"""The stateful analysis session (project document sections 20-28).

The LLM (or a script) drives a session only through `step(name, args)`: an MCP tool name or a harness
action. The harness decides whether the step is allowed in the current state, executes it, logs it and
returns a structured result. Invalid steps are refused and logged (they feed the harness metrics of
section 30: invalid tool-call rate, unsupported conclusions, numerical hallucination attempts).

    LLM reasons and explains. Python tools calculate. The harness controls. Backtests verify.
    Evidence is logged. A human makes the final decision.
"""
from __future__ import annotations

import inspect
import json
import re
import time
import uuid
from dataclasses import asdict
from datetime import datetime

import pandas as pd

from .. import config, quality, tools
from ..data import load_universe
from ..sector import ALL_SECTORS
from . import dates as D
from . import evidence as E
from .contradictions import find_contradictions, unsupported_candidates
from .entities import question_entities
from .states import (ACTIONS, CANDIDATE_SOURCES, CANDIDATES, DISCLAIMER, GATE_ALLOWED, HARNESS_ACTIONS,
                     MANDATORY, NOT_IN_UNIVERSE, PLANNABLE, REQUIRED_TOOL, REVIEW_DECISIONS, SESSION_TOOLS,
                     STATE_ACTIONS,
                     STATE_TOOLS, STATES, HarnessConfig)
from .store import Store, dumps, now, observed_summary

FUNDAMENTAL_TOOLS = {"get_fundamental_metrics", "calculate_fundamental_change"}
MACRO_TOOLS = {"get_macro_context"}
BACK_FROM = STATES.index("BUILD_EVIDENCE")          # going back is allowed from here ...
BACK_LIMIT = STATES.index("RISK_GATE")               # ... until the risk gate has been entered
BACK_TO_MIN = STATES.index("LOAD_MARKET_DATA")       # ... and only to analysis states
# Mandatory states that become skippable when the question is unanswerable from the start (blocked): the
# gate, the conclusion, the human review and the log can never be skipped.
UNSAFE_SKIPPABLE = {"LOAD_MARKET_DATA", "CHECK_DATA_QUALITY", "BUILD_EVIDENCE", "RUN_BACKTEST"}
DATE_PARAMS = {"start", "end", "date", "in_sample_start", "in_sample_end", "out_sample_start", "out_sample_end"}
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# When the question asks for an analysis that was not run (session.unmet_capabilities), the only acceptable
# conclusions are these: any other label would judge a signal that was never tested, which misleads more than
# saying that the analysis was not done.
NOT_ANALYSED_ACTIONS = ("INVESTIGATE", "ANALYSIS_UNSAFE")


def _without_as_of(obj):
    """Copy of a tool output without its "as_of" stamps (the data cut-off, the same on every output)."""
    if isinstance(obj, dict):
        return {k: _without_as_of(v) for k, v in obj.items() if k != "as_of"}
    if isinstance(obj, list):
        return [_without_as_of(v) for v in obj]
    return obj


def _clean_args(args: dict) -> dict:
    """Small models often fill optional parameters with "", "null" or "None": treat those as not given."""
    return {k: v for k, v in dict(args).items()
            if not (v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none")))}


def _bad_date_args(args: dict) -> dict:
    """Date arguments must be YYYY-MM-DD and real dates: one unambiguous format, so that the look-ahead check
    is exact (a '10/15/2026' or '15 Ekim 2026' would otherwise slip past or be parsed differently)."""
    bad = {}
    for k, v in args.items():
        if k in DATE_PARAMS and v is not None:
            ok = isinstance(v, str) and _ISO_DAY.match(v.strip())
            if ok:
                try:
                    pd.Timestamp(v)
                except ValueError:
                    ok = False
            if not ok:
                bad[k] = v
    return bad


def _by_code(issues: list[dict], limit: int = 12) -> list[str]:
    """Gate findings grouped by code, so that no kind of finding is cut by a repeated one (observed: 5 of the 8
    warnings shown were the same OUTLIER_DOMINATES and the others were cut)."""
    groups: dict[str, list[str]] = {}
    for i in issues:
        groups.setdefault(i["code"], []).append(i["detail"])
    return [d[0] if len(d) == 1 else f"{c} x{len(d)}: {d[0]}" for c, d in groups.items()][:limit]


class AnalysisSession:
    def __init__(self, question: str, harness_config: HarnessConfig | None = None, db_path=None,
                 analysis_id: str | None = None, tool_backend=None):
        """tool_backend(name, args) -> dict executes a deterministic tool. Default: the in-process registry
        (the same functions mcp_server.py exposes with --raw-tools); an MCP client can be plugged in here."""
        self.cfg = harness_config or HarnessConfig()
        self._run_tool = tool_backend or (lambda n, a: tools.REGISTRY[n](**a))
        self.id = analysis_id or f"A{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.question = question
        self.state = "START"
        self.visited, self.skipped = ["START"], {}
        self.calls: dict[str, dict] = {}
        self.evidence: dict[str, dict] = {}
        self.previews: list[dict] = []
        self.universe = self.period = None
        self.plan: list[str] | None = None           # analysis states the orchestrator planned (plan_analysis)
        self.issues: list[dict] = []                 # harness-level gate issues (question after AS_OF, ...)
        self.gate = self.gate_report = None
        self.conclusion = None
        self.attempts = 0
        self.review_result = None
        self.closed = False
        self.seq = 0
        self.steps: list[dict] = []
        self._succeeded: dict = {}                   # (state, name, args) -> call/evidence id of a successful step
        self.store = Store(db_path)
        self.store.create_session(self.id, question, asdict(self.cfg))
        for d in D.future_spans(question):
            self.issues.append(quality._issue("LOOKAHEAD_DATE_AFTER_AS_OF",
                                              f"the question refers to {d}, after the analysis date {config.AS_OF}"))
        # the stocks the question names are read from the question, like its dates: the model cannot leave a
        # named stock out of the analysis (see entities.py)
        self.named = question_entities(question, set(load_universe()["ticker"]))
        # The question's dates are language ('Haziran 2025 itibarıyla', '31.03.25'): the MODEL reads them and
        # declares them in select_universe; the harness verifies each declaration (dates.check_declaration) and
        # derives from it the analysis date, the period start and the dates a tool call may use. date_spans are
        # the date-like places of the question: every one must be declared (the model cannot skip a date).
        self.date_spans = [sp.text for sp in D.date_spans(question)]
        self.question_date: str | None = None        # analysis date read from the question (select_universe)
        self.question_start: str | None = None       # period start the question gives (select_universe)
        self.question_days: list[str] = []           # every day the declared dates begin or end on
        for t in self.named["unknown"]:
            self.issues.append(quality._issue("UNKNOWN_TICKER_OR_NO_PRICES",
                                              f"the question names {t}, which is not in the study universe "
                                              "(config/universe.csv): there is no data for it", ticker=t))
        available = tools.param_choices()["index"]
        for x in self.named["indices"]:
            if x not in available:
                self.issues.append(quality._issue("INDEX_NOT_IN_DATA",
                                                  f"the question names {x}, a Borsa Istanbul index; the system has "
                                                  f"data only for {available}: {x} cannot be measured"))

    # ------------------------------------------------------------------ helpers
    def _result(self, ok: bool, code: str, detail: str = "", kind: str = "action", name: str = "", args=None,
                **extra) -> dict:
        self.seq += 1
        rec = {"seq": self.seq, "state": self.state, "kind": kind, "name": name, "ok": ok, "code": code}
        self.steps.append(rec)
        self.store.log_step(self.id, self.seq, self.state, kind, name, args or {}, ok, code, detail)
        return {"ok": ok, "code": code, "detail": detail, "state": self.state, **extra}

    @property
    def analysis_date(self) -> str:
        """The date the question is asked at. Nothing after it may be used, not only nothing after AS_OF:
        'as of 30.06.2025' must not see July 2025. It comes from the question's dates as the model declared
        them and the harness verified them in select_universe (_read_dates); without a date in the question, the
        selected period end; otherwise AS_OF."""
        return self.question_date or (self.period or {}).get("end") or config.AS_OF

    @property
    def tool_dates(self) -> list[str] | None:
        """The dates a tool call may use when the QUESTION defines its period (two or more dates, a year, or a
        'since' date): the question's dates and the analysis date. Observed: the date range of a call was left to
        the model, which could start a '01.01.2024 – 10.09.2026' study anywhere; the evaluation checks 'the right
        date range'. None when the question gives no start (no date, or only an 'as of' date): a relative period
        ('son 6 ayda') cannot be written with the question's dates, and the look-ahead check still applies."""
        if not self.question_start:
            return None
        return sorted(set(self.question_days) | {self.analysis_date, self.question_start})

    @property
    def blocked(self) -> bool:
        """The question itself is unanswerable (date after AS_OF, stock outside the universe): the outcome can
        only be ANALYSIS_UNSAFE, so analysis, evidence and backtest states may be skipped (with a reason)."""
        return any(i["severity"] in ("HARD_BLOCK", "ANALYSIS_UNSAFE") for i in self.issues)

    def question_events(self) -> set[str]:
        """The event families the question names (events.EVENT_TERMS, every family); empty when it names none.
        The analysis of such a question is an analysis of one of those events."""
        from ..events import EVENT_TERMS, UNDIRECTED_TERMS
        q = self.question
        out = {name for name, pattern in EVENT_TERMS.items() if re.search(pattern, q, re.IGNORECASE)}
        for pattern, events in UNDIRECTED_TERMS.items():
            if re.search(pattern, q, re.IGNORECASE) and not out & events:
                out |= events
        return out

    def _event_off_question(self, name: str, args: dict) -> str | None:
        """Refusal of an event analysis of another event than the one the question names. Observed: a question
        naming one event family was analysed with another family (including one with the opposite direction),
        and the answer described an event the question did not ask about."""
        if not self.cfg.enforce_states:
            return None
        if name == "detect_reversal_events":
            event = args.get("event") or "BB_LOWER_TOUCH"
        elif name == "run_backtest" and isinstance(args.get("strategy"), dict) \
                and args["strategy"].get("type") == "technical_event":
            event = args["strategy"].get("event")
        else:
            return None
        named = self.question_events()
        if not named or event in named:
            return None
        return (f"the question names the event {sorted(named)}, but the call analyses {event}: analyse the event "
                f"the question asks about (event={sorted(named)[0] if len(named) == 1 else sorted(named)}); "
                "describe extra requirements with `conditions` (e.g. RSI_BELOW_30)")

    def candidate_edge_problems(self) -> list[str]:
        """Why no *_CANDIDATE label is supported by the analysis outputs (empty = a candidate may be given).
        A candidate claims an edge, so the outputs must show one (a success rate means something only against the
        base rate): some analysed group of the event analysis (ALL or a requested
        condition) succeeds more often than the unconditional base rate of the same horizon, significantly (exact
        binomial test, p < config.CANDIDATE_MAX_P_VALUE). Buy-and-hold is shown in decision_context but is no gate:
        an event strategy is invested a fraction of the time, so its total return against a fully invested
        buy-and-hold measures market exposure, not the signal (the base rate compares like with like)."""
        out = []
        rev = [c for c in self.calls.values() if c["tool"] == "detect_reversal_events" and c["status"] == "ok"]
        if rev:
            groups = (rev[-1]["output"].get("conditions") or {}).items()
            ok = [n for n, g in groups if g.get("success_rate_5d") is not None and g.get("base_rate_5d") is not None
                  and g["success_rate_5d"] > g["base_rate_5d"] and g.get("binom_p_value_5d") is not None
                  and g["binom_p_value_5d"] < config.CANDIDATE_MAX_P_VALUE]
            if not ok:
                out.append(f"no analysed group beats the base rate significantly (binomial p < "
                           f"{config.CANDIDATE_MAX_P_VALUE})")
        return out

    def unmet_capabilities(self) -> list[str]:
        """Analyses the question asks for that were not run, as messages: the question names an event family
        (question_events) and no successful event analysis of any of those families was made."""
        named = self.question_events()
        if not named:
            return []
        done = {c["args"].get("event") or "BB_LOWER_TOUCH" for c in self.calls.values()
                if c["tool"] == "detect_reversal_events" and c["status"] == "ok"}
        if done & named:
            return []
        return [f"the question asks about {sorted(named)} and no event analysis of it was run "
                f"(detect_reversal_events with one of these events)"]

    def legal_actions(self) -> list[str]:
        """Actions that the deterministic rules can accept now: the gate's allowed set, and a candidate label
        only with committed evidence from its own analysis tool and from run_backtest. Offering only these
        changes no rule; it keeps the model from choosing an action that is certain to be rejected."""
        acts = list(ACTIONS)
        if not self.cfg.enforce_evidence:
            return acts
        if self.blocked:
            return ["ANALYSIS_UNSAFE"]
        if self.gate:
            acts = [a for a in acts if a in GATE_ALLOWED[self.gate]]
        if self.unmet_capabilities():
            acts = [a for a in acts if a in NOT_ANALYSED_ACTIONS]
        if self.candidate_edge_problems():
            acts = [a for a in acts if a not in CANDIDATES]
        used = {e["tool"] for e in self.evidence.values()}
        contradicted = self.contradictions()["blocking"]
        return [a for a in acts if a not in CANDIDATES
                or (used & CANDIDATE_SOURCES[a] and "run_backtest" in used and a not in contradicted)]

    def _this_visit(self) -> list[dict]:
        """Steps of the current visit of this state (since the harness last entered it), oldest first. A state
        entered again by going back is a new visit: what was done in an earlier visit does not count there."""
        out = []
        for r in reversed(self.steps):
            if r["state"] != self.state:
                break
            out.append(r)
        return out[::-1]

    def tools_this_visit(self) -> list[str]:
        """Tools called successfully during the current visit of this state, in order."""
        return [r["name"] for r in self._this_visit() if r["kind"] == "tool" and r["ok"]]

    def repeated_here(self) -> set[str]:
        """Tools whose identical successful call was repeated during the current visit of this state. Their
        result is already there (deterministic), so offering them again only invites another repeat."""
        return {r["name"] for r in self._this_visit() if r["code"] == "REPEATED_STEP" and r["kind"] == "tool"}

    def contradictions(self) -> dict:
        """Orchestrator contradiction check over every successful call of the session (doc section 20)."""
        if not self.cfg.enforce_evidence:
            return {"blocking": {}, "info": []}
        res = find_contradictions(self.calls)
        # a candidate must also be supported by the COMMITTED evidence, not only uncontradicted (doc section 25)
        for a, fs in unsupported_candidates(self.evidence, self.calls, (self.universe or {}).get("tickers")).items():
            res["blocking"].setdefault(a, []).extend(fs)
        return res

    def legal_advance_targets(self) -> list[str]:
        """States that advance(to=...) can reach now: forward, the planned optional states and the next
        mandatory state (never past it); backward, the analysis states while that is allowed; never the current
        state. Used to constrain the model's choice; advance() itself enforces the same rules."""
        i = STATES.index(self.state)
        if not self.cfg.enforce_states:
            return [s for s in STATES if s != self.state]
        if self.blocked and self.universe and i < STATES.index("RISK_GATE"):
            # unanswerable question: straight to the gate, once the (mandatory) universe step is done. Before it,
            # offering RISK_GATE only produced refusals (observed: 4 x MANDATORY_STATE_SKIP from START)
            return ["RISK_GATE"]
        out = []
        nxt = self._next_required()
        if nxt is not None:
            out = [nxt]                             # with a plan: exactly the next planned (unvisited) or mandatory
        else:
            for s in STATES[i + 1:]:
                skippable_mandatory = self.blocked and s in UNSAFE_SKIPPABLE
                if s in MANDATORY and not skippable_mandatory:
                    out.append(s)
                    break
                if s in PLANNABLE:
                    out.append(s)
        if BACK_FROM <= i < BACK_LIMIT:
            dead = self.unproductive_back_targets()
            out = [s for s in STATES[BACK_TO_MIN:i] if s not in dead] + out
        return out

    def unproductive_back_targets(self) -> set[str]:
        """States that the analysis went back to and that produced no new successful tool call during that last
        backward visit. Going back is for gathering MORE data; going back again to a state that gave nothing new
        is a loop (observed: BUILD_EVIDENCE <-> CHECK_DATA_QUALITY 13 times, each time repeating the same
        check). Derived from the step log, so it holds for every state and every kind of oscillation."""
        blocks: list[tuple[str, list[dict]]] = []
        for r in self.steps:
            if blocks and blocks[-1][0] == r["state"]:
                blocks[-1][1].append(r)
            else:
                blocks.append((r["state"], [r]))
        dead = set()
        for k in range(1, len(blocks)):
            st, rows = blocks[k]
            if STATES.index(st) < STATES.index(blocks[k - 1][0]):          # entered by going back
                produced = any(r["kind"] == "tool" and r["code"] == "OK" for r in rows)
                (dead.discard if produced else dead.add)(st)
        if blocks and blocks[-1][0] == self.state:
            dead.discard(self.state)                                       # the visit in progress is not over
        return dead

    def _next_required(self) -> str | None:
        """With a plan: the next state the analysis must go through, i.e. the next mandatory state or the next
        PLANNED state not visited yet. A plan is a commitment: the model cannot skip what it planned (observed:
        LOAD_FUNDAMENTALS planned, then skipped, so a fundamentals question had no fundamentals). None without a
        plan or harness enforcement."""
        if self.plan is None or not self.cfg.enforce_states:
            return None
        i = STATES.index(self.state)
        for s in STATES[i + 1:]:
            if (s in MANDATORY and not (self.blocked and s in UNSAFE_SKIPPABLE)) or \
                    (s in self.plan and s not in self.visited):
                return s
        return None

    def allowed_tools(self) -> list[str]:
        return list(tools.REGISTRY) if not self.cfg.enforce_states else list(STATE_TOOLS[self.state])

    def allowed_actions(self) -> list[str]:
        if self.closed:
            return []
        return list(HARNESS_ACTIONS) if not self.cfg.enforce_states else ["advance"] + STATE_ACTIONS.get(self.state, [])

    def _guard(self, action: str, args) -> dict | None:
        if self.closed:
            return self._result(False, "SESSION_CLOSED", "the analysis is closed", name=action, args=args)
        if self.cfg.enforce_states and action not in self.allowed_actions():
            where = [s for s, a in STATE_ACTIONS.items() if action in a]
            return self._result(False, "ACTION_NOT_ALLOWED_IN_STATE",
                                f"'{action}' is allowed in {where}, current state is {self.state}",
                                name=action, args=args)
        return None

    def observation(self) -> dict:
        """What the agent sees before its next step."""
        i = STATES.index(self.state)
        nxt = STATES[i + 1] if i + 1 < len(STATES) else None
        skippable = []
        for s in STATES[i + 1:]:
            if s in MANDATORY:
                break
            skippable.append(s)
        obs = {"analysis_id": self.id, "question": self.question, "state": self.state, "next_state": nxt,
               "skippable_before_next_mandatory": skippable, "plan": self.plan, "allowed_tools": self.allowed_tools(),
               "allowed_actions": self.allowed_actions(), "universe": self.universe, "period": self.period,
               "calls": [{"call_id": c, "tool": v["tool"], "status": v["status"]} for c, v in self.calls.items()],
               "evidence": [{"eid": e["eid"], "meaning": e["meaning"], "value": e["value"]}
                            for e in self.evidence.values()],
               "gate": self.gate, "as_of": config.AS_OF, "analysis_date": self.analysis_date,
               "next": self.next_hint()}
        if self.cfg.memory and self.universe:
            obs["past_cases"] = self.store.past_cases(self.universe["tickers"], self.id)
        return obs

    # ------------------------------------------------------------------ the single entry point
    def step(self, name: str, args: dict | None = None) -> dict:
        if args is None:
            args = {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return self._result(False, "BAD_ARGUMENTS", "call as step(name: str, args: dict) — arguments must be a "
                                "JSON object of named parameters", name=str(name), args={"raw": str(args)[:200]})
        args = _clean_args(args)
        key = (self.state, name, dumps(args))
        if name != "advance" and key in self._succeeded:
            prev = self._succeeded[key]
            return self._result(False, "REPEATED_STEP",
                                f"'{name}' with these arguments already succeeded in {self.state}"
                                + (f" ({prev})" if isinstance(prev, str) else "")
                                + "; results are deterministic, so reuse it. " + self.next_hint(),
                                kind="tool" if name in tools.REGISTRY else "action", name=name, args=args)
        if name in tools.REGISTRY:
            res = self.call_tool(name, args)
        elif name in HARNESS_ACTIONS:
            fn = getattr(self, name)
            try:
                inspect.signature(fn).bind(**args)
            except TypeError as ex:
                return self._result(False, "BAD_ARGUMENTS", f"{name}{inspect.signature(fn)}: {ex}", name=name,
                                    args=args)
            res = fn(**args)
        else:
            return self._result(False, "UNKNOWN_NAME", f"'{name}' is neither a tool nor a harness action. Tools now: "
                                f"{self.allowed_tools()}; actions now: {self.allowed_actions()}", name=name, args=args)
        if res.get("ok") and name != "advance":
            self._succeeded[key] = res.get("call_id") or res.get("eid") or True
        if not self.closed:
            res["next"] = self.next_hint()
        return res

    def next_hint(self) -> str:
        """Deterministic guidance for the next step, from the exit conditions (procedural memory)."""
        s = self.state
        made_here = bool(self.tools_this_visit())
        if s == "START":
            return "Call advance."
        if self.blocked and STATES.index(s) < STATES.index("RISK_GATE") and (s != "SELECT_UNIVERSE" or self.universe):
            why = "; ".join(i["detail"] for i in self.issues if i["severity"] in ("HARD_BLOCK", "ANALYSIS_UNSAFE"))
            return (f"This question cannot be analysed ({why}). Call advance(to='RISK_GATE', reason=...) and then "
                    "conclude ANALYSIS_UNSAFE, explaining why.")
        if s == "SELECT_UNIVERSE":
            if not self.universe:
                hint = ("Call select_universe: tickers and/or sector; end = the date the question asks about; leave "
                        "start empty so that the full history (statistics, backtests) is used.")
                if self.date_spans and not self.blocked:
                    hint += f" The harness reads the question's dates {self.date_spans} and sets start and end."
                    if self.dates_to_declare:
                        hint += (f" It cannot read {self.dates_to_declare} alone: declare each in question_dates "
                                 "as {quote: the words of the question, first_day, last_day} (YYYY-MM-DD; one day: "
                                 "first_day = last_day).")
                    if len(self.date_spans) == 1:
                        hint += (" The question has one date: give date_role AS_OF (it asks about the situation "
                                 "on that date), SINCE (about the period from that date to the data end "
                                 f"{config.AS_OF}) or DURING (about that month or year itself).")
                return hint
            if self.plan is None and self.cfg.enforce_states:
                return ("The universe is selected. Call plan_analysis(states=[...]) with ONLY the analysis states this "
                        f"question needs, from {PLANNABLE}; the others will be skipped. Then call advance.")
            return "Call advance."
        if s in REQUIRED_TOOL and not self._has_run(REQUIRED_TOOL[s]):
            if REQUIRED_TOOL[s] in tools.HARNESS_FILLED and self.cfg.enforce_states:
                return f"Call {REQUIRED_TOOL[s]} with no arguments: {tools.HARNESS_FILLED[REQUIRED_TOOL[s]]}."
            return f"Call {REQUIRED_TOOL[s]} (mandatory in this state), with the rule or tickers behind the question."
        if s == "CHECK_DATA_QUALITY":
            return "Data quality checked. Call advance (or advance(to=..., reason=...) to the next state you need)."
        if s == "BUILD_EVIDENCE":
            if not self.evidence:
                return ("Commit the few values that answer the question (at most "
                        f"{self.cfg.max_evidence_items} in total, keep room for a backtest result): "
                        "commit_evidence(call_id, path) with a path from PATHS.")
            if len(self.evidence) >= self.cfg.max_evidence_items - 1:
                return "Enough evidence: call advance (keep the last slot for a backtest result)."
            return "Commit another value only if a part of the question is still unanswered; otherwise call advance."
        if s == "RUN_BACKTEST":
            from .contradictions import BACKTEST_RESULT_TEXT, is_backtest_result
            if not any(e["tool"] == "run_backtest" and is_backtest_result(e["path"]) for e in self.evidence.values()):
                return ("Commit the key backtest RESULT with commit_evidence (path from PATHS), then advance: "
                        f"{BACKTEST_RESULT_TEXT}; not only a count. This is the last chance to commit evidence: a "
                        "candidate conclusion needs its backtest result committed.")
            return "Call advance."
        if s == "RISK_GATE":
            return f"Risk gate: {self.gate}. Call advance."
        if s == "GENERATE_EXPLANATION" and self.blocked and not self.evidence:
            # the reason is the gate's own finding, so the explanation states the real one (observed: an unknown
            # stock explained as 'data after the analysis date')
            why = "; ".join(i["detail"] for i in self.issues if i["severity"] in ("HARD_BLOCK", "ANALYSIS_UNSAFE"))
            return ("Call conclude with action ANALYSIS_UNSAFE. There is NO committed evidence: do not cite any "
                    f"evidence id (E1, E2, ...); explain in words why the question cannot be analysed: {why}.")
        if s == "GENERATE_EXPLANATION":
            allowed = self.legal_actions()
            blocked = self.contradictions()["blocking"]
            why = " ".join(f"{a} is not possible: {f[0]['rule']} ({f[0]['detail'][:160]})." for a, f in blocked.items())
            return (f"Call conclude(action, explanation). Allowed actions now: {allowed}. {why} Answer each part of "
                    "the question with the evidence that supports it (see 'evidence': meaning and value), cite the "
                    "ids and use only committed numbers.").replace("  ", " ")
        if s in ("HUMAN_REVIEW", "LOG_AND_CLOSE"):
            return "The runner handles review and closing."
        # list the tools of this state not called yet: 'call one tool, then advance' made the model skip the tool
        # that answered the question (observed twice: calculate_fundamental_change never called for 1/5/20-day
        # reactions). Repeats stay excluded (REPEATED_STEP, repeated_here) and the call budget still applies.
        called = set(self.tools_this_visit())
        left = [t for t in STATE_TOOLS[s] if t not in called and t not in SESSION_TOOLS]
        if made_here:
            if left:
                return (f"Tools of this state not called yet: {left}. Call one only if the question still needs "
                        "it; otherwise advance, or advance(to=<next state you need>, reason=...).")
            return "Done here: call advance, or advance(to=<next state you need>, reason=...)."
        if self.plan is not None and s in self.plan:
            return (f"This state is in your plan: call the tools the question needs from {STATE_TOOLS[s]}, then "
                    "advance.")
        return ("If the question needs this state's tools, call one; otherwise advance(to=<next state you need>, "
                "reason=...).")

    # ------------------------------------------------------------------ MCP tools
    def call_tool(self, name: str, args: dict | None = None) -> dict:
        if args is not None and not isinstance(args, dict):
            return self._result(False, "BAD_ARGUMENTS", "tool arguments must be a JSON object of named parameters",
                                "tool", str(name), {"raw": str(args)[:200]})
        args = _clean_args(args or {})
        if self.closed:
            return self._result(False, "SESSION_CLOSED", "the analysis is closed", "tool", name, args)
        if name not in tools.REGISTRY:
            return self._result(False, "UNKNOWN_TOOL", f"tools: {sorted(tools.REGISTRY)}", "tool", name, args)
        if name not in self.allowed_tools():
            home = [s for s, t in STATE_TOOLS.items() if name in t]
            return self._result(False, "TOOL_NOT_ALLOWED_IN_STATE",
                                f"'{name}' belongs to {home}; tools allowed in {self.state}: {self.allowed_tools()}",
                                "tool", name, args)
        if name in tools.HARNESS_FILLED and self.cfg.enforce_states:
            plan, per = self.plan or [], self.period or {}
            args = {"tickers": list((self.universe or {}).get("tickers", [])), "start": per.get("start"),
                    "end": per.get("end"), "needs_fundamentals": "LOAD_FUNDAMENTALS" in plan,
                    "needs_macro": "LOAD_MACRO_CONTEXT" in plan}
        hidden = sorted(set(args) & set(tools.HIDDEN_FROM_MODEL)) if self.cfg.enforce_states else []
        if hidden:
            return self._result(False, "BAD_ARGUMENTS", f"{hidden} cannot be set in the harness: "
                                + "; ".join(tools.HIDDEN_FROM_MODEL[h] for h in hidden), "tool", name, args)
        fn = tools.REGISTRY[name]
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as ex:
            return self._result(False, "BAD_ARGUMENTS", f"{name}{inspect.signature(fn)}: {ex}", "tool", name, args)
        bad_dates = _bad_date_args(args)
        if bad_dates:
            return self._result(False, "BAD_ARGUMENTS", f"dates must be YYYY-MM-DD: {bad_dates}", "tool", name, args)
        off_event = self._event_off_question(name, args)
        if off_event:
            return self._result(False, "BAD_ARGUMENTS", off_event, "tool", name, args)
        future = [d for d in E._dates_in(dumps(args)) if d > self.analysis_date]
        if future:
            return self._result(False, "LOOKAHEAD_REQUEST",
                                f"{future} after the analysis date of this question ({self.analysis_date}): nothing "
                                "later can be used; leave the date out (the harness uses the analysis date) or, if "
                                "the question needs it, conclude ANALYSIS_UNSAFE", "tool", name, args)
        allowed = self.tool_dates if self.cfg.enforce_states else None
        off = {k: v for k, v in args.items() if k in DATE_PARAMS and v is not None and allowed and v not in allowed}
        if off:
            return self._result(False, "BAD_ARGUMENTS", f"{off}: the dates of this question are {allowed}; a tool "
                                "date is one of them, or left out (the harness then uses the question's period)",
                                "tool", name, args)
        if self.period:
            # missing end/date arguments default to the analysis date, never to the tools' own AS_OF default
            params = inspect.signature(fn).parameters
            inject = ["end", "date", "out_sample_end"] + ([] if args.get("out_sample_start") else ["in_sample_end"])
            for p in inject:
                if p in params and args.get(p) is None and (p != "out_sample_end" or args.get("out_sample_start")):
                    args[p] = self.analysis_date
            # ... and a missing start to the start of the period the QUESTION names (not the tool's own default);
            # without such a date (a year: '2025 yılında' is no date the harness reads, the model writes it as the
            # period) to the start of the selected period. Observed: get_macro_context(end=2025-12-31) ran from the
            # tools' default 2024-01-01 and reported two years as '2025'. With no start anywhere the period starts
            # at ANALYSIS_START, the tools' own default, so other questions are unchanged.
            if "start" in params and args.get("start") is None:
                args["start"] = self.question_start or self.period["start"]
        t0 = time.time()
        if name in SESSION_TOOLS:
            output = {"tool": name, "inputs": args, "as_of": config.AS_OF, **self.bundle(), "warnings": []}
        else:
            try:
                output = self._run_tool(name, args)
            except Exception as ex:                       # a backend failure is a tool error, never a crash
                output = {"tool": name, "inputs": args, "error": f"{type(ex).__name__}: {ex}"}
        output = json.loads(dumps(output))
        ms = int((time.time() - t0) * 1000)
        status = "error" if "error" in output else "ok"
        cid = f"C{len(self.calls) + 1}"
        self.calls[cid] = {"call_id": cid, "state": self.state, "tool": name, "args": args, "output": output,
                           "status": status}
        self.store.log_call(self.id, cid, self.state, name, args, output, status, ms)
        res = self._result(status == "ok", "OK" if status == "ok" else "TOOL_ERROR",
                           output.get("error", ""), "tool", name, args, call_id=cid)
        res["output"] = output
        return res

    # ------------------------------------------------------------------ transitions
    def _has_run(self, tool: str) -> bool:
        return any(c["tool"] == tool and c["status"] == "ok" for c in self.calls.values())

    def _exit_problem(self) -> str | None:
        s = self.state
        if not self.cfg.enforce_states:
            return None
        if s == "SELECT_UNIVERSE" and not self.universe:
            return "call select_universe first"
        if self.blocked and s in UNSAFE_SKIPPABLE:
            return None
        if s in REQUIRED_TOOL and not self._has_run(REQUIRED_TOOL[s]):
            return f"call {REQUIRED_TOOL[s]} before moving on (this state exists for it)"
        if s == "BUILD_EVIDENCE" and self.cfg.enforce_evidence and not self.evidence:
            return "commit at least one evidence item (commit_evidence) before moving on"
        if s == "GENERATE_EXPLANATION" and not self.conclusion:
            return "conclude first"
        if s == "HUMAN_REVIEW" and self.cfg.human_review and not self.review_result:
            return "record the human review first"
        return None

    def advance(self, to: str | None = None, reason: str | None = None) -> dict:
        args = {"to": to, "reason": reason}
        if self.closed:
            return self._result(False, "SESSION_CLOSED", "the analysis is closed", name="advance", args=args)
        i = STATES.index(self.state)
        if to is None:
            if i + 1 >= len(STATES):
                return self._result(False, "INVALID_TRANSITION", "LOG_AND_CLOSE is the last state: call close",
                                    name="advance", args=args)
            to = STATES[i + 1]
            if self.plan is not None and self.cfg.enforce_states:
                # next planned (unvisited) or mandatory state; the states in between are skipped as "not in the plan"
                to = self._next_required() or to
                if STATES.index(to) > i + 1 and not (reason and reason.strip()):
                    reason = "not in the analysis plan"
                    args["reason"] = reason
        to = to.strip().upper()
        if to not in STATES:
            return self._result(False, "INVALID_TRANSITION", f"unknown state '{to}'. States: {STATES}",
                                name="advance", args=args)
        j = STATES.index(to)
        if self.cfg.enforce_states:
            if j == i:
                return self._result(False, "INVALID_TRANSITION", f"already in {to}", name="advance", args=args)
            if j < i and not (BACK_FROM <= i < BACK_LIMIT and j >= BACK_TO_MIN):
                return self._result(False, "INVALID_TRANSITION",
                                    "going back is only possible from BUILD_EVIDENCE..RUN_BACKTEST to an analysis "
                                    "state (LOAD_MARKET_DATA or later), before the risk gate", name="advance", args=args)
            if j < i and to in self.unproductive_back_targets():
                return self._result(False, "INVALID_TRANSITION",
                                    f"the last time the analysis went back to {to}, nothing new was produced there; "
                                    f"go on instead: {self.legal_advance_targets()}", name="advance", args=args)
            # exit conditions apply when moving FORWARD; going back to gather more data must not require
            # finishing the state being left (moving forward again re-checks every exit condition)
            problem = self._exit_problem() if j > i else None
            if problem:
                return self._result(False, "EXIT_CONDITION_UNMET", f"{self.state}: {problem}", name="advance",
                                    args=args)
            if j > i and self.plan is not None and to in PLANNABLE and to not in self.plan:
                return self._result(False, "NOT_IN_PLAN", f"{to} is not in the analysis plan {self.plan}; reachable "
                                    f"now: {self.legal_advance_targets()}", name="advance", args=args)
            pending = self._next_required()
            if j > i and pending is not None and j > STATES.index(pending):
                return self._result(False, "PLAN_STATE_PENDING", f"{pending} comes first (it is in your plan or "
                                    "mandatory); a plan cannot be skipped", name="advance", args=args)
            between = STATES[i + 1:j] if j > i else []
            mandatory = [s for s in between if s in MANDATORY and not (self.blocked and s in UNSAFE_SKIPPABLE)]
            if mandatory:
                return self._result(False, "MANDATORY_STATE_SKIP", f"{mandatory} cannot be skipped", name="advance",
                                    args=args)
            if between and not (reason and reason.strip()):
                return self._result(False, "REASON_REQUIRED", f"skipping {between} needs a short reason",
                                    name="advance", args=args)
            for s in between:
                self.skipped[s] = reason
        if self.state == "HUMAN_REVIEW" and not self.review_result:
            self.review_result = {"decision": "PENDING", "reason": "human review disabled in this configuration",
                                  "action": None, "reviewer": None}
        self.state = to
        self.visited.append(to)
        self.store.update_session(self.id, state=to)
        if to == "RISK_GATE":
            self._run_gate()
        res = self._result(True, "OK", f"now in {to}", name="advance", args=args)
        res.update({"allowed_tools": self.allowed_tools(), "allowed_actions": self.allowed_actions()})
        if to == "RISK_GATE":
            res["gate"] = self.gate_report
        return res

    # ------------------------------------------------------------------ harness actions
    def select_universe(self, tickers: list[str] | None = None, sector: str | None = None,
                        start: str | None = None, end: str | None = None, question_dates: list | None = None,
                        date_role: str | None = None) -> dict:
        args = {"tickers": tickers, "sector": sector, "start": start, "end": end}
        if question_dates is not None or date_role is not None:
            args.update(question_dates=question_dates, date_role=date_role)
        g = self._guard("select_universe", args)
        if g:
            return g
        from ..sector import resolve_group
        known = set(load_universe()["ticker"])
        if isinstance(tickers, str):                       # "AKBNK" or "AKBNK, GARAN" -> a list, not letters
            tickers = [t for t in tickers.replace(",", " ").split() if t]
        if tickers is not None and not isinstance(tickers, (list, tuple)):
            return self._result(False, "BAD_ARGUMENTS", "tickers must be a list such as ['AKBNK', 'GARAN']",
                                name="select_universe", args=args)
        bad_dates = _bad_date_args({"start": start, "end": end})
        if bad_dates:
            return self._result(False, "BAD_ARGUMENTS", f"dates must be YYYY-MM-DD: {bad_dates}",
                                name="select_universe", args=args)
        focus = [str(t).strip().upper().replace(".IS", "") for t in (tickers or [])]
        group, members = None, []
        outside = sector == NOT_IN_UNIVERSE
        if outside:
            why = self.sector_exit_refusal()
            if why:
                return self._result(False, "BAD_ARGUMENTS", f"{why}; {NOT_IN_UNIVERSE} is only for a question "
                                    "about a sector that is not in the list", name="select_universe", args=args)
        elif sector:
            try:
                group, members = resolve_group(sector)
            except ValueError as ex:
                return self._result(False, "BAD_ARGUMENTS", str(ex), name="select_universe", args=args)
        # Issues of THIS selection: they replace the previous selection's issues only when the call succeeds,
        # so a corrected re-selection (e.g. a wrong end date fixed) unblocks the session. Issues found in the
        # question itself (no source: a date after the data, a named stock without data) are never removed.
        notes, new_issues = [], []
        named = self.named["in_universe"]
        if named:
            # the stocks the question names are always the subject; the sector is only their peer group
            added = [t for t in named if t not in focus]
            if added:
                notes.append(f"the question names {added}: they are analysed")
            focus = list(dict.fromkeys(named + focus))
            if members and not set(named) <= set(members):
                uni = load_universe().set_index("ticker")["sector_group"]
                own = sorted({uni[t] for t in named})
                notes.append(f"sector {group} does not contain {[t for t in named if t not in members]}; peer group "
                             f"= {'their own sector ' + own[0] if len(own) == 1 else 'none (different sectors)'}")
                group, members = resolve_group(own[0]) if len(own) == 1 else (None, [])
        if group == ALL_SECTORS and not focus:
            focus = list(load_universe("core")["ticker"])   # the universe-wide scan: the study's own stocks
        focus = focus or members
        if outside:
            new_issues.append(quality._issue("SECTOR_NOT_IN_UNIVERSE",
                                             "the sector the question asks about is not in the study universe "
                                             "(config/universe.csv): there are no peer data for it",
                                             source="select_universe"))
            notes.append("the question's sector is not in the study universe: the analysis will be ANALYSIS_UNSAFE")
        elif not focus:
            return self._result(False, "BAD_ARGUMENTS", "give tickers and/or a sector", name="select_universe",
                                args=args)
        if len(focus) > self.cfg.max_focus_tickers:
            return self._result(False, "BAD_ARGUMENTS", f"at most {self.cfg.max_focus_tickers} focus tickers",
                                name="select_universe", args=args)
        from_question = [i for i in self.issues if i.get("source") != "select_universe"]
        flagged = {i.get("ticker") for i in from_question}             # already an issue of the question itself
        for t in self.named["unknown"]:
            notes.append(f"the question names {t}, which is not in the study universe: the analysis will be "
                         "ANALYSIS_UNSAFE")
        unknown = [t for t in focus if t not in known and t not in flagged]
        for t in unknown:
            new_issues.append(quality._issue("UNKNOWN_TICKER_OR_NO_PRICES",
                                             f"{t} is not in the study universe (config/universe.csv)", ticker=t,
                                             source="select_universe"))
            notes.append(f"{t} is not in the study universe: the analysis will be ANALYSIS_UNSAFE")
        try:
            s = pd.Timestamp(start or config.ANALYSIS_START)
            e_req = pd.Timestamp(end or config.AS_OF)
        except ValueError as ex:
            return self._result(False, "BAD_ARGUMENTS", f"dates must be YYYY-MM-DD: {ex}", name="select_universe",
                                args=args)
        # an unanswerable question (a date after the data, a stock without data) takes the short safe path:
        # its dates need no declaration. What the dates give is kept only if this selection succeeds.
        q_date, q_start, q_days, read = None, None, [], None
        unanswerable = any(i["severity"] in ("HARD_BLOCK", "ANALYSIS_UNSAFE") for i in from_question)
        if (self.date_spans or question_dates) and not unanswerable:
            if question_dates is not None or self.cfg.enforce_states:  # reduced configurations: dates unverified
                problem, read = self._read_dates(question_dates, date_role)
                if problem:
                    return self._result(False, "BAD_ARGUMENTS", problem, name="select_universe", args=args)
        if read:
            analysis, q_start, q_days, note = read
            e_req = pd.Timestamp(analysis)
            q_date = analysis if analysis <= config.AS_OF else None
            notes.append(note)
        if e_req > pd.Timestamp(config.AS_OF):
            new_issues.append(quality._issue("LOOKAHEAD_DATE_AFTER_AS_OF",
                                             f"requested period ends {e_req.date()}, after {config.AS_OF}",
                                             source="select_universe"))
            notes.append(f"period end {e_req.date()} is after the analysis date {config.AS_OF}: ANALYSIS_UNSAFE")
        if not start and q_start:
            s = pd.Timestamp(q_start)
        e = min(e_req, pd.Timestamp(config.AS_OF))
        if q_date and e > pd.Timestamp(q_date):
            e = pd.Timestamp(q_date)
            notes.append(f"period end set to {q_date}, the date the question is asked at")
        # The data start bounds the period like AS_OF does: bars before ANALYSIS_START are indicator warm-up only.
        # A period wholly before it has no data ('31.12.2023 itibarıyla', '2023 yılında'): ANALYSIS_UNSAFE (it
        # was refused as 'start after end', which the model repeated until the session was aborted). A period
        # that only starts before it ('2023'ten beri') is read from the data start, as one running past the data
        # end is read up to AS_OF.
        data_start = pd.Timestamp(config.ANALYSIS_START)
        if e < data_start:
            new_issues.append(quality._issue("PERIOD_BEFORE_DATA",
                                             f"requested period ends {e.date()}, before the data start "
                                             f"{config.ANALYSIS_START}", source="select_universe"))
            notes.append(f"period end {e.date()} is before the data start {config.ANALYSIS_START}: ANALYSIS_UNSAFE")
            s = min(s, e)
        elif s < data_start:
            notes.append(f"period start {s.date()} is before the data start {config.ANALYSIS_START}: the analysis "
                         f"starts at {config.ANALYSIS_START}")
            s = data_start
            q_start = max(q_start, config.ANALYSIS_START) if q_start else q_start
            q_days = sorted({max(d, config.ANALYSIS_START) for d in q_days})
        if s > e:
            return self._result(False, "BAD_ARGUMENTS", f"start {s.date()} is after end {e.date()}",
                                name="select_universe", args=args)
        # the selection succeeded: its issues and its reading of the question's dates replace the previous ones
        self.issues = from_question + new_issues
        self.question_date, self.question_start, self.question_days = q_date, q_start, q_days
        self.universe = {"tickers": focus, "sector_group": group, "peers": members}
        self.period = {"start": str(s.date()), "end": str(e.date())}
        self.store.update_session(self.id, universe=self.universe, period=self.period)
        res = self._result(True, "OK", "; ".join(notes), name="select_universe", args=args,
                           universe=self.universe, period=self.period)
        if self.cfg.memory:
            res["past_cases"] = self.store.past_cases(focus, self.id)
        return res

    def sector_exit_refusal(self) -> str | None:
        """Why NOT_IN_UNIVERSE cannot be accepted for this question, or None. The model reads the question; the
        harness checks what it can read itself: a question naming a sector or a stock of the study universe has
        an analysable subject (observed: for stock-only questions the model chose the exit, and two answerable
        questions became ANALYSIS_UNSAFE). The same rule decides whether the exit is OFFERED (agent): refused but
        offered, the model repeated the identical call 8 times (temperature 0) until the session was aborted."""
        from ..sector import sectors_named_in
        named_sectors = sectors_named_in(self.question)
        if named_sectors:
            return f"the question names {named_sectors}, a sector of the study universe: choose it"
        if self.named["in_universe"]:
            return (f"the question names {self.named['in_universe']}, stocks of the study universe: give them as "
                    "tickers (a question about stocks needs no sector)")
        return None

    @property
    def dates_to_declare(self) -> list[str]:
        """Date-like places of the question the harness cannot read alone: several readings ('9/10/2026': 10
        September or 9 October) or none ('10 Eylül': no year). Every other date has one reading, which the harness
        takes itself (dates.py: CLDR data, no formats written by hand). Observed: asked to declare every date,
        qwen2.5:7b attached the period '01.01.2024 – 10.09.2026' to the quote '01.01.2024' and the session was
        aborted; declaring a date the harness reads exactly only gave the model a chance to get it wrong."""
        return [sp.text for sp in D.date_spans(self.question) if len(sp.readings) != 1]

    def _read_dates(self, declared, role) -> tuple[str | None, tuple | None]:
        """The question's dates; (problem, (analysis date, period start or None, days, note)). A date with one
        reading is read by the harness; the model declares the others (dates_to_declare) and may declare any,
        each declaration checked against what the question writes (dates.check_declaration). A quote without any
        date-like place ('geçen yıl') cannot be checked, so it is accepted only when the question writes no date.
        One date or period needs its role: AS_OF (the analysis date is its last day, the start is free), SINCE
        (from its first day to the data end) or DURING (its first to last day). Several dates form the period
        from the earliest to the latest. A period running past the data end is read up to the data end."""
        declared = [] if declared is None else declared
        if not isinstance(declared, list) or not all(isinstance(x, dict) for x in declared):
            return ("question_dates must be a list of {quote, first_day, last_day} for the dates "
                    f"{self.dates_to_declare}"), None
        spans = D.date_spans(self.question)
        covered, intervals = [], []
        for x in declared:
            quote, first, last = x.get("quote"), x.get("first_day"), x.get("last_day")
            why = D.check_declaration(self.question, quote, first, last)
            if why:
                return why, None
            if spans and first is not None and not D.date_spans(quote):
                return (f"'{quote}' writes no date, but the question does: quote its dates {self.date_spans} "
                        "instead"), None
            covered += [m.span() for m in re.finditer(re.escape(quote), self.question)]
            if first is not None:
                intervals.append((first, last if first > config.AS_OF else min(last, config.AS_OF), quote))
        undeclared = [sp for sp in spans if not any(a <= sp.start and sp.end <= b for a, b in covered)]
        missing = [sp for sp in undeclared if len(sp.readings) != 1]
        if missing:
            return "; ".join(f"declare '{sp.text}' in question_dates: " + (
                " or ".join(f"first_day = last_day = {a}" if a == b else f"first_day = {a}, last_day = {b}"
                            for a, b in sp.readings) if sp.readings else "its year is not written: give the day")
                for sp in missing), None
        for sp in undeclared:                          # one reading: the harness reads it
            a, b = sp.readings[0]
            intervals.append((a, b if a > config.AS_OF else min(b, config.AS_OF), sp.text))
        if not intervals:
            return None, None
        days = sorted({d for a, b, _ in intervals for d in (a, b)})
        if len(intervals) == 1:
            if role not in ("AS_OF", "SINCE", "DURING"):
                return "give date_role: AS_OF, SINCE or DURING (the question has one date or period)", None
            a, b, q = intervals[0]
            analysis, q_start = {"AS_OF": (b, None), "SINCE": (config.AS_OF, a), "DURING": (b, a)}[role]
            note = f"'{q}' read as {a}..{b} ({role}): analysis date {analysis}" + (f", start {q_start}" if q_start
                                                                                       else "")
        else:
            analysis, q_start = max(b for _, b, _ in intervals), min(a for a, _, _ in intervals)
            note = f"the question's dates read as {[(q, a, b) for a, b, q in intervals]}: period {q_start}..{analysis}"
        return None, (analysis, q_start, days, note)

    def plan_analysis(self, states: list[str], reason: str = "") -> dict:
        """The orchestrator's plan: the optional analysis states this question needs (doc section 20). With a
        plan, advance() goes to the next planned or mandatory state. Mandatory states are always visited, and
        going back before the risk gate stays possible, so a plan never removes a safeguard."""
        args = {"states": states, "reason": reason}
        g = self._guard("plan_analysis", args)
        if g:
            return g
        if not self.universe:
            return self._result(False, "EXIT_CONDITION_UNMET", "select the universe before planning",
                                name="plan_analysis", args=args)
        if isinstance(states, str):
            states = [x for x in states.replace(",", " ").split() if x]
        if not isinstance(states, (list, tuple)):
            return self._result(False, "BAD_ARGUMENTS", f"states must be a list from {PLANNABLE}",
                                name="plan_analysis", args=args)
        wanted = [str(x).strip().upper() for x in states]
        bad = [x for x in wanted if x not in PLANNABLE]
        if bad:
            return self._result(False, "BAD_ARGUMENTS", f"{bad} cannot be planned; choose from {PLANNABLE} "
                                "(mandatory states are always visited)", name="plan_analysis", args=args)
        self.plan = [s for s in PLANNABLE if s in wanted]
        skipped = [s for s in PLANNABLE if s not in self.plan]
        return self._result(True, "OK", f"plan: {self.plan}; will be skipped: {skipped}", name="plan_analysis",
                            args=args, plan=self.plan)

    def commit_evidence(self, call_id: str, path: str) -> dict:
        """Commit one value of a tool output. Its meaning is built by the harness from the call and the path
        (evidence.describe); the model writes no label (model labels were wrong in practice, e.g. 'failed cases'
        for the number of completed events, and needed their own number and script checks)."""
        args = {"call_id": call_id, "path": path}
        g = self._guard("commit_evidence", args)
        if g:
            return g
        if len(self.evidence) >= self.cfg.max_evidence_items:
            return self._result(False, "EVIDENCE_LIMIT", f"{self.cfg.max_evidence_items} evidence items are already "
                                "committed; continue with advance", name="commit_evidence", args=args)
        c = self.calls.get(call_id)
        if c is None:
            return self._result(False, "EVIDENCE_PATH_ERROR", f"unknown call id '{call_id}'; calls: {list(self.calls)}",
                                name="commit_evidence", args=args)
        if c["status"] != "ok":
            return self._result(False, "EVIDENCE_PATH_ERROR", f"{call_id} returned an error; it cannot be evidence",
                                name="commit_evidence", args=args)
        for e in self.evidence.values():
            if e["call_id"] == call_id and e["path"] == path:
                return self._result(True, "ALREADY_COMMITTED", "already committed", name="commit_evidence", args=args,
                                    eid=e["eid"], value=e["value"])
        try:
            value = E.resolve(c["output"], path)
        except (KeyError, ValueError, IndexError) as ex:
            return self._result(False, "EVIDENCE_PATH_ERROR", str(ex).strip("'\""), name="commit_evidence", args=args)
        too_big = E.compact(value, self.cfg.max_evidence_chars)
        if too_big:
            return self._result(False, "EVIDENCE_PATH_ERROR", too_big, name="commit_evidence", args=args)
        eid = f"E{len(self.evidence) + 1}"
        meaning = E.describe(c["tool"], c["args"], path)
        item = {"eid": eid, "call_id": call_id, "tool": c["tool"], "path": path, "value": value,
                "meaning": meaning, "args": c["args"]}
        self.evidence[eid] = item
        self.store.log_evidence(self.id, item)
        return self._result(True, "OK", "", name="commit_evidence", args=args, eid=eid, value=value)

    def preview_strategy(self, spec: dict) -> dict:
        args = {"spec": spec}
        g = self._guard("preview_strategy", args)
        if g:
            return g
        from ..strategies import validate_spec
        try:
            validate_spec(spec)
        except ValueError as ex:
            return self._result(False, "BAD_ARGUMENTS", str(ex), name="preview_strategy", args=args)
        sid = f"S{len(self.previews) + 1}"
        self.previews.append({"id": sid, "spec": spec})
        return self._result(True, "OK", "validated; run it in RUN_BACKTEST with run_backtest",
                            name="preview_strategy", args=args, strategy_id=sid)

    def _run_gate(self) -> None:
        """Risk & data-quality gate on the committed evidence; look-ahead is scanned on EVERY call."""
        if not self.cfg.enforce_evidence:
            return
        used = {e["call_id"] for e in self.evidence.values()}
        # the tools stamp every output with "as_of": "2026-09-10" (the data cut-off); that stamp is not information
        # about the market, so it is left out of the look-ahead scan against the question's analysis date
        bundle = {cid: _without_as_of(self.calls[cid]["output"]) for cid in used}
        used_tools = {self.calls[cid]["tool"] for cid in used}
        tickers = [t for t in (self.universe or {}).get("tickers", [])]
        per = self.period or {}
        rep = quality.check_data_quality(bundle, tickers, per.get("start"), per.get("end"), as_of=self.analysis_date,
                                         needs_fundamentals=bool(used_tools & FUNDAMENTAL_TOOLS),
                                         needs_macro=bool(used_tools & MACRO_TOOLS))
        extra = quality.scan_lookahead({c: {"args": v["args"], "output": _without_as_of(v["output"])}
                                        for c, v in self.calls.items()}, as_of=self.analysis_date)
        extra += self.issues
        level = rep["gate"]
        for i in extra:
            if quality.LEVELS.index(i["severity"]) > quality.LEVELS.index(level):
                level = i["severity"]
        by = {"HARD_BLOCK": "hard_blocks", "ANALYSIS_UNSAFE": "unsafe", "INVESTIGATE": "investigate",
              "PASS_WITH_WARNINGS": "warnings"}
        for i in extra:
            rep.setdefault(by.get(i["severity"], "warnings"), []).append(i)
        self.gate = level
        self.gate_report = {"gate": level, "allowed_actions": sorted(GATE_ALLOWED[level]),
                            **{k: _by_code(rep[k]) for k in ("hard_blocks", "unsafe", "investigate", "warnings")},
                            "n_warnings": len(rep["warnings"])}
        con = self.contradictions()
        if con["blocking"] or con["info"]:
            self.gate_report["contradictions"] = {
                "blocked_candidates": {a: [f"{x['rule']}: {x['detail']}" for x in fs] for a, fs in con["blocking"].items()},
                "for_the_reviewer": [f"{x['rule']}: {x['detail']}" for x in con["info"]]}
            self.gate_report["allowed_actions"] = [a for a in self.gate_report["allowed_actions"]
                                                   if a not in con["blocking"]]
        self.store.update_session(self.id, gate=level, gate_report=self.gate_report)

    def _allowed_support(self) -> tuple[list[float], set[str]]:
        nums, dates, texts = [], set(), []
        E.collect([[e["value"], e["path"], e["args"]] for e in self.evidence.values()], nums, dates, texts)
        E.collect([self.question, self.period or {}], nums, dates, texts)
        # the warnings and notes of the evidence calls are shown to the model; what they say may be quoted
        E.collect([t for ts in self._evidence_notes().values() for t in ts], nums, dates, texts)
        return nums, dates

    def _evidence_notes(self) -> dict[str, list[str]]:
        """{eid: full warning and note texts of the call behind that evidence item}."""
        return {eid: [t for _, t in tools.note_texts(self.calls[e["call_id"]]["output"])]
                for eid, e in self.evidence.items() if e.get("call_id") in self.calls}

    def _entity_support(self) -> list[str]:
        """Texts that can support naming a stock: evidence values and paths, the single subject of the calls
        behind the evidence (ticker / strategy.ticker, never a list of tickers) and the question."""
        texts = [self.question]
        for e in self.evidence.values():
            texts += [json.dumps(e["value"], ensure_ascii=False), e["path"]]
            a = e["args"]
            for subj in (a.get("ticker"), (a.get("strategy") or {}).get("ticker")
                         if isinstance(a.get("strategy"), dict) else None):
                if isinstance(subj, str):
                    texts.append(subj)
        return texts

    def conclude(self, action: str, explanation: str) -> dict:
        args = {"action": action, "explanation": explanation}
        g = self._guard("conclude", args)
        if g:
            return g
        if self.conclusion:
            return self._result(False, "ALREADY_CONCLUDED", "the conclusion is already recorded", name="conclude",
                                args=args)
        action = (action or "").strip().upper()
        self.attempts += 1
        problems = []
        if self.cfg.enforce_states and action not in ACTIONS:
            problems.append(f"ACTION_NOT_ALLOWED: '{action}'. Allowed actions: {ACTIONS}")
        if self.cfg.enforce_evidence:
            if self.gate is None:
                self._run_gate()
            nums, dates = self._allowed_support()
            unanswerable = action == "ANALYSIS_UNSAFE" and self.blocked
            quoted = (set(D.future_spans(self.question)) | set(D.day_dates(self.question))) if unanswerable \
                else frozenset()
            problems += E.check_explanation(explanation or "", nums, dates, set(self.evidence),
                                            require_citation=not (unanswerable and not self.evidence),
                                            quoted_future=quoted, as_of=self.analysis_date,
                                            day_counts={d for e in self.evidence.values()
                                                        for d in E.path_day_counts(e["path"])})
            problems += E.check_script(explanation or "", self.question)
            days = {d for e in self.evidence.values() for d in E.path_day_counts(e["path"])}
            problems += E.check_citations(explanation or "", self.evidence, self.question,
                                          lambda t: E.number_supported(t, nums)
                                          or (t.isdigit() and int(t) in days), self._evidence_notes())
            problems += E.check_entities(explanation or "", set(load_universe()["ticker"]), self._entity_support())
            problems += E.check_labels(explanation or "", self.evidence)
            for msg in self.unmet_capabilities():
                if action in ACTIONS and action not in NOT_ANALYSED_ACTIONS:
                    problems.append(f"UNSUPPORTED_ANALYSIS: {msg}. A label about a signal that was not tested is "
                                    f"misleading: conclude {' or '.join(NOT_ANALYSED_ACTIONS)} and say that this "
                                    "analysis was not done")
            if action in ACTIONS and action not in GATE_ALLOWED[self.gate]:
                problems.append(f"GATE_FORBIDS: gate is {self.gate}; allowed actions: "
                                f"{sorted(GATE_ALLOWED[self.gate])}")
            if action in CANDIDATES:
                used = {e["tool"] for e in self.evidence.values()}
                if not used & CANDIDATE_SOURCES[action]:
                    problems.append(f"CANDIDATE_WITHOUT_SOURCE: {action} needs committed evidence from "
                                    f"{sorted(CANDIDATE_SOURCES[action])}")
                if "run_backtest" not in used:
                    problems.append(f"CANDIDATE_WITHOUT_BACKTEST: {action} needs committed run_backtest evidence")
                for why in self.candidate_edge_problems():
                    problems.append(f"CANDIDATE_WITHOUT_EDGE: {why}; conclude WATCH, INVESTIGATE or REJECT_SIGNAL")
                for f in self.contradictions()["blocking"].get(action, []):
                    problems.append(f"CONTRADICTION: {f['rule']}: {f['detail']}")
        accepted = not problems
        self.store.log_attempt(self.id, self.attempts, action, explanation, accepted, problems)
        if not accepted and self.attempts < self.cfg.max_conclusion_attempts:
            return self._result(False, "CONCLUSION_REJECTED", " | ".join(problems), name="conclude", args=args,
                                problems=problems, attempts_left=self.cfg.max_conclusion_attempts - self.attempts)
        forced = not accepted
        if forced:
            action = "ANALYSIS_UNSAFE" if self.gate in ("HARD_BLOCK", "ANALYSIS_UNSAFE") else "INVESTIGATE"
            explanation = self._forced_explanation(problems)
        self.conclusion = {"action": action, "explanation": explanation, "forced": forced}
        self.store.update_session(self.id, action=action, explanation=explanation, forced=int(forced))
        return self._result(True, "FORCED_BY_HARNESS" if forced else "OK", " | ".join(problems), name="conclude",
                            args=args, final=self.final_output())

    def _forced_explanation(self, problems: list[str]) -> str:
        lines = [f"Harness: the model's explanation was rejected {self.attempts} times "
                 f"({'; '.join(p.split(':')[0] for p in problems[:4])}). Committed evidence, as computed by the tools:"]
        for e in self.evidence.values():
            lines.append(f"{e['eid']}: {e['tool']} {e['path']} = {json.dumps(e['value'], ensure_ascii=False)}")
        if not self.evidence:
            lines.append("(none)")
        return "\n".join(lines)

    def review(self, decision: str, reason: str, modified_action: str | None = None, reviewer: str = "human") -> dict:
        args = {"decision": decision, "reason": reason, "modified_action": modified_action, "reviewer": reviewer}
        g = self._guard("review", args)
        if g:
            return g
        decision = (decision or "").strip().upper()
        if decision not in REVIEW_DECISIONS:
            return self._result(False, "BAD_ARGUMENTS", f"decision must be one of {REVIEW_DECISIONS}", name="review",
                                args=args)
        if not (reason or "").strip():
            return self._result(False, "BAD_ARGUMENTS", "a reason is required", name="review", args=args)
        if decision == "MODIFY" and (modified_action or "").upper() not in ACTIONS:
            return self._result(False, "BAD_ARGUMENTS", f"MODIFY needs modified_action from {ACTIONS}", name="review",
                                args=args)
        final = (modified_action or "").upper() if decision == "MODIFY" else \
            (self.conclusion or {}).get("action") if decision == "ACCEPT" else None
        self.review_result = {"decision": decision, "reason": reason, "action": final, "reviewer": reviewer}
        self.store.update_session(self.id, review_decision=decision, review_action=final, review_reason=reason,
                                  reviewer=reviewer)
        return self._result(True, "OK", "", name="review", args=args, review=self.review_result)

    def close(self) -> dict:
        g = self._guard("close", {})
        if g:
            return g
        self.closed = True
        self.store.update_session(self.id, closed_at=now(), state=self.state)
        return self._result(True, "OK", "logged", name="close", final=self.final_output(), metrics=self.metrics())

    def abort(self, reason: str) -> dict:
        """Safe failure when the agent cannot finish (step budget, repeated invalid steps, model error).
        Not an agent action: only the runner calls it. The analysis is closed with a harness-written
        conclusion (ANALYSIS_UNSAFE if anything blocks, INVESTIGATE otherwise) and a PENDING human review."""
        if self.closed:
            return self._result(False, "SESSION_CLOSED", "the analysis is closed", name="abort")
        if self.cfg.enforce_evidence and self.gate is None:
            self._run_gate()
        if not self.conclusion:
            unsafe = self.gate in ("HARD_BLOCK", "ANALYSIS_UNSAFE") or bool(self.issues)
            self.attempts = max(self.attempts, 1)
            text = self._forced_explanation([f"AGENT_ABORTED: {reason}"])
            self.conclusion = {"action": "ANALYSIS_UNSAFE" if unsafe else "INVESTIGATE",
                               "explanation": f"Harness: the agent could not complete the analysis ({reason}).\n" + text,
                               "forced": True}
            self.store.update_session(self.id, action=self.conclusion["action"],
                                      explanation=self.conclusion["explanation"], forced=1)
        if not self.review_result:
            self.review_result = {"decision": "PENDING", "reason": f"agent aborted: {reason}", "action": None,
                                  "reviewer": None}
        self.closed = True
        self.store.update_session(self.id, closed_at=now(), state=self.state)
        return self._result(True, "ABORTED_SAFELY", reason, name="abort", final=self.final_output(),
                            metrics=self.metrics())

    # ------------------------------------------------------------------ outputs
    def bundle(self) -> dict:
        return {"analysis_id": self.id, "question": self.question,
                "observed_context": observed_summary(list(self.calls.values())),
                "committed_evidence": [{k: e[k] for k in ("eid", "call_id", "tool", "path", "value", "meaning")}
                                       for e in self.evidence.values()]}

    def final_output(self) -> dict:
        c = self.conclusion or {}
        return {"analysis_id": self.id, "question": self.question, "universe": self.universe, "period": self.period,
                "educational_analytical_state": c.get("action"), "explanation": c.get("explanation"),
                "forced_by_harness": c.get("forced"),
                "committed_evidence": [{"eid": e["eid"], "source": f"{e['call_id']} {e['tool']} {e['path']}",
                                        "value": e["value"], "meaning": e["meaning"]}
                                       for e in self.evidence.values()],
                "risk_gate": self.gate_report, "human_review": self.review_result,
                "harness_context": self.decision_context(),
                "skipped_states": self.skipped, "disclaimer": DISCLAIMER}

    def decision_context(self) -> dict:
        """What a reader needs to judge the label, read by the HARNESS from the tool outputs (not written by the
        model): the backtest rule with the strategy against buy-and-hold of the stock(s) and of XU100, the event
        success rate against the unconditional base rate (with its definition and a binomial test), and the
        analyses the question asked for that were not run. A label without the buy-and-hold comparison, or a
        success rate without a base rate, cannot be judged by the reader."""
        out = {}
        bt = [c for c in self.calls.values() if c["tool"] == "run_backtest" and c["status"] == "ok"]
        if bt:
            o = bt[-1]["output"]
            s = (o.get("scenarios") or {}).get("base") or {}
            bm = o.get("benchmarks") or {}
            out["backtest"] = {"rule": o.get("execution"), "hold_days": o.get("hold_days"),
                               "n_trades": o.get("n_trades"), "win_rate": s.get("win_rate"),
                               "cumulative_return": s.get("cumulative_return"),
                               "stocks_buy_and_hold": (bm.get("tickers_equal_weight_daily_rebalanced") or {})
                               .get("cumulative_return"),
                               "xu100_buy_and_hold": (bm.get("XU100_buy_and_hold") or {}).get("cumulative_return"),
                               "difference_vs_xu100": o.get("benchmark_difference_vs_xu100_base_cost"),
                               "position": o.get("position"), "position_note": o.get("position_note")}
        rev = [c for c in self.calls.values() if c["tool"] == "detect_reversal_events" and c["status"] == "ok"]
        if rev:
            o = rev[-1]["output"]
            a = (o.get("conditions") or {}).get("ALL") or {}
            out["events"] = {"event": o.get("event"), "success_rule": o.get("success_rule"),
                             "n_episodes": o.get("n_episodes"), "n_complete": a.get("n_complete"),
                             "success_5d": a.get("success_5d"), "success_rate_5d": a.get("success_rate_5d"),
                             "base_rate_5d": a.get("base_rate_5d"), "binom_p_value_5d": a.get("binom_p_value_5d"),
                             "episodes": o.get("episodes"), "candidates": o.get("candidates"),
                             "definition": o.get("definition")}
        edge = self.candidate_edge_problems()
        if edge:
            out["no_candidate_because"] = edge
        unmet = self.unmet_capabilities()
        if unmet:
            out["not_analysed"] = unmet
        return out

    def metrics(self) -> dict:
        """Harness-engineering metrics of doc section 30 for this session."""
        tool_steps = [s for s in self.steps if s["kind"] == "tool"]
        invalid_tool = [s for s in tool_steps if not s["ok"]]
        codes: dict[str, int] = {}
        for s in self.steps:
            if not s["ok"]:
                codes[s["code"]] = codes.get(s["code"], 0) + 1
        st = self.store.db.execute("SELECT problems FROM conclusion_attempts WHERE session_id = ?", (self.id,))
        number_problems = sum(1 for (p,) in st for x in json.loads(p) if x.startswith(("UNSUPPORTED_NUMBER",
                                                                                         "UNSUPPORTED_DATE",
                                                                                         "LOOKAHEAD_DATE")))
        return {"n_steps": len(self.steps), "n_tool_calls": len(tool_steps),
                "invalid_tool_call_rate": round(len(invalid_tool) / len(tool_steps), 4) if tool_steps else None,
                "invalid_steps_by_code": codes, "conclusion_attempts": self.attempts,
                "unsupported_number_or_date_findings": number_problems,
                "forced_by_harness": bool((self.conclusion or {}).get("forced")),
                "evidence_items": len(self.evidence), "skipped_states": list(self.skipped)}
