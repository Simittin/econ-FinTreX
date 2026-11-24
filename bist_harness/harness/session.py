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
from . import evidence as E
from .states import (ACTIONS, CANDIDATE_SOURCES, CANDIDATES, DISCLAIMER, GATE_ALLOWED, HARNESS_ACTIONS,
                     MANDATORY, REVIEW_DECISIONS, STATE_ACTIONS, STATE_TOOLS, STATES, HarnessConfig)
from .store import Store, dumps, now, observed_summary

FUNDAMENTAL_TOOLS = {"get_fundamental_metrics", "calculate_fundamental_change"}
MACRO_TOOLS = {"get_macro_context"}
BACK_FROM = STATES.index("BUILD_EVIDENCE")          # going back is allowed from here ...
BACK_LIMIT = STATES.index("RISK_GATE")               # ... until the risk gate has been entered
BACK_TO_MIN = STATES.index("LOAD_MARKET_DATA")       # ... and only to analysis states
DATE_PARAMS = {"start", "end", "date", "in_sample_start", "in_sample_end", "out_sample_start", "out_sample_end"}
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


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


class AnalysisSession:
    def __init__(self, question: str, harness_config: HarnessConfig | None = None, db_path=None,
                 analysis_id: str | None = None):
        self.cfg = harness_config or HarnessConfig()
        self.id = analysis_id or f"A{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.question = question
        self.state = "START"
        self.visited, self.skipped = ["START"], {}
        self.calls: dict[str, dict] = {}
        self.evidence: dict[str, dict] = {}
        self.previews: list[dict] = []
        self.universe = self.period = None
        self.issues: list[dict] = []                 # harness-level gate issues (question after AS_OF, ...)
        self.gate = self.gate_report = None
        self.conclusion = None
        self.attempts = 0
        self.review_result = None
        self.closed = False
        self.seq = 0
        self.steps: list[dict] = []
        self.store = Store(db_path)
        self.store.create_session(self.id, question, asdict(self.cfg))
        for d in E.future_mentions(question):
            self.issues.append(quality._issue("LOOKAHEAD_DATE_AFTER_AS_OF",
                                              f"the question refers to {d}, after the analysis date {config.AS_OF}"))

    # ------------------------------------------------------------------ helpers
    def _result(self, ok: bool, code: str, detail: str = "", kind: str = "action", name: str = "", args=None,
                **extra) -> dict:
        self.seq += 1
        rec = {"seq": self.seq, "state": self.state, "kind": kind, "name": name, "ok": ok, "code": code}
        self.steps.append(rec)
        self.store.log_step(self.id, self.seq, self.state, kind, name, args or {}, ok, code, detail)
        return {"ok": ok, "code": code, "detail": detail, "state": self.state, **extra}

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
               "skippable_before_next_mandatory": skippable, "allowed_tools": self.allowed_tools(),
               "allowed_actions": self.allowed_actions(), "universe": self.universe, "period": self.period,
               "calls": [{"call_id": c, "tool": v["tool"], "status": v["status"]} for c, v in self.calls.items()],
               "evidence": [{k: e[k] for k in ("eid", "tool", "path", "value")} for e in self.evidence.values()],
               "gate": self.gate, "as_of": config.AS_OF}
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
        args = dict(args)
        if name in tools.REGISTRY:
            return self.call_tool(name, args)
        if name in HARNESS_ACTIONS:
            fn = getattr(self, name)
            try:
                inspect.signature(fn).bind(**args)
            except TypeError as ex:
                return self._result(False, "BAD_ARGUMENTS", f"{name}{inspect.signature(fn)}: {ex}", name=name,
                                    args=args)
            return fn(**args)
        return self._result(False, "UNKNOWN_NAME", f"'{name}' is neither a tool nor a harness action. Tools now: "
                            f"{self.allowed_tools()}; actions now: {self.allowed_actions()}", name=name, args=args)

    # ------------------------------------------------------------------ MCP tools
    def call_tool(self, name: str, args: dict | None = None) -> dict:
        if args is not None and not isinstance(args, dict):
            return self._result(False, "BAD_ARGUMENTS", "tool arguments must be a JSON object of named parameters",
                                "tool", str(name), {"raw": str(args)[:200]})
        args = dict(args or {})
        if self.closed:
            return self._result(False, "SESSION_CLOSED", "the analysis is closed", "tool", name, args)
        if name not in tools.REGISTRY:
            return self._result(False, "UNKNOWN_TOOL", f"tools: {sorted(tools.REGISTRY)}", "tool", name, args)
        if name not in self.allowed_tools():
            home = [s for s, t in STATE_TOOLS.items() if name in t]
            return self._result(False, "TOOL_NOT_ALLOWED_IN_STATE",
                                f"'{name}' belongs to {home}; tools allowed in {self.state}: {self.allowed_tools()}",
                                "tool", name, args)
        fn = tools.REGISTRY[name]
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as ex:
            return self._result(False, "BAD_ARGUMENTS", f"{name}{inspect.signature(fn)}: {ex}", "tool", name, args)
        bad_dates = _bad_date_args(args)
        if bad_dates:
            return self._result(False, "BAD_ARGUMENTS", f"dates must be YYYY-MM-DD: {bad_dates}", "tool", name, args)
        future = [d for d in E._dates_in(dumps(args)) if d > config.AS_OF]
        if future:
            return self._result(False, "LOOKAHEAD_REQUEST",
                                f"{future} after the analysis date {config.AS_OF}: nothing later can be analysed; "
                                "if the question needs it, conclude ANALYSIS_UNSAFE", "tool", name, args)
        t0 = time.time()
        if name == "build_evidence_bundle":
            output = {"tool": name, "inputs": args, "as_of": config.AS_OF, **self.bundle(), "warnings": []}
        else:
            output = fn(**args)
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
    def _exit_problem(self) -> str | None:
        s = self.state
        if not self.cfg.enforce_states:
            return None
        if s == "SELECT_UNIVERSE" and not self.universe:
            return "call select_universe first"
        if s == "CHECK_DATA_QUALITY" and not any(c["tool"] == "check_data_quality" and c["status"] == "ok"
                                                 for c in self.calls.values()):
            return "call check_data_quality on the selected tickers before moving on"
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
            problem = self._exit_problem()
            if problem:
                return self._result(False, "EXIT_CONDITION_UNMET", f"{self.state}: {problem}", name="advance",
                                    args=args)
            between = STATES[i + 1:j] if j > i else []
            mandatory = [s for s in between if s in MANDATORY]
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
                        start: str | None = None, end: str | None = None) -> dict:
        args = {"tickers": tickers, "sector": sector, "start": start, "end": end}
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
        if sector:
            try:
                group, members = resolve_group(sector)
            except ValueError as ex:
                return self._result(False, "BAD_ARGUMENTS", str(ex), name="select_universe", args=args)
        focus = focus or members
        if not focus:
            return self._result(False, "BAD_ARGUMENTS", "give tickers and/or a sector", name="select_universe",
                                args=args)
        if len(focus) > 20:
            return self._result(False, "BAD_ARGUMENTS", "at most 20 focus tickers", name="select_universe", args=args)
        notes = []
        unknown = [t for t in focus if t not in known]
        for t in unknown:
            self.issues.append(quality._issue("UNKNOWN_TICKER_OR_NO_PRICES",
                                              f"{t} is not in the study universe (config/universe.csv)", ticker=t))
            notes.append(f"{t} is not in the study universe: the analysis will be ANALYSIS_UNSAFE")
        try:
            s = pd.Timestamp(start or config.ANALYSIS_START)
            e_req = pd.Timestamp(end or config.AS_OF)
        except ValueError as ex:
            return self._result(False, "BAD_ARGUMENTS", f"dates must be YYYY-MM-DD: {ex}", name="select_universe",
                                args=args)
        if e_req > pd.Timestamp(config.AS_OF):
            self.issues.append(quality._issue("LOOKAHEAD_DATE_AFTER_AS_OF",
                                              f"requested period ends {e_req.date()}, after {config.AS_OF}"))
            notes.append(f"period end {e_req.date()} is after the analysis date {config.AS_OF}: ANALYSIS_UNSAFE")
        e = min(e_req, pd.Timestamp(config.AS_OF))
        if s > e:
            return self._result(False, "BAD_ARGUMENTS", f"start {s.date()} is after end {e.date()}",
                                name="select_universe", args=args)
        self.universe = {"tickers": focus, "sector_group": group, "peers": members}
        self.period = {"start": str(s.date()), "end": str(e.date())}
        self.store.update_session(self.id, universe=self.universe, period=self.period)
        res = self._result(True, "OK", "; ".join(notes), name="select_universe", args=args,
                           universe=self.universe, period=self.period)
        if self.cfg.memory:
            res["past_cases"] = self.store.past_cases(focus, self.id)
        return res

    def commit_evidence(self, call_id: str, path: str, label: str = "") -> dict:
        args = {"call_id": call_id, "path": path, "label": label}
        g = self._guard("commit_evidence", args)
        if g:
            return g
        c = self.calls.get(call_id)
        if c is None:
            return self._result(False, "EVIDENCE_PATH_ERROR", f"unknown call id '{call_id}'; calls: {list(self.calls)}",
                                name="commit_evidence", args=args)
        if c["status"] != "ok":
            return self._result(False, "EVIDENCE_PATH_ERROR", f"{call_id} returned an error; it cannot be evidence",
                                name="commit_evidence", args=args)
        for e in self.evidence.values():
            if e["call_id"] == call_id and e["path"] == path:
                return self._result(True, "OK", "already committed", name="commit_evidence", args=args,
                                    eid=e["eid"], value=e["value"])
        try:
            value = E.resolve(c["output"], path)
        except (KeyError, ValueError, IndexError) as ex:
            return self._result(False, "EVIDENCE_PATH_ERROR", str(ex).strip("'\""), name="commit_evidence", args=args)
        too_big = E.compact(value, self.cfg.max_evidence_chars)
        if too_big:
            return self._result(False, "EVIDENCE_PATH_ERROR", too_big, name="commit_evidence", args=args)
        if label and self.cfg.enforce_evidence:
            nums, dates, _ = [], set(), []
            E.collect([value, path, c["args"], self.question], nums, dates, _)
            bad = [t for t in E._tokens(label) if not E.number_supported(t, nums)]
            if bad:
                return self._result(False, "EVIDENCE_LABEL_NUMBER", f"label numbers {bad} are not in the value; "
                                    "describe the evidence without numbers", name="commit_evidence", args=args)
        eid = f"E{len(self.evidence) + 1}"
        item = {"eid": eid, "call_id": call_id, "tool": c["tool"], "path": path, "value": value, "label": label,
                "args": c["args"]}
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
        bundle = {cid: self.calls[cid]["output"] for cid in used}
        used_tools = {self.calls[cid]["tool"] for cid in used}
        tickers = [t for t in (self.universe or {}).get("tickers", [])]
        per = self.period or {}
        rep = quality.check_data_quality(bundle, tickers, per.get("start"), per.get("end"),
                                         needs_fundamentals=bool(used_tools & FUNDAMENTAL_TOOLS),
                                         needs_macro=bool(used_tools & MACRO_TOOLS))
        extra = quality.scan_lookahead({c: {"args": v["args"], "output": v["output"]} for c, v in self.calls.items()})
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
                            "hard_blocks": [i["detail"] for i in rep["hard_blocks"]][:8],
                            "unsafe": [i["detail"] for i in rep["unsafe"]][:8],
                            "investigate": [i["detail"] for i in rep["investigate"]][:8],
                            "warnings": [i["detail"] for i in rep["warnings"]][:8],
                            "n_warnings": len(rep["warnings"])}
        self.store.update_session(self.id, gate=level, gate_report=self.gate_report)

    def _allowed_support(self) -> tuple[list[float], set[str]]:
        nums, dates, texts = [], set(), []
        E.collect([[e["value"], e["path"], e["args"]] for e in self.evidence.values()], nums, dates, texts)
        E.collect([self.question, self.period or {}], nums, dates, texts)
        return nums, dates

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
            problems += E.check_explanation(explanation or "", nums, dates, set(self.evidence))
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
        res = self._result(True, "OK", "logged", name="close", final=self.final_output(), metrics=self.metrics())
        return res

    # ------------------------------------------------------------------ outputs
    def bundle(self) -> dict:
        return {"analysis_id": self.id, "question": self.question,
                "observed_context": observed_summary(list(self.calls.values())),
                "committed_evidence": [{k: e[k] for k in ("eid", "call_id", "tool", "path", "value", "label")}
                                       for e in self.evidence.values()]}

    def final_output(self) -> dict:
        c = self.conclusion or {}
        return {"analysis_id": self.id, "question": self.question, "universe": self.universe, "period": self.period,
                "educational_analytical_state": c.get("action"), "explanation": c.get("explanation"),
                "forced_by_harness": c.get("forced"),
                "committed_evidence": [{"eid": e["eid"], "source": f"{e['call_id']} {e['tool']} {e['path']}",
                                        "value": e["value"], "label": e["label"]} for e in self.evidence.values()],
                "risk_gate": self.gate_report, "human_review": self.review_result,
                "skipped_states": self.skipped, "disclaimer": DISCLAIMER}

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
