"""LLM agent loop over the harness, with the agent roles of the project document (sections 20-21).

One local model (Ollama, offline) plays every reasoning role; the role and its instructions change with the
harness state. Data collection, indicators, the risk gate and the backtest stay deterministic, as the document
requires. Each turn is built from scratch (system rules for the current role + the observation + the last
result + a short summary of recent steps): a small model degrades with a long conversation history.

    from bist_harness.harness.agent import OllamaClient, run_agent
    out = run_agent("Perakendede geride kalan hisse var mı?", OllamaClient("qwen2.5:7b"))

The model is only offered the tools and actions allowed in the current state. HUMAN_REVIEW is handled by the
runner (a human, or an explicit automatic reviewer in experiments), never by the model. If the agent cannot
finish (step budget, repeated invalid steps, model failure) the harness closes the analysis safely (abort).
Every turn is kept in a transcript (runs/transcripts/<id>.json): the raw material for fine-tuning data.
"""
from __future__ import annotations

import json
import re
import time
import typing
import urllib.error
import urllib.request
from pathlib import Path

from .. import config, tools
from .session import AnalysisSession, _clean_args
from .states import ACTIONS, DEFAULT_DB, MANDATORY, STATES, HarnessConfig

STUCK_PATIENCE = 4
NO_PROGRESS_TURNS = 6         # model turns without anything new before the runner moves forward (any loop)
CALLS_PER_STATE = 3           # successful tool calls per state before the runner moves on (grows with tickers)
from .store import dumps

ROLES = {
    "ORCHESTRATOR": ("Financial Orchestrator Agent",
                     "Control the workflow: read the question, select the universe and period, decide which analysis "
                     "states are needed (skip the others with a short reason), commit the evidence that answers the "
                     "question, and write the conclusion."),
    "MARKET": ("Market & Relative-Value Agent",
               "Use this state's tools to measure what the question asks: prices, sector lag, weekday patterns, "
               "technical indicators or reversal-event statistics. One or two calls are usually enough; then advance."),
    "FUNDAMENTAL_MACRO": ("Fundamental & Macro Agent",
                          "Load point-in-time quarterly metrics (KAP filings) or macro context (USD/TRY, policy rate, "
                          "Fed, CPI) when the question needs them; then advance."),
    "NEWS": ("News & Speech Intelligence Agent",
             "Load timestamped news or speech context if the question needs it. Opinion is context, not fact. If the "
             "tools report NOT_AVAILABLE, advance."),
    "STRATEGY": ("Strategy & Backtest Agent",
                 "Verify the rule behind the question with run_backtest (a backtest is mandatory for every question; "
                 "for a technical rule, type 'variants' compares A-E). Then commit the key backtest results as "
                 "evidence (commit_evidence works here too) and advance."),
    "RISK": ("Risk & Data Quality Agent",
             "Run check_data_quality on the selected tickers and period, then advance. The final risk gate is computed "
             "by the harness."),
}
STATE_ROLE = {
    "START": "ORCHESTRATOR", "SELECT_UNIVERSE": "ORCHESTRATOR", "LOAD_MARKET_DATA": "MARKET",
    "CHECK_DATA_QUALITY": "RISK", "CALCULATE_TECHNICALS": "MARKET", "RUN_SECTOR_RELATIVE_ANALYSIS": "MARKET",
    "RUN_PATTERN_AND_REVERSAL_ANALYSIS": "MARKET", "LOAD_FUNDAMENTALS": "FUNDAMENTAL_MACRO",
    "LOAD_MACRO_CONTEXT": "FUNDAMENTAL_MACRO", "LOAD_NEWS_AND_SPEECH_CONTEXT": "NEWS", "BUILD_EVIDENCE": "ORCHESTRATOR",
    "PREVIEW_STRATEGIES": "STRATEGY", "RUN_BACKTEST": "STRATEGY", "RISK_GATE": "RISK",
    "GENERATE_EXPLANATION": "ORCHESTRATOR", "HUMAN_REVIEW": "ORCHESTRATOR", "LOG_AND_CLOSE": "ORCHESTRATOR",
}

ACTION_DOCS = {
    "advance": "Move to the next state, or to a later state `to`, skipping states this question does not need "
               "(`reason` required when skipping). Mandatory states cannot be skipped. From BUILD_EVIDENCE.."
               "RUN_BACKTEST you may go back to an analysis state.",
    "select_universe": "Choose the focus `tickers` (list) and/or a `sector`. `end` = the date the question asks about "
                       f"(YYYY-MM-DD, at most {config.AS_OF}). Leave `start` empty: statistics and backtests need the "
                       "full history (a '20-day window' is a tool parameter, not the analysis period). Call it once.",
    "plan_analysis": "Plan the analysis once, right after select_universe: `states` = ONLY the optional analysis "
                     "states this question needs; the others are skipped. CALCULATE_TECHNICALS: indicator values "
                     "and support/resistance on a date. RUN_SECTOR_RELATIVE_ANALYSIS: sector lag and ranking. "
                     "RUN_PATTERN_AND_REVERSAL_ANALYSIS: technical reversal events, weekday/multi-day patterns. "
                     "LOAD_FUNDAMENTALS: quarterly KAP metrics and post-disclosure reaction. LOAD_MACRO_CONTEXT: "
                     "FX, policy rate, Fed, CPI. LOAD_NEWS_AND_SPEECH_CONTEXT: news/speech. PREVIEW_STRATEGIES: "
                     "validate several strategy variants before backtesting. Market data, data quality, evidence, "
                     "backtest, gate and conclusion are always visited.",
    "commit_evidence": "Commit ONE value of a tool output as evidence: `call_id` (e.g. 'C3') and `path` copied from "
                       "the PATHS list (e.g. 'windows.20d.peers[ticker=MAVI].lag_vs_sector_median'). The harness reads "
                       "the value. Optional `label` describes it without numbers.",
    "preview_strategy": "Optional: validate a strategy `spec` before backtesting, e.g. {'type': 'sector_catchup', "
                        "'sector': 'Perakende', 'hold': 10}. If you do not need it, call advance.",
    "conclude": f"Final educational state `action` (one of {ACTIONS}) and `explanation`. The explanation cites the "
                "evidence ids it uses (E1, E2, ...) and contains only numbers and dates from committed evidence.",
    "close": "Log and close the analysis.",
}


# ----------------------------------------------------------------------------- function schemas
def _json_type(tp) -> dict:
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, getattr(__import__("types"), "UnionType", object)):
        inner = [a for a in args if a is not type(None)]
        return _json_type(inner[0]) if len(inner) == 1 else {}
    if origin in (list, tuple):
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin is dict or tp is dict:
        return {"type": "object"}
    return {str: {"type": "string"}, int: {"type": "integer"}, float: {"type": "number"},
            bool: {"type": "boolean"}}.get(tp, {})


def _field_schemas() -> dict:
    """Schema of every strategy field. The closed sets come from tools.param_choices, the same source as the
    tool descriptions (free text let qwen2.5:7b write "CLOSE > EMA(20) AND CLOSE < EMA(50)" eight times)."""
    from ..patterns import pattern_schema
    from ..variants import VARIANTS
    ch = tools.param_choices()
    technical = {"tickers": {"type": "array", "items": {"type": "string"}},
                 "event": {"type": "string", "enum": ch["event"]},
                 "condition": {"type": "string", "enum": ch["condition"]},
                 "hold": {"type": "integer"}, "episodes_only": {"type": "boolean"},
                 "variant": {"type": "string", "enum": VARIANTS}}
    return {**technical, "sector": {"type": "string", "enum": ch["sector"]}, "window": {"type": "integer"},
            "lag_threshold": {"type": "number"}, "require_strong_sector": {"type": "boolean"},
            "only_worst": {"type": "boolean"}, "episode_gap": {"type": "integer"}, "ticker": {"type": "string"},
            "pattern": pattern_schema(weekday_only=True),
            "name": {"type": "string"},
            "base": {"type": "object", "additionalProperties": False, "required": ["tickers", "event"],
                     "properties": {k: v for k, v in technical.items() if k != "variant"}}}


def strategy_schema() -> dict:
    """One alternative per strategy type, each with ONLY that type's fields (generated from STRATEGY_TYPES).
    A single object with every field of every type let qwen2.5:7b fill 'base' and 'ticker' into a
    sector_catchup spec and repeat the invalid call; with one alternative per type that cannot be produced."""
    from ..strategies import STRATEGY_TYPES
    fields = _field_schemas()
    alts = []
    for kind, spec in STRATEGY_TYPES.items():
        names = [n for f in spec["required"] for n in f.split(" | ")] + list(spec["optional"]) + ["name"]
        required = [f for f in spec["required"] if " | " not in f]          # 'sector | tickers': one of them
        alts.append({"type": "object", "additionalProperties": False, "required": ["type", *required],
                     "properties": {"type": {"const": kind}, **{n: fields[n] for n in dict.fromkeys(names)}}})
    return {"anyOf": alts}


def function_schema(name: str, fn, description: str, enforce: bool = True, choices: dict | None = None) -> dict:
    """JSON schema of one callable. With `enforce` (harness configurations C-E) every closed set is part of the
    schema: the harness's own (`advance.to`, `conclude.action`, plan states) and every tool parameter listed in
    `choices` (tools.param_choices: sectors, events, conditions, metrics, index, fx). Observed without it:
    sector='ALL' 8 times, metrics=['revenue', 'net_income'] in 3 runs. Tickers are never restricted
    (tools.OPEN_PARAMS): an unknown stock must reach the gate."""
    import inspect
    from .states import STATES
    hints = typing.get_type_hints(fn)
    props, required = {}, []
    for p in inspect.signature(fn).parameters.values():
        if p.name in ("self", "reviewer") or (enforce and p.name in tools.HIDDEN_FROM_MODEL):
            continue
        props[p.name] = strategy_schema() if p.name in ("spec", "strategy") else _json_type(hints.get(p.name, str))
        if enforce and (name, p.name) == ("advance", "to"):
            props[p.name] = {"type": "string", "enum": STATES}
        if enforce and (name, p.name) == ("conclude", "action"):
            props[p.name] = {"type": "string", "enum": ACTIONS}
        if enforce and p.name in tools.PARAM_GRAMMARS:
            props[p.name] = tools.PARAM_GRAMMARS[p.name]()
        if enforce and choices and p.name in choices:
            enum = {"type": "string", "enum": choices[p.name]}
            props[p.name] = {"type": "array", "items": enum} if props[p.name].get("type") == "array" else enum
        if (name, p.name) == ("plan_analysis", "states"):
            from .states import PLANNABLE
            props[p.name] = {"type": "array", "items": {"type": "string", "enum": PLANNABLE}}
        if p.default is inspect.Parameter.empty:
            required.append(p.name)
    return {"type": "function", "function": {"name": name, "description": description[:1500],
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required}}}


def offered_functions(s: AnalysisSession) -> list[dict]:
    enforce = s.cfg.enforce_states
    # a tool repeated with identical arguments in this state visit is not offered again until the state changes
    # (observed: get_stock_history / get_index_history repeated 4 times in LOAD_MARKET_DATA)
    skip = s.repeated_here() if enforce else set()
    choices = tools.param_choices((s.universe or {}).get("tickers")) if enforce else None
    out = [function_schema(n, tools.REGISTRY[n], tools.REGISTRY[n].__doc__ or n, enforce, choices)
           for n in s.allowed_tools() if n not in skip]
    for a in s.allowed_actions():
        if a in ACTION_DOCS:
            f = function_schema(a, getattr(s, a), ACTION_DOCS[a], enforce, choices)
            if a == "conclude" and enforce:
                # only the actions that can pass the deterministic rules now (gate, candidate evidence)
                f["function"]["parameters"]["properties"]["action"]["enum"] = s.legal_actions()
            if a == "advance" and enforce and s.legal_advance_targets():
                # only reachable states: the plan, the next mandatory state, allowed backward moves; never the
                # current state (observed: 8 calls of advance(to=<current state>) in one run)
                f["function"]["parameters"]["properties"]["to"]["enum"] = s.legal_advance_targets()
            if a == "commit_evidence" and enforce:
                # only (call, path) pairs that exist: one alternative per call with that call's listed paths
                # (qwen2.5:7b invented 'lag_vs_xu100' 8 times although the error listed the real fields)
                alts = [{"type": "object", "additionalProperties": False, "required": ["call_id", "path"],
                         "properties": {"call_id": {"const": cid}, "path": {"type": "string", "enum": paths},
                                        "label": {"type": "string", "maxLength": TEXT_LIMITS["label"]}}}
                        for cid, paths in evidence_paths(s) if paths]
                if alts:
                    f["function"]["x_arguments_any_of"] = alts
            if a == "commit_evidence" and len(s.evidence) >= s.cfg.max_evidence_items:
                continue                    # evidence limit reached: not offered any more (harness refuses too)
            # free-text fields get a length limit: constrained decoding of an unbounded string let qwen2.5:7b
            # write one label for more than 10 minutes (timeout)
            for p, spec in f["function"]["parameters"]["properties"].items():
                if spec.get("type") == "string" and "enum" not in spec and p in TEXT_LIMITS:
                    spec["maxLength"] = TEXT_LIMITS[p]
            out.append(f)
    return out


TEXT_LIMITS = {"label": 120, "reason": 200, "explanation": 1500}


def evidence_paths(s: AnalysisSession) -> list[tuple[str, list[str]]]:
    """(call_id, paths) the model may commit: exactly the calls and lines listed in PATHS (listed_calls), so a
    value the model has not been shown can never be offered; already committed pairs are left out (observed:
    the same evidence re-committed 10 times)."""
    out = []
    for c, lines in listed_calls(s):
        if lines is None:
            continue
        done = {e["path"] for e in s.evidence.values() if e["call_id"] == c["call_id"]}
        out.append((c["call_id"], [p for p in (ln.split(" = ", 1)[0] for ln in lines) if p not in done]))
    return out


def call_schema(functions: list[dict]) -> dict:
    """Constrained-output schema: one call {"name": <an offered function>, "arguments": <its parameters>}.
    Decoding is restricted to this schema, so the model cannot answer in prose, name a function that is not
    offered, nest or add arguments, or give the wrong type. (Checked with qwen2.5:7b: asked explicitly to
    nest the arguments and add a field, it still produced a conforming call.)"""
    alts = []
    for f in functions:
        fn, params = f["function"], f["function"]["parameters"]
        arguments = {"anyOf": fn["x_arguments_any_of"]} if fn.get("x_arguments_any_of") else \
            {"type": "object", "properties": params["properties"], "required": params.get("required", []),
             "additionalProperties": False}
        alts.append({"type": "object", "additionalProperties": False, "required": ["name", "arguments"],
                     "properties": {"name": {"const": fn["name"]}, "arguments": arguments}})
    return {"anyOf": alts}


def function_catalogue(functions: list[dict]) -> str:
    """Text list of the callable functions (structured mode has no native tool list in the prompt)."""
    lines = ["FUNCTIONS YOU CAN CALL NOW (reply with one JSON object {\"name\": ..., \"arguments\": {...}}):"]
    for f in functions:
        fn = f["function"]
        props, req = fn["parameters"]["properties"], set(fn["parameters"].get("required", []))
        sig = ", ".join(f"{p}{'' if p in req else '?'}" for p in props)
        desc = " ".join(fn["description"].split())
        lines.append(f"- {fn['name']}({sig}): {desc[:700]}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- what the model sees
# Lines of PATHS per tool (answering tools first) and keys that are never useful evidence. The whole PATHS block
# is also capped: a small model with an 8k context loses the function-call format when the prompt overflows
# (observed with qwen2.5:7b at ~6.6k tokens of PATHS).
PATH_LINES = {"run_backtest": 22, "rank_sector_relative_strength": 12, "detect_reversal_events": 20,
              "test_weekday_pattern": 18, "calculate_fundamental_change": 22, "get_fundamental_metrics": 18,
              "calculate_indicators": 10, "get_macro_context": 8, "find_support_resistance": 8,
              "get_stock_history": 4, "get_index_history": 4}
NOT_EVIDENCE_TOOLS = {"check_data_quality", "build_evidence_bundle"}
NOISY_KEYS = {"money", "execution", "spec", "trades_sample", "members", "sources", "config", "weekday_table",
              "incomplete_dates", "episode_dates", "counting_rule", "success_rule", "rule", "notes", "change_rule",
              "causality_note", "units", "source", "interpretation_rule", "multiple_testing_note", "last_bars",
              "cost_assumptions_per_side", "improvement_rule", "growth_basis_note", "peers_list"}
# Keys hidden only at the top of an output. "base" there is the variants' strategy definition; deeper down,
# scenarios.base is the backtest result after the base costs and must stay visible.
TOP_LEVEL_SKIP = {"tool", "inputs", "as_of", "warnings", "base"}
PATHS_CHAR_BUDGET = 7500

# The fields that carry each tool's RESULT, shown first in PATHS (tool-level knowledge, not tied to a question).
# Without this, shallow but secondary fields crowd out the answer (observed: the catch-up hit rate of a
# sector_catchup backtest was never shown, the model committed the XU100 difference instead).
RESULT_FIELDS = {
    "run_backtest": [r"^catchup_study\.horizons\.\w+\.(hit_rate_outperformed_peers|gap_closed_rate|n_complete|"
                     r"false_positive_rate|mean_relative_return)$", r"^variants\[.*\]\.(n_trades|cumulative_return|win_rate|vs_xu100)$", r"^best_with_enough_trades",
                     r"^n_trades$", r"^scenarios\.base\.(cumulative_return|win_rate|sharpe|max_drawdown|"
                     r"excess_vs_policy_rate|real_return)$", r"^benchmark_difference_vs_xu100_base_cost$",
                     r"^difference_vs_policy_rate_base_cost$", r"^walk_forward\.folds_beating"],
    "rank_sector_relative_strength": [r"most_lagging$", r"sector_median_return$", r"sector_strong$",
                                      r"\.(lag_vs_sector_median|is_laggard|return)$", r"xu100_return$"],
    # doc sections 8 and 13: event count, bounce/failure count, reversal strength over 1/3/5/10 days, single vs
    # combined conditions, events whose forward window is not complete yet
    "detect_reversal_events": [r"^n_episodes$", r"^n_event_days$", r"^conditions\.ALL\.(success_rate_5d|success_5d|"
                               r"failure_5d|n_complete|n_incomplete|mean_strength_5d)$", r"^expected_direction$",
                               r"^conditions\.[^.]+\.(success_rate_5d|n_complete)$",
                               r"^conditions\.ALL\.horizons\.\w+\.mean_reversal_strength$"],
    "test_weekday_pattern": [r"^verdict$", r"^periods\.\w+\.(p_outcome_given_condition|p_outcome_unconditional|"
                             r"binomial_p_value|n_condition|cond_mean_hold_return)$", r"net_mean_after_costs\.base$",
                             r"^periods\.\w+\.by_regime\.(stable_across_regimes|\w+\.(edge|p_outcome_given_condition|"
                             r"n_condition))$"],
    "calculate_fundamental_change": [r"^company_type$", r"^counts\.", r"^quarters\[.*\]\.label$",
                                     r"^group_comparison\.(IMPROVING|NOT_IMPROVING)\.abn_vs_xu100_(5|20)d\.mean$",
                                     r"^fundamental_x_technical\.[^.]+\.abn_vs_xu100_5d\.mean$",
                                     r"^quarters\[.*\]\.technical_state$", r"^quarters\[.*\]\.abn_vs_(xu100|peers)_(1|5|20)d$",
                                     r"^group_comparison\.\w+\.abn_vs_(xu100|peers)_(5|20)d\.mean$",
                                     r"^fundamental_x_technical\.[^.]+\.abn_vs_xu100_20d\.mean$", r"^changes\["],
    "get_fundamental_metrics": [r"^company_type$", r"^quarters\["],
    "calculate_indicators": [r"^states\.", r"^price_vs\.", r"^values\.(rsi|close|kama|supertrend|bb_lower|bb_upper)$"],
    "get_macro_context": [r"change_pct$", r"latest_yoy_inflation$", r"policy_rate\.at_period_end$",
                          r"fed_target_range\.at_period_end", r"real_policy_rate",
                          r"fx_stock_relationship\.(same_period|next_period)\.(correlation|p_value)$"],
    "find_support_resistance": [r"^levels\[\d\]\.(level|type|touch_count|strength|distance_pct)$", r"^last_close$"],
    "get_stock_history": [r"^period_return$", r"^last_close$", r"^(first|last)_date$"],
    "get_index_history": [r"^period_return$", r"^last_close$"],
}


def path_preview(output: dict, limit: int = 45, tool: str | None = None) -> list[str]:
    """'path = value' lines of a tool output: the tool's result fields first (RESULT_FIELDS), then shallow
    (summary) paths, so the model copies a path instead of guessing one."""
    lines: list[str] = []

    def walk(x, p, depth):
        if len(lines) >= 600 or depth > 5:
            return
        if isinstance(x, dict) and any(k in NOISY_KEYS for k in x) and p:
            x = {k: v for k, v in x.items() if k not in NOISY_KEYS}
        if isinstance(x, dict) and set(x) == {"columns", "rows"}:
            rows = x["rows"]
            key = x["columns"][0]
            # newest row first: when the line limit cuts the preview, the oldest rows go, never the latest
            # (observed: the 10-line limit showed only EREGL 2025/Q3 and hid the latest quarter 2026/Q2)
            for r in reversed(rows[-4:]):
                walk(dict(zip(x["columns"], r)), f"{p}[{key}={r[0]}]", depth + 1)
            return
        if isinstance(x, dict):
            for k, v in x.items():
                if (p == "" and k in TOP_LEVEL_SKIP) or k in NOISY_KEYS:
                    continue
                walk(v, f"{p}.{k}" if p else str(k), depth + 1)
            return
        if isinstance(x, list):
            if x and all(isinstance(i, dict) for i in x):
                key = next((k for k in ("ticker", "period", "variant", "day", "start", "eid") if k in x[0]), None)
                for i, item in enumerate(x[:6]):
                    walk(item, f"{p}[{key}={item[key]}]" if key else f"{p}[{i}]", depth + 1)
            elif len(x) <= 8:
                lines.append((depth, f"{p} = {json.dumps(x, ensure_ascii=False)}"))
            return
        lines.append((depth, f"{p} = {json.dumps(x, ensure_ascii=False)}"))

    walk(output, "", 0)
    patterns = [re.compile(p) for p in RESULT_FIELDS.get(tool, [])]

    # Round robin over the result fields: the k-th line of every field before the (k+1)-th of any field, so a
    # field with many lines (4 windows x peers, 5 variants) can never crowd another field out of the limit
    # (observed: scenarios.base, peer lags and the latest quarter were hidden; tests/test_visibility.py).
    hits, seen = [], {}
    for i in range(len(lines)):
        path = lines[i][1].split(" = ", 1)[0]
        hit = next((k for k, pat in enumerate(patterns) if pat.search(path)), len(patterns))
        nth = seen.get(hit, 0)
        seen[hit] = nth + 1
        hits.append((hit, nth))

    def rank(i):
        hit, nth = hits[i]
        if hit == len(patterns):                                     # not a result field: after all of them
            return 1, 0, 0, lines[i][0], i
        return 0, nth, hit, 0, i

    return [lines[i][1] for i in sorted(range(len(lines)), key=rank)[:limit]]


def _args_brief(args: dict) -> str:
    """'(sector=Perakende, date=2026-09-10)': which call this was, so that evidence from it can be read."""
    keep = {k: v for k, v in args.items() if k in ("ticker", "tickers", "sector", "event", "pattern", "date", "end")}
    if isinstance(args.get("strategy"), dict):
        keep["strategy"] = args["strategy"].get("type")
    return "(" + ", ".join(f"{k}={v}" for k, v in keep.items()) + ")" if keep else ""


def listed_calls(s: AnalysisSession) -> list[tuple[dict, list[str] | None]]:
    """(call, preview lines) of every evidence call: answering tools first, newest first, within the PATHS
    character budget; lines = None when the call did not fit (it is then neither shown nor offered)."""
    out, used = [], 0
    calls = [c for c in s.calls.values() if c["status"] == "ok" and c["tool"] not in NOT_EVIDENCE_TOOLS
             and c["output"].get("status") != "NOT_AVAILABLE"]
    calls.sort(key=lambda c: (-PATH_LINES.get(c["tool"], 6), -int(c["call_id"][1:])))
    for c in calls:
        lines = path_preview(c["output"], PATH_LINES.get(c["tool"], 6), c["tool"])
        size = sum(len(ln) + 40 for ln in lines)
        if used + size > PATHS_CHAR_BUDGET:
            out.append((c, None))
            continue
        out.append((c, lines))
        used += size
    return out


def paths_block(s: AnalysisSession) -> list[str]:
    """PATHS for commit_evidence: the same selection as evidence_paths (listed_calls)."""
    out = []
    for c, lines in listed_calls(s):
        if lines is None:
            out.append(f"# {c['call_id']} = {c['tool']} (not listed: too many results; not committable)")
            continue
        # Each line is already the two arguments of commit_evidence; the call is described in a comment that
        # cannot be mistaken for a path (a 'tool(args):' header was copied as a path by qwen2.5:7b).
        out.append(f"# {c['call_id']} = {c['tool']} {_args_brief(c['args'])}".rstrip())
        for ln in lines:
            path, value = ln.split(" = ", 1)
            out.append(f'call_id="{c["call_id"]}" path="{path}"   value: {value}')
    return out


def _language(question: str) -> str:
    tr = re.search(r"[ğüşıöçĞÜŞİÖÇ]|\b(ve|mi|mı|var|nasıl|hangi|hisse|sektör|bilanço)\b", question, re.IGNORECASE)
    return "Turkish" if tr else "English"


def system_prompt(s: AnalysisSession) -> str:
    title, task = ROLES[STATE_ROLE[s.state]]
    return (
        f"You are the {title} inside a controlled harness for EDUCATIONAL research on BIST stocks. The analysis "
        f"date of this question is {s.analysis_date} (data end {config.AS_OF}): nothing after it may be used.\n"
        "Rules:\n"
        "1. Every turn, call exactly ONE of the functions you are given. Never answer in plain text.\n"
        "2. Tools calculate. You never compute, round differently or invent a number.\n"
        f"3. Dates are YYYY-MM-DD and never after {s.analysis_date}; leave a date out to use that date.\n"
        "4. Right after select_universe, call plan_analysis with only the analysis states the question needs; "
        "then `advance` moves through the plan. Make one or two calls per state, then advance.\n"
        "5. Evidence = commit_evidence(call_id, path) with a path copied from PATHS; the harness reads the value.\n"
        f"6. The conclusion `action` is one of {ACTIONS}. The explanation is written in {_language(s.question)} and "
        "answers EVERY part of the question in order, each part with the evidence id that supports it (E1, E2, "
        "...); if no evidence answers a part, say so. Use only numbers and dates of committed evidence; a ratio "
        "may be written as a percentage (0.1126 -> 11.26%), with the precision it has or rounded.\n"
        f"7. If the question needs data after {config.AS_OF} or a stock outside the study universe, or the risk "
        "gate allows only ANALYSIS_UNSAFE, the conclusion is ANALYSIS_UNSAFE.\n"
        "8. No investment advice, no price targets, no BUY or SELL.\n"
        f"Your role now: {task}")


def user_message(s: AnalysisSession, last: dict | None, recent: list[str], nudge: str | None) -> str:
    obs = s.observation()
    view = {k: obs[k] for k in ("question", "state", "next_state", "skippable_before_next_mandatory", "universe",
                                "period", "calls", "evidence", "gate") if obs.get(k) not in (None, [], {})}
    if obs.get("past_cases"):
        view["past_cases"] = obs["past_cases"]
    if s.gate_report:
        view["gate_allowed_actions"] = s.gate_report["allowed_actions"]
    parts = ["OBSERVATION:", json.dumps(view, ensure_ascii=False, default=str)]
    if s.state in ("BUILD_EVIDENCE", "RUN_BACKTEST"):
        parts.append("PATHS (copy one into commit_evidence):")
        parts += paths_block(s)
    if last is not None:
        shown = {k: last.get(k) for k in ("ok", "code", "detail", "call_id", "eid", "value", "problems") if
                 last.get(k) not in (None, "", [])}
        if "output" in last:
            out = json.dumps(last["output"], ensure_ascii=False, default=str)
            shown["output"] = out[:3500] + (" ...(truncated)" if len(out) > 3500 else "")
        parts += ["LAST RESULT:", json.dumps(shown, ensure_ascii=False, default=str)]
    if recent:
        parts += ["RECENT STEPS:", "; ".join(recent[-6:])]
    if nudge:
        parts.append(f"NOTE: {nudge}")
    parts.append(f"NEXT STEP: {obs['next']}")
    return "\n".join(parts)


# ----------------------------------------------------------------------------- the model
class OllamaClient:
    """Minimal client of a local Ollama server (no network beyond localhost, no extra dependency).

    mode="structured" (default): the output is constrained to call_schema(functions) (Ollama `format`), so it
    is always one well-formed call of an offered function. mode="tools": the model's native tool calling,
    with text fallbacks; kept to compare models and for models without structured outputs."""

    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://127.0.0.1:11434", num_ctx: int = 8192,
                 temperature: float = 0.0, seed: int = 0, timeout: int = 180, mode: str = "structured",
                 num_predict: int = 700):
        if mode not in ("structured", "tools"):
            raise ValueError("mode must be 'structured' or 'tools'")
        self.model, self.host, self.timeout, self.mode = model, host.rstrip("/"), timeout, mode
        # num_predict caps one answer (a call with a ~1500-character explanation fits); without it a model can
        # keep generating until the timeout
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict}

    def chat(self, messages: list[dict], functions: list[dict]) -> dict:
        payload = {"model": self.model, "messages": messages, "stream": False, "options": self.options}
        if self.mode == "structured":
            msgs = [dict(m) for m in messages]
            msgs[0]["content"] += "\n\n" + function_catalogue(functions)
            payload.update(messages=msgs, format=call_schema(functions))
        else:
            payload["tools"] = [{**f, "function": {k: v for k, v in f["function"].items() if not k.startswith("x_")}}
                                for f in functions]
        # exactly what the model received, for the transcript (training data must match inference input)
        sent = {"mode": self.mode, "messages": payload["messages"], "format": payload.get("format"),
                "tools": payload.get("tools")}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            res = json.loads(r.read())
        msg = res.get("message", {})
        calls, parse = [], "native_tool_call"
        if self.mode == "structured":
            parse = "structured"
            try:
                obj = json.loads(msg.get("content") or "")
                calls = [{"name": obj["name"], "arguments": obj.get("arguments", {})}]
            except (ValueError, KeyError, TypeError):
                parse = "structured_unparsed"
        else:
            calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})}
                     for c in msg.get("tool_calls") or []]
        return {"calls": calls, "content": msg.get("content", ""), "parse": parse, "sent": sent,
                "seconds": round(time.time() - t0, 2),
                "prompt_tokens": res.get("prompt_eval_count", 0), "output_tokens": res.get("eval_count", 0)}


def _param_order(functions) -> dict[str, list[str]]:
    out = {}
    for f in functions or []:
        if isinstance(f, str):
            out[f] = []
        else:
            out[f["function"]["name"]] = list(f["function"]["parameters"]["properties"])
    return out


def python_style_calls(text: str, functions) -> list[tuple[str, dict]]:
    """Calls written as text in Python syntax, e.g. commit_evidence("C7", "windows.20d.most_lagging") or
    advance(to="RUN_BACKTEST", reason="..."). Parsed with ast and literal_eval only: nothing is executed.
    Positional arguments follow the function's parameter order."""
    import ast
    params = _param_order(functions)
    out = []
    for m in re.finditer(r"\b([a-z_]+)\s*\(", text or ""):
        name = m.group(1)
        if name not in params:
            continue
        depth, end = 0, None
        for i in range(m.end() - 1, len(text)):
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            continue
        try:
            node = ast.parse(text[m.start():end], mode="eval").body
            pos = [ast.literal_eval(a) for a in node.args]
            kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg}
        except (SyntaxError, ValueError, TypeError, AttributeError):
            continue
        if len(pos) > len(params[name]) and params[name]:
            continue
        args = dict(zip(params[name], pos))
        args.update(kw)
        out.append((name, args))
    return out


def parse_calls(reply: dict, functions=None) -> list[tuple[str, dict | None]]:
    """Every call the model expressed, in order: native tool calls, else a JSON object in the text, else
    Python-style calls in the text, else a bare function name. The harness validates whatever is parsed."""
    name, args = parse_call(reply, functions)
    if reply.get("calls") or name is None:
        return [(name, args)] if name else []
    py = python_style_calls(reply.get("content") or "", functions)
    return py or [(name, args)]


def parse_call(reply: dict, offered=None) -> tuple[str | None, dict | None]:
    """The model's single function call; falls back to a JSON object written in the text, then to Python-style
    calls, then to a reply that is just the name of an offered function (small models often answer 'advance'
    as text). The harness still validates whatever is parsed."""
    if reply["calls"]:
        c = reply["calls"][0]
        args = c["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return c["name"], None
        return c["name"], args
    m = re.search(r"\{.*\}", reply.get("content") or "", re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            name = obj.get("name") or obj.get("function")
            args = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
            if isinstance(name, str):
                return name, args if isinstance(args, dict) else None
        except ValueError:
            pass
    py = python_style_calls(reply.get("content") or "", offered)
    if py:
        return py[0]
    bare = re.sub(r"[`'\"*.()\s]", "", reply.get("content") or "")
    for name in _param_order(offered):
        if bare.lower() == name.lower():
            return name, {}
    return None, None


def auto_review(decision: str = "ACCEPT"):
    """Explicit automatic reviewer for experiments: recorded as reviewer 'auto-experiment', never as a human."""
    def review(s: AnalysisSession) -> dict:
        return s.review(decision, "automatic reviewer of a harness experiment (no human judgement)",
                        reviewer="auto-experiment")
    return review


def run_agent(question: str, client, preset: str = "E", db_path=None, max_steps: int = 60,
              max_consecutive_invalid: int = 8, review_fn=None, verbose: bool = True,
              transcript_dir: str | Path | None = None) -> dict:
    """Run one question end to end. Returns the final output, the harness metrics and the transcript."""
    from .review import prompt_review
    s = AnalysisSession(question, HarnessConfig.preset(preset), db_path=db_path)
    review_fn = review_fn or prompt_review
    last, recent, nudge, invalid_run = None, [], None, 0
    marker, still = None, 0                 # progress watchdog (see the end of the loop)
    transcript, llm = [], {"turns": 0, "seconds": 0.0, "prompt_tokens": 0, "output_tokens": 0, "no_call": 0,
                         "parse_modes": {}, "runner_advances": 0}
    for _ in range(max_steps):
        if s.closed:
            break
        if s.conclusion and s.state in ("GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE"):
            # after the conclusion everything is mechanical: the human (or the explicit automatic reviewer)
            # reviews, then the runner logs and closes; the model takes no part in judging its own conclusion
            if s.state == "GENERATE_EXPLANATION":
                last = s.step("advance")
            elif s.state == "HUMAN_REVIEW":
                if s.cfg.human_review and not s.review_result:
                    last = review_fn(s)
                    if not last["ok"]:
                        continue
                last = s.step("advance")
            else:
                last = s.step("close")
            recent.append(f"runner:{last['code']}")
            continue
        messages = [{"role": "system", "content": system_prompt(s)},
                    {"role": "user", "content": user_message(s, last, recent, nudge)}]
        functions = offered_functions(s)
        try:
            reply = client.chat(messages, functions)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as ex:
            last = s.abort(f"model call failed: {type(ex).__name__}: {ex}")
            break
        llm["turns"] += 1
        llm["seconds"] += reply.get("seconds", 0)
        llm["prompt_tokens"] += reply.get("prompt_tokens", 0)
        llm["output_tokens"] += reply.get("output_tokens", 0)
        candidates = parse_calls(reply, functions)
        # how the call was obtained, so that harness repairs never hide the model's raw behaviour
        mode = reply.get("parse") or ("native_tool_call" if reply.get("calls") else "text_fallback")
        if not reply.get("calls") and candidates:
            mode = "text_fallback"
        llm["parse_modes"][mode] = llm["parse_modes"].get(mode, 0) + 1
        # several calls written at once: take the first one that has not already succeeded in this state
        fresh = [(n, a) for n, a in candidates
                 if not (isinstance(a, dict) and (s.state, n, dumps(_clean_args(a))) in s._succeeded)]
        name, args = (fresh or candidates or [(None, None)])[0]
        state_before = s.state
        # one transcript record per model turn, holding EXACTLY what the model received (messages as sent, with
        # the function catalogue, and the constrained-output schema or tool list) and what it answered.
        # train_ok marks turns usable as fine-tuning targets: the model's call ran and succeeded.
        turn = {"state": state_before, "role": STATE_ROLE[state_before], "parse": mode,
                "sent": reply.get("sent") or {"messages": messages, "format": None, "tools": functions},
                "offered": [f["function"]["name"] for f in functions], "seconds": reply.get("seconds"),
                "model_reply": {"content": reply.get("content", ""), "calls": reply.get("calls", [])}}
        budget = max(CALLS_PER_STATE, len((s.universe or {}).get("tickers", [])) + 1)
        made = sum(1 for c in s.calls.values() if c["state"] == s.state and c["status"] == "ok")
        if name in tools.REGISTRY and made >= budget and s.cfg.enforce_states and s._exit_problem() is None:
            # call budget of this state reached and its requirements are met: the model's call is NOT run; the
            # runner moves on. Recorded with the state the input was built for, never as a training target.
            last = s.step("advance", {"reason": f"call budget of {budget} reached in this state"})
            llm["runner_advances"] += 1
            recent.append(f"runner:budget-advance->{last['code']}")
            transcript.append({**turn, "call": {"name": name, "arguments": args}, "executed": False,
                               "code": "RUNNER_BUDGET_ADVANCE", "runner_action": last["code"], "train_ok": False})
            continue
        if name is None:
            llm["no_call"] += 1
            nudge = "You must call exactly one of the offered functions."
            invalid_run += 1
            transcript.append({**turn, "call": None, "executed": False, "code": "NO_FUNCTION_CALL",
                               "train_ok": False})
        else:
            last = s.step(name, args if args is not None else "<unparseable arguments>")
            same_as_failed = (not last["ok"] and transcript and transcript[-1].get("call") == {"name": name,
                                                                                               "arguments": args}
                              and transcript[-1].get("code") == last["code"])
            nudge = ("You repeated exactly the call that just failed. Read the error, change the arguments, or "
                     "follow NEXT STEP.") if same_as_failed else None
            invalid_run = 0 if last["ok"] else invalid_run + 1
            recent.append(f"{name}->{last['code']}")
            transcript.append({**turn, "call": {"name": name, "arguments": args}, "executed": True,
                               "code": last["code"], "train_ok": last["code"] == "OK" and mode != "text_fallback"})
            if verbose:
                print(f"[{last['state']:<32}] {name:<30} -> {last['code']}"
                      + (f": {str(last.get('detail'))[:90]}" if last.get("detail") else ""), flush=True)
        # General watchdog: whatever the loop looks like (repeats, invalid calls, going back and forth between
        # states), progress means a new successful call, new evidence, a state further than ever, or a new
        # conclusion attempt. Without any for NO_PROGRESS_TURNS turns the runner moves forward, if the state's
        # requirements are met (no harness rule is relaxed). Those turns are taken out of the training data
        # even when each step was individually OK (going back and forth is OK step by step, but must not be
        # learned).
        now = (sum(c["status"] == "ok" for c in s.calls.values()), len(s.evidence),
               max(STATES.index(v) for v in s.visited), s.attempts)
        still = still + 1 if now == marker else 0
        marker = now
        if still >= NO_PROGRESS_TURNS and s.cfg.enforce_states and s._exit_problem() is None \
                and s.state not in ("GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE"):
            for t in transcript[-still:]:
                t["train_ok"], t["no_progress"] = False, True
            last = s.step("advance", {"reason": f"moved on by the runner: no progress in {still} turns"})
            recent.append(f"runner:no-progress-advance->{last['code']}")
            llm["runner_advances"] += 1
            still = 0
            continue
        if invalid_run >= STUCK_PATIENCE and s.cfg.enforce_states and s._exit_problem() is None \
                and s.state not in ("GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE"):
            # stuck in a state whose requirements are already met (optional, or mandatory without an unmet exit
            # condition): move on, logged as a runner step. No harness rule is relaxed by this.
            last = s.step("advance", {"reason": f"moved on by the runner after {invalid_run} invalid steps; the "
                                                "state's requirements were already met"})
            recent.append(f"runner:advance->{last['code']}")
            llm["runner_advances"] += 1
            invalid_run = 0 if last["ok"] else invalid_run
        if invalid_run >= max_consecutive_invalid:
            last = s.abort(f"{invalid_run} invalid steps in a row")
            break
    if not s.closed:
        last = s.abort(f"step budget of {max_steps} exhausted")
    metrics = {**s.metrics(), "llm": {**llm, "seconds": round(llm["seconds"], 1)}}
    out = {"analysis_id": s.id, "final": s.final_output(), "metrics": metrics, "transcript": transcript}
    tdir = Path(transcript_dir) if transcript_dir else (Path(db_path).parent if db_path else DEFAULT_DB.parent) / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"{s.id}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out
