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
from . import evidence as E
from ..sector import ALL_SECTORS
from ..tools import ENVELOPE_KEYS, NOISE_KEYS, PREVIEW_LINES, RESULT_FIELDS, output_notes
from .session import DATE_PARAMS, AnalysisSession
from .states import (ACTIONS, DEFAULT_DB, NOT_EVIDENCE_TOOLS, NOT_IN_UNIVERSE, STATE_TOOLS, STATES,
                     HarnessConfig)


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
    "select_universe": "Choose the focus `tickers` (list) and/or a `sector`. The harness reads the question's dates "
                       "and sets the period; `question_dates` / `date_role`, when offered, give only what it cannot "
                       f"read. Without a date in the question: `end` = the date asked about (at most {config.AS_OF}); "
                       "leave `start` empty (statistics and backtests need the full history). Sector: none for a "
                       f"question about stocks; '{ALL_SECTORS}' for the whole market or every sector; "
                       f"'{NOT_IN_UNIVERSE}' only for one sector that is not in the list. Call it once.",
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
                       "the value and records what it means.",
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
    from ..fundamentals import QUARTER_LABELS
    from ..patterns import pattern_schema
    from ..variants import VARIANTS
    ch = tools.param_choices()
    technical = {"tickers": {"type": "array", "items": {"type": "string"}},
                 "event": {"type": "string", "enum": ch["event"]},
                 "condition": {"type": "string", "enum": ch["condition"]},
                 "hold": {"type": "integer", "minimum": 1}, "episodes_only": {"type": "boolean"},
                 "variant": {"type": "string", "enum": VARIANTS}}
    return {**technical, "sector": {"type": "string", "enum": ch["sector"]}, "window": {"type": "integer", "minimum": 1},
            "lag_threshold": {"type": "number"}, "require_strong_sector": {"type": "boolean"},
            "only_worst": {"type": "boolean"}, "episode_gap": {"type": "integer"}, "ticker": {"type": "string"},
            "pattern": pattern_schema(weekday_only=True),
            "label": {"type": "string", "enum": list(QUARTER_LABELS[:2])},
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


def function_schema(name: str, fn, description: str, enforce: bool = True, choices: dict | None = None,
                    doc_chars: int = HarnessConfig.tool_doc_chars) -> dict:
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
    return {"type": "function", "function": {"name": name, "description": " ".join(description.split())[:doc_chars],
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required}}}


def offered_functions(s: AnalysisSession) -> list[dict]:
    enforce = s.cfg.enforce_states
    # a tool repeated with identical arguments in this state visit is not offered again until the state changes
    # (observed: get_stock_history / get_index_history repeated 4 times in LOAD_MARKET_DATA)
    skip = s.repeated_here() if enforce else set()
    choices = tools.param_choices((s.universe or {}).get("tickers")) if enforce else None
    out = [function_schema(n, tools.REGISTRY[n], tools.REGISTRY[n].__doc__ or n, enforce, choices, s.cfg.tool_doc_chars)
           for n in s.allowed_tools() if n not in skip]
    if enforce:
        for f in out:
            if f["function"]["name"] in tools.HARNESS_FILLED:     # the harness fills its arguments
                f["function"]["parameters"] = {"type": "object", "properties": {}, "required": []}
        named = s.question_events()
        for f in out if named else []:
            # the question names its event: only that event can be analysed, in the event analysis and in a
            # technical-event backtest alike (session._event_off_question). Observed: with only the analysis
            # narrowed, the backtest was asked 8 times for another event and the session was aborted.
            props = f["function"]["parameters"]["properties"]
            slots = [props.get("event")] if f["function"]["name"] == "detect_reversal_events" else []
            if f["function"]["name"] == "run_backtest" and isinstance(props.get("strategy"), dict):
                slots += [alt["properties"].get("event") for alt in props["strategy"].get("anyOf", [])
                          if alt.get("properties", {}).get("type", {}).get("const") == "technical_event"]
            for ev in slots:
                if ev and "enum" in ev:
                    ev["enum"] = [e for e in ev["enum"] if e in named] or ev["enum"]
    if enforce and s.tool_dates:
        # the date range of a call comes from the question: its dates are the only values (or none: the
        # harness then uses the question's period)
        for f in out:
            for p, spec in f["function"]["parameters"]["properties"].items():
                if p in DATE_PARAMS:
                    spec.clear()
                    spec.update({"type": "string", "enum": s.tool_dates})
    for a in s.allowed_actions():
        if a in ACTION_DOCS:
            f = function_schema(a, getattr(s, a), ACTION_DOCS[a], enforce, choices, s.cfg.tool_doc_chars)
            if a == "conclude" and enforce:
                # only the actions that can pass the deterministic rules now (gate, candidate evidence)
                f["function"]["parameters"]["properties"]["action"]["enum"] = s.legal_actions()
            if a == "advance" and enforce and s.legal_advance_targets():
                # only reachable states: the plan, the next mandatory state, allowed backward moves; never the
                # current state (observed: 8 calls of advance(to=<current state>) in one run)
                f["function"]["parameters"]["properties"]["to"]["enum"] = s.legal_advance_targets()
            if a == "select_universe" and enforce:
                # the closed sector list with its exit, offered only when it can be accepted
                if s.sector_exit_refusal() is None:
                    sec = f["function"]["parameters"]["properties"]["sector"]
                    sec["enum"] = [*sec["enum"], NOT_IN_UNIVERSE]
            if a == "select_universe" and enforce:
                props = f["function"]["parameters"]["properties"]
                props.pop("question_dates", None)
                props.pop("date_role", None)
                if s.date_spans and not s.blocked:
                    # the harness reads the question's dates and derives end and start (a free `start` / `end` is
                    # not offered); the model declares only what needs the language: a date with several readings
                    # or none, and the role of a single date
                    props.pop("end", None)
                    props.pop("start", None)
                    need = set()
                    if s.dates_to_declare:
                        day = {"anyOf": [{"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}, {"type": "null"}]}
                        props["question_dates"] = {"type": "array", "minItems": 1, "items": {
                            "type": "object", "additionalProperties": False,
                            "required": ["quote", "first_day", "last_day"],
                            "properties": {"quote": {"type": "string", "maxLength": 80}, "first_day": day,
                                           "last_day": day}}}
                        need.add("question_dates")
                    if len(s.date_spans) == 1:
                        props["date_role"] = {"type": "string", "enum": ["AS_OF", "SINCE", "DURING"]}
                        need.add("date_role")
                    f["function"]["parameters"]["required"] = sorted(
                        set(f["function"]["parameters"]["required"]) | need)
            if a == "commit_evidence" and enforce:
                # only (call, path) pairs that exist: one alternative per call with that call's listed paths
                # (qwen2.5:7b invented 'lag_vs_xu100' 8 times although the error listed the real fields)
                alts = [{"type": "object", "additionalProperties": False, "required": ["call_id", "path"],
                         "properties": {"call_id": {"const": cid}, "path": {"type": "string", "enum": paths}}}
                        for cid, paths in evidence_paths(s) if paths]
                if alts:
                    f["function"]["x_arguments_any_of"] = alts
            if a == "commit_evidence" and len(s.evidence) >= s.cfg.max_evidence_items:
                continue                    # evidence limit reached: not offered any more (harness refuses too)
            # free-text fields get a length limit: constrained decoding of an unbounded string let qwen2.5:7b
            # write one text field for more than 10 minutes (timeout)
            for p, spec in f["function"]["parameters"]["properties"].items():
                if spec.get("type") == "string" and "enum" not in spec and p in s.cfg.text_limits:
                    spec["maxLength"] = s.cfg.text_limits[p]
            out.append(f)
    return out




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
        lines.append(f"- {fn['name']}({sig}): {fn['description']}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- what the model sees


# Upper bound of lines walked in one tool output before selection (a safety bound on very large outputs, not
# a visibility rule: what is shown is chosen by path_preview's ranking and the PATHS budget).
_WALK_LIMIT = 2000


def preview_focus(args: dict, question: str = "", named=()) -> dict:
    """What a call asked for, read from its own arguments (windows, hold, horizons, conditions, metrics,
    tickers), and what the question asks for (its numbers and the stocks it names). path_preview shows the
    values about these first. Observed: for 'son 20 işlem günü' the 5- and 10-day values were shown and the
    20-day lag and hit rate were cut by the line limit, because the order did not depend on the question."""
    nums, names = set(), set()

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, int):
            nums.add(x)
        elif isinstance(x, str):
            if not E._dates_in(x):
                names.add(x.replace(" ", "").upper())
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(args or {})
    q_nums = set()
    for tok in E._tokens(question or ""):
        for v in E._readings(tok):
            if v == int(v):
                q_nums.add(int(v))
    return {"arg_numbers": nums, "arg_names": names, "question_numbers": q_nums,
            "question_names": {str(t).upper() for t in named}}


def _segments(path: str) -> tuple[set[int], set[str], set[str]]:
    """(day horizons, key names, selector values) of an evidence path, upper case without spaces."""
    days, keys, sels = set(), set(), set()
    for raw_key, raw_sel in E._SEG.findall(path):
        key, sel = raw_key.strip(), raw_sel.strip()
        if key:
            keys.add(key.replace(" ", "").upper())
            days |= {int(d) for d in E.DAY_HORIZON.findall(key)}
        elif "=" in sel:
            sels.add(sel.split("=", 1)[1].strip().strip("'\"").replace(" ", "").upper())
    return days, keys, sels


def _relevance(path: str, focus: dict | None) -> int:
    """3 = about what the call asked for (its window, horizon, condition, metric, stock), 2 = about a stock the
    question names, 1 = neutral, 0 = about a horizon or window that neither the call nor the question names
    (e.g. 60d when they name 5, 10 and 20 days). A number of the question only keeps its horizon from being
    demoted: it does not outrank fields without a horizon (an earnings label, a margin change)."""
    if not focus:
        return 1
    days, keys, sels = _segments(path)
    asked_days = focus["arg_numbers"] | focus["question_numbers"]
    if days and asked_days and not days & asked_days:
        return 0
    if days & focus["arg_numbers"] or (keys | sels) & focus["arg_names"]:
        return 3
    if sels & focus["question_names"]:
        return 2
    return 1


def _discriminating(focus: dict | None, paths: list[str]) -> dict | None:
    """A name selects something only if it does not cover every item: when the call's ticker list (or the
    question) names all peers, naming them ranks none of them first."""
    if not focus:
        return focus
    sels = set().union(*(_segments(p)[2] for p in paths)) if paths else set()
    out = dict(focus)
    for k in ("arg_names", "question_names"):
        if sels and sels <= focus[k] | {s for s in sels if not s.isalpha()}:
            out[k] = focus[k] - sels
    return out


def _row_key(rows: list[dict], columns: list[str]) -> str | None:
    """The column that names a row in a path ('[period=2026/Q2]'): the first one whose values are distinct, so
    that the path selects exactly ONE row (observed: news rows named by their publication time, which two
    disclosures can share; false_positive_examples named by a ticker that occurs twice). A row is named by a
    name: text first, then whole numbers, then any distinct value; the column order is no guide, because a
    logged output has its keys sorted (observed: peers named by rank_in_sector instead of ticker). None when no
    column is distinct (rows are then named by position)."""
    def distinct(c):
        vals = [r.get(c) for r in rows]
        return all(isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in vals) and \
            len({str(v) for v in vals}) == len(vals)
    cols = [c for c in columns if all(c in r for r in rows) and distinct(c)]
    for kind in (str, int):
        named = [c for c in cols if all(isinstance(r[c], kind) for r in rows)]
        if named:
            return named[0]
    return (cols or [None])[0]


def path_preview(output: dict, limit: int = 45, tool: str | None = None, focus: dict | None = None) -> list[str]:
    """'path = value' lines of a tool output, best first: the tool's result fields (RESULT_FIELDS) before other
    paths; among them, values about what the call and the question ask for (focus, see preview_focus) first;
    then a round robin over the result fields. Every row of a table and every item of a list is considered
    (observed: only the last 4 of 11 TUPRS quarters could ever be shown); the row key, which the path already
    carries ('changes[period=2026/Q2].period'), is not repeated as a line."""
    lines: list[tuple[int, str]] = []

    def walk(x, p, depth):
        if len(lines) >= _WALK_LIMIT or depth > 5:
            return
        if isinstance(x, dict) and any(k in NOISE_KEYS for k in x) and p:
            x = {k: v for k, v in x.items() if k not in NOISE_KEYS}
        if isinstance(x, dict) and set(x) == {"columns", "rows"}:
            dict_rows = [dict(zip(x["columns"], r, strict=False)) for r in x["rows"]]
            key = _row_key(dict_rows, x["columns"]) if x["rows"] else None
            # a table whose rows are named by a time (quarters, dates) is shown newest first, whatever order the
            # tool used: when the limit cuts, the oldest rows go, never the latest (observed: only EREGL 2025/Q3
            # shown, 2026/Q2 hidden; news, already newest first, were reversed to oldest first). Any other table is
            # shown in the tool's own order (support/resistance levels come strongest first; reversing it showed
            # the weakest, farthest level)
            timed = bool(key) and all(isinstance(r[key], str) and (E._PERIOD.fullmatch(r[key]) or E._dates_in(r[key]))
                                      for r in dict_rows)
            order = list(enumerate(dict_rows))
            if timed:
                order.sort(key=lambda t: str(t[1][key]), reverse=True)
            for i, row in order:
                where = f"{p}[{key}={row[key]}]" if key else f"{p}[{i}]"
                walk({c: v for c, v in row.items() if c != key}, where, depth + 1)
            return
        if isinstance(x, dict):
            for k, v in x.items():
                if (p == "" and k in ENVELOPE_KEYS) or k in NOISE_KEYS:
                    continue
                walk(v, f"{p}.{k}" if p else str(k), depth + 1)
            return
        if isinstance(x, list):
            if x and all(isinstance(i, dict) for i in x):
                key = _row_key(x, list(x[0]))
                for i, item in enumerate(x):
                    if key:
                        walk({k: v for k, v in item.items() if k != key}, f"{p}[{key}={item[key]}]", depth + 1)
                    else:
                        walk(item, f"{p}[{i}]", depth + 1)
            elif len(x) <= 8:
                lines.append((depth, f"{p} = {json.dumps(x, ensure_ascii=False)}"))
            return
        lines.append((depth, f"{p} = {json.dumps(x, ensure_ascii=False)}"))

    walk(output, "", 0)
    patterns = [re.compile(p) for p in RESULT_FIELDS.get(tool, [])]
    focus = _discriminating(focus, [ln.split(" = ", 1)[0] for _, ln in lines])

    # Round robin over the result fields within a relevance level: the k-th line of every field before the
    # (k+1)-th of any field, so a field with many lines (4 windows x peers, 5 variants) can never crowd another
    # field out of the limit (observed: scenarios.base, peer lags and the latest quarter were hidden;
    # tests/test_visibility.py).
    # Before that, the first line of EVERY result field (its most relevant one; a field about a window or horizon
    # nobody asked for has none): relevance orders the fields, it must not remove one (observed: horizons=[1, 5,
    # 20] in the call made every abnormal-return line relevant and no quarter label was shown, so 'is the latest
    # quarter improving?' could not be answered).
    info = []
    for i, (depth, line) in enumerate(lines):
        path = line.split(" = ", 1)[0]
        info.append((next((k for k, pat in enumerate(patterns) if pat.search(path)), len(patterns)),
                     _relevance(path, focus), depth))
    lead: dict[int, int] = {}
    for i, (hit, rel, _) in enumerate(info):
        if hit < len(patterns) and rel > 0 and (hit not in lead or rel > info[lead[hit]][1]):
            lead[hit] = i
    leads = set(lead.values())
    keys, seen = [], {}
    for i, (hit, rel, depth) in enumerate(info):
        nth = seen.get((rel, hit), 0)
        seen[(rel, hit)] = nth + 1
        if i in leads:
            keys.append((0, 0, -rel, 0, hit, 0, i))
        elif hit == len(patterns):                                   # not a result field: after all of them
            keys.append((1, 1, -rel, 0, 0, depth, i))
        else:
            keys.append((0, 1, -rel, nth, hit, 0, i))
    return [lines[i][1] for i in sorted(range(len(lines)), key=lambda i: keys[i])[:limit]]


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
    # analysis results before plain price summaries (the tools of LOAD_MARKET_DATA), newest first
    data_tools = set(STATE_TOOLS["LOAD_MARKET_DATA"])
    calls.sort(key=lambda c: (c["tool"] in data_tools, -int(c["call_id"][1:])))
    named = s.named["in_universe"]
    for c in calls:
        lines = path_preview(c["output"], PREVIEW_LINES.get(c["tool"], 6), c["tool"],
                             preview_focus(c["args"], s.question, named))
        size = sum(len(ln) + 40 for ln in lines) + sum(len(n) + 12 for n in output_notes(c["output"]))
        if used + size > s.cfg.paths_char_budget:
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
        out += [f"#   read: {n}" for n in output_notes(c["output"])]
        for ln in lines:
            path, value = ln.split(" = ", 1)
            out.append(f'call_id="{c["call_id"]}" path="{path}"   value: {value}')
    return out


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
        f"6. The conclusion `action` is one of {ACTIONS}. The explanation is written in the language of the question and "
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
        parts.append("PATHS (copy one into commit_evidence; '# read:' lines are warnings and notes to take into "
                     "account, not evidence):")
        parts += paths_block(s)
    if s.gate_report and s.state in ("RISK_GATE", "GENERATE_EXPLANATION"):
        # what the explanation must take into account: the gate's findings and the notes of the evidence calls
        g = s.gate_report
        findings = [f"{k}: {d}" for k in ("hard_blocks", "unsafe", "investigate", "warnings") for d in g.get(k, [])]
        used = dict.fromkeys(e["call_id"] for e in s.evidence.values())
        notes = list(dict.fromkeys(n for cid in used if cid in s.calls for n in output_notes(s.calls[cid]["output"])))
        if findings or notes:
            parts.append("TAKE INTO ACCOUNT IN THE EXPLANATION (risk gate findings, warnings and notes of the "
                         "evidence):")
            parts += [f"- {x}" for x in findings + notes]
    if last is not None:
        shown = {k: last.get(k) for k in ("ok", "code", "detail", "call_id", "eid", "value", "problems") if
                 last.get(k) not in (None, "", [])}
        if "output" in last:
            out = json.dumps(last["output"], ensure_ascii=False, default=str)
            n = s.cfg.last_output_chars
            shown["output"] = out[:n] + (" ...(truncated)" if len(out) > n else "")
        parts += ["LAST RESULT:", json.dumps(shown, ensure_ascii=False, default=str)]
    if recent:
        parts += ["RECENT STEPS:", "; ".join(recent[-s.cfg.recent_steps:])]
    if nudge:
        parts.append(f"NOTE: {nudge}")
    parts.append(f"NEXT STEP: {obs['next']}")
    return "\n".join(parts)


# ----------------------------------------------------------------------------- the model
class OllamaClient:
    """Minimal client of a local Ollama server (no network beyond localhost, no extra dependency).

    The output is constrained to call_schema(functions) (Ollama `format`): it is always one well-formed call
    of an offered function, so no text parsing or repair is needed."""

    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://127.0.0.1:11434", num_ctx: int = 8192,
                 temperature: float = 0.0, seed: int = 0, timeout: int = 180, num_predict: int = 700):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        # num_predict caps one answer (a call with a ~1500-character explanation fits); without it a model can
        # keep generating until the timeout
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict}

    def chat(self, messages: list[dict], functions: list[dict]) -> dict:
        msgs = [dict(m) for m in messages]
        msgs[0]["content"] += "\n\n" + function_catalogue(functions)
        payload = {"model": self.model, "messages": msgs, "stream": False, "options": self.options,
                   "format": call_schema(functions)}
        # exactly what the model received, for the transcript (training data must match inference input)
        sent = {"mode": "structured", "messages": msgs, "format": payload["format"]}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            res = json.loads(r.read())
        msg = res.get("message", {})
        calls, parse = [], "structured"
        try:
            obj = json.loads(msg.get("content") or "")
            calls = [{"name": obj["name"], "arguments": obj.get("arguments", {})}]
        except (ValueError, KeyError, TypeError):
            parse = "structured_unparsed"
        return {"calls": calls, "content": msg.get("content", ""), "parse": parse, "sent": sent,
                "seconds": round(time.time() - t0, 2),
                "prompt_tokens": res.get("prompt_eval_count", 0), "output_tokens": res.get("eval_count", 0)}


def parse_call(reply: dict) -> tuple[str | None, dict | None]:
    """The model's call from a structured reply; (None, None) when there is none."""
    if not reply.get("calls"):
        return None, None
    c = reply["calls"][0]
    args = c.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return c["name"], None
    return c["name"], args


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
        name, args = parse_call(reply)
        mode = reply.get("parse", "structured")
        llm["parse_modes"][mode] = llm["parse_modes"].get(mode, 0) + 1
        state_before = s.state
        # one transcript record per model turn, holding EXACTLY what the model received (messages as sent, with
        # the function catalogue, and the constrained-output schema or tool list) and what it answered.
        # train_ok marks turns usable as fine-tuning targets: the model's call ran and succeeded.
        turn = {"state": state_before, "role": STATE_ROLE[state_before], "parse": mode,
                "sent": reply.get("sent") or {"messages": messages, "format": None, "tools": functions},
                "offered": [f["function"]["name"] for f in functions], "seconds": reply.get("seconds"),
                "model_reply": {"content": reply.get("content", ""), "calls": reply.get("calls", [])}}
        budget = max(s.cfg.calls_per_state, len((s.universe or {}).get("tickers", [])) + 1)
        # calls of THIS visit: a state entered again by going back gets its own budget (observed: the earlier
        # visit's calls filled the budget, so the call the model went back for was never run)
        made = len(s.tools_this_visit())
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
                               "code": last["code"], "train_ok": last["code"] == "OK" and mode == "structured"})
            if verbose:
                print(f"[{last['state']:<32}] {name:<30} -> {last['code']}"
                      + (f": {str(last.get('detail'))[:90]}" if last.get("detail") else ""), flush=True)
        # General watchdog: whatever the loop looks like (repeats, invalid calls, going back and forth between
        # states), progress means a new successful call, new evidence, a state further than ever, or a new
        # conclusion attempt. Without any for cfg.no_progress_turns turns the runner moves forward, if the state's
        # requirements are met (no harness rule is relaxed). Those turns are taken out of the training data
        # even when each step was individually OK (going back and forth is OK step by step, but must not be
        # learned).
        now = (sum(c["status"] == "ok" for c in s.calls.values()), len(s.evidence),
               max(STATES.index(v) for v in s.visited), s.attempts)
        still = still + 1 if now == marker else 0
        marker = now
        if still >= s.cfg.no_progress_turns and s.cfg.enforce_states and s._exit_problem() is None \
                and s.state not in ("GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE"):
            for t in transcript[-still:]:
                t["train_ok"], t["no_progress"] = False, True
            last = s.step("advance", {"reason": f"moved on by the runner: no progress in {still} turns"})
            recent.append(f"runner:no-progress-advance->{last['code']}")
            llm["runner_advances"] += 1
            still = 0
            continue
        if invalid_run >= s.cfg.stuck_patience and s.cfg.enforce_states and s._exit_problem() is None \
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
