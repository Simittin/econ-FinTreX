"""Contradiction detection of the orchestrator (project document section 20: "merges evidence, detects
contradictions and requests verification").

A candidate label is a strong claim. It is CONTRADICTED when the session's own tool outputs say otherwise, and
then it is not allowed. All successful calls of the session are considered, not only the committed evidence:
a model must not be able to hide a contradicting verification by simply not committing it.

Thresholds are not tuned to questions: 0.5 is the coin-flip line (a rule that works at most half of the time
does not support a candidate), and a "countable" sample uses the risk gate's own very-small-sample limit.

Blocking findings remove a candidate from the legal actions; informational findings are shown to the human
reviewer (doc section 27) and logged.
"""
from __future__ import annotations

import re

from ..quality import THRESHOLDS
from ..strategies import STRATEGY_TYPES

COIN_FLIP = 0.5
MIN_COUNT = THRESHOLDS["very_small_sample"]          # fewer observations than this cannot support a candidate


def _finding(rule: str, action: str | None, call_id: str, detail: str, blocking: bool) -> dict:
    return {"rule": rule, "action": action, "call_id": call_id, "detail": detail, "blocking": blocking}


def _ok_calls(calls: dict, tool: str) -> list[dict]:
    return [c for c in calls.values() if c["tool"] == tool and c["status"] == "ok"]


def _strategy_type(c: dict) -> str | None:
    spec = c["output"].get("spec") or (c["args"].get("strategy") if isinstance(c["args"].get("strategy"), dict)
                                        else None) or {}
    if "variants" in c["output"]:
        return "variants"
    return spec.get("type")


def _table_rows(t) -> list[dict]:
    if isinstance(t, dict) and set(t) == {"columns", "rows"}:
        return [dict(zip(t["columns"], r, strict=False)) for r in t["rows"]]
    return t if isinstance(t, list) else []


# ----------------------------------------------------------------------------- catch-up
def _catch_up(calls: dict) -> list[dict]:
    a = "POTENTIAL_CATCH_UP_CANDIDATE"
    out = []
    ranks = _ok_calls(calls, "rank_sector_relative_strength")
    if ranks:
        # a laggard whose own sector is strong (a universe-wide scan gives each stock its own sector's strength)
        hits = [(c["call_id"], w) for c in ranks for w, v in (c["output"].get("windows") or {}).items()
                if any(p.get("is_laggard") and p.get("sector_strong", v.get("sector_strong"))
                       for p in v.get("peers", []))]
        if not hits:
            out.append(_finding("NO_LAGGARD_IN_STRONG_SECTOR", a, ranks[-1]["call_id"],
                                "no window shows a laggard (lag <= -5 points) in a STRONG sector (median > 0 and "
                                ">= XU100), the catch-up situation of doc section 11", True))
    tests = [c for c in _ok_calls(calls, "run_backtest") if _strategy_type(c) == "sector_catchup"]
    if not tests:
        out.append(_finding("NO_CATCHUP_VERIFICATION", a, "", "no sector_catchup backtest verifies the catch-up "
                                                               "rule", True))
    else:
        weak = []
        for c in tests:
            o = c["output"]
            h = f"{o.get('hold_days')}d"
            st = ((o.get("catchup_study") or {}).get("horizons") or {}).get(h) or {}   # the backtested holding period
            n, hit = st.get("n_complete") or 0, st.get("hit_rate_outperformed_peers")
            if n < MIN_COUNT or hit is None or hit <= COIN_FLIP:
                weak.append(f"{c['call_id']}: {h} hit rate {hit} over {n} laggard events")
        if len(weak) == len(tests):
            out.append(_finding("CATCHUP_NOT_SUPPORTED", a, tests[-1]["call_id"],
                                "historically, laggards did not outperform their peers more often than not ("
                                + "; ".join(weak) + ")", True))
    return out


# ----------------------------------------------------------------------------- technical reversal
def _backtest_supports(c: dict) -> tuple[bool, str]:
    o = c["output"]
    if "variants" in o:
        good = [v for v in o["variants"] if (v.get("n_trades") or 0) >= MIN_COUNT
                and (v.get("win_rate") or 0) > COIN_FLIP and (v.get("cumulative_return") or 0) > 0]
        return bool(good), f"{c['call_id']}: no variant with >= {MIN_COUNT} trades, win rate > 50% and positive return"
    b = (o.get("scenarios") or {}).get("base", {})
    n = o.get("n_trades") or 0
    ok = n >= MIN_COUNT and (b.get("win_rate") or 0) > COIN_FLIP and (b.get("avg_trade_net_return") or 0) > 0
    return ok, (f"{c['call_id']}: {n} trades, win rate {b.get('win_rate')}, average net trade return "
                f"{b.get('avg_trade_net_return')}")


def _technical(calls: dict) -> list[dict]:
    a = "TECHNICAL_REVERSAL_CANDIDATE"
    out = []
    tests = [c for c in _ok_calls(calls, "run_backtest") if _strategy_type(c) in ("technical_event", "variants")]
    if not tests:
        out.append(_finding("NO_REVERSAL_VERIFICATION", a, "", "no technical_event or variants backtest verifies "
                                                                "the reversal rule", True))
    else:
        res = [_backtest_supports(c) for c in tests]
        if not any(ok for ok, _ in res):
            out.append(_finding("REVERSAL_BACKTEST_NOT_SUPPORTED", a, tests[-1]["call_id"],
                                "; ".join(d for _, d in res), True))
    events = _ok_calls(calls, "detect_reversal_events")
    if events:
        weak = []
        for c in events:
            al = ((c["output"].get("conditions") or {}).get("ALL")) or {}
            n, rate, strength = al.get("n_complete") or 0, al.get("success_rate_5d"), al.get("mean_strength_5d")
            if n < MIN_COUNT or rate is None or rate <= COIN_FLIP or (strength is not None and strength <= 0):
                weak.append(f"{c['call_id']} {c['output'].get('event')}: 5-day success {rate} over {n} episodes, "
                            f"mean strength {strength}")
        if len(weak) == len(events):
            out.append(_finding("REVERSAL_HISTORY_WEAK", a, events[-1]["call_id"],
                                "the event did not reverse more often than not historically (" + "; ".join(weak) + ")",
                                True))
    return out


# ----------------------------------------------------------------------------- fundamentals
def _fundamental(calls: dict) -> list[dict]:
    a = "FUNDAMENTAL_IMPROVEMENT_CANDIDATE"
    out = []
    changes = _ok_calls(calls, "calculate_fundamental_change")
    if changes:
        latest = []
        for c in changes:
            rows = _table_rows(c["output"].get("quarters"))
            if rows:
                latest.append((c["call_id"], rows[-1].get("period"), rows[-1].get("label")))
        if latest and not any(lab == "IMPROVING" for _, _, lab in latest):
            out.append(_finding("LATEST_QUARTER_NOT_IMPROVING", a, latest[-1][0],
                                "the latest disclosed quarter is not IMPROVING ("
                                + "; ".join(f"{cid} {p}: {lab}" for cid, p, lab in latest) + ")", True))
    tests = [c for c in _ok_calls(calls, "run_backtest") if _strategy_type(c) == "fundamental_event"]
    if not tests:
        out.append(_finding("NO_FUNDAMENTAL_VERIFICATION", a, "", "no fundamental_event backtest verifies the "
                                                                  "improving-quarter rule", True))
    else:
        res = [_backtest_supports(c) for c in tests]
        if not any(ok for ok, _ in res):
            out.append(_finding("FUNDAMENTAL_BACKTEST_NOT_SUPPORTED", a, tests[-1]["call_id"],
                                "; ".join(d for _, d in res), True))
    if changes:
        for c in changes:
            g = ((c["output"].get("group_comparison") or {}).get("IMPROVING") or {}).get("abn_vs_xu100_5d") or {}
            if g.get("mean") is not None and g["mean"] <= 0:
                out.append(_finding("IMPROVEMENT_NOT_REWARDED", a, c["call_id"],
                                    f"improving quarters were followed by a mean 5-day abnormal return of "
                                    f"{g['mean']} vs XU100 (n={g.get('n')})", False))
    return out


# ----------------------------------------------------------------------------- information for the reviewer
def _benchmarks(calls: dict) -> list[dict]:
    out = []
    for c in _ok_calls(calls, "run_backtest"):
        o = c["output"]
        if o.get("benchmark_difference_vs_xu100_base_cost") is not None and o["benchmark_difference_vs_xu100_base_cost"] < 0:
            out.append(_finding("UNDERPERFORMED_XU100", None, c["call_id"],
                                f"after costs the rule trailed XU100 buy-and-hold by "
                                f"{o['benchmark_difference_vs_xu100_base_cost']}", False))
        if o.get("difference_vs_policy_rate_base_cost") is not None and o["difference_vs_policy_rate_base_cost"] < 0:
            out.append(_finding("BELOW_POLICY_RATE", None, c["call_id"],
                                f"after costs the rule earned {o['difference_vs_policy_rate_base_cost']} less than "
                                "keeping the money at the policy rate", False))
    return out


# ----------------------------------------------------------------------------- support by COMMITTED evidence
def _sibling(output: dict, path: str, leaf: str):
    """Value of `leaf` next to `path` (e.g. the n_complete of the same horizon), or None."""
    from .evidence import resolve
    parent = path.rsplit(".", 1)[0] if "." in path else ""
    try:
        return resolve(output, f"{parent}.{leaf}" if parent else leaf)
    except (KeyError, ValueError, IndexError):
        return None


def _supports(action: str, e: dict, c: dict) -> bool:
    """Does committed evidence item `e` (from call `c`) support candidate `action`? Defined by the tool and the
    value, never by a single field name chosen for one question."""
    v, p, o = e["value"], e["path"], c["output"]
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return False
    if action == "POTENTIAL_CATCH_UP_CANDIDATE" and c["tool"] == "run_backtest" and _strategy_type(c) == "sector_catchup" \
            and p.startswith("catchup_study.horizons."):
        n = _sibling(o, p, "n_complete") or 0
        leaf = p.rsplit(".", 1)[-1]
        return n >= MIN_COUNT and ((leaf == "hit_rate_outperformed_peers" and v > COIN_FLIP)
                                   or (leaf == "median_relative_return" and v > 0))
    if action == "TECHNICAL_REVERSAL_CANDIDATE":
        if c["tool"] == "detect_reversal_events" and p.endswith("success_rate_5d"):
            return (_sibling(o, p, "n_complete") or 0) >= MIN_COUNT and v > COIN_FLIP
        if c["tool"] == "run_backtest" and _strategy_type(c) in ("technical_event", "variants") and p.endswith("win_rate"):
            n = _sibling(o, p, "n_trades") if p.startswith("variants") else o.get("n_trades")
            return (n or 0) >= MIN_COUNT and v > COIN_FLIP
    if action == "FUNDAMENTAL_IMPROVEMENT_CANDIDATE" and c["tool"] == "calculate_fundamental_change" \
            and p.endswith(".label") and v == "IMPROVING":
        rows = _table_rows(o.get("quarters"))
        return bool(rows) and _sibling(o, p, "period") == rows[-1].get("period")
    return False


SUPPORT_NEEDED = {
    "POTENTIAL_CATCH_UP_CANDIDATE": "a committed catch-up hit rate above 50% (catchup_study.horizons.<h>."
                                    "hit_rate_outperformed_peers of a sector_catchup backtest, enough events)",
    "TECHNICAL_REVERSAL_CANDIDATE": "a committed reversal success rate or backtest win rate above 50% (enough events)",
    "FUNDAMENTAL_IMPROVEMENT_CANDIDATE": "the committed label IMPROVING of the latest disclosed quarter",
}


PERFORMANCE_LEAVES = ("cumulative_return", "win_rate", "sharpe", "max_drawdown", "avg_trade_net_return",
                      "excess_vs_policy_rate", "real_return", "vs_xu100", "vs_policy_rate")
BENCHMARK_FIELDS = ("benchmark_difference_vs_xu100_base_cost", "difference_vs_policy_rate_base_cost")


def is_backtest_result(path: str) -> bool:
    """A committed backtest value that is a RESULT (performance after costs, benchmark difference, a variant's
    result, or the catch-up study), not a count or a setting."""
    return _is_performance_path(path) or path.startswith("catchup_study.horizons.")


BACKTEST_RESULT_TEXT = (f"scenarios.base.<{' | '.join(PERFORMANCE_LEAVES[:5])}>, a variant's result, "
                        f"{' or '.join(BENCHMARK_FIELDS)}, or catchup_study.horizons.<h>.<hit rate ...>")


def _is_performance_path(p: str) -> bool:
    leaf = p.rsplit(".", 1)[-1]
    return p in BENCHMARK_FIELDS or (leaf in PERFORMANCE_LEAVES and (p.startswith("scenarios.base.")
                                                                     or p.startswith("variants[")))


def _verifies(action: str, e: dict, c: dict) -> bool:
    """Is committed item `e` (from call `c`) the HISTORICAL VERIFICATION of `action` (doc section 18: a pattern
    is verified historically before a strong conclusion; section 25, E7: 'backtest ... outperformed benchmark
    after costs')? The value may be good or bad: the contradiction rules judge it, this only requires that the
    verification is in the committed set, so the explanation and the human reviewer see it."""
    p = e["path"]
    if action == "POTENTIAL_CATCH_UP_CANDIDATE":
        return c["tool"] == "run_backtest" and _strategy_type(c) == "sector_catchup" and (
            p.startswith("catchup_study.horizons.") or _is_performance_path(p))
    if action == "TECHNICAL_REVERSAL_CANDIDATE":
        return c["tool"] == "run_backtest" and _strategy_type(c) in ("technical_event", "variants") \
            and _is_performance_path(p) and _backtest_supports(c)[0]
    if action == "FUNDAMENTAL_IMPROVEMENT_CANDIDATE":   # the backtest of the improving-quarter rule (sections 14, 18)
        return c["tool"] == "run_backtest" and _strategy_type(c) == "fundamental_event" and _is_performance_path(p)
    return False


VERIFICATION_NEEDED = {
    "POTENTIAL_CATCH_UP_CANDIDATE": "a result of the sector_catchup backtest (catchup_study.horizons.<h>.*, "
                                    "scenarios.base.<metric> or the benchmark difference)",
    "TECHNICAL_REVERSAL_CANDIDATE": "a performance result of the supporting technical_event/variants backtest "
                                    "(scenarios.base.win_rate / cumulative_return / sharpe, a variant's result, or "
                                    "benchmark_difference_vs_xu100_base_cost)",
    "FUNDAMENTAL_IMPROVEMENT_CANDIDATE": "a performance result of the fundamental_event backtest (buy after the "
                                         "KAP disclosure of an IMPROVING quarter: scenarios.base.win_rate / "
                                         "cumulative_return, or benchmark_difference_vs_xu100_base_cost)",
}


_LAG_PATH = re.compile(r"^windows\.(\w+)\.(?:peers\[ticker=([^\]]+)\]\.\w+|(most_lagging))$")


def _catchup_situation(e: dict, c: dict, focus) -> tuple[str, str, str | None] | None:
    """(window, stock, problem) of a committed sector-lag value, or None if `e` is not one. The claim of a
    catch-up candidate is the window and the stock of the committed evidence (observed: a laggard in the 60-day
    window, of a stock the question did not ask about, let the candidate pass for a 20-day question).
    problem = None when, in THAT window, the sector is strong and THAT stock is a laggard of the analysis focus."""
    if c["tool"] != "rank_sector_relative_strength":
        return None
    m = _LAG_PATH.match(e["path"])
    if not m:
        return None
    win = m.group(1)
    stock = m.group(2) or (e["value"] if m.group(3) else None)
    if not isinstance(stock, str):
        return None
    w = (c["output"].get("windows") or {}).get(win) or {}
    peer = next((p for p in w.get("peers", []) if p.get("ticker") == stock), {})
    # a universe-wide scan (ALL_SECTORS) gives each stock its own sector's strength
    strong = peer.get("sector_strong", w.get("sector_strong"))
    if focus and stock not in focus:
        problem = f"{stock} is not a stock this analysis is about ({sorted(focus)})"
    elif not strong:
        problem = f"the sector is not strong in the {win} window"
    elif not peer.get("is_laggard"):
        problem = f"{stock} is not a laggard in the {win} window"
    else:
        problem = None
    return win, stock, problem


def _backtest_window(c: dict) -> str:
    spec = c["output"].get("spec") or {}
    return f"{spec.get('window', STRATEGY_TYPES['sector_catchup']['optional']['window'])}d"


def _catchup_claim(items: list, focus) -> list[dict]:
    """The committed catch-up claim must be a real catch-up situation, and its verification must test it."""
    sits = [x for e, c in items if (x := _catchup_situation(e, c, focus))]
    good = {(w, t) for w, t, problem in sits if problem is None}
    a = "POTENTIAL_CATCH_UP_CANDIDATE"
    if not good:
        seen = "; ".join(f"{w} {t}: {problem}" for w, t, problem in sits) or "no sector-lag value committed"
        return [_finding("CATCHUP_SITUATION_NOT_COMMITTED", a, "",
                         "the committed evidence must show the analysed stock lagging (is_laggard) in a window where "
                         "its sector is strong: commit windows.<window>.peers[ticker=<stock>].lag_vs_sector_median of "
                         f"such a window ({seen})", True)]
    tested = {_backtest_window(c) for e, c in items
              if c["tool"] == "run_backtest" and _strategy_type(c) == "sector_catchup"}
    if tested and not tested & {w for w, _ in good}:
        return [_finding("CATCHUP_WINDOW_MISMATCH", a, "",
                         f"the lag is measured over {sorted({w for w, _ in good})} but the committed sector_catchup "
                         f"backtest tests a lag over {sorted(tested)}: backtest the same window "
                         "(strategy.window)", True)]
    return []


def unsupported_candidates(evidence: dict, calls: dict, focus=None) -> dict[str, list[dict]]:
    """Candidates that the COMMITTED evidence does not justify (doc section 25: the committed set is what
    'actually justifies' the conclusion). A candidate needs (1) at least one committed value that supports it
    and (2) its historical verification in the committed set; a catch-up candidate also (3) a committed lag of a
    focus stock in a strong-sector window, tested by its backtest (focus = the analysis' stocks)."""
    out = {}
    items = [(e, calls[e["call_id"]]) for e in evidence.values() if e.get("call_id") in calls]
    for action, need in SUPPORT_NEEDED.items():
        found = []
        if action == "POTENTIAL_CATCH_UP_CANDIDATE":
            found += _catchup_claim(items, set(focus or ()))
        if not any(_supports(action, e, c) for e, c in items):
            found.append(_finding("COMMITTED_EVIDENCE_DOES_NOT_SUPPORT", action, "",
                                  f"the committed evidence has no value that supports {action}: commit {need}, or "
                                  "conclude without a candidate label", True))
        if not any(_verifies(action, e, c) for e, c in items):
            found.append(_finding("VERIFICATION_NOT_COMMITTED", action, "",
                                  f"the historical verification of {action} is not in the committed evidence: "
                                  f"commit {VERIFICATION_NEEDED[action]}, or conclude without a candidate label",
                                  True))
        if found:
            out[action] = found
    return out


def find_contradictions(calls: dict) -> dict:
    """{'blocking': {candidate action: [findings]}, 'info': [findings]} for the session's calls."""
    findings = _catch_up(calls) + _technical(calls) + _fundamental(calls) + _benchmarks(calls)
    blocking: dict[str, list[dict]] = {}
    for f in findings:
        if f["blocking"]:
            blocking.setdefault(f["action"], []).append(f)
    return {"blocking": blocking, "info": [f for f in findings if not f["blocking"]]}
