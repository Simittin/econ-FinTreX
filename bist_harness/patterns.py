"""Weekday and multi-day return patterns with in-sample / out-of-sample checks.

Pattern syntax
* weekday-anchored:  "MON-,TUE-,WED- => THU+,FRI+"   (same calendar week, all days must trade)
* consecutive-day:   "DDD => UU"                      (D = down day, U = up day)
* preset names: see PRESETS.
A day matches '-' only if its close-to-close return is < 0 and '+' only if > 0
(zero-return days match neither). Outcome days must lie inside the same period as
the condition, so in-sample and out-of-sample sets never share observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config
from .data import get_index_history, get_stock_history

DAYS = {"MON": 0, "TUE": 1, "WED": 2, "THU": 3, "FRI": 4}
DAY_NAMES = ["MON", "TUE", "WED", "THU", "FRI"]

PRESETS = {
    "MON_TUE_WED_DOWN_THU_FRI_UP": "MON-,TUE-,WED- => THU+,FRI+",
    "MONDAY_WEAK_FRIDAY_STRONG": "MON- => FRI+",
    "THREE_DOWN_TWO_UP": "DDD => UU",
    "END_OF_WEEK_CONTINUATION": "THU+ => FRI+",
    "END_OF_WEEK_REVERSAL": "THU- => FRI+",
    "POST_LARGE_DOWN": "LARGE_DOWN => UUU",
}


def _weekday_tokens(side: str, pattern: str) -> list[tuple[int, int]]:
    out = []
    for tok in side.replace(" ", "").split(","):
        if len(tok) != 4 or tok[:3] not in DAYS or tok[3] not in "+-":
            raise ValueError(f"bad weekday token '{tok}' in pattern '{pattern}' (use e.g. MON-, FRI+)")
        out.append((DAYS[tok[:3]], 1 if tok[3] == "+" else -1))
    return out


def _signs(side: str, pattern: str) -> list[int]:
    s = side.replace(" ", "")
    if not s or set(s) - {"U", "D"}:
        raise ValueError(f"bad up/down sequence '{side}' in pattern '{pattern}' (use U and D, e.g. DDD => UU)")
    return [1 if ch == "U" else -1 for ch in s]


def pattern_schema(weekday_only: bool = False) -> dict:
    """JSON schema of a valid pattern, generated from the parser's own grammar (DAYS, PRESETS, U/D, LARGE_DOWN),
    so a model can only write something this module can parse (observed: an invented preset name
    'MON_TUE_WED_FALLS_THU_FRI_RISES' repeated until the session was aborted). The order rule (condition days
    before outcome days) is not expressible here and stays a parser check with an explanatory error."""
    day = "(" + "|".join(DAYS) + ")[+-]"
    days = f"{day}(,{day}){{0,{len(DAYS) - 1}}}"
    presets = sorted(k for k, v in PRESETS.items() if not weekday_only or any(d in v for d in DAYS))
    alts = [{"type": "string", "enum": presets},
            {"type": "string", "pattern": f"^{days} => {days}$", "description": "e.g. MON-,TUE-,WED- => THU+,FRI+"}]
    if not weekday_only:
        alts += [{"type": "string", "pattern": "^[UD]{1,5} => [UD]{1,5}$", "description": "e.g. DDD => UU"},
                 {"type": "string", "pattern": "^LARGE_DOWN => [UD]{1,5}$"}]
    return {"anyOf": alts}


def _parse(pattern: str):
    """Validated pattern. Weekday patterns must put every condition day BEFORE every outcome day of the
    same week: otherwise a test (and a backtest signal) would condition on days that have not happened yet."""
    pattern = PRESETS.get(pattern.strip().upper(), pattern)
    if pattern.count("=>") != 1:
        raise ValueError(f"pattern '{pattern}' needs exactly one '=>' (condition => outcome)")
    cond, outc = [p.strip().upper() for p in pattern.split("=>")]
    if cond.startswith("LARGE_DOWN"):
        return "large_down", cond, _signs(outc, pattern), pattern
    if any(d in cond for d in DAYS) or any(d in outc for d in DAYS):
        c, o = _weekday_tokens(cond, pattern), _weekday_tokens(outc, pattern)
        if max(d for d, _ in c) >= min(d for d, _ in o):
            raise ValueError(f"pattern '{pattern}': every condition day must come before every outcome day "
                             "within the same Monday-Friday week")
        return "weekday", c, o, pattern
    return "sequence", _signs(cond, pattern), _signs(outc, pattern), pattern


def _match(r: np.ndarray, signs) -> bool:
    return all((x > 0) if s > 0 else (x < 0) for x, s in zip(r, signs))


def _observations(ret: pd.Series, kind, cond, outc, large_k: float = 2.0) -> pd.DataFrame:
    """One row per opportunity: condition met?, outcome met?, holding return over outcome days."""
    rows = []
    if kind == "weekday":
        needed = sorted({d for d, _ in cond} | {d for d, _ in outc})
        first_out, last_out = min(d for d, _ in outc), max(d for d, _ in outc)
        iso = ret.index.isocalendar()
        for _, wk in ret.groupby([iso.year.values, iso.week.values]):
            by_day = dict(zip(wk.index.day_of_week, wk.values))
            if not all(d in by_day for d in range(min(needed), last_out + 1)):
                continue  # holiday-shortened week
            c = _match([by_day[d] for d, _ in cond], [s for _, s in cond])
            o = _match([by_day[d] for d, _ in outc], [s for _, s in outc])
            hold = float(np.prod([1 + by_day[d] for d in range(first_out, last_out + 1)]) - 1)
            rows.append({"date": wk.index[0], "cond": c, "outcome": o, "hold_return": hold})
    else:
        v = ret.to_numpy()
        n_out = len(outc)
        if kind == "large_down":
            sigma = ret.rolling(60, min_periods=40).std().shift(1).to_numpy()
            n_cond = 1
        else:
            n_cond = len(cond)
        for i in range(n_cond - 1, len(v) - n_out):
            if kind == "large_down":
                if np.isnan(sigma[i]):
                    continue
                c = v[i] < -large_k * sigma[i]
            else:
                c = _match(v[i - n_cond + 1:i + 1], cond)
            fut = v[i + 1:i + 1 + n_out]
            o = _match(fut, outc)
            rows.append({"date": ret.index[i], "cond": bool(c), "outcome": o,
                         "hold_return": float(np.prod(1 + fut) - 1)})
    return pd.DataFrame(rows)


def _period_stats(obs: pd.DataFrame, cost_per_side: dict) -> dict:
    n = len(obs)
    if n == 0:
        return {"n_opportunities": 0, "n_condition": 0, "verdict_hint": "NO_DATA"}
    c = obs[obs["cond"]]
    nc, k = len(c), int(c["outcome"].sum()) if len(c) else 0
    p_uncond = float(obs["outcome"].mean())
    p_cond = k / nc if nc else None
    out = {
        "n_opportunities": int(n),
        "n_condition": int(nc),
        "n_full_pattern": k,
        "p_outcome_given_condition": round(p_cond, 4) if p_cond is not None else None,
        "p_outcome_unconditional": round(p_uncond, 4),
        "expected_full_pattern_if_independent": round(nc * p_uncond, 2),
        "cond_mean_hold_return": round(float(c["hold_return"].mean()), 5) if nc else None,
        "cond_median_hold_return": round(float(c["hold_return"].median()), 5) if nc else None,
        "uncond_mean_hold_return": round(float(obs["hold_return"].mean()), 5),
        "uncond_median_hold_return": round(float(obs["hold_return"].median()), 5),
    }
    if nc:
        out["binomial_p_value"] = round(float(stats.binomtest(k, nc, p_uncond, alternative="greater").pvalue), 4) \
            if 0 < p_uncond < 1 else None
        rest = obs[~obs["cond"]]["hold_return"]
        if nc >= 3 and len(rest) >= 3:
            out["welch_t_p_value"] = round(float(stats.ttest_ind(c["hold_return"], rest, equal_var=False,
                                                                alternative="greater").pvalue), 4)
        out["net_mean_after_costs"] = {
            name: round(float(c["hold_return"].mean()) - 2 * (s["commission"] + s["slippage"]), 5)
            for name, s in cost_per_side.items()}
    return out


REGIME_KEYS = ("n_condition", "p_outcome_given_condition", "p_outcome_unconditional", "cond_mean_hold_return",
               "uncond_mean_hold_return")


def _by_regime(obs: pd.DataFrame, market: pd.DataFrame, edge, min_condition: int) -> dict:
    """The same statistics inside each XU100 regime (doc section 12: 'test different market regimes',
    'patterns conditional on XU100 direction'). Each regime is compared with its OWN unconditional rate, so a
    pattern that only reflects a rising market does not look like an edge. The regime is read at the first
    day of the observation (weekday: the week's first session; sequences: the last condition day), so it is
    known when the condition is checked. `stable` = an edge in every regime that has enough cases."""
    if obs.empty:
        return {}
    from .events import market_regimes
    reg = market_regimes(market, pd.DatetimeIndex(obs["date"]))
    out, verdicts = {}, []
    for col in ("market_trend", "vol_regime"):
        for label in sorted(reg[col].dropna().unique()):
            sub = obs[(reg[col] == label).to_numpy()]
            st = _period_stats(sub, config.COST_SCENARIOS)
            row = {k: st.get(k) for k in REGIME_KEYS}
            row["edge"] = bool(edge(st)) if st.get("n_condition", 0) >= min_condition else None
            if row["edge"] is not None:
                verdicts.append(row["edge"])
            out[label] = row
    out["stable_across_regimes"] = (all(verdicts) if verdicts else None)
    return out


def weekday_table(ret: pd.Series) -> list[dict]:
    """Mean/median/positive share for each weekday with Bonferroni-adjusted p-values (x5)."""
    rows = []
    for d in range(5):
        r = ret[ret.index.day_of_week == d].dropna()
        p = float(stats.ttest_1samp(r, 0).pvalue) if len(r) > 2 else None
        rows.append({"day": DAY_NAMES[d], "n": int(len(r)), "mean": round(float(r.mean()), 5),
                     "median": round(float(r.median()), 5), "positive_share": round(float((r > 0).mean()), 4),
                     "t_test_p": round(p, 4) if p is not None else None,
                     "bonferroni_p": round(min(1.0, p * 5), 4) if p is not None else None})
    return rows


def test_weekday_pattern(ticker: str, pattern: str, in_sample=(None, None), out_sample=None,
                         n_patterns_tested: int = 1, min_condition: int = 10) -> dict:
    """Count, conditional vs unconditional returns, significance and costs, IS and OOS separately."""
    kind, cond, outc, text = _parse(pattern)
    df = get_stock_history(ticker, warmup=True)
    ret = df["close"].pct_change(fill_method=None).dropna()
    is_start = pd.Timestamp(in_sample[0] or config.ANALYSIS_START)
    is_end = min(pd.Timestamp(in_sample[1] or config.AS_OF), pd.Timestamp(config.AS_OF))
    periods = {"in_sample": (is_start, is_end)}
    if out_sample:
        os_ = pd.Timestamp(out_sample[0])
        oe = min(pd.Timestamp(out_sample[1] or config.AS_OF), pd.Timestamp(config.AS_OF))
        if os_ <= is_end and is_start <= oe:
            raise ValueError(f"in-sample {is_start.date()}..{is_end.date()} overlaps out-of-sample "
                             f"{os_.date()}..{oe.date()}: the two periods must not share any day")
        periods["out_of_sample"] = (os_, oe)
    result = {"ticker": df.attrs["meta"]["ticker"], "pattern": text, "pattern_type": kind,
              "periods": {}, "warnings": [],
              "cost_assumptions_per_side": config.COST_SCENARIOS}
    alpha = 0.05 / max(1, n_patterns_tested)

    def edge(st):
        return (st.get("p_outcome_given_condition") is not None
                and st["p_outcome_given_condition"] > st["p_outcome_unconditional"]
                and (st.get("cond_mean_hold_return") or -1) > st["uncond_mean_hold_return"])

    market = get_index_history(warmup=True)
    for name, (s, e) in periods.items():
        r = ret.loc[(ret.index >= s) & (ret.index <= e)]
        obs = _observations(r, kind, cond, outc)
        st = _period_stats(obs, config.COST_SCENARIOS)
        st["start"], st["end"] = str(s.date()), str(e.date())
        st["weekday_table"] = weekday_table(r)
        st["by_regime"] = _by_regime(obs, market, edge, min_condition)
        result["periods"][name] = st
        if st.get("n_condition", 0) < min_condition:
            result["warnings"].append(f"SMALL_SAMPLE_{name.upper()}: condition met only {st.get('n_condition', 0)} times")
    ins = result["periods"]["in_sample"]
    sig = (ins.get("binomial_p_value") is not None and ins["binomial_p_value"] < alpha)
    net_ok = (ins.get("net_mean_after_costs", {}).get(config.BASE_COST, -1) > 0)
    if ins.get("n_condition", 0) < min_condition:
        verdict = "INSUFFICIENT_DATA"
    elif not (edge(ins) and sig):
        verdict = "NOT_SIGNIFICANT_IN_SAMPLE"
    elif "out_of_sample" not in result["periods"]:
        verdict = "IN_SAMPLE_ONLY_UNVERIFIED"
    else:
        oos = result["periods"]["out_of_sample"]
        verdict = "PERSISTED_OUT_OF_SAMPLE" if edge(oos) else "DID_NOT_PERSIST_OUT_OF_SAMPLE"
    if verdict.startswith("PERSISTED") and not net_ok:
        verdict = "PERSISTED_BUT_NOT_PROFITABLE_AFTER_COSTS"
    result["verdict"] = verdict
    result["significance_level_used"] = round(alpha, 5)
    result["multiple_testing_note"] = (
        f"{n_patterns_tested} pattern(s) declared as tested; Bonferroni alpha = {alpha:.4f}. "
        "There are 32 possible up/down sign sequences in a 5-day week, so scanning many patterns "
        "will produce some 'significant' ones by chance.")
    return result


def detect_multiday_patterns(ticker: str, start=None, end=None, max_len: int = 3) -> dict:
    """Frequency of every up/down sequence of length 1..max_len and the next-day return after it."""
    df = get_stock_history(ticker, warmup=True)
    ret = df["close"].pct_change(fill_method=None).dropna()
    s = pd.Timestamp(start or config.ANALYSIS_START)
    e = min(pd.Timestamp(end or config.AS_OF), pd.Timestamp(config.AS_OF))
    r = ret.loc[(ret.index >= s) & (ret.index <= e)]
    signs = np.where(r > 0, "U", np.where(r < 0, "D", "0"))
    nxt = r.shift(-1)
    out = {"ticker": df.attrs["meta"]["ticker"], "start": str(s.date()), "end": str(e.date()),
           "uncond_next_day_mean": round(float(nxt.mean()), 5), "sequences": [],
           "multiple_testing_note": f"{sum(2 ** k for k in range(1, max_len + 1))} sequences scanned; "
                                    "treat any single one as a hypothesis, not a finding."}
    for L in range(1, max_len + 1):
        seq = pd.Series(["".join(signs[i - L + 1:i + 1]) if i >= L - 1 else None for i in range(len(signs))],
                        index=r.index)
        for key, grp in nxt.groupby(seq):
            if "0" in key:
                continue
            g = grp.dropna()
            out["sequences"].append({"sequence": key, "n": int(len(g)),
                                     "next_day_mean": round(float(g.mean()), 5),
                                     "next_day_up_share": round(float((g > 0).mean()), 4)})
    return out
