"""The model must SEE every result a tool produces (the evidence paths it may commit).

Observed before: scenarios.base (the backtest result after costs) was hidden by a noise filter, and the latest
disclosed quarter was cut by the line limit; the model could not commit what it never saw. Instead of fixing
such cases one by one, this test runs every tool on real inputs, flattens the RAW output (no filter, no limit)
and requires: for every result field of the tool (tools.RESULT_FIELDS) that exists in the raw output, at least
one path of that field is offered to the model (path_preview with the real line limit).
"""
import re

import pytest

from bist_harness import tools
from bist_harness.harness.agent import path_preview
from bist_harness.tools import PREVIEW_LINES, RESULT_FIELDS

CALLS = [
    ("run_backtest", {"strategy": {"type": "technical_event", "tickers": ["ASELS"], "event": "BB_LOWER_TOUCH"}}),
    ("run_backtest", {"strategy": {"type": "sector_catchup", "sector": "Bankacılık"}}),
    ("run_backtest", {"strategy": {"type": "variants", "base": {"tickers": ["ASELS"], "event": "BB_LOWER_TOUCH"}}}),
    ("run_backtest", {"strategy": {"type": "weekday", "ticker": "THYAO", "pattern": "MON- => FRI+"}}),
    ("rank_sector_relative_strength", {"sector": "Bankacılık"}),
    ("detect_reversal_events", {"ticker": "ASELS", "event": "BB_LOWER_TOUCH", "conditions": ["RSI_LOCAL_LOW"]}),
    ("test_weekday_pattern", {"ticker": "THYAO", "pattern": "DDD => UU", "out_sample_start": "2026-01-01"}),
    ("calculate_fundamental_change", {"ticker": "EREGL"}),
    ("calculate_fundamental_change", {"ticker": "AKBNK"}),
    ("get_fundamental_metrics", {"ticker": "EREGL"}),
    ("get_fundamental_metrics", {"ticker": "AKBNK"}),
    ("calculate_indicators", {"ticker": "ASELS"}),
    ("get_macro_context", {"ticker": "EREGL", "start": "2025-01-01", "end": "2025-12-31"}),
    ("find_support_resistance", {"ticker": "ASELS"}),
    ("get_stock_history", {"ticker": "ASELS"}),
    ("get_index_history", {}),
    ("get_news_events", {"ticker": "THYAO", "start": "2026-06-01"}),
]


def raw_paths(x, p=""):
    """Every leaf path of an output, in the evidence path syntax, without any filter."""
    if isinstance(x, dict) and set(x) == {"columns", "rows"}:
        for i, r in enumerate(x["rows"]):
            yield from raw_paths(dict(zip(x["columns"], r)), f"{p}[{i}]")
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from raw_paths(v, f"{p}.{k}" if p else str(k))
    elif isinstance(x, list) and x and all(isinstance(i, dict) for i in x):
        for i, item in enumerate(x):
            yield from raw_paths(item, f"{p}[{i}]")
    else:
        yield p


@pytest.mark.parametrize("tool,args", CALLS, ids=[f"{t}-{i}" for i, (t, _) in enumerate(CALLS)])
def test_every_result_field_of_a_tool_is_offered(tool, args):
    out = tools.REGISTRY[tool](**args)
    assert "error" not in out, out.get("error")
    raw = list(raw_paths(out))
    offered = [ln.split(" = ", 1)[0] for ln in path_preview(out, PREVIEW_LINES.get(tool, 6), tool)]
    missing = []
    for pat in map(re.compile, RESULT_FIELDS.get(tool, [])):
        if any(pat.search(r) for r in raw) and not any(pat.search(o) for o in offered):
            missing.append(pat.pattern)
    assert not missing, f"{tool}: result fields in the output but never offered to the model: {missing}"


def test_every_tool_with_results_is_covered():
    """A new analysis tool must get RESULT_FIELDS and a call above (otherwise it is never checked here)."""
    covered = {t for t, _ in CALLS}
    assert set(RESULT_FIELDS) <= covered


def test_offered_paths_are_exactly_the_listed_paths(tmp_path):
    """The schema offers a (call, path) only if the model was shown it in PATHS, also when the character
    budget leaves calls out (before: such calls were 'not listed' but still committable, i.e. blind)."""
    import re as _re
    from bist_harness.harness import AnalysisSession
    from bist_harness.harness.agent import evidence_paths, listed_calls, paths_block
    s = AnalysisSession("q", db_path=tmp_path / "v.db")
    for i, (tool, args) in enumerate(CALLS[:10]):
        s.calls[f"C{i + 1}"] = {"call_id": f"C{i + 1}", "tool": tool, "args": args, "status": "ok",
                               "output": tools.REGISTRY[tool](**args), "state": "X"}
    assert any(lines is None for _, lines in listed_calls(s))              # the budget is really exceeded
    shown = set(_re.findall(r'call_id="(C\d+)" path="([^"]+)"', "\n".join(paths_block(s))))
    offered = {(cid, p) for cid, paths in evidence_paths(s) for p in paths}
    assert offered == shown


# ----------------------------------------------------------------------------- what the question asks is shown
def _shown(tool, args, question="", named=()):
    from bist_harness.harness.agent import preview_focus
    out = tools.REGISTRY[tool](**args)
    assert "error" not in out, out.get("error")
    lines = path_preview(out, PREVIEW_LINES.get(tool, 6), tool, preview_focus(args, question, named))
    return [ln.split(" = ", 1)[0] for ln in lines]


def test_the_horizon_the_call_asks_for_is_shown_first():
    """Observed: for a 20-day catch-up question the 5- and 10-day hit rates were shown and the 20-day one was cut."""
    shown = _shown("run_backtest", {"strategy": {"type": "sector_catchup", "tickers": ["BIMAS", "MGROS", "MAVI"],
                                                 "hold": 20}}, "5, 10 ve 20 gün içinde kapanmış mı?")
    assert shown[0].startswith("catchup_study.horizons.20d.")
    for h in ("5d", "10d", "20d"):
        assert f"catchup_study.horizons.{h}.hit_rate_outperformed_peers" in shown


def test_a_window_nobody_asked_for_comes_after_the_asked_ones():
    shown = _shown("rank_sector_relative_strength", {"sector": "Perakende"}, "son 20 işlem gününde geride kalan?")
    assert "windows.20d.most_lagging" in shown
    first_60 = next((i for i, p in enumerate(shown) if ".60d." in p), len(shown))
    assert all(".60d." not in p for p in shown[:first_60]) and first_60 > shown.index("windows.20d.most_lagging")


def test_the_window_given_in_the_call_shows_every_peer():
    shown = _shown("rank_sector_relative_strength", {"tickers": ["BIMAS", "MGROS", "MAVI"], "windows": [20]})
    for t in ("BIMAS", "MGROS", "MAVI"):
        assert f"windows.20d.peers[ticker={t}].lag_vs_sector_median" in shown


def test_the_conditions_the_call_asks_for_are_shown():
    """Question 3 of the sample set compares two combined conditions."""
    shown = _shown("detect_reversal_events", {"ticker": "ASELS", "event": "BB_LOWER_TOUCH",
                                              "conditions": ["RSI_LOCAL_LOW & VOLUME_HIGH",
                                                             "SUPERTREND_BEARISH & BELOW_CLOUD"]},
                   "Bunların kaçında fiyat 5 gün içinde yükseldi?")
    for c in ("RSI_LOCAL_LOW & VOLUME_HIGH", "SUPERTREND_BEARISH & BELOW_CLOUD"):
        assert f"conditions.{c}.success_rate_5d" in shown and f"conditions.{c}.n_complete" in shown


def test_fundamental_changes_show_the_metrics_not_the_row_key():
    """Observed: changes[period=...].period and .growth_basis were shown, the EBITDA margin never."""
    shown = _shown("calculate_fundamental_change", {"ticker": "TUPRS", "start": "2024-01-01"},
                   "FAVÖK marjı nasıl değişti? 1, 5 ve 20 günlük getiriler?")
    assert any(p.endswith(".ebitda_margin_q") for p in shown)
    assert any(p.endswith(".net_debt_to_ebitda_ttm") for p in shown)
    assert not any(p.endswith((".period", ".growth_basis")) for p in shown)
    assert sum(p.endswith(".label") for p in shown) >= 3                      # more than the latest quarter


def test_a_stock_the_question_names_is_shown_before_its_peers():
    shown = _shown("rank_sector_relative_strength", {"sector": "Perakende", "windows": [20]},
                   "MAVI sektörünün gerisinde mi?", named=["MAVI"])
    peers = [p for p in shown if "peers[" in p]
    assert peers and all("ticker=MAVI" in p for p in peers[:3])


def test_a_table_not_ordered_by_time_keeps_the_tools_order():
    """Observed: the support/resistance table (strongest level first) was reversed like a quarter table, so the
    weakest and farthest level was shown and the strongest resistance never; its distance was never shown."""
    out = tools.REGISTRY["find_support_resistance"](ticker="ASELS")
    first = out["levels"]["rows"][0][0]
    shown = _shown("find_support_resistance", {"ticker": "ASELS"})
    assert shown[0] == f"levels[level={first}].type"
    assert f"levels[level={first}].distance_pct" in shown and f"levels[level={first}].strength" in shown


# ----------------------------------------------------------------------------- warnings and notes reach the model
def test_what_the_sample_questions_expect_is_shown():
    """Sample question 2 expects the median and the unconditional return, question 4 the KAP disclosure day."""
    shown = _shown("test_weekday_pattern", {"ticker": "THYAO", "pattern": "MON_TUE_WED_DOWN_THU_FRI_UP",
                                            "in_sample_start": "2024-01-01", "in_sample_end": "2025-12-31",
                                            "out_sample_start": "2026-01-01", "out_sample_end": "2026-09-10"})
    for f in ("cond_median_hold_return", "uncond_mean_hold_return"):
        assert any(p.endswith(f) for p in shown), f
    shown = _shown("calculate_fundamental_change", {"ticker": "TUPRS", "start": "2024-01-01"})
    assert any(p.endswith(".event_day") for p in shown)


def test_warnings_and_result_notes_are_read_with_where_they_come_from():
    """Observed: the warnings were at the end of long outputs and cut; two small conditions collapsed into one."""
    from bist_harness.harness.agent import output_notes
    wk = output_notes(tools.test_weekday_pattern(ticker="THYAO", pattern="MON_TUE_WED_DOWN_THU_FRI_UP",
                                                 in_sample_start="2024-01-01", in_sample_end="2025-12-31",
                                                 out_sample_start="2026-01-01", out_sample_end="2026-09-10"))
    assert any(n.startswith("multiple_testing_note") for n in wk)
    assert any(n.startswith("SMALL_SAMPLE_OUT_OF_SAMPLE") for n in wk)
    rv = output_notes(tools.detect_reversal_events(ticker="ASELS", event="BB_LOWER_TOUCH", start="2024-01-01",
                                                   conditions=["RSI_LOCAL_LOW & VOLUME_HIGH",
                                                               "SUPERTREND_BEARISH & BELOW_CLOUD"]))
    small = [n for n in rv if n.startswith("SMALL_SAMPLE")]
    assert small and "RSI_LOCAL_LOW & VOLUME_HIGH" in small[0] and "SUPERTREND_BEARISH & BELOW_CLOUD" in small[0]
    fu = output_notes(tools.calculate_fundamental_change(ticker="BIMAS", start="2024-01-01"))
    assert any(n.startswith("causality_note") for n in fu) and any("INCOMPLETE_HORIZONS" in n for n in fu)


def test_gate_findings_are_grouped_by_code_so_none_is_cut():
    from bist_harness.harness.session import _by_code
    issues = [{"code": "OUTLIER_DOMINATES", "detail": f"o{i}"} for i in range(6)] + \
             [{"code": "INCOMPLETE_HORIZONS", "detail": "2026/Q2 20d"}]
    assert _by_code(issues) == ["OUTLIER_DOMINATES x6: o0", "2026/Q2 20d"]


def test_every_shown_path_selects_exactly_one_value():
    """Observed: news rows were named by their publication time, which two disclosures can share; a path that
    matches two rows cannot be committed. Every path offered to the model must resolve."""
    from bist_harness.harness.evidence import resolve
    for tool, args in CALLS:
        out = tools.REGISTRY[tool](**args)
        for ln in path_preview(out, PREVIEW_LINES.get(tool, 6), tool):
            path = ln.split(" = ", 1)[0]
            resolve(out, path)                                   # raises if the path names 0 or 2+ rows


def test_the_model_sees_the_news_themselves():
    shown = _shown("get_news_events", {"ticker": "THYAO", "start": "2026-06-01"})
    assert any(p.startswith("events[") and p.endswith(".summary") for p in shown)   # what the disclosure says
    assert any(p.startswith("events[") and p.endswith(".category") for p in shown)


def test_the_universe_wide_scan_compares_each_stock_with_its_own_sector():
    """Doc section 33: 'which stocks lag a strong sector in the BIST 100?' needs every sector at once."""
    from bist_harness.sector import ALL_SECTORS
    out = tools.rank_sector_relative_strength(sector=ALL_SECTORS, date="2026-09-10", windows=[20])
    w = out["windows"]["20d"]
    assert w["n_sectors"] > 10 and len(w["peers"]) == len(out["members"])
    lags = [p["lag_vs_sector_median"] for p in w["peers"]]
    assert lags == sorted(lags)                                            # the most lagging of the universe first
    assert all({"sector", "sector_strong", "sector_median_return"} <= set(p) for p in w["peers"])
    first_strong = next(p for p in w["peers"] if p["sector_strong"])
    assert w["most_lagging_in_strong_sector"] == first_strong["ticker"]
    shown = _shown("rank_sector_relative_strength", {"sector": ALL_SECTORS, "windows": [20]})
    assert "windows.20d.most_lagging_in_strong_sector" in shown and any(p.endswith(".sector") for p in shown)



def test_rows_are_named_by_a_name_also_in_a_logged_output():
    """A logged output has its keys sorted: peers were then named [rank_in_sector=3] instead of [ticker=MGROS]."""
    import json
    from bist_harness.harness.store import dumps
    out = json.loads(dumps(tools.rank_sector_relative_strength(tickers=["BIMAS", "MGROS", "MAVI"], windows=[10])))
    shown = [ln.split(" = ", 1)[0] for ln in path_preview(out, 16, "rank_sector_relative_strength")]
    peers = [p for p in shown if ".peers[" in p]
    assert peers and all(".peers[ticker=" in p for p in peers)


def test_a_ticker_list_with_all_sectors_does_not_make_one_peer_group():
    """Observed: ALL_SECTORS given with the 30 study stocks ranked them as ONE peer group (one 'sector median'
    across 30 sectors). The list only selects the stocks reported; each keeps its own sector."""
    from bist_harness.sector import ALL_SECTORS
    some = ["GUBRF", "ASELS", "AKBNK", "BIMAS"]
    out = tools.rank_sector_relative_strength(sector=ALL_SECTORS, tickers=some, date="2026-06-30", windows=[20])
    w = out["windows"]["20d"]
    assert "sector_median_return" not in w and {p["ticker"] for p in w["peers"]} == set(some)
    full = tools.rank_sector_relative_strength(sector=ALL_SECTORS, date="2026-06-30", windows=[20])["windows"]["20d"]
    own = {p["ticker"]: p["lag_vs_sector_median"] for p in full["peers"]}
    assert all(p["lag_vs_sector_median"] == own[p["ticker"]] for p in w["peers"])    # the same own-sector lags



# ----------------------------------------------------------------------------- the answer of the question is shown
def test_the_same_week_fx_relationship_is_shown():
    """Sample question 5 asks whether the weekly returns are related to the FX change: the same-week correlation
    (EREGL 2025: -0.49, p=0.0002) was hidden and only the next-week one (0.18, p=0.20) shown, so the model could
    only answer 'no relation'. Same-week and next-week are two results, each must be shown with its p-value."""
    shown = _shown("get_macro_context", {"ticker": "EREGL", "start": "2025-01-01", "end": "2025-12-31"},
                   "2025 yılında dolar/TL ne kadar değişti ve EREGL'in haftalık getirileri kurdaki değişimle "
                   "ilişkili mi?", named=["EREGL"])
    for p in ("same_period.correlation", "same_period.p_value", "next_period.correlation", "next_period.p_value"):
        assert f"fx_stock_relationship.{p}" in shown, p
    assert "series.usdtry.change_pct" in shown


def test_the_out_of_sample_result_is_shown():
    """Sample question 2 asks whether the pattern persists out of sample: the out-of-sample count and rate were
    crowded out by the in-sample regime breakdown (only the out-of-sample net mean was shown)."""
    shown = _shown("test_weekday_pattern", {"ticker": "ARCLK", "pattern": "MON- => TUE-",
                                            "in_sample_start": "2024-04-01", "in_sample_end": "2024-12-31",
                                            "out_sample_start": "2025-01-02", "out_sample_end": "2026-09-10"},
                   "ARCLK hissesinde 1 Nisan 2024 – 31 Aralık 2024 döneminde 'Pazartesi düşüşü sonrası Salı "
                   "düşüş' örüntüsü var mı? 2 Ocak 2025 – 10 Eylül 2026 döneminde de devam ediyor mu?")
    for f in ("n_condition", "p_outcome_given_condition", "p_outcome_unconditional"):
        for period in ("in_sample", "out_of_sample"):
            assert f"periods.{period}.{f}" in shown, (period, f)


def test_the_quarter_labels_are_shown_when_the_call_asks_for_horizons():
    """'Is the latest quarter improving?': with horizons=[1, 5, 20] in the call, the abnormal returns of those
    horizons filled the lines and no quarter label was shown."""
    shown = _shown("calculate_fundamental_change", {"ticker": "ARCLK", "start": "2024-01-01", "horizons": [1, 5, 20]},
                   "İyileşen çeyreklerin ardından hisse 1, 5 ve 20 günde endeksi geçmiş mi? Son açıklanan çeyrek "
                   "iyileşen mi?", named=["ARCLK"])
    labels = [p for p in shown if p.endswith(".label")]
    assert labels and labels[0] == "quarters[period=2026/Q2].label"           # the latest quarter first
    assert any(p.startswith("group_comparison.IMPROVING.abn_vs_xu100_") for p in shown)
