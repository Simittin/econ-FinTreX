"""KAP disclosure timing and point-in-time fundamentals (uses the committed data snapshot)."""
import pandas as pd
import pytest

from bist_harness import config
from bist_harness.kap import REPORTS_PATH, event_day, load_report_calendar

needs_kap = pytest.mark.skipif(not REPORTS_PATH.exists(), reason="KAP index not built")


def test_event_day_rule():
    cal = pd.bdate_range("2026-08-03", "2026-08-14")
    assert event_day(pd.Timestamp("2026-08-04 18:24:32"), cal) == pd.Timestamp("2026-08-05")  # after close
    assert event_day(pd.Timestamp("2026-08-04 07:40:00"), cal) == pd.Timestamp("2026-08-04")  # before open
    assert event_day(pd.Timestamp("2026-08-04 17:59:59"), cal) == pd.Timestamp("2026-08-04")
    assert event_day(pd.Timestamp("2026-08-08 10:00:00"), cal) == pd.Timestamp("2026-08-10")  # Saturday


@needs_kap
def test_no_report_after_as_of():
    cal = load_report_calendar()
    assert cal["publish_ts"].max() < pd.Timestamp(config.AS_OF) + pd.Timedelta(days=1)
    tuprs = load_report_calendar("TUPRS")
    assert not ((tuprs["year"] == 2026) & (tuprs["term"] == 3)).any()   # 2026/Q3 published in Oct/Nov 2026


@needs_kap
def test_tuprs_matches_fintables_cross_check():
    from bist_harness.fundamentals import get_fundamental_metrics
    m = get_fundamental_metrics("TUPRS").set_index("period")
    # values independently reproduced from the Fintables export (ratio is invariant to restatement)
    assert m.at["2026/Q2", "net_debt_to_ebitda_ttm"] == pytest.approx(-1.1636, abs=1e-3)
    assert m.at["2025/Q1", "ebitda_margin_q"] == pytest.approx(0.0615, abs=1e-3)
    assert str(m.at["2026/Q2", "event_day"]) == "2026-08-05"


@needs_kap
def test_post_disclosure_returns_never_use_post_as_of_prices():
    from bist_harness.fundamentals import post_disclosure_returns
    r = post_disclosure_returns("TUPRS", "2024-01-01", config.AS_OF)
    for h in (1, 5, 20):
        done = r[r[f"complete_{h}d"]]
        assert (pd.to_datetime(done[f"end_day_{h}d"]) <= pd.Timestamp(config.AS_OF)).all()


@needs_kap
def test_missing_ticker_is_explicit():
    from bist_harness.fundamentals import get_fundamental_metrics
    df = get_fundamental_metrics("NOSUCH")        # a code with no KAP financial reports
    assert df.empty and df.attrs["meta"]["status"] == "NO_DATA"


@needs_kap
def test_renamed_koza_tickers_are_covered():
    cal = load_report_calendar("TRALT")
    assert len(cal) >= 14 and str(cal["event_day"].max().date()) <= config.AS_OF


@needs_kap
def test_improving_quarter_labels_tuprs():
    from bist_harness.fundamentals import classify_quarter_improvement, fundamental_reaction_study
    c = classify_quarter_improvement("TUPRS", "2024-01-01", config.AS_OF).set_index("period")["label"]
    assert c[c == "IMPROVING"].index.tolist() == ["2025/Q2", "2025/Q3", "2026/Q2"]
    assert c["2023/Q4"] == "UNDETERMINED"            # 2022/Q4 margin not available -> no YoY comparison
    s = fundamental_reaction_study("TUPRS", "2024-01-01", config.AS_OF)
    assert any(w.startswith("SMALL_GROUP: IMPROVING") for w in s["warnings"])


@needs_kap
def test_sector_specific_improvement_rules():
    from bist_harness.fundamentals import classify_quarter_improvement
    a = classify_quarter_improvement("AKBNK")
    assert a.attrs["meta"]["rule"]["profit"] == "roe_ttm YOY up"
    assert a.attrs["meta"]["rule"]["risk"] == "ecl_to_loans QOQ not_up (tolerance ±0.001)"
    # 2026/Q2: ROE up, ECL/loans +0.0005 pp (inside the 0.1 pp tolerance) -> improving
    assert a.set_index("period").at["2026/Q2", "label"] == "IMPROVING"
    assert classify_quarter_improvement("TURSG").attrs["meta"]["rule"]["profit"] == "technical_margin_q YOY up"


def test_tolerance_semantics():
    from bist_harness.fundamentals import _TEST
    assert not _TEST["down"](-0.01, 0.05) and _TEST["down"](-0.06, 0.05)     # cosmetic drop is not a drop
    assert _TEST["not_up"](0.0005, 0.001) and not _TEST["not_up"](0.002, 0.001)


@needs_kap
def test_bank_uses_bank_metrics():
    from bist_harness.fundamentals import get_fundamental_metrics
    a = get_fundamental_metrics("AKBNK")
    assert (a["sector_type"] == "BANK").all()
    assert a["ebitda_margin_q"].isna().all() and a["loan_to_deposit"].notna().any()


@needs_kap
def test_growth_rate_changes_are_differences_not_percentages():
    from bist_harness.fundamentals import calculate_fundamental_change, get_fundamental_metrics
    c = calculate_fundamental_change("AKBNK", metrics=["nii_growth_yoy"]).set_index("period")
    m = get_fundamental_metrics("AKBNK").set_index("period")["nii_growth_yoy"]
    assert c.at["2025/Q3", "nii_growth_yoy_qoq_change"] == pytest.approx(m["2025/Q3"] - m["2025/Q2"])
    assert abs(c["nii_growth_yoy_qoq_change"].dropna()).max() < 5      # was +1026% before the fix


@needs_kap
def test_holding_reit_broker_labels_are_undetermined():
    from bist_harness.fundamentals import classify_quarter_improvement, get_fundamental_metrics
    for ticker, ctype in (("KCHOL", "HOLDING"), ("EKGYO", "REIT"), ("ISMEN", "BROKER")):
        c = classify_quarter_improvement(ticker)
        assert c.attrs["meta"]["company_type"] == ctype
        assert (c["label"] == "UNDETERMINED").all()
        assert c["reason"].str.startswith(f"company type {ctype}").all()
        assert get_fundamental_metrics(ticker)["roe_ttm"].notna().any()   # metrics are still reported
    assert (get_fundamental_metrics("TUPRS")["company_type"] == "INDUSTRIAL").all()
    assert (classify_quarter_improvement("AKBNK")["label"] == "IMPROVING").any()


@needs_kap
def test_q4_growth_is_full_year_and_not_compared_with_quarters():
    from bist_harness.fundamentals import calculate_fundamental_change, get_fundamental_metrics
    m = get_fundamental_metrics("AKBNK").set_index("period")
    assert m.at["2025/Q4", "growth_basis"] == "YEAR_TO_DATE" and m.at["2025/Q3", "growth_basis"] == "QUARTER"
    c = calculate_fundamental_change("AKBNK", metrics=["nii_growth_yoy"]).set_index("period")
    assert pd.isna(c.at["2025/Q4", "nii_growth_yoy_qoq_change"])      # Q3 quarter vs Q4 full year
    assert pd.isna(c.at["2026/Q1", "nii_growth_yoy_qoq_change"])      # Q4 full year vs Q1 quarter
    assert pd.notna(c.at["2025/Q4", "nii_growth_yoy_yoy_change"])     # Q4 vs Q4: same basis


def test_fundamental_reaction_split_by_technical_state():
    """Doc section 14: compare improving quarters with weak technical states and vice versa. The state is the
    Supertrend direction at the last close BEFORE publication, computed from bars up to that day only."""
    import pandas as pd
    from bist_harness.data import get_stock_history
    from bist_harness.fundamentals import fundamental_reaction_study, technical_state_at
    from bist_harness.indicators import supertrend
    st = fundamental_reaction_study("EREGL")
    q = st["quarters"]
    assert set(q["technical_state"].dropna()) <= {"TECH_STRONG", "TECH_WEAK"}
    cross = st["fundamental_x_technical"]
    assert sum(v["n_quarters"] for v in cross.values()) == q["technical_state"].notna().sum()
    for key, v in cross.items():
        label, tech = key.split("&")
        assert set(v["periods"]) == set(q[(q["label"] == label) & (q["technical_state"] == tech)]["period"])
    px = get_stock_history("EREGL", warmup=True)
    for b in q["base_day"].dropna().tail(3):                              # causal: future bars change nothing
        cut = supertrend(px.loc[:pd.Timestamp(b)])["supertrend_dir"].iloc[-1]
        assert technical_state_at("EREGL", [b])[0] == {1.0: "TECH_STRONG", -1.0: "TECH_WEAK"}[cut]
