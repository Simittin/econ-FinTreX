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
def test_bank_uses_bank_metrics():
    from bist_harness.fundamentals import get_fundamental_metrics
    a = get_fundamental_metrics("AKBNK")
    assert (a["sector_type"] == "BANK").all()
    assert a["ebitda_margin_q"].isna().all() and a["loan_to_deposit"].notna().any()
