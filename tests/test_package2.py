"""Team decisions of 2026-11-24: forward windows close at `end`, policy-rate risk-free / real returns,
walk-forward folds, condition names only, and tool descriptions generated from the code."""
import numpy as np
import pandas as pd
import pytest

from bist_harness import config, tools
from bist_harness import indicators as ind
from bist_harness.events import detect_events, condition_query
from bist_harness.sector import catchup_events
from tests.test_no_lookahead import synthetic_ohlcv


def test_event_forward_returns_stop_at_end():
    df = synthetic_ohlcv()
    end = df.index[250]
    ev = detect_events(ind.calculate_indicators(df), start=df.index[0], end=end)
    late = ev[ev.index > df.index[245]]                 # t+5 after `end`
    assert len(late) == 0 or late["fwd_ret_5d"].isna().all()
    early = ev[ev.index <= df.index[240]]
    assert early["fwd_ret_10d"].notna().all()           # t+10 <= end: complete


def test_catchup_forward_returns_stop_at_end():
    idx = pd.bdate_range("2024-01-01", periods=80)
    panel = pd.DataFrame({"A": np.linspace(100, 130, 80), "B": np.linspace(100, 128, 80),
                          "C": np.r_[np.full(40, 100.0), np.linspace(100, 150, 40)]}, index=idx)
    xu = pd.Series(100.0, index=idx)
    end = idx[45]
    ev = catchup_events(panel, xu, window=20, forward=(5, 10, 20), start=idx[0], end=end)
    for f in (5, 10, 20):
        beyond = ev[ev["date"] > idx[45 - f]]
        assert beyond[f"fwd_rel_{f}d"].isna().all()


@pytest.mark.skipif(not (config.DATA_DIR / "fundamentals" / "kap_reports.parquet").exists(), reason="no KAP")
def test_post_disclosure_windows_stop_at_end():
    from bist_harness.fundamentals import post_disclosure_returns
    r = post_disclosure_returns("TUPRS", "2024-01-01", "2026-08-10").set_index("period")
    assert not r.at["2026/Q2", "complete_20d"]          # published 2026-08-04, 20 sessions run past 08-10
    done = r[r["complete_20d"]]
    assert (pd.to_datetime(done["end_day_20d"]) <= pd.Timestamp("2026-08-10")).all()


def test_backtest_reports_policy_rate_and_real_returns():
    out = tools.run_backtest({"type": "technical_event", "tickers": ["ASELS"], "event": "BB_LOWER_TOUCH", "hold": 5})
    m = out["money"]
    assert m["policy_rate_cash_cumulative"] > 0.5 and m["inflation_cumulative"] > 0.5      # 2024-2026 Türkiye
    for perf in (out["scenarios"]["base"], out["benchmarks"]["XU100_buy_and_hold"]):
        cum = perf["cumulative_return"]
        assert perf["real_return"] == pytest.approx((1 + cum) / (1 + m["inflation_cumulative"]) - 1, abs=1e-4)
        assert perf["excess_vs_policy_rate"] == pytest.approx((1 + cum) / (1 + m["policy_rate_cash_cumulative"]) - 1,
                                                              abs=1e-4)
    assert out["difference_vs_policy_rate_base_cost"] == pytest.approx(
        out["scenarios"]["base"]["cumulative_return"] - m["policy_rate_cash_cumulative"], abs=1e-4)


def test_inflation_uses_only_published_cpi():
    from bist_harness.backtest import backtest_calendar, money_context
    _, _, info = money_context(backtest_calendar("2024-01-01", "2024-01-31"))
    assert info["inflation_cpi_months"] == ["2023-11", "2023-12"]     # Dec CPI published 3 Jan, Jan CPI in Feb


def test_walk_forward_folds_and_short_period():
    out = tools.run_backtest({"type": "sector_catchup", "sector": "Bankacilik", "hold": 10}, walk_forward_folds=3)
    wf = out["walk_forward"]
    assert len(wf["folds"]) == 3 and sum(f["n_trades"] for f in wf["folds"]) <= out["n_trades"] + 3
    assert wf["folds"][0]["start"] == "2024-01-01" and wf["folds"][-1]["end"] == config.AS_OF
    short = tools.run_backtest({"type": "technical_event", "tickers": ["AKBNK"], "event": "BB_LOWER_TOUCH"},
                               start="2026-09-01", end="2026-09-10")
    assert "error" not in short and short["walk_forward"]["status"] == "SKIPPED"
    off = tools.run_backtest({"type": "weekday", "ticker": "THYAO", "pattern": "MON- => FRI+"}, walk_forward_folds=0)
    assert "walk_forward" not in off


def test_backtest_without_signals_does_not_crash():
    out = tools.run_backtest({"type": "technical_event", "tickers": ["AKBNK"], "event": "BB_LOWER_TOUCH",
                              "condition": "LOW_VOL"}, start="2026-09-01", end="2026-09-10", walk_forward_folds=0)
    assert "error" not in out and out["n_trades"] == 0


def test_conditions_are_names_never_free_text():
    assert condition_query("RSI_LOCAL_LOW & VOLUME_HIGH") == "rsi_state == 'LOCAL_LOW' and volume_regime == 'HIGH'"
    assert condition_query("supertrend_bearish & below_cloud") is not None
    for bad in ("close > 0", "__import__('os')", "RSI_LOCAL_LOW and VOLUME_HIGH"):
        with pytest.raises(ValueError, match="unknown condition"):
            condition_query(bad)
    out = tools.detect_reversal_events("ASELS", conditions=["RSI_LOCAL_LOW & VOLUME_HIGH"])
    assert list(out["conditions"]) == ["ALL", "RSI_LOCAL_LOW & VOLUME_HIGH"]


def test_strategy_spec_is_validated():
    assert "Allowed" in tools.run_backtest({"type": "momentum"})["error"]
    assert "needs ['event']" in tools.run_backtest({"type": "technical_event", "tickers": ["ASELS"]})["error"]
    assert "unknown event" in tools.run_backtest({"type": "technical_event", "tickers": ["ASELS"],
                                                  "event": "BOLLINGER"})["error"]


def test_unknown_metric_is_reported_with_the_available_list():
    out = tools.get_fundamental_metrics("TUPRS", metrics=["ebitda_margin_q", "magic_ratio"])
    assert "unknown metric" in out["error"] and "net_debt_to_ebitda_ttm" in out["error"]


def test_macro_relationship_on_a_short_period():
    out = tools.get_macro_context("2026-09-01", "2026-12-31", "EREGL")
    assert "error" not in out and out["fx_stock_relationship"]["status"] == "INSUFFICIENT_DATA"


def test_tool_descriptions_list_the_allowed_values():
    from bist_harness.events import EVENT_FAMILIES
    from bist_harness.patterns import PRESETS
    for e in EVENT_FAMILIES:
        assert e in tools.detect_reversal_events.__doc__ and e in tools.run_backtest.__doc__
    for p in PRESETS:
        assert p in tools.test_weekday_pattern.__doc__
    assert "Bankacilik" in tools.rank_sector_relative_strength.__doc__
    assert sum(len(f.__doc__) for f in tools.REGISTRY.values()) / 4 < 2500      # small local model budget


def test_catchup_study_measures_the_backtested_rule():
    """The study used to run with default settings whatever the backtest's rule was: a backtest without the
    strong-sector condition was judged by a study with it, and a 15-day hold by the 10-day horizon."""
    from bist_harness import tools
    a = tools.run_backtest({"type": "sector_catchup", "sector": "Perakende", "hold": 15,
                            "require_strong_sector": False}, walk_forward_folds=0)
    b = tools.run_backtest({"type": "sector_catchup", "sector": "Perakende", "hold": 15}, walk_forward_folds=0)
    assert "15d" in a["catchup_study"]["horizons"] and a["hold_days"] == 15
    na = a["catchup_study"]["horizons"]["15d"]["n_complete"]
    nb = b["catchup_study"]["horizons"]["15d"]["n_complete"]
    assert na >= nb and na != nb                              # without the condition there are more laggard events
