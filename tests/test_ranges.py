"""Day counts are positive whole numbers: a negative window or horizon shifts the series the other way and reads
FUTURE prices (observed: a sector_catchup backtest with window=-5 ran and traded); zero crashed (hold=0)."""
import pytest

from bist_harness import tools
from bist_harness.strategies import positive_days, validate_spec


@pytest.mark.parametrize("bad", [-5, 0, 2.5, True, "20", [], [20, -1]])
def test_positive_days_refuses_what_is_not_a_positive_day_count(bad):
    with pytest.raises(ValueError):
        positive_days("x", bad)


def test_strategy_day_fields_and_lag_threshold_are_checked():
    for spec in [{"type": "sector_catchup", "sector": "Perakende", "window": -5},
                 {"type": "sector_catchup", "sector": "Perakende", "hold": 0},
                 {"type": "sector_catchup", "sector": "Perakende", "episode_gap": -1},
                 {"type": "sector_catchup", "sector": "Perakende", "lag_threshold": 0.05},
                 {"type": "technical_event", "tickers": ["ASELS"], "event": "BB_LOWER_TOUCH", "hold": -3}]:
        with pytest.raises(ValueError):
            validate_spec(spec)
    validate_spec({"type": "sector_catchup", "sector": "Perakende", "window": 20, "hold": 10, "lag_threshold": -0.05})


def test_tools_refuse_negative_windows_and_horizons():
    assert "positive" in tools.rank_sector_relative_strength(sector="Perakende", windows=[-20])["error"]
    assert "positive" in tools.calculate_fundamental_change(ticker="TUPRS", horizons=[-5])["error"]
    assert "positive" in tools.run_backtest(strategy={"type": "sector_catchup", "sector": "Perakende",
                                                      "window": -5})["error"]


def test_the_fundamental_rule_is_backtested_from_kap_event_days():
    """Doc sections 14 and 18: buy after the KAP disclosure of an IMPROVING quarter, hold N days."""
    r = tools.run_backtest(strategy={"type": "fundamental_event", "tickers": ["TUPRS", "BIMAS"], "hold": 20},
                           start="2024-01-01", end="2026-09-10")
    assert "error" not in r and r["n_signals"] >= 1 and r["hold_days"] == 20
    assert "positive" in tools.run_backtest(strategy={"type": "fundamental_event", "tickers": ["TUPRS"],
                                                      "hold": 0})["error"]
    assert "label" in tools.run_backtest(strategy={"type": "fundamental_event", "tickers": ["TUPRS"],
                                                   "label": "GOOD"})["error"]

