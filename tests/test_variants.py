"""Strategy variants A-E (doc section 29): same metrics, one more evidence layer each, no look-ahead."""
import pandas as pd
import pytest

from bist_harness import config, tools
from bist_harness import variants as V


def test_variants_compare_with_the_same_metrics():
    out = tools.run_backtest({"type": "variants", "base": {"tickers": ["ASELS", "THYAO", "EREGL"],
                                                            "event": "BB_LOWER_TOUCH", "hold": 5}})
    assert "error" not in out and [v["variant"] for v in out["variants"]] == V.VARIANTS
    n = [f["signals"] for f in out["funnel"]]
    assert n == sorted(n, reverse=True)                                   # each layer only removes signals
    d, e = out["variants"][3], out["variants"][4]
    if len(out["funnel"]) == 5:                                           # signals reached the news layer
        assert out["funnel"][4]["signals"] == out["funnel"][3]["signals"] - len(out["funnel"][4]["vetoed_by_news"])
    if e["n_signals"] == d["n_signals"]:                                  # nothing vetoed: E equals D
        assert {k: d[k] for k in d if k not in ("variant", "evidence_used")} == \
               {k: e[k] for k in e if k not in ("variant", "evidence_used")}
    thin = [v["variant"] for v in out["variants"] if v["n_trades"] < config.MIN_EVENTS_WARNING]
    assert all(any(w.startswith(f"FEW_TRADES_VARIANT_{v}") for w in out["warnings"]) for v in thin)
    keys = {"n_trades", "cumulative_return", "sharpe", "max_drawdown", "win_rate", "vs_xu100", "vs_policy_rate",
            "real_return"}
    assert all(keys <= set(v) for v in out["variants"])


def test_variant_specs_are_validated():
    assert "unknown variant" in tools.run_backtest({"type": "technical_event", "tickers": ["ASELS"],
                                                    "event": "BB_LOWER_TOUCH", "variant": "Z"})["error"]
    assert "base" in tools.run_backtest({"type": "variants", "base": "ASELS"})["error"]
    assert "unknown event" in tools.run_backtest({"type": "variants", "base": {"tickers": ["ASELS"],
                                                                               "event": "X"}})["error"]


@pytest.mark.skipif(not (config.DATA_DIR / "fundamentals" / "kap_reports.parquet").exists(), reason="no KAP")
def test_fundamental_layer_uses_only_published_quarters():
    labels = V._quarter_labels("TUPRS")
    row = labels[labels["period"] == "2025/Q2"].iloc[0]
    assert row["label"] == "IMPROVING"
    day = row["event_day"]
    assert V.known_quarter_label(labels, day) == "IMPROVING"                       # known from its event day
    previous = labels[labels["event_day"] < day].iloc[-1]
    assert previous["period"] == "2025/Q1"
    assert V.known_quarter_label(labels, day - pd.Timedelta(days=1)) == previous["label"]   # the day before: Q1
    assert V.known_quarter_label(labels, "2023-01-02") is None


@pytest.mark.skipif(not (config.DATA_DIR / "news" / "kap_news.parquet").exists(), reason="no news index")
def test_news_veto_uses_only_news_known_at_the_signal_close():
    def vetoed(day, ticker="EREGL"):
        return V.news_risk_vetoes(pd.DataFrame({"date": [pd.Timestamp(day)], "ticker": [ticker]}))
    # EREGL 'Anti-damping Soruşturmaları' (LITIGATION_REGULATION) published 2024-04-02 13:47, during the session
    assert vetoed("2024-04-02") and vetoed("2024-04-02")[0]["category"] == "LITIGATION_REGULATION"
    assert not vetoed("2024-04-01")                                       # published the next day: unknown
    assert vetoed("2024-04-08")                                           # within the 5 sessions up to t
    assert not vetoed("2024-04-15")                                       # 5 sessions later: out of the window
    # lawsuit disclosure published 2024-03-20 18:32, after the close: not known at that day's close
    assert not vetoed("2024-03-20") and vetoed("2024-03-21")
    assert not vetoed("2024-04-02", "ASELS")                              # another company's news never counts
    # TTRAK 'yıllık izin dönemi ve periyodik bakım' (2025-07-29 00:38) is planned maintenance: no veto
    assert not vetoed("2025-07-30", "TTRAK")


def test_macro_layer_is_causal_and_finds_known_episodes(monkeypatch):
    from bist_harness import macro
    cal = pd.bdate_range("2024-01-02", config.AS_OF)
    full = V.macro_hard_risk(cal)
    assert full["2025-03-24"] and full["2024-03-25"]          # March 2025 FX shock, March 2024 hike
    assert not full["2025-09-15"]
    cut = pd.Timestamp("2025-03-24")
    real = macro.load_series
    monkeypatch.setattr(macro, "load_series", lambda name, as_of=None: real(name, cut))
    part = V.macro_hard_risk(cal[cal <= cut])
    assert (part == full[full.index <= cut]).all()            # same answer without any later data
