"""Data quality gate, corporate-action adjustment and trading calendar."""
import pandas as pd

from bist_harness import config
from bist_harness.data import get_stock_history, trading_calendar
from bist_harness.quality import check_data_quality, collect_tool_warnings, scan_lookahead


def test_lookahead_scan_blocks_future_dates():
    bundle = {"a": {"event_day": "2026-10-05", "ok": "2026-09-10"}, "b": [pd.Timestamp("2026-12-01")]}
    found = scan_lookahead(bundle)
    assert {f["path"] for f in found} == {"bundle.a.event_day", "bundle.b[0]"}
    assert check_data_quality(bundle)["gate"] == "HARD_BLOCK"


def test_clean_bundle_passes():
    assert check_data_quality({"x": {"date": config.AS_OF, "value": 1.0}})["gate"] == "PASS"


def test_tool_warnings_are_graded():
    issues = collect_tool_warnings({"t": {"warnings": ["SMALL_SAMPLE: only 3 complete events (< 10)",
                                                       "SMALL_SAMPLE: only 8 complete events (< 10)"]}})
    assert [i["code"] for i in issues] == ["VERY_SMALL_SAMPLE", "SMALL_SAMPLE"]
    assert check_data_quality({"t": {"status": "NO_DATA"}})["gate"] == "ANALYSIS_UNSAFE"


def test_small_subsets_only_warn_primary_escalates():
    sub = {"r": {"conditions": {"ALL": {"warnings": []},
                                "VOLUME_HIGH": {"warnings": ["SMALL_SAMPLE: only 2 complete events (< 10)"]}}}}
    assert check_data_quality(sub)["gate"] == "PASS_WITH_WARNINGS"
    oos = {"w": {"warnings": ["SMALL_SAMPLE_OUT_OF_SAMPLE: condition met only 3 times"]}}
    assert check_data_quality(oos)["gate"] == "PASS_WITH_WARNINGS"
    primary = {"r": {"conditions": {"ALL": {"warnings": ["SMALL_SAMPLE: only 4 complete events (< 10)"]}}}}
    assert check_data_quality(primary)["gate"] == "INVESTIGATE"
    trades = {"b": {"warnings": ["FEW_TRADES: only 3 completed trades; results are not reliable"]}}
    assert check_data_quality(trades)["gate"] == "INVESTIGATE"


def test_unknown_ticker_is_hard_block():
    assert check_data_quality(None, ["ZZZZZ"])["gate"] == "HARD_BLOCK"


def test_ccola_bonus_issue_adjusted():
    df = get_stock_history("CCOLA", warmup=True)
    r = df["close"].pct_change(fill_method=None)
    assert abs(r.loc["2024-08-01"]) < 0.11                       # was -90.7% before the KAP-based fix
    assert df.attrs["meta"]["corporate_action_adjustments"][0]["factor"] == 11.0
    g = check_data_quality(None, ["CCOLA"])
    assert g["gate"] == "PASS_WITH_WARNINGS" and not g["hard_blocks"]


def test_trading_calendar_includes_bist_sessions_missing_from_xu100():
    cal = trading_calendar()
    assert pd.Timestamp("2025-12-25") in cal                   # BIST open, Yahoo XU100 has no bar
    assert cal.max() <= pd.Timestamp(config.AS_OF)


def test_unknown_ticker_is_never_downloaded(monkeypatch):
    import pytest
    monkeypatch.delenv("BIST_ALLOW_DOWNLOAD", raising=False)
    with pytest.raises(ValueError, match="not in the frozen snapshot"):
        get_stock_history("ZZZZZ")
    assert not (config.RAW_DIR / "ZZZZZ.IS.parquet").exists()
