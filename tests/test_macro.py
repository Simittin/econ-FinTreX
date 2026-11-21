"""Macro layer: point-in-time filtering and publication rules (uses the committed snapshot)."""
import pandas as pd
import pytest

from bist_harness import config
from bist_harness.macro import MACRO_DIR, _next_business_day, get_macro_context, load_series

needs_macro = pytest.mark.skipif(not (MACRO_DIR / "usdtry.parquet").exists(), reason="macro snapshot missing")


def test_cpi_release_rule_skips_weekend():
    # CPI of a month is released on the 3rd of the next month, moved to Monday when it is a weekend
    assert _next_business_day(pd.Timestamp("2024-02-03")) == pd.Timestamp("2024-02-05")   # Saturday
    assert _next_business_day(pd.Timestamp("2026-09-03")) == pd.Timestamp("2026-09-03")   # Thursday


@needs_macro
@pytest.mark.parametrize("name", ["usdtry", "eurtry", "cpi_index", "policy_rate", "fed_upper", "fed_lower"])
def test_no_macro_value_published_after_as_of(name):
    df = load_series(name)
    assert df["publish_date"].max() <= pd.Timestamp(config.AS_OF)


@needs_macro
def test_september_cpi_not_known_on_as_of():
    ctx = get_macro_context("2024-01-01", config.AS_OF)
    assert ctx["series"]["cpi"]["latest_month"] == "2026-08"          # September CPI comes out in October
    assert ctx["series"]["usdtry"]["end_date"] <= config.AS_OF
    assert all(c["effective"] <= config.AS_OF for c in ctx["series"]["policy_rate"]["changes_in_period"])
