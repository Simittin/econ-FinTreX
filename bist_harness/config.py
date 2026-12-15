"""Global experiment configuration. Every tool reads its date limits from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CONFIG_DIR = ROOT / "config"
GLOSSARY_PATH = CONFIG_DIR / "glossary.csv"   # terms of the project (sources, indices, currencies)
# Locales the questions are written in: month names and date orders come from their Unicode CLDR data
# (harness/dates.py). Turkish, and English with both day-month orders (US and UK).
TEXT_LOCALES = ("tr", "en_US", "en_GB")
LISTED_PATH = CONFIG_DIR / "bist_listed.csv"  # stock codes listed on Borsa Istanbul (scripts/fetch_bist_listed.py)

# Point-in-time rules (fixed by the course test protocol).
ANALYSIS_START = "2024-01-01"   # events, statistics and backtests start here
AS_OF = "2026-09-10"            # analysis date: nothing published after this may be used
WARMUP_START = "2023-01-01"     # extra history used ONLY to warm up indicators

INDEX_SYMBOL = "XU100.IS"

# Transaction cost scenarios, per side (buy or sell), as fractions.
COST_SCENARIOS = {
    "zero":        {"commission": 0.0000, "slippage": 0.0000},
    "optimistic":  {"commission": 0.0005, "slippage": 0.0005},
    "base":        {"commission": 0.0010, "slippage": 0.0005},
    "pessimistic": {"commission": 0.0020, "slippage": 0.0010},
}
BASE_COST = "base"

# Company types whose business the improvement rules (EBITDA margin, Net Debt/EBITDA, bank/insurer
# ratios) do not describe (project doc section 14). Keyed by a `sector` or `sector_group` value of
# config/universe.csv; XBRL has no reliable concept that identifies them. Team decision 2026-11-24:
# metrics are still shown, the improving-quarter label is UNDETERMINED with the reason.
NON_STANDARD_COMPANY_TYPES = {
    "Holding_Yatirim": "HOLDING",                  # consolidated statements mix banks, industry, energy...
    "GYO": "REIT",                                 # value sits in the property portfolio, not in EBITDA
    "Brokerage / Capital Markets": "BROKER",       # borrowing finances client trading (it is the business)
}

TRADING_DAYS_PER_YEAR = 252
FORWARD_HORIZONS = (1, 3, 5, 10, 20)
MIN_EVENTS_WARNING = 10         # fewer events than this -> small-sample warning
CANDIDATE_MAX_P_VALUE = 0.05    # a *_CANDIDATE label needs an event edge over the base rate at this significance
