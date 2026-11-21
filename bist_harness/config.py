"""Global experiment configuration. Every tool reads its date limits from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CONFIG_DIR = ROOT / "config"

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

TRADING_DAYS_PER_YEAR = 252
FORWARD_HORIZONS = (1, 3, 5, 10)
MIN_EVENTS_WARNING = 10         # fewer events than this -> small-sample warning
