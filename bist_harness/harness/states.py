"""Procedural memory of the harness: states, tool permissions, mandatory states, action space and gate rules.

Project document: section 17 (finite action space), 23 (stateful harness), 24 (procedural memory),
26 (gate outputs), 30 (harness experiments A-E).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

STATES = [
    "START", "SELECT_UNIVERSE", "LOAD_MARKET_DATA", "CHECK_DATA_QUALITY", "CALCULATE_TECHNICALS",
    "RUN_SECTOR_RELATIVE_ANALYSIS", "RUN_PATTERN_AND_REVERSAL_ANALYSIS", "LOAD_FUNDAMENTALS",
    "LOAD_MACRO_CONTEXT", "LOAD_NEWS_AND_SPEECH_CONTEXT", "BUILD_EVIDENCE", "PREVIEW_STRATEGIES",
    "RUN_BACKTEST", "RISK_GATE", "GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE",
]

# The exit from the closed list of sectors in select_universe: the sector the question asks about is not in the
# study universe (config/universe.csv). A closed list without it forced the model to pick an unrelated sector
# (observed for 'Turizm sektörü').
NOT_IN_UNIVERSE = "NOT_IN_STUDY_UNIVERSE"

# Each state exposes only these MCP tools (doc section 23).
STATE_TOOLS = {
    "START": [],
    "SELECT_UNIVERSE": [],
    "LOAD_MARKET_DATA": ["get_stock_history", "get_index_history"],
    "CHECK_DATA_QUALITY": ["check_data_quality"],
    "CALCULATE_TECHNICALS": ["calculate_indicators", "find_support_resistance"],
    "RUN_SECTOR_RELATIVE_ANALYSIS": ["rank_sector_relative_strength"],
    "RUN_PATTERN_AND_REVERSAL_ANALYSIS": ["detect_reversal_events", "test_weekday_pattern"],
    "LOAD_FUNDAMENTALS": ["get_fundamental_metrics", "calculate_fundamental_change"],
    "LOAD_MACRO_CONTEXT": ["get_macro_context"],
    "LOAD_NEWS_AND_SPEECH_CONTEXT": ["get_news_events", "get_speech_features"],
    "BUILD_EVIDENCE": ["build_evidence_bundle"],
    "PREVIEW_STRATEGIES": [],
    "RUN_BACKTEST": ["run_backtest"],
    "RISK_GATE": [],
    "GENERATE_EXPLANATION": [],
    "HUMAN_REVIEW": [],
    "LOG_AND_CLOSE": [],
}

# Tools that report on the session itself rather than analysing market data (replay skips them too).
SESSION_TOOLS = {"build_evidence_bundle"}
# Tools whose outputs are not evidence for a conclusion: the session report and the data quality check.
NOT_EVIDENCE_TOOLS = SESSION_TOOLS | {"check_data_quality"}
# The tool a mandatory state exists for: its exit condition and its guidance both come from here.
REQUIRED_TOOL = {"CHECK_DATA_QUALITY": "check_data_quality", "RUN_BACKTEST": "run_backtest"}

# Harness actions (not MCP tools) and where they are allowed. `advance` is allowed everywhere.
# commit_evidence is also allowed in RUN_BACKTEST: backtest results are evidence too (doc section 25, E7),
# and they only exist after BUILD_EVIDENCE in the document's state order.
STATE_ACTIONS = {
    "SELECT_UNIVERSE": ["select_universe", "plan_analysis"],
    "BUILD_EVIDENCE": ["commit_evidence"],
    "RUN_BACKTEST": ["commit_evidence"],
    "PREVIEW_STRATEGIES": ["preview_strategy"],
    "GENERATE_EXPLANATION": ["conclude"],
    "HUMAN_REVIEW": ["review"],
    "LOG_AND_CLOSE": ["close"],
}
HARNESS_ACTIONS = ["advance", "select_universe", "plan_analysis", "commit_evidence", "preview_strategy", "conclude",
                   "review", "close"]

# Optional states the orchestrator may plan (doc section 20: the orchestrator "chooses the allowed next state").
# With a plan, advance() goes to the next planned or mandatory state; the rest are skipped as "not in the plan".
PLANNABLE = ["CALCULATE_TECHNICALS", "RUN_SECTOR_RELATIVE_ANALYSIS", "RUN_PATTERN_AND_REVERSAL_ANALYSIS",
             "LOAD_FUNDAMENTALS", "LOAD_MACRO_CONTEXT", "LOAD_NEWS_AND_SPEECH_CONTEXT", "PREVIEW_STRATEGIES"]

# States that can never be skipped. The others may be skipped with a written reason (a weekday question
# does not need fundamentals). RUN_BACKTEST is mandatory for every question and needs at least one
# successful run_backtest call (team decision 2026-11-24, doc section 23: "must not skip mandatory
# quality/backtest states"); candidate actions additionally need committed backtest evidence.
MANDATORY = {"START", "SELECT_UNIVERSE", "LOAD_MARKET_DATA", "CHECK_DATA_QUALITY", "BUILD_EVIDENCE",
             "RUN_BACKTEST", "RISK_GATE", "GENERATE_EXPLANATION", "HUMAN_REVIEW", "LOG_AND_CLOSE"}

# Finite action space (doc section 17).
ACTIONS = ["HOLD", "WATCH", "INVESTIGATE", "POTENTIAL_CATCH_UP_CANDIDATE", "TECHNICAL_REVERSAL_CANDIDATE",
           "FUNDAMENTAL_IMPROVEMENT_CANDIDATE", "REJECT_SIGNAL", "ANALYSIS_UNSAFE"]

# A candidate label needs committed evidence from its own analysis tool AND from run_backtest
# (team decision 2026-11-24: backtest is mandatory for candidates).
CANDIDATE_SOURCES = {
    "POTENTIAL_CATCH_UP_CANDIDATE": {"rank_sector_relative_strength"},
    "TECHNICAL_REVERSAL_CANDIDATE": {"detect_reversal_events"},
    "FUNDAMENTAL_IMPROVEMENT_CANDIDATE": {"calculate_fundamental_change", "get_fundamental_metrics"},
}
CANDIDATES = set(CANDIDATE_SOURCES)

# Which actions each gate level still allows (doc section 26: safe failure states).
GATE_ALLOWED = {
    "PASS": set(ACTIONS),
    "PASS_WITH_WARNINGS": set(ACTIONS),
    "INVESTIGATE": set(ACTIONS) - CANDIDATES,
    "ANALYSIS_UNSAFE": {"ANALYSIS_UNSAFE"},
    "HARD_BLOCK": {"ANALYSIS_UNSAFE"},
}

REVIEW_DECISIONS = ["ACCEPT", "MODIFY", "REJECT"]

DISCLAIMER = ("Educational analysis of historical data only; not investment advice and no guarantee of "
              "future returns. No order is sent anywhere.")

DEFAULT_DB = Path(__file__).resolve().parents[2] / "runs" / "harness.db"


@dataclass(frozen=True)
class HarnessConfig:
    """Feature switches, so that harness experiments B-E (doc section 30) run on the same code.

    A (raw LLM, no tools) is outside the harness. B = tools only; C = + states and tool permissions and
    the action space; D = + committed evidence, number check and risk gate; E = + memory and human review.
    """
    enforce_states: bool = True
    enforce_evidence: bool = True
    memory: bool = True
    human_review: bool = True
    max_conclusion_attempts: int = 3
    max_evidence_chars: int = 600
    # a conclusion rests on a bounded set of committed values: unbounded, a model committed 21 values in ~20 turns;
    # 6 was too few for a comparison question (sample question 3 needs ~12 numbers: counts and rates of 3 groups)
    max_evidence_items: int = 12
    max_focus_tickers: int = 30      # the study universe has 30 core stocks
    # Runner (agent.run_agent): when the runner moves on by itself; none of these relaxes a harness rule.
    calls_per_state: int = 3         # successful tool calls in a state before moving on (grows with tickers)
    stuck_patience: int = 4          # consecutive invalid steps in a state whose requirements are met
    no_progress_turns: int = 6       # turns without a new result, evidence, state or conclusion attempt
    # Model interface: length of free text and of the evidence path listing in the prompt.
    reason_chars: int = 200
    explanation_chars: int = 1500
    paths_char_budget: int = 7500    # observed: ~6.6k tokens of PATHS overflowed the 8k context
    last_output_chars: int = 3500    # the last tool output shown in full up to this length
    recent_steps: int = 6            # recent step codes shown, so the model sees its own loop
    tool_doc_chars: int = 700        # one function's description in the catalogue

    @property
    def text_limits(self) -> dict[str, int]:
        return {"reason": self.reason_chars, "explanation": self.explanation_chars}

    @classmethod
    def preset(cls, name: str) -> "HarnessConfig":
        name = name.upper()
        full = cls()
        presets = {
            "B": replace(full, enforce_states=False, enforce_evidence=False, memory=False, human_review=False),
            "C": replace(full, enforce_evidence=False, memory=False, human_review=False),
            "D": replace(full, memory=False, human_review=False),
            "E": full,
        }
        if name not in presets:
            raise ValueError(f"unknown preset '{name}'. Allowed: {sorted(presets)} (A runs without the harness)")
        return presets[name]
