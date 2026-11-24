"""Stateful agent harness: states and tool permissions, committed evidence, risk gate, finite action space,
decision log, replay and human review (project document sections 17, 20-30).

    from bist_harness.harness import AnalysisSession
    s = AnalysisSession("Perakendede geride kalan hisse var mı?")
    s.step("advance")                                   # -> SELECT_UNIVERSE
    s.step("select_universe", {"sector": "Perakende"})
    ...

See scripts/demo_harness.py for a complete scripted analysis.
"""
from .session import AnalysisSession
from .states import ACTIONS, MANDATORY, STATE_TOOLS, STATES, HarnessConfig
from .store import load_bundle, replay_analysis

__all__ = ["AnalysisSession", "HarnessConfig", "ACTIONS", "STATES", "STATE_TOOLS", "MANDATORY", "load_bundle",
           "replay_analysis"]
