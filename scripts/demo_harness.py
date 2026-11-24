"""Scripted (no-LLM) end-to-end analysis through the harness: scenario 1, sector catch-up.

    python scripts/demo_harness.py                 # human review in the terminal
    python scripts/demo_harness.py --auto-review   # non-interactive (records ACCEPT)
    python scripts/demo_harness.py --db runs/demo.db

It shows every step the LLM agent will take in package 5: allowed tools per state, evidence committed by
path (the harness reads the values), the risk gate, the conclusion check, human review, log and replay.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bist_harness.harness import AnalysisSession, replay_analysis   # noqa: E402
from bist_harness.harness.review import prompt_review               # noqa: E402

QUESTION = ("Perakende sektöründe 10.09.2026 itibarıyla son 20 işlem gününde sektörünün gerisinde kalan bir hisse "
            "var mı? Böyle hisseler tarihsel olarak sonraki 10 günde emsallerini geçmiş mi?")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--auto-review", action="store_true")
    a = ap.parse_args()
    s = AnalysisSession(QUESTION, db_path=a.db)

    def step(name, args=None):
        r = s.step(name, args or {})
        print(f"[{r['state']:<32}] {name:<30} -> {r['code']}" + (f": {r['detail'][:100]}" if r["detail"] else ""))
        if not r["ok"] and r["code"] not in ("CONCLUSION_REJECTED",):
            raise SystemExit(f"unexpected refusal: {r}")
        return r

    step("advance")
    step("select_universe", {"sector": "Perakende", "end": "2026-09-10"})
    step("advance")
    step("get_index_history", {"index": "XU100", "start": "2026-08-01", "end": "2026-09-10"})
    step("advance")
    step("check_data_quality", {"tickers": s.universe["tickers"], "start": "2024-01-01", "end": "2026-09-10"})
    step("advance", {"to": "RUN_SECTOR_RELATIVE_ANALYSIS", "reason": "question is about relative strength only"})
    rank = step("rank_sector_relative_strength", {"sector": "Perakende", "date": "2026-09-10", "windows": [20]})
    step("advance", {"to": "BUILD_EVIDENCE", "reason": "no pattern, fundamental, macro or news question"})
    r1 = rank["call_id"]
    laggard = rank["output"]["windows"]["20d"]["most_lagging"]
    step("commit_evidence", {"call_id": r1, "path": "windows.20d.most_lagging", "label": "most lagging stock"})
    step("commit_evidence", {"call_id": r1, "path": f"windows.20d.peers[ticker={laggard}].lag_vs_sector_median",
                             "label": "lag vs sector median, 20 days"})
    step("commit_evidence", {"call_id": r1, "path": "windows.20d.sector_strong", "label": "sector strong"})
    step("advance", {"to": "RUN_BACKTEST", "reason": "a single predefined rule, no variants to preview"})
    bt = step("run_backtest", {"strategy": {"type": "sector_catchup", "sector": "Perakende", "hold": 10}})
    r2 = bt["call_id"]
    step("commit_evidence", {"call_id": r2, "path": "catchup_study.horizons.10d.hit_rate_outperformed_peers",
                             "label": "historical 10-day hit rate"})
    step("commit_evidence", {"call_id": r2, "path": "catchup_study.horizons.10d.n_complete",
                             "label": "number of historical laggard events"})
    step("commit_evidence", {"call_id": r2, "path": "scenarios.base.excess_vs_policy_rate",
                             "label": "strategy vs keeping the money at the policy rate"})
    gate = step("advance")
    print("risk gate:", json.dumps(gate["gate"], ensure_ascii=False)[:400])
    step("advance")
    ev = {e: v["value"] for e, v in s.evidence.items()}
    lag, hit, n, excess = ev["E2"], ev["E4"], ev["E5"], ev["E6"]
    strong = ev["E3"]
    # First attempt: a number the tools never produced (rounded hit rate * 2) -> refused by the harness
    step("conclude", {"action": "POTENTIAL_CATCH_UP_CANDIDATE",
                      "explanation": f"E1 {laggard} lags its sector; hit rate {round(hit * 200, 1)}% (E4)."})
    action = "POTENTIAL_CATCH_UP_CANDIDATE" if strong and hit and hit > 0.5 and gate["gate"]["gate"] in (
        "PASS", "PASS_WITH_WARNINGS") else "WATCH"
    text = (f"{laggard} (E1) is {lag * 100:.1f}% behind the Perakende median over 20 days (E2); sector strong: "
            f"{strong} (E3). Historically, the most lagging stock outperformed its peers within 10 days in "
            f"{hit * 100:.1f}% of {n} cases (E4, E5); the rule returned {excess * 100:.1f}% versus keeping the "
            f"money at the policy rate (E6). Historical evidence only.")
    step("conclude", {"action": action, "explanation": text})
    step("advance")
    if a.auto_review:
        step("review", {"decision": "ACCEPT", "reason": "demo run", "reviewer": "demo"})
    else:
        r = prompt_review(s)
        print("review:", r["code"])
    step("advance")
    done = step("close")
    print(json.dumps(done["metrics"], ensure_ascii=False, indent=1))
    rep = replay_analysis(s.id, a.db)
    print("replay:", {k: rep[k] for k in ("n_calls", "identical_outputs", "evidence_identical", "reproducibility_rate")})
    print("analysis id:", s.id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
