"""Human review in the terminal (doc section 27).

    python -m bist_harness.harness.review <analysis_id> [--db runs/harness.db]   # review a logged analysis
    python -m bist_harness.harness.review --pending                                # list analyses awaiting review

Inside a running session, prompt_review(session) shows the conclusion and records the decision.
The system never turns a conclusion into an order: the review only records a human judgement.
"""
from __future__ import annotations

import argparse
import json
import sys

from .states import ACTIONS, REVIEW_DECISIONS
from .store import Store, load_bundle


def render(final: dict) -> str:
    lines = ["=" * 78, f"Analysis {final['analysis_id']}", f"Question : {final['question']}",
             f"State    : {final.get('educational_analytical_state')}"
             + ("   (forced by the harness)" if final.get("forced_by_harness") else ""), "", "Explanation:",
             str(final.get("explanation") or ""), "", "Committed evidence:"]
    for e in final.get("committed_evidence", []):
        # what the value IS (built by the harness from the call and path) next to what the model CALLED it:
        # the harness checks numbers, not meanings, so a wrong label is for the reviewer to spot
        lines.append(f"  {e['eid']} = {json.dumps(e['value'], ensure_ascii=False)}")
        lines.append(f"      harness meaning : {e.get('meaning') or e.get('source', '')}")
        if e.get("label") and e.get("label") != e.get("meaning"):
            lines.append(f"      model's label   : {e['label']}")
    gate = final.get("risk_gate") or {}
    if gate:
        lines += ["", f"Risk gate: {gate.get('gate')}"]
        for k in ("hard_blocks", "unsafe", "investigate", "warnings"):
            for d in gate.get(k, [])[:5]:
                lines.append(f"  [{k}] {d}")
        con = gate.get("contradictions") or {}
        if con:
            lines += ["", "Contradictions found by the orchestrator:"]
            for action, items in (con.get("blocked_candidates") or {}).items():
                for d in items:
                    lines.append(f"  [not allowed: {action}] {d}")
            for d in con.get("for_the_reviewer", []):
                lines.append(f"  [note] {d}")
    lines += ["", final.get("disclaimer", ""), "=" * 78]
    return "\n".join(lines)


def ask(read=input, write=print) -> tuple[str, str, str | None]:
    while True:
        d = read(f"Decision {REVIEW_DECISIONS}: ").strip().upper()
        if d in REVIEW_DECISIONS:
            break
        write(f"  please type one of {REVIEW_DECISIONS}")
    mod = None
    if d == "MODIFY":
        while (mod := read(f"New state {ACTIONS}: ").strip().upper()) not in ACTIONS:
            write("  not an allowed state")
    while not (reason := read("Reason: ").strip()):
        write("  a reason is required")
    return d, reason, mod


def prompt_review(session, read=input, write=print, reviewer: str = "human") -> dict:
    write(render(session.final_output()))
    d, reason, mod = ask(read, write)
    return session.review(d, reason, mod, reviewer)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis_id", nargs="?")
    ap.add_argument("--db", default=None)
    ap.add_argument("--pending", action="store_true")
    ap.add_argument("--reviewer", default="human")
    a = ap.parse_args(argv)
    st = Store(a.db)
    try:
        if a.pending or not a.analysis_id:
            rows = st.db.execute("SELECT id, created_at, action, question FROM sessions WHERE closed_at IS NOT NULL "
                                 "AND (review_decision IS NULL OR review_decision = 'PENDING') ORDER BY created_at")
            for r in rows:
                print(f"{r['id']}  {r['created_at'][:16]}  {r['action']:<34} {r['question'][:60]}")
            return 0
        s = st.session(a.analysis_id)
        if s is None:
            print(f"unknown analysis id {a.analysis_id}", file=sys.stderr)
            return 1
        b = load_bundle(a.analysis_id, a.db)
        final = {"analysis_id": a.analysis_id, "question": s["question"], "educational_analytical_state": s["action"],
                 "forced_by_harness": bool(s["forced"]), "explanation": s["explanation"],
                 "committed_evidence": [{**e, "source": f"{e['call_id']} {e['tool']} {e['path']}"}
                                        for e in b["committed_evidence"]],
                 "risk_gate": json.loads(s["gate_report"]) if s["gate_report"] else None, "disclaimer": ""}
        print(render(final))
        d, reason, mod = ask()
        action = mod if d == "MODIFY" else s["action"] if d == "ACCEPT" else None
        st.update_session(a.analysis_id, review_decision=d, review_action=action, review_reason=reason,
                          reviewer=a.reviewer)
        print("recorded.")
        return 0
    finally:
        st.close()


if __name__ == "__main__":
    raise SystemExit(main())
