"""Decision log, episodic memory and replay (doc sections 24, 27, 28) in SQLite.

Everything a session does is written as it happens, so an interrupted analysis is still inspectable.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .. import config
from .states import DEFAULT_DB, SESSION_TOOLS

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, created_at TEXT, closed_at TEXT, question TEXT, harness_config TEXT,
    code_version TEXT, data_fingerprint TEXT, as_of TEXT, universe TEXT, period TEXT, state TEXT,
    action TEXT, explanation TEXT, forced INTEGER, gate TEXT, gate_report TEXT,
    review_decision TEXT, review_action TEXT, review_reason TEXT, reviewer TEXT);
CREATE TABLE IF NOT EXISTS steps (
    session_id TEXT, seq INTEGER, state TEXT, kind TEXT, name TEXT, args TEXT, ok INTEGER, code TEXT,
    detail TEXT, at TEXT, PRIMARY KEY (session_id, seq));
CREATE TABLE IF NOT EXISTS tool_calls (
    session_id TEXT, call_id TEXT, state TEXT, tool TEXT, args TEXT, output TEXT, status TEXT,
    duration_ms INTEGER, PRIMARY KEY (session_id, call_id));
CREATE TABLE IF NOT EXISTS evidence (
    session_id TEXT, eid TEXT, call_id TEXT, tool TEXT, path TEXT, value TEXT, label TEXT,
    PRIMARY KEY (session_id, eid));
CREATE TABLE IF NOT EXISTS conclusion_attempts (
    session_id TEXT, attempt INTEGER, action TEXT, explanation TEXT, accepted INTEGER, problems TEXT,
    PRIMARY KEY (session_id, attempt));
"""




def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str, sort_keys=True)


@lru_cache(maxsize=1)
def code_version() -> str:
    root = config.ROOT
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                             timeout=5, check=False).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "bist_harness", "config"], cwd=root,
                               capture_output=True, text=True, timeout=5, check=False).stdout.strip()
        return f"{rev}{'+dirty' if dirty else ''}" or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@lru_cache(maxsize=1)
def data_fingerprint() -> str:
    """Hash of the frozen data snapshot and the universe/corporate-action config (data version)."""
    h = hashlib.sha256()
    files = sorted(config.DATA_DIR.rglob("*.parquet")) + sorted(config.CONFIG_DIR.glob("*.csv"))
    for p in files:
        h.update(p.relative_to(config.ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ------------------------------------------------------------------ writes
    def create_session(self, sid: str, question: str, harness_config: dict):
        self.db.execute("INSERT INTO sessions (id, created_at, question, harness_config, code_version, "
                        "data_fingerprint, as_of, state) VALUES (?,?,?,?,?,?,?,?)",
                        (sid, now(), question, dumps(harness_config), code_version(), data_fingerprint(),
                         config.AS_OF, "START"))
        self.db.commit()

    def update_session(self, sid: str, **fields):
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = [dumps(v) if isinstance(v, (dict, list)) else v for v in fields.values()]
        self.db.execute(f"UPDATE sessions SET {cols} WHERE id = ?", (*vals, sid))
        self.db.commit()

    def log_step(self, sid: str, seq: int, state: str, kind: str, name: str, args, ok: bool, code: str,
                 detail: str):
        self.db.execute("INSERT INTO steps VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (sid, seq, state, kind, name, dumps(args), int(ok), code, detail, now()))
        self.db.commit()

    def log_call(self, sid: str, call_id: str, state: str, tool: str, args, output, status: str, ms: int):
        self.db.execute("INSERT INTO tool_calls VALUES (?,?,?,?,?,?,?,?)",
                        (sid, call_id, state, tool, dumps(args), dumps(output), status, ms))
        self.db.commit()

    def log_evidence(self, sid: str, item: dict):
        self.db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?,?)",
                        (sid, item["eid"], item["call_id"], item["tool"], item["path"], dumps(item["value"]),
                         item.get("meaning", "")))          # the 'label' column holds the harness meaning
        self.db.commit()

    def log_attempt(self, sid: str, attempt: int, action, explanation, accepted: bool, problems: list):
        self.db.execute("INSERT INTO conclusion_attempts VALUES (?,?,?,?,?,?)",
                        (sid, attempt, action, explanation, int(accepted), dumps(problems)))
        self.db.commit()

    # ------------------------------------------------------------------ reads
    def session(self, sid: str) -> dict | None:
        r = self.db.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        return dict(r) if r else None

    def calls(self, sid: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM tool_calls WHERE session_id = ? ORDER BY rowid",
                                                 (sid,))]

    def evidence(self, sid: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM evidence WHERE session_id = ? ORDER BY rowid",
                                                 (sid,))]

    def steps(self, sid: str) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM steps WHERE session_id = ? ORDER BY seq", (sid,))]

    def past_cases(self, tickers: list[str], exclude: str, limit: int = 3) -> list[dict]:
        """Episodic memory: earlier closed analyses of the same tickers REVIEWED BY A HUMAN (doc section 24:
        state -> evidence -> action -> human decision), newest first. Aborted, unreviewed and automatically
        reviewed (experiment) runs carry no human judgement and are left out (observed: an auto-reviewed run fed
        into the next run's prompt and changed its answer). No wall-clock date is shown: it lies after the
        analysis date and would make the same question's input depend on when it is asked."""
        out = []
        rows = self.db.execute("SELECT id, created_at, question, universe, action, gate, review_decision, "
                               "review_action, review_reason FROM sessions WHERE closed_at IS NOT NULL AND id != ? "
                               "AND review_decision IN ('ACCEPT', 'MODIFY', 'REJECT') AND COALESCE(reviewer, '') != 'auto-experiment' "
                               "ORDER BY created_at DESC",
                               (exclude,))
        for r in rows:
            uni = json.loads(r["universe"] or "{}")
            if set(uni.get("tickers", [])) & set(tickers):
                out.append({"analysis_id": r["id"], "question": r["question"][:160],
                            "action": r["action"], "gate": r["gate"], "human_review": r["review_decision"],
                            "human_action": r["review_action"], "human_reason": r["review_reason"]})
            if len(out) >= limit:
                break
        return out


# ----------------------------------------------------------------------------- bundle / replay
def observed_summary(calls: list[dict]) -> list[dict]:
    """Observed context: what was looked at, without the full outputs (token budget)."""
    out = []
    for c in calls:
        output = json.loads(c["output"]) if isinstance(c["output"], str) else c["output"]
        args = json.loads(c["args"]) if isinstance(c["args"], str) else c["args"]
        out.append({"call_id": c["call_id"], "state": c["state"], "tool": c["tool"], "args": args,
                    "status": c["status"], "keys": [k for k in output if k not in ("inputs", "tool")][:12]})
    return out


def load_bundle(analysis_id: str, db_path: str | Path | None = None) -> dict:
    """Full observed context and committed evidence set of a logged analysis (MCP build_evidence_bundle)."""
    st = Store(db_path)
    try:
        s = st.session(analysis_id)
        if s is None:
            raise ValueError(f"unknown analysis id '{analysis_id}'")
        from .evidence import describe
        ev, calls = st.evidence(analysis_id), st.calls(analysis_id)
        args = {c["call_id"]: json.loads(c["args"]) if c["args"] else {} for c in calls}
        return {"analysis_id": analysis_id, "question": s["question"], "state": s["state"],
                "observed_context": observed_summary(calls),
                # meaning: rebuilt by the harness from the call and the path, also for older logs whose
                # 'label' column may hold a model-written label
                "committed_evidence": [{"eid": e["eid"], "call_id": e["call_id"], "tool": e["tool"],
                                        "path": e["path"], "value": json.loads(e["value"]),
                                        "meaning": describe(e["tool"], args.get(e["call_id"], {}), e["path"])}
                                       for e in ev],
                "action": s["action"], "gate": s["gate"], "human_review": s["review_decision"]}
    finally:
        st.close()


def replay_analysis(analysis_id: str, db_path: str | Path | None = None) -> dict:
    """Re-run every logged tool call with the same arguments and compare the outputs (reproducibility),
    then re-read every committed evidence value from the new outputs."""
    from .. import tools
    from .evidence import resolve

    st = Store(db_path)
    try:
        s = st.session(analysis_id)
        if s is None:
            raise ValueError(f"unknown analysis id '{analysis_id}'")
        calls, ev = st.calls(analysis_id), st.evidence(analysis_id)
    finally:
        st.close()
    new_out, differing = {}, []
    for c in calls:
        # build_evidence_bundle reports the session's state at that moment, not a calculation on the data:
        # it is not part of the reproducibility measure
        if c["tool"] not in tools.REGISTRY or c["tool"] in SESSION_TOOLS:
            continue
        out = json.loads(dumps(tools.REGISTRY[c["tool"]](**json.loads(c["args"]))))
        new_out[c["call_id"]] = out
        if dumps(out) != c["output"]:
            differing.append(c["call_id"])
    ev_diff = []
    for e in ev:
        if e["call_id"] not in new_out:
            continue
        try:
            v = resolve(new_out[e["call_id"]], e["path"])
        except (KeyError, ValueError):
            v = "<missing>"
        if dumps(v) != e["value"]:
            ev_diff.append(e["eid"])
    n = len(new_out)
    return {"analysis_id": analysis_id, "code_version_logged": s["code_version"], "code_version_now": code_version(),
            "data_fingerprint_logged": s["data_fingerprint"], "data_fingerprint_now": data_fingerprint(),
            "n_calls": n, "identical_outputs": n - len(differing), "differing_calls": differing,
            "evidence_identical": len(ev) - len(ev_diff), "differing_evidence": ev_diff,
            "reproducibility_rate": round((n - len(differing)) / n, 4) if n else None,
            "logged_action": s["action"], "logged_gate": s["gate"]}
