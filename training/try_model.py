"""Run a local Ollama model through the harness on the instructor's sample questions (or one given question).

    python training/try_model.py --model fintrex-qwen:7b
    python training/try_model.py --model qwen2.5:7b                  # the base model, for comparison
    python training/try_model.py --model fintrex-qwen:7b --question "THYAO son 20 günde sektörünün gerisinde mi?"
    python training/try_model.py --model qwen2.5:7b --export-only    # rebuild the traces of an earlier run

A smoke test of the trained model, not the evaluation: it shows whether the model follows the harness end to end
(valid calls, evidence, an accepted conclusion). Transcripts go to runs/try_<model>/.

Each question also gets one self-contained trace in runs/try_<model>/traces/ (the "iz kaydı" of the submission):
the model with its Ollama digest and the sampling options (temperature, seed), every model turn with the exact
system and user prompts and the model's reply, every harness step with its timestamp, every tool call with its
arguments (dates included) and output, the evidence, the conclusion attempts and the final answer.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bist_harness.finetune.questions import SAMPLE_QUESTIONS  # noqa: E402
from bist_harness.harness.agent import OllamaClient, auto_review, run_agent  # noqa: E402


def ollama_get(client: OllamaClient, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(client.host + path, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def model_info(client: OllamaClient) -> dict:
    """The model as Ollama runs it: name, digest (the exact weights), base and adapter, sampling options."""
    show = ollama_get(client, "/api/show", {"model": client.model})
    tags = ollama_get(client, "/api/tags")["models"]
    modelfile = show.get("modelfile", "")
    return {"name": client.model,
            "digest": next((m["digest"] for m in tags if m["name"] == client.model), None),
            "ollama_version": ollama_get(client, "/api/version")["version"],
            "details": show.get("details"),
            "modelfile_from_adapter": [ln for ln in modelfile.splitlines() if ln.startswith(("FROM", "ADAPTER"))],
            "parameters": show.get("parameters"),
            "options": client.options}           # temperature, seed, num_ctx, num_predict of every call


def _json(v):
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            pass
    return v


def trace(out: dict, db: Path, model: dict) -> dict:
    """One self-contained record of a run: the transcript (prompts, replies) and the harness log of the session."""
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    sid = out["analysis_id"]

    def rows(table: str, key: str, order: str) -> list[dict]:
        return [{k: _json(r[k]) for k in r.keys() if k != key}
                for r in con.execute(f"SELECT * FROM {table} WHERE {key} = ? ORDER BY {order}", (sid,))]

    session = rows("sessions", "id", "id")[0]
    rec = {"analysis_id": sid, "question": session["question"], "model": model,
           "started_at": session["created_at"], "finished_at": session["closed_at"],
           "harness": {k: session[k] for k in ("code_version", "data_fingerprint", "as_of", "harness_config")},
           "final": out["final"],
           "model_turns": [{"n": i + 1, "state": t["state"], "seconds": t.get("seconds"),
                            "system_prompt": t["sent"]["messages"][0]["content"],
                            "user_prompt": t["sent"]["messages"][1]["content"],
                            "output_schema": t["sent"].get("format"), "model_reply": t["model_reply"]["content"],
                            "call": t.get("call"), "result_code": t["code"]}
                           for i, t in enumerate(out["transcript"])],
           "steps": rows("steps", "session_id", "seq"),
           "tool_calls": rows("tool_calls", "session_id", "CAST(SUBSTR(call_id, 2) AS INTEGER)"),
           "evidence": rows("evidence", "session_id", "CAST(SUBSTR(eid, 2) AS INTEGER)"),
           "conclusion_attempts": rows("conclusion_attempts", "session_id", "attempt"),
           "metrics": out["metrics"]}
    con.close()
    return rec


ACTION_TR = {
    "HOLD": "Mevcut durumu koru (yeni bir bulgu yok)",
    "WATCH": "İzle (bulgular var ama işlem kuralı sınanmadı ya da zayıf)",
    "INVESTIGATE": "İncele (kanıt yetersiz, çelişkili ya da veri kalitesi uyarısı var)",
    "POTENTIAL_CATCH_UP_CANDIDATE": "Sektörüne yetişme adayı",
    "TECHNICAL_REVERSAL_CANDIDATE": "Teknik dönüş adayı",
    "FUNDAMENTAL_IMPROVEMENT_CANDIDATE": "Temel iyileşme adayı",
    "REJECT_SIGNAL": "Sinyal reddedildi (geçmiş veride desteklenmiyor)",
    "ANALYSIS_UNSAFE": "Analiz güvenli değil (veri yok, kapsam dışı ya da analiz tarihinden sonrası)",
}


def print_answer(out: dict, trace_path: Path) -> None:
    """The answer in plain text: decision, the model's explanation sentence by sentence, the evidence."""
    fin = out["final"]
    act = fin.get("educational_analytical_state")
    per = fin.get("period") or {}
    print("\n" + "=" * 78)
    print(f"SORU    : {fin.get('question')}")
    print(f"DÖNEM   : {(per.get('start') or '-')} – {(per.get('end') or '-')}")
    print(f"KARAR   : {act} — {ACTION_TR.get(act, '')}")
    print("-" * 78)
    if fin.get("forced_by_harness") and "could not complete" in (fin.get("explanation") or ""):
        print("Analiz tamamlanamadı: model üst üste geçersiz adımlar attı ve harness analizi güvenli biçimde "
              "durdurdu.\nModelin hangi adımda takıldığı iz kaydındaki 'steps' bölümünde.")
        reasons = [ln.strip() for ln in (fin.get("explanation") or "").splitlines() if "could not complete" in ln]
        print(f"Harness: {re.sub(r'^Harness:\s*', '', reasons[0]) if reasons else ''}")
    elif fin.get("forced_by_harness"):
        print("Model geçerli bir açıklama yazamadı (açıklaması 3 kez reddedildi); harness sonucu kanıtlardan "
              "kendisi oluşturdu.\nAraçların hesapladığı değerler:")
        for e in fin.get("committed_evidence") or []:
            print(f"  {e.get('eid')}: {e.get('meaning')} = {e.get('value')}")
    else:
        # Turkish decimals use a comma, so a period followed by a space ends a sentence (also before a digit)
        for s in re.split(r"(?<=\.)\s+(?=[A-ZÇĞİÖŞÜ0-9%])", fin.get("explanation") or ""):
            print(f"  {s}")
    ctx = fin.get("harness_context") or {}
    if ctx:
        pct = lambda v: "-" if v is None else f"%{v * 100:.2f}".replace(".", ",")
        print("-" * 78)
        print("KARAR BAĞLAMI (harness'ın araç çıktılarından okuduğu değerler; model yazmadı):")
        ev, bt = ctx.get("events"), ctx.get("backtest")
        if ev:
            print(f"  Olay: {ev['event']}, {ev['n_episodes']} epizod. Başarı: 5. işlem günü kapanışı olay günü "
                  f"kapanışına göre beklenen yönde.")
            print(f"  5 günlük başarı {ev['success_5d']}/{ev['n_complete']} = {pct(ev['success_rate_5d'])}; "
                  f"aynı dönemde rastgele bir gün için temel oran {pct(ev['base_rate_5d'])} "
                  f"(binom testi p = {ev['binom_p_value_5d']}).")
        if bt:
            print(f"  Backtest kuralı: {bt['rule']}, elde tutma {bt['hold_days']} gün, {bt['n_trades']} işlem.")
            print(f"  Strateji (baz maliyet): {pct(bt['cumulative_return'])}, kazanma oranı {pct(bt['win_rate'])}; "
                  f"hisse al-tut {pct(bt['stocks_buy_and_hold'])}, XU100 al-tut {pct(bt['xu100_buy_and_hold'])} "
                  f"(XU100'e göre fark {pct(bt['difference_vs_xu100'])}).")
            if bt.get("position_note"):
                print("  DİKKAT: backtest yalnızca alış yönlü; bu aşağı yönlü bir olay. Kazanma oranı, sinyalden "
                      "sonra fiyatın YÜKSELDİĞİ (sinyalin tutmadığı) işlemlerin oranıdır.")
        if ev and ev.get("definition"):
            d = ev["definition"]
            print(f"  Tanım: {d.get('pivot_window')}; {d.get('comparison')}; {d.get('price_rule')}; "
                  f"{d.get('rsi_rule')}; {d.get('signal_day')}.")
        if ev and (ev.get("candidates") or {}).get("rows"):
            c = ev["candidates"]
            print("  Adaylar (pivot 1 → pivot 2, sinyal günü, 20 gün getiri):")
            for r in [dict(zip(c["columns"], row)) for row in c["rows"]]:
                num = lambda v, d: f"{v:.{d}f}".replace(".", ",")
                print(f"    {r['pivot1_date']} {num(r['pivot1_price'], 2)} (RSI {num(r['pivot1_rsi'], 1)}) → "
                      f"{r['pivot2_date']} {num(r['pivot2_price'], 2)} (RSI {num(r['pivot2_rsi'], 1)}); sinyal "
                      f"{r['signal_date']}; 20 gün {pct(r.get('fwd_ret_20d'))}")
        if ev and (ev.get("episodes") or {}).get("rows"):
            t = ev["episodes"]
            conds = [c for c in t["columns"] if c.isupper()]
            print("  Olay listesi (epizod başı; RSI aralığı; 5/10/20 gün getiri" + (f"; {', '.join(conds)}" if conds
                                                                                  else "") + "):")
            for r in [dict(zip(t["columns"], row)) for row in t["rows"]][:30]:
                flags = " ".join(c for c in conds if r.get(c))
                rsi = f"{r['rsi_min_in_episode']:.1f}-{r['rsi_max_in_episode']:.1f}".replace(".", ",")
                print(f"    {r['date']}  RSI {rsi}  "
                      f"{pct(r.get('fwd_ret_5d'))} / {pct(r.get('fwd_ret_10d'))} / {pct(r.get('fwd_ret_20d'))}"
                      + (f"  [{flags}]" if flags else ""))
        for m in ctx.get("no_candidate_because") or []:
            print(f"  ADAY ETİKETİ VERİLEMEZ: {m}")
        for m in ctx.get("not_analysed") or []:
            print(f"  YAPILMAYAN ANALİZ: {m}")
    print("-" * 78)
    print(f"İz kaydı: {trace_path}")
    print("=" * 78, flush=True)


def write_trace(out_dir: Path, k: int, out: dict, model: dict, sub: str = "traces") -> Path:
    path = out_dir / sub / f"{k:02d}_{out['analysis_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace(out, out_dir / "harness.db", model), ensure_ascii=False, indent=1,
                               default=str), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fintrex-qwen:7b")
    ap.add_argument("--question", default=None)
    ap.add_argument("--export-only", action="store_true", help="write the traces of the runs in summary.json")
    ap.add_argument("--quiet", action="store_true", help="hide the harness steps, print only the answer")
    ap.add_argument("--folder", default=None, help="subfolder of runs/try_<model>/ for the traces (default: traces "
                    "for the five scenarios, manual for single and interactive questions)")
    ap.add_argument("-i", "--interactive", action="store_true",
                    help="ask questions one after another in the terminal (empty line or 'q' quits)")
    a = ap.parse_args()
    out_dir = ROOT / "runs" / f"try_{a.model.replace(':', '_').replace('/', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(a.model)
    model = model_info(client)
    if a.export_only:
        for k, row in enumerate(json.loads((out_dir / "summary.json").read_text(encoding="utf-8")), 1):
            out = json.loads((out_dir / "transcripts" / f"{row['analysis_id']}.json").read_text(encoding="utf-8"))
            print(write_trace(out_dir, k, out, model))
        return 0
    # the five scenarios go to traces/ (the submission); single and interactive questions go to manual/
    sub = a.folder or ("manual" if (a.question or a.interactive) else "traces")

    def ask(k: int, q: str) -> dict:
        print(f"\n=== {q}", flush=True)
        out = run_agent(q, client, preset="E", db_path=out_dir / "harness.db", review_fn=auto_review(),
                        verbose=not a.quiet, transcript_dir=out_dir / "transcripts")
        fin, m = out["final"], out["metrics"]
        trace_path = write_trace(out_dir, k, out, model, sub)
        row = {"question": q, "action": fin.get("educational_analytical_state"),
               "forced": fin.get("forced_by_harness"), "turns": m["llm"]["turns"],
               "invalid_steps": sum((m.get("invalid_steps_by_code") or {}).values()),
               "seconds": m["llm"]["seconds"], "analysis_id": out["analysis_id"],
               "trace": str(trace_path.relative_to(ROOT))}
        print_answer(out, trace_path.relative_to(ROOT))
        print(f"({row['turns']} tur, {row['invalid_steps']} geçersiz adım, {row['seconds']} sn)", flush=True)
        return row

    if a.interactive:
        print(f"Model: {a.model}. Sorunuzu yazıp Enter'a basın; çıkmak için boş satır ya da q.", flush=True)
        k = 0
        while True:
            try:
                q = re.sub(r"^\s*soru\s*:\s*", "", input("\nSoru: "), flags=re.IGNORECASE).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("", "q", "quit", "exit", "çık"):
                break
            k += 1
            ask(k, q)
        return 0
    questions = [a.question] if a.question else [q for _, _, q in SAMPLE_QUESTIONS]
    rows = [ask(k, q) for k, q in enumerate(questions, 1)]
    if not a.question:
        summary = out_dir / a.folder / "summary.json" if a.folder else out_dir / "summary.json"
        summary.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nsummary: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
