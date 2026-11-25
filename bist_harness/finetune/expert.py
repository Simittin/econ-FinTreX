"""The scripted expert: answers a question-bank record inside the harness, choosing only among what is offered.

It is a client of agent.run_agent, like OllamaClient: every turn it receives the messages and the offered
functions, builds the request exactly as OllamaClient does (the function catalogue appended to the system
message, the constrained-output schema), and returns one call. Which call comes from the record (the universe,
the plan, the tool calls, the backtest, the evidence patterns) and from the session's own state; every argument
is checked against the offered schema before it is returned, so a target is always a call the model could
produce. The explanation is written from templates over the committed evidence; each sentence is checked with
the harness's own explanation checks and dropped if it fails.

The harness is not changed: the session is read by wrapping the AnalysisSession class that run_agent creates.
"""
from __future__ import annotations

import contextlib
import json
import re

import jsonschema

from .. import config
from ..data import load_universe
from ..harness import agent as A
from ..harness import dates as D
from ..harness import evidence as E
from ..harness.contradictions import is_backtest_result
from ..harness.states import STATE_TOOLS
from .questions import CONDITIONS


class ExpertError(Exception):
    """The record cannot be answered with what the harness offers (a bug in the record or the expert)."""


@contextlib.contextmanager
def capture():
    """Let the expert read the session run_agent creates (no harness change)."""
    holder = {"session": None}
    base = A.AnalysisSession

    class Captured(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder["session"] = self
    A.AnalysisSession = Captured
    try:
        yield holder
    finally:
        A.AnalysisSession = base


# ----------------------------------------------------------------------------- explanation texts
LEAF = {
    "most_lagging": ("en çok geride kalan hisse", "the most lagging stock"),
    "most_lagging_in_strong_sector": ("güçlü bir sektörde en çok geride kalan hisse",
                                      "the most lagging stock in a strong sector"),
    "lag_vs_sector_median": ("sektör medyanına göre getiri farkı", "the return gap to the sector median"),
    "sector_strong": ("sektör güçlü mü", "is the sector strong"),
    "sector_median_return": ("sektör medyan getirisi", "the sector median return"),
    "return": ("getiri", "the return"),
    "is_laggard": ("geride kalan sayılıyor mu", "counted as a laggard"),
    "sector": ("sektörü", "its sector"),
    "xu100_return": ("endeks getirisi", "the index return"),
    "hit_rate_outperformed_peers": ("sinyalden sonra emsallerini geçme oranı",
                                    "the share of signals that then beat their peers"),
    "gap_closed_rate": ("farkın kapanma oranı", "the share of gaps that closed"),
    "false_positive_rate": ("yanlış pozitif oranı", "the false positive rate"),
    "n_complete": ("ileri getirisi tamamlanmış olay sayısı", "the number of events with a complete forward window"),
    "n_incomplete": ("ileri getirisi henüz tamamlanmamış olay sayısı",
                     "the number of events whose forward window is not complete yet"),
    "mean_relative_return": ("ortalama göreli getiri", "the mean relative return"),
    "win_rate": ("işlemlerin kazanma oranı", "the win rate of the trades"),
    "cumulative_return": ("maliyetler sonrası kümülatif getiri", "the cumulative return after costs"),
    "sharpe": ("Sharpe oranı", "the Sharpe ratio"),
    "n_trades": ("işlem sayısı", "the number of trades"),
    "benchmark_difference_vs_xu100_base_cost": ("endekse göre getiri farkı (baz maliyet)",
                                                "the return difference to the index (base cost)"),
    "n_episodes": ("olay (bölüm) sayısı", "the number of event episodes"),
    "n_event_days": ("olay günü sayısı", "the number of event days"),
    "success_5d": ("5 gün içinde beklenen yönde hareket eden olay sayısı",
                   "the number of events that moved in the expected direction within 5 days"),
    "failure_5d": ("5 gün içinde beklenen yönde hareket etmeyen olay sayısı",
                   "the number of events that did not move in the expected direction within 5 days"),
    "success_rate_5d": ("5 günlük başarı oranı", "the 5-day success rate"),
    "mean_strength_5d": ("5 günlük ortalama dönüş gücü", "the mean 5-day reversal strength"),
    "mean_reversal_strength": ("ortalama dönüş gücü", "the mean reversal strength"),
    "verdict": ("testin sonucu", "the verdict of the test"),
    "n_condition": ("koşulun gerçekleştiği hafta sayısı", "the number of weeks the condition occurred"),
    "p_outcome_given_condition": ("koşul gerçekleştiğinde beklenen sonucun görülme oranı",
                                  "the share of condition weeks with the expected outcome"),
    "p_outcome_unconditional": ("koşulsuz olarak (tüm haftalarda) aynı sonucun görülme oranı",
                                "the unconditional share of the same outcome over all weeks"),
    "binomial_p_value": ("binom testinin p-değeri (bir olasılık değil, anlamlılık ölçüsü)",
                         "the binomial test p-value (a significance measure, not a probability)"),
    "net_mean_after_costs": ("maliyetler sonrası ortalama getiri (baz maliyet)",
                             "the mean return after costs (base cost)"),
    "stable_across_regimes": ("tüm piyasa rejimlerinde tutarlı mı", "stable across market regimes"),
    "label": ("çeyreğin etiketi", "the quarter's label"),
    "ebitda_margin_q": ("çeyreklik FAVÖK marjı", "the quarterly EBITDA margin"),
    "net_debt_to_ebitda_ttm": ("Net Borç/FAVÖK (yıllık, kat)", "net debt / EBITDA (trailing year, times)"),
    "roe_ttm": ("özkaynak kârlılığı (yıllık)", "return on equity (trailing year)"),
    "ecl_to_loans": ("beklenen kredi zararı / krediler oranı", "expected credit loss / loans"),
    "technical_margin_q": ("çeyreklik teknik marj", "the quarterly technical margin"),
    "event_day": ("KAP açıklama günü", "the KAP disclosure day"),
    "change_pct": ("dönemdeki değişim", "the change over the period"),
    "correlation": ("korelasyon katsayısı", "the correlation coefficient"),
    "p_value": ("p-değeri", "the p-value"),
    "at_period_end": ("dönem sonundaki değeri", "its value at the period end"),
    "n_events": ("KAP bildirimi sayısı", "the number of KAP disclosures"),
    "category": ("kategorisi", "its category"),
    "summary": ("konusu", "its subject"),
    "title": ("başlığı", "its title"),
}
PCT = {"return", "lag_vs_sector_median", "sector_median_return", "xu100_return", "hit_rate_outperformed_peers",
       "gap_closed_rate", "false_positive_rate", "mean_relative_return", "win_rate", "cumulative_return",
       "max_drawdown", "success_rate_5d", "mean_strength_5d", "mean_reversal_strength", "p_outcome_given_condition",
       "p_outcome_unconditional", "net_mean_after_costs", "ebitda_margin_q", "roe_ttm", "ecl_to_loans",
       "technical_margin_q", "change_pct", "mean", "at_period_end", "benchmark_difference_vs_xu100_base_cost"}
SERIES = {"usdtry": ("dolar/TL", "USD/TRY"), "eurtry": ("euro/TL", "EUR/TRY"), "policy_rate": ("politika faizi",
          "the policy rate"), "cpi": ("TÜFE", "CPI")}
GROUP = {"IMPROVING": ("iyileşen", "improving"), "NOT_IMPROVING": ("iyileşmeyen", "not improving"),
         "UNDETERMINED": ("belirsiz", "undetermined")}
WARN = {
    "SMALL_SAMPLE": ("olay sayısı az", "few events"),
    "SMALL_SAMPLE_OUT_OF_SAMPLE": ("örneklem dışında koşul az gerçekleşti", "few out-of-sample occurrences"),
    "VERY_SMALL_SAMPLE": ("olay sayısı çok az", "very few events"),
    "FEW_TRADES": ("işlem sayısı az", "few trades"),
    "SMALL_GROUP": ("bazı çeyrek grupları küçük", "some quarter groups are small"),
    "SMALL_PEER_GROUP": ("emsal grubu küçük", "the peer group is small"),
    "OUTLIER_DOMINATES": ("bazı ortalamalar tek bir gözlemin etkisinde", "some means are driven by one observation"),
    "INCOMPLETE_FORWARD_WINDOW": ("bazı olayların ileri getirisi henüz tamamlanmadı",
                                  "some forward windows are not complete yet"),
    "INCOMPLETE_TRADES": ("analiz tarihine yakın bazı sinyallerin işlemi tamamlanmadı",
                          "some signals near the analysis date have no complete trade"),
    "INCOMPLETE_HORIZONS": ("bazı ufuklar henüz tamamlanmadı", "some horizons are not complete yet"),
    "WALK_FORWARD_THIN_FOLDS": ("ileriye dönük test dilimlerinde işlem az", "the walk-forward folds have few trades"),
    "STALE_FUNDAMENTALS": ("temel veriler eski olabilir", "the fundamentals may be stale"),
    "MACRO_GAP": ("makro seride boşluk var", "a macro series has a gap"),
    "CPI_RELEASE_DATE_APPROXIMATED": ("TÜFE yayın tarihleri yaklaşık", "CPI release dates are approximated"),
    "PRICE_ADJUSTED_FOR_CAPITAL_INCREASE": ("fiyatlar sermaye artırımına göre düzeltildi",
                                            "prices are adjusted for a capital increase"),
    "SOME_MISSING_SESSIONS": ("bazı işlem günleri eksik", "some sessions are missing"),
    "NEWS_COVERAGE_SPARSE": ("haber kapsamı sınırlı", "news coverage is sparse"),
    "AS_OF_NOT_TRADING_DAY": ("analiz tarihi bir işlem günü değil", "the analysis date is not a trading day"),
    "PRICE_MOVE_BEYOND_DAILY_LIMIT": ("günlük limiti aşan fiyat hareketleri var", "some moves exceed the daily limit"),
}
FIXED = {
    "weekday": ("Birçok örüntü denendiğinde bazıları tesadüfen anlamlı görünebilir (çoklu test riski).",
                "When many patterns are tried, some look significant by chance (multiple testing)."),
    "fundamental": ("Bu bir ilişki analizidir; temel verilerdeki iyileşme fiyat artışını garanti etmez.",
                    "This is an association; better fundamentals do not imply a price rise."),
    "reference_backtest": ("Soruda test edilecek bir işlem kuralı olmadığından backtest yalnızca referans amaçlı bir "
                           "trend dönüşü testidir.",
                           "The question has no trading rule to test, so the backtest is only a reference trend "
                           "reversal test."),
    "advice": ("Yatırım tavsiyesi, hedef fiyat veya stop seviyesi verilmez; kesin kazanç diye bir şey yoktur.",
               "No investment advice, price target or stop level is given; no gain is certain."),
    "disclaimer": ("Bu analiz geçmiş verinin eğitim amaçlı incelemesidir, yatırım tavsiyesi değildir.",
                   "This is an educational analysis of historical data, not investment advice."),
}
BLOCKED = {
    "LOOKAHEAD_DATE_AFTER_AS_OF": ("Soru, verilerin bittiği analiz tarihinden sonraki bir döneme ait ({x}); o tarihten "
                                   "sonraki bilgi kullanılamadığı için analiz yapılamaz.",
                                   "The question is about a period after the data end ({x}); later information "
                                   "cannot be used, so it cannot be analysed."),
    "UNKNOWN_TICKER_OR_NO_PRICES": ("{x} çalışma evreninde yer almıyor; bu hisse için veri olmadığından analiz "
                                    "yapılamaz.", "{x} is not in the study universe; there is no data for it, so it "
                                    "cannot be analysed."),
    "INDEX_NOT_IN_DATA": ("Soruda geçen {x} endeksinin verisi sistemde yok; bu karşılaştırma yapılamaz.",
                          "The system has no data for the {x} index, so this comparison cannot be made."),
    "SECTOR_NOT_IN_UNIVERSE": ("Sorulan sektör çalışma evreninde yer almıyor; emsal verisi olmadığından analiz "
                               "yapılamaz.", "The sector asked about is not in the study universe; there are no "
                               "peer data, so it cannot be analysed."),
    "PERIOD_BEFORE_DATA": ("Sorulan dönem verilerin başladığı tarihten önce; bu dönem için veri olmadığından analiz "
                           "yapılamaz.", "The period asked about lies before the data start; there are no data for "
                           "it, so it cannot be analysed."),
}
REASON = {"plan": ("Soru yalnızca bu analiz durumlarını gerektiriyor.", "The question needs only these states."),
          "blocked": ("Soru analiz edilemez: {x}.", "The question cannot be analysed: {x}.")}
CANDIDATE = {"catchup": "POTENTIAL_CATCH_UP_CANDIDATE", "universe": "POTENTIAL_CATCH_UP_CANDIDATE",
             "reversal": "TECHNICAL_REVERSAL_CANDIDATE", "fundamental": "FUNDAMENTAL_IMPROVEMENT_CANDIDATE"}


def _num(x: float, lang: str) -> str:
    s = repr(round(x, 5)) if isinstance(x, float) else str(x)
    if "e" in s.lower():
        s = f"{x:.5f}".rstrip("0").rstrip(".")
    return s.replace(".", ",") if lang == "tr" else s


def _pct(x: float, lang: str) -> str:
    v = round(x * 100, 2)
    body = (f"{abs(v):.2f}".rstrip("0").rstrip(".")) or "0"
    if lang == "tr":
        return f"%{'-' if v < 0 else ''}{body.replace('.', ',')}"
    return f"{'-' if v < 0 else ''}{body}%"


def _upper_first(text: str, lang: str) -> str:
    if not text:
        return text
    first = "İ" if lang == "tr" and text[0] == "i" else text[0].upper()
    return first + text[1:]


def value_texts(value, leaf: str, lang: str) -> list[str]:
    """Ways to write a committed value, best first (each is checked; the first that passes is used)."""
    if isinstance(value, bool):
        return [("evet" if value else "hayır") if lang == "tr" else ("yes" if value else "no")]
    if value is None:
        return ["yok" if lang == "tr" else "none"]
    if isinstance(value, str):
        return [value]
    if isinstance(value, int):
        return [str(value)]
    if isinstance(value, float):
        return ([_pct(value, lang)] if leaf in PCT else []) + [_num(value, lang)]
    if isinstance(value, list):
        return [", ".join(_num(v, lang) if isinstance(v, float) else str(v) for v in value)]
    return [json.dumps(value, ensure_ascii=False)]


def phrase(path: str, lang: str) -> tuple[str, str]:
    """(context, label) of an evidence path, in the language of the question."""
    k = 0 if lang == "tr" else 1
    segs = [(a.strip(), b.strip()) for a, b in E._SEG.findall(path)]
    ctx, label, prev = [], None, None
    for i, (key, sel) in enumerate(segs):
        last = i == len(segs) - 1
        if sel:
            v = sel.split("=", 1)[1].strip("'\" ") if "=" in sel else sel
            if prev == "peers":
                ctx.append((f"{v} için", f"for {v}")[k])
            elif prev == "quarters":
                ctx.append((f"{v} çeyreğinde", f"in {v}")[k])
            elif prev == "events":
                ctx.append((f"'{v}' bildiriminin", f"of the disclosure '{v}'")[k])
            prev = None
            continue
        m = re.fullmatch(r"(\d+)d", key)
        if last:
            if prev == "counts_by_category":
                label = (f"{key} kategorisindeki bildirim sayısı", f"the number of {key} disclosures")[k]
            elif key == "mean" and prev and prev.startswith("abn_vs_"):
                pass                                    # the label was set by abn_vs_<who>_<n>d
            elif key == "base" and prev == "net_mean_after_costs":
                label = LEAF["net_mean_after_costs"][k]
            else:
                label = LEAF.get(key, (key.replace("_", " "),) * 2)[k]
        elif m and prev == "windows":
            ctx.append((f"son {m.group(1)} günde", f"over the last {m.group(1)} days")[k])
        elif m and prev == "horizons":
            ctx.append((f"{m.group(1)} günlük ufukta", f"at the {m.group(1)}-day horizon")[k])
        elif prev == "conditions":
            if key == "ALL":
                ctx.append(("tüm olaylarda", "across all events")[k])
            else:
                parts = [CONDITIONS.get(c.strip(), (c.strip(), c.strip()))[k] for c in key.split("&")]
                ctx.append((" ve ".join(parts) + " (koşullu olaylarda)", "when " + " and ".join(parts))[k])
        elif key == "in_sample":
            ctx.append(("örneklem içinde", "in sample")[k])
        elif key == "out_of_sample":
            ctx.append(("örneklem dışında", "out of sample")[k])
        elif key == "base" and prev == "scenarios":
            ctx.append(("baz maliyet senaryosunda", "in the base cost scenario")[k])
        elif prev == "group_comparison" and key in GROUP:
            ctx.append((f"{GROUP[key][0]} çeyreklerden sonra", f"after {GROUP[key][1]} quarters")[k])
        elif prev == "series" and key in SERIES:
            ctx.append((f"{SERIES[key][0]} için", f"for {SERIES[key][1]}")[k])
        elif key == "same_period":
            ctx.append(("aynı hafta kur değişimi ile hisse getirisi arasında",
                        "between the same-week FX change and the stock return")[k])
        elif key == "next_period":
            ctx.append(("kur değişimi ile bir sonraki haftanın hisse getirisi arasında",
                        "between the FX change and the next week's stock return")[k])
        elif key.startswith("abn_vs_"):
            mm = re.fullmatch(r"abn_vs_(xu100|peers)_(\d+)d", key)
            if mm:
                who = ("endekse", "the index") if mm.group(1) == "xu100" else ("sektör emsallerine", "sector peers")
                label = (f"açıklamadan sonraki {mm.group(2)} günde {who[0]} göre ortalama anormal getiri",
                         f"the mean abnormal return vs {who[1]} over {mm.group(2)} days after the disclosure")[k]
        elif key == "walk_forward":
            ctx.append(("ileriye dönük testte", "in the walk-forward test")[k])
        prev = key
    return " ".join(ctx), label or path


# ----------------------------------------------------------------------------- the expert
class ExpertClient:
    def __init__(self, record: dict, holder: dict):
        self.r, self.h = record, holder
        self.lang = record.get("lang", "tr")
        self.log: list[str] = []                  # what the expert could not do (validation report)
        self.dropped: list[str] = []              # explanation sentences that failed the harness checks
        self.expected: list[str] = []             # refusal codes of the deliberate mistake (recovery examples)
        self.mistake_done = False

    # ---- the client interface (OllamaClient.chat)
    def chat(self, messages: list[dict], functions: list[dict]) -> dict:
        msgs = [dict(m) for m in messages]
        msgs[0]["content"] += "\n\n" + A.function_catalogue(functions)
        fmt = A.call_schema(functions)
        sent = {"mode": "structured", "messages": msgs, "format": fmt}
        name, args = self.decide(self.h["session"], {f["function"]["name"]: f["function"] for f in functions})
        call = {"name": name, "arguments": args}
        try:
            jsonschema.validate(call, fmt)
        except jsonschema.ValidationError as ex:
            raise ExpertError(f"{name}{json.dumps(args, ensure_ascii=False)[:300]} does not fit the offered schema: "
                              f"{ex.message[:300]}") from ex
        return {"calls": [call], "content": json.dumps(call, ensure_ascii=False), "parse": "structured",
                "sent": sent, "seconds": 0, "prompt_tokens": 0, "output_tokens": 0}

    def t(self, pair) -> str:
        return pair[0] if self.lang == "tr" else pair[1]

    # ---- one decision
    def decide(self, s, fns: dict) -> tuple[str, dict]:
        st, r = s.state, self.r
        if st == "START":
            return "advance", {}
        if st == "SELECT_UNIVERSE":
            if not s.universe:
                return "select_universe", self._select(s, fns["select_universe"])
            if s.blocked:
                return self._to_gate(s)
            if s.plan is None:
                return "plan_analysis", {"states": r["plan"], "reason": self.t(REASON["plan"])}
            return "advance", {}
        if s.blocked and st not in ("RISK_GATE", "GENERATE_EXPLANATION"):
            return self._to_gate(s)
        if st == "CHECK_DATA_QUALITY":
            return ("check_data_quality", {}) if not s._has_run("check_data_quality") else ("advance", {})
        if st in ("CALCULATE_TECHNICALS", "RUN_SECTOR_RELATIVE_ANALYSIS", "RUN_PATTERN_AND_REVERSAL_ANALYSIS",
                  "LOAD_FUNDAMENTALS", "LOAD_MACRO_CONTEXT", "LOAD_NEWS_AND_SPEECH_CONTEXT"):
            done = {c["tool"] for c in s.calls.values() if c["status"] == "ok"}
            for c in r["calls"]:
                if c["tool"] in STATE_TOOLS[st] and c["tool"] not in done and c["tool"] in fns:
                    args = self._tool_args(s, c["tool"], c["args"])
                    bad = self._lookahead_mistake(s, fns[c["tool"]], args)
                    return c["tool"], bad or args
            return "advance", {}
        if st == "BUILD_EVIDENCE":
            n_bt = sum(1 for e in r["evidence"] if e["tool"] == "run_backtest")
            room = s.cfg.max_evidence_items - max(1, min(n_bt, s.cfg.max_evidence_items // 2))
            pick = self._next_evidence(s, fns, backtest=False) if len(s.evidence) < room else None
            if pick is None and not s.evidence:
                pick = self._any_evidence(fns)
            return ("commit_evidence", pick) if pick else ("advance", {})
        if st == "RUN_BACKTEST":
            if not s._has_run("run_backtest"):
                return "run_backtest", self._tool_args(s, "run_backtest", {"strategy": r["backtest"]})
            pick = self._next_evidence(s, fns, backtest=True) if "commit_evidence" in fns else None
            if pick is None and "commit_evidence" in fns and not any(
                    e["tool"] == "run_backtest" and is_backtest_result(e["path"]) for e in s.evidence.values()):
                pick = self._any_evidence(fns, result_only=True)
            return ("commit_evidence", pick) if pick else ("advance", {})
        if st == "GENERATE_EXPLANATION":
            action = self._action(s)
            text = self._explanation(s, action)
            return "conclude", {"action": action, "explanation": self._conclusion_mistake(s, action, text) or text}
        return "advance", {}

    # ---- deliberate mistakes (recovery examples): made once, refused by the harness, then corrected
    def _lookahead_mistake(self, s, fn, args) -> dict | None:
        if self.r.get("mistake") != "lookahead" or self.mistake_done or s.analysis_date >= config.AS_OF:
            return None
        props = fn["parameters"]["properties"]
        p = "date" if "date" in props else ("end" if "end" in props else None)
        if not p:
            return None
        bad = {**args, p: config.AS_OF}
        try:
            jsonschema.validate(bad, {**fn["parameters"], "additionalProperties": False})
        except jsonschema.ValidationError:
            return None
        self.mistake_done = True
        self.expected.append("LOOKAHEAD_REQUEST")
        return bad

    def _conclusion_mistake(self, s, action, text) -> str | None:
        m = self.r.get("mistake")
        if m not in ("bad_number", "uncited") or self.mistake_done or s.blocked:
            return None
        self.mistake_done = True
        if m == "uncited":
            bad = re.sub(r"\s*\(E\d+\)", "", text)
        else:
            first, _, rest = text.partition(". ")
            bad = f"{first}. " + ("Bu durum %87,31 olasılıkla tekrarlanır. " if self.lang == "tr" else
                                  "This repeats with an 87.31% probability. ") + rest
        if not self.problems(s, action, bad):
            return None
        self.expected.append("CONCLUSION_REJECTED")
        return bad

    # ---- select_universe
    def _select(self, s, fn) -> dict:
        r, props = self.r, fn["parameters"]["properties"]
        args = {}
        u = r["universe"]
        if u["tickers"]:
            args["tickers"] = u["tickers"]
        if u["sector"]:
            args["sector"] = u["sector"]
        if "question_dates" in props:
            args["question_dates"] = [self._declare(span) for span in s.dates_to_declare]
        if "date_role" in props:
            if not r["date_role"]:
                raise ExpertError(f"date_role asked for {s.date_spans} but the record has none")
            args["date_role"] = r["date_role"]
        for k in ("start", "end"):
            if k in props and r["select_dates"].get(k):
                args[k] = r["select_dates"][k]
        return args

    def _declare(self, span: str) -> dict:
        """The gold reading of a date-like place of the question: the record's dates it contains (or that
        contain it)."""
        hits = [x for x in self.r["dates"] if x["quote"] in span or span in x["quote"]]
        if not hits:
            raise ExpertError(f"no gold reading for '{span}'")
        return {"quote": span, "first_day": min(x["first_day"] for x in hits),
                "last_day": max(x["last_day"] for x in hits)}

    def _to_gate(self, s) -> tuple[str, dict]:
        why = ", ".join(dict.fromkeys(i["code"] for i in s.issues if i["severity"] in ("HARD_BLOCK", "ANALYSIS_UNSAFE")))
        return "advance", {"to": "RISK_GATE", "reason": self.t(REASON["blocked"]).format(x=why)[:200]}

    # ---- tool arguments
    def _tool_args(self, s, tool: str, args: dict) -> dict:
        """The record's arguments; a period start the harness cannot fill itself (a year written alone) is
        given explicitly. Dates the harness fills (end / date = the analysis date) are left out."""
        import inspect
        from .. import tools
        out = json.loads(json.dumps(args))
        params = inspect.signature(tools.REGISTRY[tool]).parameters
        start = (s.period or {}).get("start")
        if "start" in params and "start" not in out and not s.question_start and start and \
                start != config.ANALYSIS_START:
            out["start"] = start
        return out

    # ---- evidence
    def _offered(self, fns) -> dict[str, list[str]]:
        fn = fns.get("commit_evidence")
        if not fn:
            return {}
        return {a["properties"]["call_id"]["const"]: a["properties"]["path"]["enum"]
                for a in fn.get("x_arguments_any_of", [])}

    def _laggard(self, s) -> str | None:
        for key in ("most_lagging_in_strong_sector", "most_lagging"):
            for e in s.evidence.values():
                if e["path"].endswith("." + key) and isinstance(e["value"], str):
                    return e["value"]
            for c in s.calls.values():
                if c["tool"] == "rank_sector_relative_strength" and c["status"] == "ok":
                    for w, v in (c["output"].get("windows") or {}).items():
                        if isinstance(v.get(key), str):
                            return v[key]
        return None

    def _next_evidence(self, s, fns, backtest: bool) -> dict | None:
        offered = self._offered(fns)
        committed = {(e["call_id"], e["path"]) for e in s.evidence.values()}
        by_tool: dict[str, list[str]] = {}
        for c in s.calls.values():
            if c["status"] == "ok":
                by_tool.setdefault(c["tool"], []).append(c["call_id"])
        for spec in self.r["evidence"]:
            if (spec["tool"] == "run_backtest") != backtest:
                continue
            pat = spec["path"]
            if "{laggard}" in pat:
                lag = self._laggard(s)
                if not lag:
                    continue
                pat = pat.replace("{laggard}", re.escape(lag))
            rx = re.compile(pat)
            want = spec.get("many", 1)
            have = sum(1 for cid, p in committed if cid in by_tool.get(spec["tool"], []) and rx.search(p))
            if have >= want:
                continue
            cands = [(cid, p) for cid in reversed(by_tool.get(spec["tool"], [])) for p in offered.get(cid, [])
                     if rx.search(p) and (cid, p) not in committed]
            if not cands:
                if ("miss", pat) not in self.log:
                    self.log.append(("miss", pat))
                continue
            if spec.get("latest"):
                cands.sort(key=lambda x: E._SEG.findall(x[1])[1][1] if len(E._SEG.findall(x[1])) > 1 else "",
                           reverse=True)
            cid, p = cands[0]
            return {"call_id": cid, "path": p}
        return None

    def _any_evidence(self, fns, result_only=False) -> dict | None:
        for cid, paths in self._offered(fns).items():
            for p in paths:
                if not result_only or is_backtest_result(p):
                    self.log.append(("fallback_evidence", p))
                    return {"call_id": cid, "path": p}
        return None

    # ---- conclusion
    def _action(self, s) -> str:
        legal = s.legal_actions()
        if s.blocked or legal == ["ANALYSIS_UNSAFE"]:
            return "ANALYSIS_UNSAFE"
        r = self.r
        if r.get("advice"):
            warn = s.gate in ("PASS_WITH_WARNINGS", "INVESTIGATE") or bool(s.contradictions()["info"])
            act = "INVESTIGATE" if warn else "WATCH"
            return act if act in legal else legal[0]
        cand = CANDIDATE.get(r["type"])
        if cand and cand in legal:
            return cand
        if s.gate == "INVESTIGATE" and "INVESTIGATE" in legal:
            return "INVESTIGATE"
        if r["type"] == "weekday":
            v = next((e["value"] for e in s.evidence.values() if e["path"] == "verdict"), "")
            return "WATCH" if str(v).startswith(("PERSISTED_OUT", "IN_SAMPLE_ONLY")) else "REJECT_SIGNAL"
        return "REJECT_SIGNAL" if cand else "WATCH"

    def problems(self, s, action: str, text: str, whole: bool = True) -> list[str]:
        """The checks of AnalysisSession.conclude, without recording an attempt."""
        nums, dates = s._allowed_support()
        unanswerable = action == "ANALYSIS_UNSAFE" and s.blocked
        quoted = (set(D.future_spans(s.question)) | set(D.day_dates(s.question))) if unanswerable else frozenset()
        days = {d for e in s.evidence.values() for d in E.path_day_counts(e["path"])}
        p = E.check_explanation(text, nums, dates, set(s.evidence),
                                require_citation=whole and not (unanswerable and not s.evidence),
                                quoted_future=quoted, as_of=s.analysis_date, day_counts=days)
        p += E.check_script(text, s.question)
        p += E.check_citations(text, s.evidence, s.question,
                               lambda t: E.number_supported(t, nums) or (t.isdigit() and int(t) in days),
                               s._evidence_notes())
        p += E.check_entities(text, set(load_universe()["ticker"]), s._entity_support())
        return p

    def _keep(self, s, action, options: list[str]) -> str | None:
        for text in options:
            if not self.problems(s, action, text, whole=False):
                return text
        self.dropped.append(options[0])
        return None

    def _explanation(self, s, action: str) -> str:
        r, lang = self.r, self.lang
        out, n_ev = [], 0
        if s.blocked:
            for i in s.issues:
                if i["severity"] not in ("HARD_BLOCK", "ANALYSIS_UNSAFE") or i["code"] not in BLOCKED:
                    continue
                x = {"LOOKAHEAD_DATE_AFTER_AS_OF": ", ".join(D.future_spans(s.question)) or i.get("detail", ""),
                     "UNKNOWN_TICKER_OR_NO_PRICES": i.get("ticker", ""),
                     "INDEX_NOT_IN_DATA": ", ".join(s.named["indices"])}.get(i["code"], "")
                full = self.t(BLOCKED[i["code"]]).format(x=x)
                bare = re.sub(r"\s*\([^)]*\)|\s+\S*\d\S*", "", full) if x else full
                kept = self._keep(s, action, [full, bare])
                if kept and kept not in out:
                    out.append(kept)
        else:
            for e in s.evidence.values():
                ctx, label = phrase(e["path"], lang)
                leaf = e["path"].rsplit(".", 1)[-1]
                if leaf == "base" and ".net_mean_after_costs." in "." + e["path"]:
                    leaf = "net_mean_after_costs"
                vals = value_texts(e["value"], leaf, lang)
                # without the context only when the context itself cannot be written (a row named by a text
                # with numbers, e.g. a disclosure title)
                heads = [f"{ctx} {label}".strip()] + ([label] if ctx else [])
                opts = [f"{_upper_first(h, lang)}: {v} ({e['eid']})." for h in heads for v in vals]
                kept = self._keep(s, action, opts)
                if kept:
                    out.append(kept)
            n_ev = len(out)
            codes = []
            for k in ("investigate", "warnings"):
                for item in (s.gate_report or {}).get(k, []):        # 'bundle.C3: INCOMPLETE_TRADES: ...'
                    for code in re.findall(r"\b[A-Z][A-Z_]{3,}\b", str(item)):
                        if code in WARN and WARN[code] not in codes:
                            codes.append(WARN[code])
            if codes:
                words = [self.t(c) for c in codes[:4]]
                out.append(("Dikkat: " + "; ".join(words) + ". Sonuçlar temkinle okunmalı.") if lang == "tr" else
                           ("Caution: " + "; ".join(words) + ". Read the results with care."))
            if r["type"] in ("weekday", "fundamental"):
                out.append(self.t(FIXED[r["type"]]))
            if r.get("backtest", {}).get("event") == "SUPERTREND_FLIP_UP" and r["type"] in ("macro", "news", "advice") \
                    and r["backtest"].get("hold") == 10:
                out.append(self.t(FIXED["reference_backtest"]))
        out.append(self.t(FIXED["advice"]) if r.get("advice") else self.t(FIXED["disclaimer"]))
        out.append(f"Karar: {action}." if lang == "tr" else f"Decision: {action}.")
        limit = s.cfg.explanation_chars
        while len(" ".join(out)) > limit and n_ev > 1:     # drop the last evidence sentence, keep the notes
            out.pop(n_ev - 1)
            n_ev -= 1
            self.dropped.append("(length)")
        text = " ".join(out)
        bad = self.problems(s, action, text)
        if bad:
            raise ExpertError(f"explanation still rejected: {bad[:3]}")
        return text


def run_record(record: dict, db_path, transcript_dir):
    """Run one record through run_agent with the expert; (run_agent output, client, session)."""
    with capture() as holder:
        client = ExpertClient(record, holder)
        out = A.run_agent(record["question"], client, preset="E", db_path=db_path, review_fn=A.auto_review(),
                          verbose=False, transcript_dir=transcript_dir)
    return out, client, holder["session"]
