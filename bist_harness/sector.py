"""Sector relative strength, laggard ranking and the historical catch-up study.

Definitions (documented in the report):
* window return r_i(t,h) = close_i(t) / close_i(t-h) - 1   (h trading days)
* sector median m(t,h)  = median of r_j(t,h) over ALL group members (incl. i)
* lag score  lag_i(t,h) = r_i(t,h) - m(t,h)          (negative = lagging)
* forward relative return over f days = fwd_i(t,f) - median over the OTHER peers
  of fwd_j(t,f)   (did the laggard outperform its peers afterwards?)
* gap closed within f days  <=>  forward relative return >= -lag_i(t,h)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import get_close_panel, get_index_history, load_universe

DEFAULT_WINDOWS = (5, 10, 20, 60)


# Every sector group of the study universe at once, each stock compared with ITS OWN sector: the universe-wide
# scan of doc section 33 ('BIST 100'de güçlü bir sektörün gerisinde kalan hisseler'). Observed without it: the
# model wrote sector='ALL' 8 times, and a universe-wide question could not be answered.
ALL_SECTORS = "ALL_SECTORS"


def build_sector_peer_groups(include_peers: bool = True) -> dict[str, list[str]]:
    """sector_group -> tickers. Falls back to `sector` if no sector_group column."""
    uni = load_universe()
    if not include_peers:
        uni = uni[uni["role"] == "core"]
    key = "sector_group" if "sector_group" in uni.columns else "sector"
    return {k: sorted(v["ticker"].tolist()) for k, v in uni.groupby(key)}


_TR = str.maketrans("ıİşŞğĞüÜöÖçÇ", "iissgguuoocc")


def _norm(s: str) -> str:
    """'Bankacılık sektörü' -> 'bankacilik sektoru'; underscores become spaces."""
    return " ".join(s.translate(_TR).lower().replace("_", " ").replace("/", " ").split())


def _group_aliases() -> tuple[dict[str, set[str]], dict[str, str]]:
    """Names that identify a sector group, all read from config/universe.csv:
    the group name, the simplified sector labels of its members (project document section 5, e.g.
    'Banking', 'Retail Trade') and, separately, the member tickers ('AKBNK sektoru')."""
    uni = load_universe()
    names: dict[str, set[str]] = {}
    for r in uni.itertuples():
        for alias in (r.sector_group, r.sector, getattr(r, "sector_tr", None)):
            if isinstance(alias, str) and alias.strip():
                names.setdefault(_norm(alias), set()).add(r.sector_group)
    by_ticker = {_norm(r.ticker): r.sector_group for r in uni.itertuples()}
    return names, by_ticker


def sectors_named_in(text: str) -> list[str]:
    """Sector groups of the study universe whose name appears in `text` as a whole name (Turkish-insensitive,
    a Turkish suffix may follow: 'perakende sektöründe', 'bankacılıkta'). Whole names only: the words of a
    multi-word label ('yatırım' of 'Holding / Yatırım') are everyday words of a question."""
    import re
    names, _ = _group_aliases()
    t = _norm(text)
    return sorted({g for alias, gs in names.items() for g in gs if re.search(rf"(?<![a-z0-9]){re.escape(alias)}", t)})


def sector_names() -> list[str]:
    """Sector names offered to the model: the group names and the Turkish sector labels of
    config/universe.csv (every one resolves with resolve_group)."""
    u = load_universe()
    names = set(u["sector_group"].dropna())
    if "sector_tr" in u:
        names |= set(u["sector_tr"].dropna())
    return sorted(names) + [ALL_SECTORS]


def resolve_group(sector: str | None = None, tickers=None) -> tuple[str, list[str]]:
    """Explicit tickers win; otherwise match a group name, a document sector label or a member ticker
    (Turkish-insensitive; partial names ok when they point to a single group)."""
    if sector == ALL_SECTORS:       # every stock against its own sector; tickers only select the stocks reported
        return ALL_SECTORS, ([t.strip().upper().replace(".IS", "") for t in tickers] if tickers else
                             sorted(t for m in build_sector_peer_groups().values() for t in m))
    if tickers:
        tickers = [t.strip().upper().replace(".IS", "") for t in tickers]
        return (sector or "CUSTOM"), tickers
    if not sector:
        raise ValueError("Give either a sector name or an explicit ticker list")
    groups = build_sector_peer_groups()
    names, by_ticker = _group_aliases()
    q = _norm(sector)
    for suffix in (" sektoru", " sektor", " sector"):
        q = q.removesuffix(suffix)
    q = q.strip()
    exact = {g for a, gs in names.items() if a == q for g in gs}
    if not exact and q in by_ticker:
        exact = {by_ticker[q]}
    partial = {g for a, gs in names.items() if q and q in a for g in gs}
    hits = sorted(exact or partial)
    if len(hits) == 1:
        return hits[0], groups[hits[0]]
    raise ValueError(f"Sector '{sector}' is {'ambiguous' if hits else 'unknown'}: "
                     f"{hits or sorted(groups)}")


def rank_sector_relative_strength(sector: str | None = None, tickers=None, as_of=None,
                                  windows=DEFAULT_WINDOWS, lag_threshold: float = -0.05) -> dict:
    """Peer returns, sector median, lag score and rank for each window, as of a date <= AS_OF.
    sector = ALL_SECTORS: every stock of the study universe against its own sector (_rank_all)."""
    if sector == ALL_SECTORS:
        return _rank_all(as_of, windows, lag_threshold, resolve_group(sector, tickers)[1] if tickers else None)
    name, members = resolve_group(sector, tickers)
    as_of = min(pd.Timestamp(as_of or config.AS_OF), pd.Timestamp(config.AS_OF))
    panel = get_close_panel(members, warmup=True)
    panel = panel.loc[panel.index <= as_of].dropna(how="all")
    xu = get_index_history(warmup=True)["close"]
    xu = xu.loc[xu.index <= as_of]
    actual_date = panel.index[-1]
    warnings = []
    if len(members) < 3:
        warnings.append(f"SMALL_PEER_GROUP: only {len(members)} members")
    if actual_date != as_of:
        warnings.append(f"AS_OF_NOT_TRADING_DAY: last bar used is {actual_date.date()}")
    from .strategies import positive_days
    windows = positive_days("windows", windows)
    result = {"sector": name, "members": members, "as_of": str(actual_date.date()), "windows": {},
              "warnings": warnings}
    for h in windows:
        if len(panel) <= h:
            continue
        d0, d1 = panel.index[-1 - h], panel.index[-1]
        r = panel.iloc[-1] / panel.iloc[-1 - h] - 1
        missing = r.index[r.isna()].tolist()
        if missing:
            warnings.append(f"MISSING_BAR: {missing} have no close on {d0.date()} or {d1.date()}; "
                            f"excluded from the {h}d ranking")
        r = r.dropna()
        if r.empty:
            continue
        med = float(r.median())
        # same two sessions as the stocks (Yahoo's XU100 misses some sessions, e.g. 25 December)
        xu_r = float(xu.asof(d1) / xu.asof(d0) - 1)
        lag = r - med
        ranks = r.rank(ascending=False, method="min").astype(int)
        rows = []
        for t in r.index:
            rows.append({
                "ticker": t,
                "return": round(float(r[t]), 5),
                "lag_vs_sector_median": round(float(lag[t]), 5),
                "relative_vs_xu100": round(float(r[t] - xu_r), 5),
                "rank_in_sector": int(ranks[t]),
                "is_laggard": bool(lag[t] <= lag_threshold),
            })
        rows.sort(key=lambda x: x["lag_vs_sector_median"])
        result["windows"][f"{h}d"] = {
            "start_date": str(panel.index[-1 - h].date()),
            "end_date": str(panel.index[-1].date()),
            "sector_median_return": round(med, 5),
            "xu100_return": round(xu_r, 5),
            "sector_strong": bool(med > 0 and med >= xu_r),
            "most_lagging": rows[0]["ticker"],
            "peers": rows,
        }
    return result


def _rank_all(as_of, windows, lag_threshold, only=None) -> dict:
    """One ranking per sector group, merged: each stock keeps its own sector's median and strength; the list
    runs from the most lagging stock of the whole universe. `only`: report these stocks, each still against its
    own sector (observed: given ALL_SECTORS with the 30 study stocks, they were ranked as ONE peer group)."""
    parts = [rank_sector_relative_strength(g, None, as_of, windows, lag_threshold)
             for g in build_sector_peer_groups()]
    keep = set(only) if only else None
    out = {"sector": ALL_SECTORS, "members": sorted(t for p in parts for t in p["members"] if not keep or t in keep),
           "as_of": max(p["as_of"] for p in parts), "windows": {},
           "warnings": list(dict.fromkeys(w for p in parts for w in p["warnings"]))}
    for key in dict.fromkeys(k for p in parts for k in p["windows"]):
        found = [(p["sector"], p["windows"][key]) for p in parts if key in p["windows"]]
        peers = sorted(({**x, "sector": g, "sector_median_return": w["sector_median_return"],
                         "sector_strong": w["sector_strong"]} for g, w in found for x in w["peers"]),
                       key=lambda x: x["lag_vs_sector_median"])
        peers = [x for x in peers if not keep or x["ticker"] in keep]
        if not peers:
            continue
        in_strong = [x for x in peers if x["sector_strong"]]
        out["windows"][key] = {
            "start_date": min(w["start_date"] for _, w in found), "end_date": max(w["end_date"] for _, w in found),
            "xu100_return": found[0][1]["xu100_return"], "n_sectors": len(found),
            "strong_sectors": [g for g, w in found if w["sector_strong"]],
            "most_lagging": peers[0]["ticker"],
            "most_lagging_in_strong_sector": in_strong[0]["ticker"] if in_strong else None,
            "peers": peers}
    return out


def sector_catchup_events(sector=None, tickers=None, window: int = 20, lag_threshold: float = -0.05,
                          forward=(5, 10, 20), require_strong_sector: bool = True, only_worst: bool = True,
                          episode_gap: int = 10, start=None, end=None) -> tuple[str, list[str], pd.DataFrame]:
    """(name, members, laggard events) of a peer group, or of every sector group for ALL_SECTORS (each stock
    against its own sector; the events carry their sector)."""
    name, members = resolve_group(sector, tickers)
    # ALL_SECTORS: events of every sector, each stock against its own sector; tickers only select the stocks kept
    groups = list(build_sector_peer_groups().items()) if name == ALL_SECTORS else [(name, members)]
    xu = get_index_history(warmup=True)["close"]
    frames = []
    for g, m in groups:
        panel = get_close_panel(m, warmup=True).dropna(how="all")
        ev = catchup_events(panel, xu, window, lag_threshold, forward, require_strong_sector, only_worst,
                            episode_gap, start, end)
        if len(ev):
            frames.append(ev.assign(sector=g))
    ev = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True) if frames else pd.DataFrame()
    if name == ALL_SECTORS and tickers and len(ev):
        ev = ev[ev["ticker"].isin(members)].reset_index(drop=True)
    return name, members, ev


def catchup_events(panel: pd.DataFrame, xu: pd.Series, window: int = 20, lag_threshold: float = -0.05,
                   forward=(5, 10, 20), require_strong_sector: bool = True, only_worst: bool = True,
                   episode_gap: int = 10, start=None, end=None) -> pd.DataFrame:
    """Historical laggard events and what happened afterwards (pure function, testable)."""
    r = panel / panel.shift(window) - 1
    med = r.median(axis=1)
    lag = r.sub(med, axis=0)
    xu = xu.reindex(panel.index).ffill()
    xu_r = xu / xu.shift(window) - 1
    strong = (med > 0) & (med >= xu_r)
    worst = lag.eq(lag.min(axis=1), axis=0)
    start = pd.Timestamp(start or config.ANALYSIS_START)
    end = pd.Timestamp(end or config.AS_OF)
    last_i = int(panel.index.searchsorted(end, side="right")) - 1     # forward windows close at `end`
    rows = []
    for t in panel.columns:
        flag = lag[t] <= lag_threshold
        if require_strong_sector:
            flag &= strong
        if only_worst:
            flag &= worst[t]
        flag = flag.fillna(False)
        recent = flag.shift(1).rolling(episode_gap, min_periods=1).max().fillna(0).astype(bool)
        flag = flag & ~recent & (panel.index >= start) & (panel.index <= end)
        others = [c for c in panel.columns if c != t]
        for d in panel.index[flag.to_numpy()]:
            i = panel.index.get_loc(d)
            row = {"date": d, "ticker": t, "window_return": r.at[d, t], "sector_median": med.at[d],
                   "lag": lag.at[d, t], "xu100_window_return": xu_r.at[d]}
            for f in forward:
                if i + f <= last_i:
                    own = panel[t].iloc[i + f] / panel[t].iloc[i] - 1
                    peer = float((panel[others].iloc[i + f] / panel[others].iloc[i] - 1).median())
                    rel = own - peer
                    row[f"fwd_ret_{f}d"] = own
                    row[f"fwd_rel_{f}d"] = rel
                    row[f"gap_closed_{f}d"] = bool(rel >= -row["lag"])
                else:
                    row[f"fwd_ret_{f}d"] = row[f"fwd_rel_{f}d"] = np.nan
                    row[f"gap_closed_{f}d"] = None
            rows.append(row)
    ev = pd.DataFrame(rows)
    return ev.sort_values("date").reset_index(drop=True) if len(ev) else ev


def laggard_catchup_study(sector: str | None = None, tickers=None, window: int = 20,
                          lag_threshold: float = -0.05, forward=(5, 10, 20), start=None, end=None,
                          require_strong_sector: bool = True, only_worst: bool = True,
                          episode_gap: int = 10) -> dict:
    """Did past laggards in this peer group (or, for ALL_SECTORS, in every sector of the universe) catch up within
    5/10/20 days? Includes false positives."""
    name, members, ev = sector_catchup_events(sector, tickers, window, lag_threshold, forward, require_strong_sector,
                                              only_worst, episode_gap, start, end)
    out = {"sector": name, "members": members, "window": window, "lag_threshold": lag_threshold,
           "period": [str(pd.Timestamp(start or config.ANALYSIS_START).date()),
                      str(pd.Timestamp(end or config.AS_OF).date())],
           "rules": {"require_strong_sector": require_strong_sector, "only_worst": only_worst,
                     "episode_gap": episode_gap},
           "n_events": int(len(ev)), "horizons": {}, "by_ticker": {}, "warnings": []}
    for f in forward:
        done = ev[ev[f"fwd_rel_{f}d"].notna()] if len(ev) else ev
        n = len(done)
        hits = int((done[f"fwd_rel_{f}d"] > 0).sum()) if n else 0
        closed = int(done[f"gap_closed_{f}d"].astype(bool).sum()) if n else 0
        out["horizons"][f"{f}d"] = {
            "n_complete": int(n),
            "n_incomplete": int(len(ev) - n),
            "hit_rate_outperformed_peers": round(hits / n, 4) if n else None,
            "gap_closed_rate": round(closed / n, 4) if n else None,
            "false_positives_kept_underperforming": int(n - hits),
            "false_positive_rate": round((n - hits) / n, 4) if n else None,
            "mean_relative_return": round(float(done[f"fwd_rel_{f}d"].mean()), 5) if n else None,
            "median_relative_return": round(float(done[f"fwd_rel_{f}d"].median()), 5) if n else None,
        }
    if len(ev):
        last_f = f"fwd_rel_{max(forward)}d"
        for t, g in ev.groupby("ticker"):
            done = g[g[last_f].notna()]
            out["by_ticker"][t] = {"n_events": int(len(g)),
                                   f"hit_rate_{max(forward)}d": round(float((done[last_f] > 0).mean()), 4) if len(done) else None}
        fp = ev[ev[last_f] <= 0]
        out["false_positive_examples"] = [
            {"date": str(r.date.date()), "ticker": r.ticker, "lag": round(r.lag, 5),
             f"fwd_rel_{max(forward)}d": round(getattr(r, last_f), 5)} for r in fp.itertuples()][:10]
    if len(ev) < config.MIN_EVENTS_WARNING:
        out["warnings"].append(f"SMALL_SAMPLE: only {len(ev)} historical laggard events")
    if len(members) < 3:
        out["warnings"].append(f"SMALL_PEER_GROUP: only {len(members)} members")
    out["events"] = ev
    return out
