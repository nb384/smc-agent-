"""Nacht-Backtest: in der signalfreien Zeit (z. B. 22–6 Uhr) testet der Bot vergangene Tage
Kerze für Kerze mit genau derselben Strategie wie live und speichert die Ergebnisse als
Lern-Trades (history mit "bt": true). So lernt er viel schneller als nur aus Live-Trades.

Ablauf pro Einheit: 1 Tag × 1 Coin × 1 Timeframe. Der Bot arbeitet sich Tag für Tag in die
Vergangenheit (bis backtest.max_days), immer der Coin/Timeframe, der am wenigsten weit ist.
Live-Zeitraum wird nicht doppelt getestet: der Backtest beginnt vor dem ersten Live-Trade.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import learner
from data import fetch_range
from strategy import analyze
from tracker import _TF_MIN

WIN = 300  # gleiche Fensterlänge wie live (300 Kerzen)


def _key(sym, tf):
    return f"{sym}|{tf['ltf']}"


def _start_cursor(state) -> str:
    """Erster Backtest-Tag endet dort, wo die Live-Trades beginnen (keine Doppelzählung)."""
    live = [h["closed"] for h in state.get("history", []) if not h.get("bt")]
    first = min(live) if live else datetime.now(timezone.utc).isoformat()
    day = pd.Timestamp(first).floor("D")
    return day.isoformat()


def check_reset(state: dict, cfg: dict) -> bool:
    """Neue Strategie-Version (backtest.version in config.yaml)? Dann alte Backtest-Trades löschen und
    von vorn testen – sonst lernt der Bot aus Trades mit alten Regeln."""
    ver = cfg.get("backtest", {}).get("version", 1)
    bt = state.setdefault("bt", {})
    if bt.get("version", 1) == ver:
        return False
    state["history"] = [h for h in state.get("history", []) if not h.get("bt")]
    state["bt"] = {"version": ver}
    state["bt_night"] = {}
    print(f"🔬 Backtest zurückgesetzt (Version {ver}) – testet mit den neuen Regeln von vorn.")
    return True


def next_unit(state: dict, cfg: dict):
    """Nächste Einheit (Coin, Timeframe) – die, die am wenigsten weit zurück ist."""
    check_reset(state, cfg)
    bt = state.setdefault("bt", {})
    cur, done = bt.setdefault("cursor", {}), bt.setdefault("days", {})
    max_days = cfg.get("backtest", {}).get("max_days", 90)
    tfs = cfg.get("timeframes") or [{"ltf": cfg["ltf"], "htf": cfg["htf"]}]
    best = None
    for sym in cfg["symbols"]:
        for tf in tfs:
            k = _key(sym, tf)
            cur.setdefault(k, _start_cursor(state))
            if done.get(k, 0) >= max_days:
                continue
            if best is None or cur[k] > cur[_key(*best)]:
                best = (sym, tf)
    return best


def _simulate(s, df, i, cfg):
    """Trade ab Kerze i verfolgen – gleiche Regeln wie tracker.py. -> (ergebnis, r, end_i, p)"""
    t_cfg = cfg.get("tracking", {})
    long = s.direction == "LONG"
    tps = [t for t in (s.tp1, s.tp2, s.tp3) if t]
    p = {"entry": s.entry, "sl": s.sl, "tps": tps, "hits": 0, "features": s.features}
    sg = 1 if long else -1
    E, S, T = sg * s.entry, sg * s.sl, [sg * t for t in tps]
    stage = "wait" if s.status == "LIMIT" else "active"
    be, be_on = False, t_cfg.get("breakeven_after_tp1", True)
    max_age = t_cfg.get("max_age_bars", 100)
    end = min(len(df), i + cfg.get("backtest", {}).get("forward_bars", 1000))
    hi_a = (df["high"].values if long else -df["low"].values)
    lo_a = (df["low"].values if long else -df["high"].values)
    M = sg * (s.miss_level or tps[0])
    for j in range(i, end):
        hi, lo = hi_a[j], lo_a[j]
        if stage == "wait":
            if hi >= M:
                return "missed", 0.0, j, p
            if j - i >= max_age:
                return "expired", 0.0, j, p
            if lo <= E:
                stage = "active"
                if lo <= S:
                    return "loss", -1.0, j, p
            continue
        stop = E if be else S
        if lo <= stop:
            return ("win", learner.realized_r(p), j, p) if be else ("loss", -1.0, j, p)
        while p["hits"] < len(T) and hi >= T[p["hits"]]:
            p["hits"] += 1
            if p["hits"] == 1 and be_on:
                be = True
        if p["hits"] == len(T):
            return "win", learner.realized_r(p), j, p
    return "open", 0.0, end, p


def run_unit(state: dict, cfg: dict, sym: str, tf: dict) -> dict:
    """Einen Tag für Coin/Timeframe backtesten und die Trades als Lern-Daten speichern."""
    bt = state["bt"]
    k = _key(sym, tf)
    day_end = pd.Timestamp(bt["cursor"][k])
    day_start = day_end - pd.Timedelta(days=1)
    lm, hm = _TF_MIN[tf["ltf"]], _TF_MIN[tf["htf"]]
    now = pd.Timestamp.now(tz="UTC")
    fwd = cfg.get("backtest", {}).get("forward_bars", 1000)
    ltf = fetch_range(sym, tf["ltf"], day_start - pd.Timedelta(minutes=lm * WIN),
                      min(day_end + pd.Timedelta(minutes=lm * fwd), now - pd.Timedelta(minutes=lm)))
    htf = fetch_range(sym, tf["htf"], day_start - pd.Timedelta(minutes=hm * WIN), day_end)
    h_close = (htf["time"] + pd.Timedelta(minutes=hm)).values
    times = ltf["time"].values
    res = {"trades": 0, "wins": 0, "r": 0.0, "missed": 0, "signals": 0}
    seen, running = set(), []
    first = max(WIN, int(np.searchsorted(times, day_start.to_datetime64())))
    last = int(np.searchsorted(times, day_end.to_datetime64()))
    for i in range(first, last):
        now_i = times[i]                      # "Jetzt" = Beginn von Kerze i, Fenster = 300 abgeschlossene Kerzen davor
        hn = int(np.searchsorted(h_close, now_i, side="right"))
        if hn < 100:
            continue
        hwin = htf.iloc[max(0, hn - WIN):hn].reset_index(drop=True)
        win = ltf.iloc[i - WIN:i].reset_index(drop=True)
        for s in analyze(sym, win, hwin, cfg, tf):
            if s.key in seen:
                continue
            seen.add(s.key)
            risk = abs(s.entry - s.sl)
            long = s.direction == "LONG"
            if any(e_i > i and l == long and abs(e - s.entry) <= risk for l, e, e_i in running):
                continue  # gleiche Zone läuft schon (wie live)
            res["signals"] += 1
            outcome, r, end_i, p = _simulate(s, ltf, i, cfg)
            running.append((long, s.entry, end_i))
            if outcome in ("win", "loss"):
                closed = pd.Timestamp(times[min(end_i, len(times) - 1)]).tz_localize("UTC").isoformat()
                learner.record(state, p, outcome, r, cfg, closed=closed, bt=True)
                res["trades"] += 1
                res["wins"] += outcome == "win"
                res["r"] += r
            elif outcome in ("missed", "expired"):
                res["missed"] += 1
    bt["cursor"][k] = day_start.isoformat()
    bt["days"][k] = bt["days"].get(k, 0) + 1
    night = state.get("bt_night") or {}
    for f in ("units", "trades", "wins", "r", "signals"):
        night.setdefault(f, 0)
    state["bt_night"] = night
    night["units"] += 1
    for f in ("trades", "wins", "r", "signals"):
        night[f] += res[f]
    print(f"🔬 Backtest {sym} {tf['ltf']} {day_start:%d.%m.%Y}: {res['signals']} Signale, "
          f"{res['trades']} Trades, {res['wins']} Gewinner, {res['r']:+.1f} R")
    return res


def night_summary(state: dict, cfg: dict) -> str | None:
    """Morgen-Nachricht: was hat der Backtest in der Nacht ergeben?"""
    n = state.get("bt_night")
    if not n or not n.get("units"):
        return None
    allbt = [h for h in state.get("history", []) if h.get("bt")]
    w = sum(h["outcome"] == "win" for h in allbt)
    rs = sum(h["r"] for h in allbt)
    days = state.get("bt", {}).get("days", {})
    lines = ["🌙 <b>Nacht-Backtest</b>",
             f"Getestet: {n['units']} Tag(e) × Coin/Timeframe",
             f"Trades: <b>{n['trades']}</b> · Gewinner: {n['wins']}"
             + (f" ({n['wins'] / n['trades'] * 100:.0f} %)" if n["trades"] else "")
             + f" · Ergebnis: <b>{n['r']:+.1f} R</b>"]
    if allbt:
        lines.append(f"📚 Backtest gesamt: {len(allbt)} Trades · {w / len(allbt) * 100:.0f} % · {rs:+.1f} R")
    if days:
        lines.append("Zurück getestet: " + " · ".join(f"{k.replace('USDT', '')} {v} T." for k, v in sorted(days.items())))
    lines.append("<i>Die Ergebnisse fließen ins Lernen ein. Ab 6 Uhr kommen wieder Setups.</i>")
    return "\n".join(lines)
