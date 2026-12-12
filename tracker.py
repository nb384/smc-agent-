"""Trade-Verfolgung: meldet, wenn der Kurs sich der Zone nähert, der Entry erreicht wird
und ob danach TP1 / TP2 / TP3 oder der SL gekommen ist.

Offene Signale liegen in state["open"]. Bei jedem Scan werden die Kerzen seit der letzten
Prüfung der Reihe nach durchgegangen (bevorzugt 1m-Kerzen = genaueste Reihenfolge).
Trifft eine Kerze SL und TP gleichzeitig, wird vorsichtig der SL gewertet.
"""
from datetime import datetime, timedelta, timezone

import pandas as pd

import learner
import stats
from notifier import _fmt

_TF_MIN = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "1d": 1440}


def register(state: dict, sig, last_close: float, msg_id, cfg: dict):
    """Neues Signal zur Verfolgung anmelden."""
    t_cfg = cfg.get("tracking", {})
    if not t_cfg.get("enabled", True):
        return
    risk = abs(sig.entry - sig.sl)
    near_dist = t_cfg.get("approach_risk_mult", 1.0) * risk
    long = sig.direction == "LONG"
    touched = sig.status != "LIMIT"
    state.setdefault("open", {})[sig.key] = {
        "symbol": sig.symbol, "long": long, "ltf": sig.ltf,
        "entry": float(sig.entry), "sl": float(sig.sl),
        "tps": [float(t) for t in (sig.tp1, sig.tp2, getattr(sig, "tp3", None)) if t],
        "miss": float(getattr(sig, "miss_level", None) or sig.tp1),
        "stage": "active" if touched else "wait",
        # war der Kurs beim Signal schon nah an der Zone, ist das Signal selbst die Vorwarnung
        "near_sent": bool(touched or abs(last_close - sig.entry) <= near_dist),
        "hits": 0, "be": False, "msg_id": msg_id, "features": getattr(sig, "features", {}),
        "created": datetime.now(timezone.utc).isoformat(),
        "last_ts": None,
    }


def _r(p: dict, price: float) -> float:
    risk = abs(p["entry"] - p["sl"])
    return ((price - p["entry"]) if p["long"] else (p["entry"] - price)) / risk


def _head(p: dict) -> str:
    return f"<b>{p['symbol']}</b> {'🟢 LONG' if p['long'] else '🔴 SHORT'} ({p['ltf']})"


def update(state: dict, symbol: str, cache: dict, fetch, cfg: dict, notifier):
    """Alle offenen Trades dieses Coins prüfen. cache = bereits geladene Kerzen je Timeframe."""
    t_cfg = cfg.get("tracking", {})
    open_ = state.get("open", {})
    mine = {k: p for k, p in open_.items() if p["symbol"] == symbol}
    if not mine:
        return
    # Immer mit 1m-Kerzen verfolgen: Entry, TP, SL und "verpasst" genau und ohne Verzögerung.
    # Nur wenn 1m nicht ladbar ist, auf den kleinsten schon geladenen Timeframe (max. 15m) ausweichen.
    if "1m" not in cache:
        try:
            cache["1m"] = fetch(cfg["exchange"], symbol, "1m", 300)
        except Exception as e:
            print(f"[{symbol}] 1m-Daten fehlen: {e}")
    tf = "1m" if "1m" in cache else min(cache, key=lambda t: _TF_MIN.get(t, 999), default=None)
    if tf is None or _TF_MIN.get(tf, 999) > 15:
        print(f"[{symbol}] Tracking-Daten fehlen")
        return
    df = cache[tf]
    be_on = t_cfg.get("breakeven_after_tp1", True)
    near_mult = t_cfg.get("approach_risk_mult", 1.0)
    now = datetime.now(timezone.utc)

    for key, p in mine.items():
        created = pd.Timestamp(p["created"])
        start = pd.Timestamp(p["last_ts"]) if p["last_ts"] else created - timedelta(minutes=_TF_MIN.get(tf, 1))
        bars = df[df["time"] > start]
        long, e, risk = p["long"], p["entry"], abs(p["entry"] - p["sl"])
        msgs, done, outcome = [], False, None

        for _, b in bars.iterrows():
            hi, lo = (b["high"], b["low"]) if long else (-b["low"], -b["high"])  # gespiegelt: Long-Sicht
            E, S = (e, p["sl"]) if long else (-e, -p["sl"])
            T = [t if long else -t for t in p["tps"]]

            if p["stage"] == "wait":
                miss = p.get("miss", p["tps"][0])
                if hi >= (miss if long else -miss):
                    stats.log(state, "missed", p)
                    msgs.append(f"⌛ {_head(p)}: <b>verpasst</b> – Ziel {_fmt(miss)} erreicht, ohne dass der Entry kam.")
                    done = True
                    break
                if not p["near_sent"] and lo - E <= near_mult * risk:
                    p["near_sent"] = True  # (Python-bool, JSON-tauglich)
                    if lo > E:
                        msgs.append(f"⏳ {_head(p)}: Kurs <b>nähert sich der Zone</b>\n"
                                    f"Entry {_fmt(e)} · aktuell {_fmt(b['close'])} · SL {_fmt(p['sl'])}\n"
                                    f"<i>Limit-Order prüfen / bereit machen.</i>")
                if lo <= E:
                    p["stage"] = "active"
                    stats.log(state, "entry", p)
                    msgs.append(f"🎯 {_head(p)}: <b>Entry erreicht</b> @ {_fmt(e)} · SL {_fmt(p['sl'])}")
                    if lo <= S:  # gleiche Kerze bis zum SL durchgerauscht
                        msgs.append(f"❌ {_head(p)}: <b>SL erreicht</b> @ {_fmt(p['sl'])} (−1 R)")
                        done, outcome = True, "loss"
                        break
                    continue

            if p["stage"] == "active":
                stop = E if p["be"] else S
                if lo <= stop:
                    if p["be"]:
                        msgs.append(f"⚖️ {_head(p)}: Rest bei <b>Break-even</b> (Entry {_fmt(e)}) geschlossen. "
                                    f"Bis dahin {p['hits']} TP(s) erreicht · Ergebnis {learner.realized_r(p):+.1f} R")
                        outcome = "win"
                    else:
                        msgs.append(f"❌ {_head(p)}: <b>SL erreicht</b> @ {_fmt(p['sl'])} (−1 R)")
                        outcome = "loss"
                    done = True
                    break
                while p["hits"] < len(T) and hi >= T[p["hits"]]:
                    n = p["hits"] + 1
                    tp = p["tps"][n - 1]
                    p["hits"] = n
                    last = n == len(T)
                    txt = f"✅ {_head(p)}: <b>TP{n} erreicht</b> @ {_fmt(tp)} (+{_r(p, tp):.1f} R)"
                    if last:
                        txt += "\n🏁 Letztes Ziel – Trade komplett."
                    elif n == 1 and be_on:
                        p["be"] = True
                        txt += "\n💡 SL auf Entry ziehen (Break-even)."
                    msgs.append(txt)
                if p["hits"] == len(T):
                    done, outcome = True, "win"
                    break

        if len(bars):
            p["last_ts"] = bars["time"].iloc[-1].isoformat()
        # abgelaufen: Entry nach max_age_bars Kerzen des Signal-Timeframes nicht erreicht
        max_age = timedelta(minutes=_TF_MIN.get(p["ltf"], 15) * t_cfg.get("max_age_bars", 100))
        if not done and p["stage"] == "wait" and now - created.to_pydatetime() > max_age:
            stats.log(state, "expired", p)
            msgs.append(f"⌛ {_head(p)}: Setup <b>abgelaufen</b> – Entry {_fmt(e)} wurde nicht erreicht.")
            done = True
        for m in msgs:
            notifier.send_text(m, reply_to=p.get("msg_id"))
        if done:
            if outcome:
                learner.record(state, p, outcome, learner.realized_r(p) if outcome == "win" else -1.0, cfg)
            open_.pop(key, None)
