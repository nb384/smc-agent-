"""Tägliche Statistik: was hat der Bot in den letzten 24 Stunden gemacht?

Ereignisse (Signal, Entry, verpasst, abgelaufen) werden in state["events"] protokolliert,
abgeschlossene Trades stehen in state["history"] (learner.record). Einmal am Tag zur
eingestellten Uhrzeit (config: daily_report.hour, Zeitzone Europe/Berlin) geht der Bericht raus.
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Berlin")


def log(state: dict, ev: str, p: dict):
    """Ereignis merken (p = Signal-Dict aus dem Tracker)."""
    evs = state.setdefault("events", [])
    evs.append({"t": datetime.now(timezone.utc).isoformat(), "ev": ev,
                "sym": p.get("symbol"), "tf": p.get("ltf")})
    cutoff = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
    state["events"] = [e for e in evs if e["t"] >= cutoff]


def _since(items, key, since):
    return [x for x in items if datetime.fromisoformat(x[key]) >= since]


def report(state: dict, hours: int = 24) -> str:
    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=hours)
    evs = _since(state.get("events", []), "t", since)
    hist = [h for h in _since(state.get("history", []), "closed", since)
            if h["outcome"] in ("win", "loss") and not h.get("bt")]
    cnt = lambda ev: sum(e["ev"] == ev for e in evs)

    lines = [f"📊 <b>Tagesstatistik</b> – {now.astimezone(TZ):%d.%m.%Y}",
             f"<i>letzte {hours} Stunden</i>", "",
             f"📨 Signale: <b>{cnt('signal')}</b> · 🎯 Entries: <b>{cnt('entry')}</b>",
             f"⌛ Verpasst: {cnt('missed')} · Abgelaufen: {cnt('expired')}"]

    if hist:
        n = len(hist)
        wins = [h for h in hist if h["outcome"] == "win"]
        rsum = sum(h["r"] for h in hist)
        lines += ["", f"✅ Gewinner: <b>{len(wins)}</b> · ❌ Verlierer: <b>{n - len(wins)}</b> · "
                      f"Trefferquote <b>{len(wins) / n * 100:.0f} %</b>",
                  f"💰 Ergebnis: <b>{rsum:+.1f} R</b> (Ø {rsum / n:+.2f} R/Trade)"]
        best, worst = max(hist, key=lambda h: h["r"]), min(hist, key=lambda h: h["r"])
        desc = lambda h: f"{h['f'].get('symbol', '?')} {h['f'].get('tf', '')} {h['f'].get('richtung', '')}".strip()
        lines.append(f"🏆 Bester: {desc(best)} {best['r']:+.1f} R · 📉 Schlechtester: {desc(worst)} {worst['r']:+.1f} R")
        for k, lab in (("symbol", "Coin"), ("tf", "Timeframe")):
            g = {}
            for h in hist:
                v = h["f"].get(k, "?")
                a = g.setdefault(v, [0, 0, 0.0])
                a[0] += 1
                a[1] += h["outcome"] == "win"
                a[2] += h["r"]
            lines.append(f"<b>{lab}</b>: " + " · ".join(
                f"{v} {a[1]}/{a[0]} ({a[2]:+.1f} R)" for v, a in sorted(g.items())))
    else:
        lines += ["", "Heute wurde kein Trade abgeschlossen."]

    open_ = state.get("open", {}).values()
    active = sum(p["stage"] == "active" for p in open_)
    waiting = sum(p["stage"] == "wait" for p in open_)
    lines += ["", f"📂 Offen: {active} im Trade · {waiting} warten auf Entry"]

    allh = [h for h in state.get("history", []) if h["outcome"] in ("win", "loss") and not h.get("bt")]
    if allh:
        w = sum(h["outcome"] == "win" for h in allh)
        r = sum(h["r"] for h in allh)
        lines.append(f"📈 Live gesamt seit Start: {len(allh)} Trades · {w / len(allh) * 100:.0f} % · {r:+.1f} R")
    bth = [h for h in state.get("history", []) if h.get("bt")]
    if bth:
        w = sum(h["outcome"] == "win" for h in bth)
        lines.append(f"🔬 Backtest gesamt: {len(bth)} Trades · {w / len(bth) * 100:.0f} % · {sum(h['r'] for h in bth):+.1f} R")
    lines.append("\n<i>R = Vielfaches des Risikos (1 R = Abstand Entry–SL).</i>")
    return "\n".join(lines)


def signal_hours(cfg: dict) -> bool:
    """Liegt die aktuelle deutsche Uhrzeit im Zeitfenster für Setups (active_hours)?"""
    a = cfg.get("active_hours")
    if not a:
        return True
    h = datetime.now(TZ).hour
    return a.get("from", 0) <= h < a.get("to", 24)


def due(state: dict, cfg: dict) -> bool:
    """Ist der tägliche Bericht fällig (Uhrzeit erreicht und heute noch nicht gesendet)?"""
    d = cfg.get("daily_report", {})
    if not d.get("enabled", True):
        return False
    local = datetime.now(TZ)
    return local.hour >= d.get("hour", 21) and state.get("last_daily") != local.date().isoformat()


def mark_sent(state: dict):
    state["last_daily"] = datetime.now(TZ).date().isoformat()
