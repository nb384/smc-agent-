"""Lernen aus abgeschlossenen Trades.

Jeder verfolgte Trade landet mit seinen Merkmalen (Timeframe, Zone FVG/OB, mit/gegen Trend,
Sweep, Killzone, ...) und seinem Ergebnis in state["history"]. Daraus wird bei jedem Scan
berechnet, welche Merkmale besser oder schlechter als der Durchschnitt laufen:

  • Score-Anpassung: Merkmale mit überdurchschnittlicher Trefferquote geben Pluspunkte,
    schwache Merkmale Minuspunkte (gedämpft, gedeckelt, erst ab genug Trades).
  • FVG oder OB: läuft der Entry im FVG deutlich besser/schlechter als am OB, wird die
    Schwelle für FVG-Entries automatisch gesenkt/erhöht.

Ergebnis-Definition (pro Trade, in R = Vielfachen des Risikos):
  SL vor TP1 = Verlust (−1 R). Sonst Gewinn: je erreichtem TP ein gleicher Positionsteil,
  der Rest wird nach TP1 bei Break-even (0 R) geschlossen. Verpasste/abgelaufene Setups
  (Entry nie erreicht) zählen nicht.
"""
from datetime import datetime, timezone

LABELS = {
    "modell": "Modell", "tf": "Timeframe", "trend": "Trend", "struktur": "Struktur", "zone": "Entry-Zone",
    "price_action": "Price Action", "equal_level": "Equal High/Low", "killzone": "Killzone", "symbol": "Coin",
    "richtung": "Richtung", "sweep": "Sweep am Ursprung", "htf_fvg": "in HTF-FVG", "discount": "Discount",
    "starker_impuls": "starker Impuls", "sd_zone": "S/D-Zone", "ote": "Entry in OTE", "fvg_in_ote": "FVG in OTE",
}


def _name(k: str, v) -> str:
    lab = LABELS.get(k, k)
    if isinstance(v, bool):
        return lab if v else f"ohne {lab}"
    return f"{lab} {v}"


def record(state: dict, p: dict, outcome: str, r: float, cfg: dict, closed: str | None = None, bt: bool = False):
    """Abgeschlossenen Trade speichern (live aus tracker.py, bt=True aus dem Nacht-Backtest)."""
    if outcome not in ("win", "loss"):
        return
    if not bt:
        state["closed_total"] = state.get("closed_total", 0) + 1
    hist = state.setdefault("history", [])
    h = {"f": p.get("features", {}), "outcome": outcome, "r": round(float(r), 2),
         "closed": closed or datetime.now(timezone.utc).isoformat()}
    if bt:
        h["bt"] = True
    hist.append(h)
    keep = cfg.get("learning", {}).get("keep_trades", 3000)
    if len(hist) > keep:  # Live-Trades bevorzugt behalten, älteste Backtest-Trades zuerst löschen
        n_bt = sum(1 for x in hist if x.get("bt"))
        drop = len(hist) - keep
        if n_bt >= drop:
            idx = [i for i, x in enumerate(hist) if x.get("bt")][:drop]
            for i in reversed(idx):
                del hist[i]
        else:
            del hist[:drop]


def realized_r(p: dict) -> float:
    """R des Trades: gleiche Teile je TP, Rest nach TP1 bei Break-even; SL vor TP1 = −1."""
    if p["hits"] == 0:
        return -1.0
    risk = abs(p["entry"] - p["sl"])
    rs = [abs(t - p["entry"]) / risk for t in p["tps"]]
    part = 1 / len(rs)
    return sum(rs[i] * part for i in range(p["hits"]))


def _hist(state: dict, cfg: dict) -> list:
    use_bt = cfg.get("learning", {}).get("use_backtest", True)
    return [h for h in state.get("history", []) if h["outcome"] in ("win", "loss") and (use_bt or not h.get("bt"))]


def build(state: dict, cfg: dict) -> dict:
    l_cfg = cfg.get("learning", {})
    hist = _hist(state, cfg)
    n = len(hist)
    model = {"active": False, "n": n, "max_adjust": l_cfg.get("max_adjust", 15)}
    if not l_cfg.get("enabled", True) or n < l_cfg.get("min_trades", 15):
        return model
    wins = sum(h["outcome"] == "win" for h in hist)
    base = (wins + 1) / (n + 2)
    prior = l_cfg.get("prior_strength", 10)     # dämpft kleine Stichproben Richtung Durchschnitt
    scale = l_cfg.get("points_per_10pct", 5) * 10
    min_f = l_cfg.get("min_feature_trades", 6)
    stats = {}
    for h in hist:
        for k, v in h["f"].items():
            st = stats.setdefault(f"{k}={v}", [0, 0, 0.0, k, v])
            st[0] += 1
            st[1] += h["outcome"] == "win"
            st[2] += h["r"]
    deltas = {}
    for key, (nf, wf, rsum, k, v) in stats.items():
        if nf < min_f or k in ("symbol",) and not l_cfg.get("learn_symbols", True):
            continue
        post = (wf + prior * base) / (nf + prior)
        d = round((post - base) * scale)
        if d:
            deltas[key] = {"d": d, "n": nf, "wr": wf / nf, "name": _name(k, v)}
    model.update(active=True, base=base, deltas=deltas, stats=stats)

    # FVG vs. OB beim Retracement: Schwelle für FVG-Entries nachjustieren
    def wr(zone):
        z = [h for h in hist if h["f"].get("modell") == "Retracement" and h["f"].get("zone") == zone]
        return (sum(h["outcome"] == "win" for h in z) / len(z), len(z)) if z else (None, 0)
    (wf, nf), (wo, no) = wr("FVG"), wr("OB")
    need = l_cfg.get("min_zone_trades", 10)
    if nf >= need and no >= need:
        diff = wf - wo
        model["fvg_conf_delta"] = -1 if diff > 0.15 else 1 if diff < -0.15 else 0
        model["fvg_vs_ob"] = (wf, nf, wo, no)
    return model


def adjust(features: dict, model: dict) -> tuple[int, str]:
    """Score-Anpassung für ein neues Setup + kurze Begründung."""
    hits = [model["deltas"][f"{k}={v}"] for k, v in features.items() if f"{k}={v}" in model.get("deltas", {})]
    if not hits:
        return 0, ""
    total = max(-model["max_adjust"], min(model["max_adjust"], sum(x["d"] for x in hits)))
    top = sorted(hits, key=lambda x: -abs(x["d"]))[:2]
    why = ", ".join(f"{x['name']} {x['wr'] * 100:.0f} % Treffer ({x['n']} Trades)" for x in top)
    return int(total), why


def report(state: dict, cfg: dict) -> str:
    """Lern-Bericht für Telegram."""
    hist = _hist(state, cfg)
    if not hist:
        return "🧠 <b>Lern-Bericht</b>\nNoch keine abgeschlossenen Trades."
    n = len(hist)
    wins = sum(h["outcome"] == "win" for h in hist)
    rsum = sum(h["r"] for h in hist)
    lines = ["🧠 <b>Lern-Bericht</b>",
             f"Trades: <b>{n}</b> · Trefferquote: <b>{wins / n * 100:.0f} %</b> · "
             f"Summe: <b>{rsum:+.1f} R</b> · Ø {rsum / n:+.2f} R/Trade"]
    for lab, part in (("Live", [h for h in hist if not h.get("bt")]), ("Backtest", [h for h in hist if h.get("bt")])):
        if part:
            w = sum(h["outcome"] == "win" for h in part)
            lines.append(f"{lab}: {len(part)} Trades · {w / len(part) * 100:.0f} % · {sum(h['r'] for h in part):+.1f} R")
    lines.append("")
    for k in ("tf", "modell", "zone", "trend", "symbol"):
        groups = {}
        for h in hist:
            v = h["f"].get(k)
            if v is None:
                continue
            g = groups.setdefault(v, [0, 0, 0.0])
            g[0] += 1
            g[1] += h["outcome"] == "win"
            g[2] += h["r"]
        if groups:
            parts = [f"{v}: {g[1] / g[0] * 100:.0f} % ({g[0]}, {g[2]:+.1f} R)" for v, g in sorted(groups.items())]
            lines.append(f"<b>{LABELS.get(k, k)}</b> – " + " · ".join(parts))
    m = build(state, cfg)
    if m["active"] and m["deltas"]:
        best = sorted(m["deltas"].values(), key=lambda x: -x["d"])
        lines += ["", "<b>Was der Bot daraus macht:</b>"]
        lines += [f"➕ {x['name']}: {x['d']:+d} Punkte" for x in best if x["d"] > 0][:3]
        lines += [f"➖ {x['name']}: {x['d']:+d} Punkte" for x in reversed(best) if x["d"] < 0][:3]
        if m.get("fvg_conf_delta"):
            lines.append("🔁 FVG-Entries werden " + ("öfter" if m["fvg_conf_delta"] < 0 else "seltener") +
                         " gewählt (FVG vs. OB Trefferquote).")
    else:
        need = cfg.get("learning", {}).get("min_trades", 15)
        lines += ["", f"<i>Lernen startet ab {need} abgeschlossenen Trades (aktuell {n}).</i>"]
    return "\n".join(lines)
