"""SMC-Setup-Logik (Multi-Timeframe) mit Price-Action-Bestätigung.

Modell (Long – Short spiegelbildlich):
 1. LTF: Sell-Side-Liquidität wird gesweept (Wick unter Swing-Tief, Close zurück darüber)
 2. Danach Strukturbruch nach oben: BOS, CHoCH oder MSS (= CHoCH mit Displacement)
 3. Im Impuls bleibt ein unmitigiertes FVG (oder ein Order Block) zurück
 4. Entry im FVG (50 % = Consequent Encroachment), SL hinter dem Extrem des Moves
 5. Ziele: nächste Buy-Side-Liquidität (Swing-Hochs 15m/4h), nur ab CRV >= min_rr

Modell B – Retracement (dein Stil, ohne Sweep-Pflicht):
 1. Impuls mit Strukturbruch (BOS / CHoCH / MSS)
 2. Zone = Order Block am Ursprung des Impulses (+ FVG im Impuls als Konfluenz)
 3. Rücklauf in die Zone: Entry an der Zonen-Kante (oder 50 %), SL unter der Zone
 4. Ziel: Hoch des Impulses (Buy-Side-Liquidität), danach nächste Liquidität
 Bonus: Zone im Discount des Impulses, Zone liegt in einem HTF-FVG (z.B. H4-FVG)
 Scoring B (max. 100): Bruch + OB 20 · HTF-Bias 20 · MSS 15 / CHoCH 12 / BOS 10 ·
 FVG im Impuls 12 · Discount/Premium 10 · HTF-FVG-Konfluenz 10 · Sweep am Ursprung 8 · Killzone 5

Trend-Modus:
 • MIT TREND   – HTF-Bias zeigt in Trade-Richtung, Mindest-Score min_score
 • GEGEN TREND – HTF-Bias zeigt dagegen. Strengere Regeln: CHoCH/MSS Pflicht,
                 Price-Action-Bestätigung Pflicht (Pin Bar / Engulfing), Score >= counter_min_score

Scoring (max. 100):
 Sweep + Bruch 15 · HTF-Alignment 20 · MSS 15 / CHoCH 12 / BOS 6 · FVG 12 / nur OB 6 ·
 OB-Konfluenz 8 · Discount/Premium 10 · Price Action 7 (beide Muster 10) ·
 Equal Highs/Lows gesweept 5 · Killzone 5
"""
from dataclasses import dataclass, field

import pandas as pd

import smc


@dataclass
class Signal:
    symbol: str
    direction: str        # "LONG" | "SHORT"
    status: str           # "LIMIT" | "ENTRY ERREICHT"
    entry: float
    sl: float
    tp1: float
    tp2: float | None
    rr: float
    score: int
    htf_bias: str
    ltf: str
    htf: str
    trend_mode: str = "MIT TREND"   # "MIT TREND" | "GEGEN TREND"
    structure: str = ""             # "BOS" | "CHoCH" | "MSS"
    model: str = "Sweep-Reversal"   # "Sweep-Reversal" | "Retracement (OB/FVG)"
    reasons: list = field(default_factory=list)
    sweep_time: pd.Timestamp | None = None
    key: str = ""


def _in_killzone(ts: pd.Timestamp, zones) -> bool:
    return any(a <= ts.hour < b for a, b in zones)


def _setup(symbol, df, htf_struct, cfg, direction, tf_names):
    s_cfg = cfg["strategy"]
    bull = direction == "bull"
    word = "bullisch" if bull else "bärisch"
    n = s_cfg["swing_length"]
    lookback = s_cfg["lookback"]
    disp_atr = s_cfg.get("displacement_atr", 1.0)
    eq_tol = s_cfg.get("eq_tolerance_atr", 0.1)
    allow_counter = s_cfg.get("counter_trend", not s_cfg.get("require_htf_alignment", True))
    last = len(df) - 1
    a = smc.atr(df).values

    struct = smc.market_structure(df, n)
    sweeps = [s for s in smc.find_sweeps(df, struct.swings)
              if s.side == ("sell" if bull else "buy") and s.idx >= last - lookback]
    fvgs = [g for g in smc.find_fvgs(df) if g.direction == direction]
    breaks = [b for b in struct.breaks if b.direction == direction]
    highs, lows = df["high"].values, df["low"].values

    aligned = htf_struct.trend == direction
    counter = not aligned
    if counter and not allow_counter:
        return None

    for sw in reversed(sweeps):  # jüngster Sweep zuerst
        brk = next((b for b in breaks if sw.idx < b.idx <= sw.idx + 20), None)
        if brk is None:
            continue

        # ---- Strukturbruch einordnen: BOS / CHoCH / MSS ----
        kind = brk.kind
        if kind == "CHoCH" and smc.has_displacement(df, sw.idx, brk.idx, direction, disp_atr):
            kind = "MSS"
        pa = smc.price_action(df, sw.idx, direction)
        eq = smc.is_equal_level(struct.swings, sw, "low" if bull else "high", eq_tol * a[sw.idx])

        # Gegen den Trend nur mit klarer Umkehr-Bestätigung
        if counter and (kind == "BOS" or (s_cfg.get("counter_require_pa", True) and not pa)):
            continue

        gaps = [g for g in fvgs if sw.idx <= g.idx <= brk.idx + 2 and g.mitigated_at is None]
        ob = smc.order_block_for(df, brk, sw.idx)
        if not gaps and ob is None:
            continue

        liq = ("Equal Lows" if bull else "Equal Highs") if eq else ("Swing-Tief" if bull else "Swing-Hoch")
        reasons = [f"Liquidity Sweep {'unter' if bull else 'über'} {liq} @ {sw.level:.6g}",
                   f"{kind} {word} @ {brk.level:.6g}" + (" (mit Displacement)" if kind == "MSS" else "")]
        if gaps:
            zone = gaps[-1]
            entry = zone.ce if s_cfg["entry_mode"] == "ce" else (zone.top if bull else zone.bottom)
            reasons.append(f"Unmitigiertes FVG {zone.bottom:.6g} – {zone.top:.6g}")
        else:
            zone = ob
            entry = (ob.top + ob.bottom) / 2
            reasons.append(f"Order Block {ob.bottom:.6g} – {ob.top:.6g}")
        ob_confluence = bool(gaps and ob and ob.bottom <= zone.top and ob.top >= zone.bottom)
        if ob_confluence:
            reasons.append("Order Block überlappt FVG (Konfluenz)")
        for p in pa:
            reasons.append(f"Price Action: {p}")

        # SL hinter das Extrem des Moves (Sweep-Wick oder tieferes Tief vor dem Bruch)
        buf = s_cfg["sl_buffer_atr"] * a[sw.idx]
        sl = min(lows[sw.idx:brk.idx + 1]) - buf if bull else max(highs[sw.idx:brk.idx + 1]) + buf
        if (entry <= sl) if bull else (entry >= sl):
            continue
        risk = abs(entry - sl)

        after = range(brk.idx + 1, last + 1)
        if any((lows[k] <= sl) if bull else (highs[k] >= sl) for k in after):
            continue  # SL nach dem Bruch schon getroffen → Setup ungültig
        touched = any((lows[k] <= entry) if bull else (highs[k] >= entry) for k in after)

        # Liquiditätsziele
        kind_t = "high" if bull else "low"
        pool = {s.price for s in struct.swings if s.kind == kind_t and s.confirmed_at <= last}
        pool |= {s.price for s in htf_struct.swings if s.kind == kind_t}
        leg_ext = max(highs[sw.idx:last + 1]) if bull else min(lows[sw.idx:last + 1])
        pool.add(leg_ext)
        # nur noch nicht abgeholte Liquidität: alles zwischen Entry und Impuls-Extrem ist schon gelaufen
        targets = sorted((p for p in pool if (p >= leg_ext if bull else p <= leg_ext)), reverse=not bull)
        targets = [t for t in targets if abs(t - entry) / risk >= s_cfg["min_rr"]]
        if not targets:
            continue
        tp1 = targets[0]
        tp2 = targets[1] if len(targets) > 1 else None
        if touched and (max(highs[brk.idx:]) >= tp1 if bull else min(lows[brk.idx:]) <= tp1):
            continue  # schon gelaufen
        rr = abs(tp1 - entry) / risk

        # ---- Scoring (0–100) ----
        score = 15
        if aligned:
            score += 20
            reasons.insert(0, f"HTF-Bias ({tf_names[1]}) {word}")
        else:
            reasons.insert(0, f"⚠️ Gegen den HTF-Bias ({tf_names[1]} {'bärisch' if bull else 'bullisch'})")
        score += {"MSS": 15, "CHoCH": 12, "BOS": 6}[kind]
        score += 12 if gaps else 6
        score += 8 if ob_confluence else 0
        score += 10 if len(pa) >= 2 else 7 if pa else 0
        score += 5 if eq else 0
        rng = smc.dealing_range(htf_struct)
        if rng:
            mid = (rng[0] + rng[1]) / 2
            if (entry < mid) if bull else (entry > mid):
                score += 10
                reasons.append(f"Entry im {'Discount' if bull else 'Premium'} der HTF-Range")
        if _in_killzone(df["time"].iloc[sw.idx], s_cfg["killzones_utc"]):
            score += 5
            reasons.append("Sweep in einer Killzone (London/NY)")

        min_score = s_cfg.get("counter_min_score", 65) if counter else s_cfg["min_score"]
        if score < min_score:
            continue

        sweep_time = df["time"].iloc[sw.idx]
        return Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT",
            status="ENTRY ERREICHT" if touched else "LIMIT",
            entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=round(rr, 2), score=min(score, 100),
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            trend_mode="GEGEN TREND" if counter else "MIT TREND", structure=kind,
            reasons=reasons, sweep_time=sweep_time,
            key=f"{symbol}|{direction}|{sweep_time.isoformat()}",
        )
    return None


def _setup_retrace(symbol, df, htf_struct, htf_fvgs, cfg, direction, tf_names):
    """Modell B: Impuls mit Strukturbruch → Rücklauf in den Order Block am Ursprung."""
    s_cfg = cfg["strategy"]
    bull = direction == "bull"
    word = "bullisch" if bull else "bärisch"
    n = s_cfg["swing_length"]
    last = len(df) - 1
    a = smc.atr(df).values
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    allow_counter = s_cfg.get("counter_trend", not s_cfg.get("require_htf_alignment", True))
    aligned = htf_struct.trend == direction
    if not aligned and not allow_counter:
        return None

    struct = smc.market_structure(df, n)
    fvgs = [g for g in smc.find_fvgs(df) if g.direction == direction]
    sweeps = [sw for sw in smc.find_sweeps(df, struct.swings) if sw.side == ("sell" if bull else "buy")]
    breaks = [b for b in struct.breaks if b.direction == direction and b.idx >= last - s_cfg["lookback"]]

    for brk in reversed(breaks):  # jüngster Bruch zuerst
        start = brk.swing_idx
        seg = range(start, brk.idx + 1)
        origin = min(seg, key=lambda k: l[k]) if bull else max(seg, key=lambda k: h[k])
        ob = smc.order_block_for(df, brk, start)
        if ob is None:
            continue
        top, bot = ob.top, ob.bottom
        after = range(brk.idx + 1, last + 1)
        # Zone gebrochen? (Schlusskurs durch die Zone)
        if any((c[k] < bot) if bull else (c[k] > top) for k in after):
            continue
        leg = range(brk.idx, last + 1)
        leg_idx = max(leg, key=lambda k: h[k]) if bull else min(leg, key=lambda k: l[k])
        leg_ext = h[leg_idx] if bull else l[leg_idx]
        edge = s_cfg.get("retrace_entry", "edge") == "edge"
        entry = (top if bull else bot) if edge else (top + bot) / 2
        touch_idx = next((k for k in after if (l[k] <= entry if bull else h[k] >= entry)), None)
        if touch_idx is None and last - leg_idx < n:
            continue  # Impuls läuft noch – Rücklauf noch nicht bestätigt
        buf = s_cfg["sl_buffer_atr"] * a[origin]
        sl = bot - buf if bull else top + buf
        risk = abs(entry - sl)
        if risk <= 0:
            continue

        kind_t = "high" if bull else "low"
        pool = {s.price for s in struct.swings if s.kind == kind_t and s.confirmed_at <= last}
        pool |= {s.price for s in htf_struct.swings if s.kind == kind_t}
        pool.add(leg_ext)
        targets = sorted((p for p in pool if (p >= leg_ext if bull else p <= leg_ext)), reverse=not bull)
        targets = [t for t in targets if abs(t - entry) / risk >= s_cfg["min_rr"]]
        if not targets:
            continue
        tp1 = targets[0]
        tp2 = targets[1] if len(targets) > 1 else None
        if touch_idx is not None and (max(h[touch_idx:]) >= tp1 if bull else min(l[touch_idx:]) <= tp1):
            continue  # schon gelaufen

        # Nur echte Impulse: Move vom Ursprung bis zum Extrem >= x ATR
        if abs(leg_ext - (l[origin] if bull else h[origin])) < s_cfg.get("retrace_min_impulse_atr", 4.0) * a[origin]:
            continue
        kind = brk.kind
        if kind == "CHoCH" and smc.has_displacement(df, origin, brk.idx, direction, s_cfg.get("displacement_atr", 1.3)):
            kind = "MSS"
        fvg_conf = any(origin <= g.idx <= brk.idx + 2 for g in fvgs)
        org_px = l[origin] if bull else h[origin]
        disc = (entry <= org_px + 0.5 * (leg_ext - org_px)) if bull else (entry >= org_px - 0.5 * (org_px - leg_ext))
        htf_poi = any(g.mitigated_at is None and g.direction == direction and g.bottom <= top and g.top >= bot
                      for g in htf_fvgs)
        swept = any(abs(sw.idx - origin) <= 2 for sw in sweeps)
        kz = _in_killzone(df["time"].iloc[brk.idx], s_cfg["killzones_utc"])

        # Zone muss ein POI sein: in einem HTF-FVG oder mit Liquidity Sweep am Ursprung
        if s_cfg.get("retrace_require_poi", True) and not (htf_poi or swept):
            continue
        counter = not aligned
        if counter and (kind == "BOS" or not (htf_poi or swept)):
            continue

        score = 20 + (20 if aligned else 0) + {"MSS": 15, "CHoCH": 12, "BOS": 10}[kind] \
            + (12 if fvg_conf else 0) + (10 if disc else 0) + (10 if htf_poi else 0) + (8 if swept else 0) + (5 if kz else 0)
        if score < (s_cfg.get("counter_min_score", 55) if counter else s_cfg["min_score"]):
            continue

        reasons = [f"HTF-Bias ({tf_names[1]}) {word}" if aligned
                   else f"⚠️ Gegen den HTF-Bias ({tf_names[1]} {'bärisch' if bull else 'bullisch'})",
                   f"Impuls mit {kind} {word} @ {brk.level:.6g}" + (" (mit Displacement)" if kind == "MSS" else ""),
                   f"Rücklauf in Order Block {bot:.6g} – {top:.6g} (Entry an der {'Kante' if edge else '50 %-Linie'})"]
        if fvg_conf:
            reasons.append("FVG im Impuls (Imbalance)")
        if htf_poi:
            reasons.append(f"Zone liegt in einem {tf_names[1]}-FVG")
        if disc:
            reasons.append(f"Zone im {'Discount' if bull else 'Premium'} des Impulses")
        if swept:
            reasons.append("Liquidity Sweep am Ursprung des Impulses")
        if kz:
            reasons.append("Strukturbruch in einer Killzone (London/NY)")

        t0 = df["time"].iloc[brk.idx]
        return Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT",
            status="ENTRY ERREICHT" if touch_idx is not None else "LIMIT",
            entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=round(abs(tp1 - entry) / risk, 2), score=min(score, 100),
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            trend_mode="GEGEN TREND" if counter else "MIT TREND", structure=kind, model="Retracement (OB/FVG)",
            reasons=reasons, sweep_time=t0, key=f"{symbol}|{direction}|R|{t0.isoformat()}",
        )
    return None


def analyze(symbol: str, ltf_df: pd.DataFrame, htf_df: pd.DataFrame, cfg: dict) -> list[Signal]:
    s_cfg = cfg["strategy"]
    htf_struct = smc.market_structure(htf_df, s_cfg["htf_swing_length"])
    htf_fvgs = smc.find_fvgs(htf_df)
    tf = (cfg["ltf"], cfg["htf"])
    out = []
    for direction in ("bull", "bear"):
        cands = [_setup(symbol, ltf_df, htf_struct, cfg, direction, tf)]
        if s_cfg.get("retrace_model", True):
            cands.append(_setup_retrace(symbol, ltf_df, htf_struct, htf_fvgs, cfg, direction, tf))
        cands = [x for x in cands if x]
        if cands:  # pro Richtung nur das stärkste Setup senden
            out.append(max(cands, key=lambda x: x.score))
    return out
