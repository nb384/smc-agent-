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
    tp3: float | None = None
    tp_src: list = field(default_factory=list)   # Herkunft von TP1/TP2/TP3 (Liquidität / POI)
    features: dict = field(default_factory=dict)  # Merkmale fürs Lernen (welche Setups funktionieren?)
    miss_level: float | None = None  # "verpasst", wenn dieses Ziel vor dem Entry erreicht wird (ursprüngliches TP1)


def _in_killzone(ts: pd.Timestamp, zones) -> bool:
    return any(a <= ts.hour < b for a, b in zones)


def _sd_hit(cfg, df, direction, top, bot, since_idx):
    """Liegt die Entry-Zone in einer gültigen Demand- (Long) bzw. Supply-Zone (Short)?
    Die S/D-Zone muss vor dem Setup entstanden, ungebrochen und bis dahin unberührt (frisch) sein.
    Rückgabe: Timeframe-Name der Zone (HTF bevorzugt) oder None."""
    sd = cfg["strategy"].get("_sd")
    if not sd:
        return None
    since_t = df["time"].iloc[since_idx]
    for tf_name, zones, frame in (sd["htf_name"], sd["htf"], sd["htf_df"]), (sd["ltf_name"], sd["ltf"], df):
        for z in zones:
            if z.direction != direction or z.broken_at is not None or z.time > since_t:
                continue
            if z.touched_at is not None and frame["time"].iloc[z.touched_at] < since_t:
                continue  # schon vorher angelaufen → nicht mehr frisch
            if z.bottom <= top and z.top >= bot:
                return tf_name
    return None


def _targets(df, struct, htf_struct, htf_fvgs, cfg, bull, entry, risk, leg_ext, tf_htf, extra=None):
    """Bis zu 3 Ziele, nur in noch nicht abgeholter Richtung (jenseits des Impuls-Extrems).
    Kandidaten: Liquidität (Swing-Hochs/-Tiefs, EQH/EQL, HTF-Swings) und gegenläufige POIs
    (unmitigierte FVGs auf Chart- und HTF, ungebrochene Order Blocks) – POIs an ihrer nahen Kante.
    TP1 = erstes Ziel mit Mindest-CRV, TP2/TP3 = die jeweils nächste Liquidität bzw. der nächste POI."""
    s_cfg = cfg["strategy"]
    last = len(df) - 1
    a_last = smc.atr(df).values[last]
    c = df["close"].values
    kind_t = "high" if bull else "low"
    hl, opp = ("Hoch", "bear") if bull else ("Tief", "bull")
    liq_word = "BSL" if bull else "SSL"
    eq_tol = s_cfg.get("eq_tolerance_atr", 0.1) * a_last
    cands = [(leg_ext, f"Impuls-{hl}")]
    sw = [x for x in struct.swings if x.kind == kind_t and x.confirmed_at <= last]
    for x in sw:
        eq = any(y is not x and abs(y.price - x.price) <= eq_tol for y in sw)
        cands.append((x.price, f"{'EQH' if bull else 'EQL'} ({liq_word})" if eq else f"Swing-{hl} ({liq_word})"))
    cands += [(x.price, f"{tf_htf}-{hl} ({liq_word})") for x in htf_struct.swings if x.kind == kind_t]
    for g in smc.find_fvgs(df):
        if g.direction == opp and g.mitigated_at is None:
            cands.append((g.bottom if bull else g.top, f"{'Bear' if bull else 'Bull'}-FVG (POI)"))
    for g in htf_fvgs:
        if g.direction == opp and g.mitigated_at is None:
            cands.append((g.bottom if bull else g.top, f"{tf_htf}-FVG (POI)"))
    sd = cfg["strategy"].get("_sd")
    if sd:  # frische gegenläufige Supply/Demand-Zonen als Ziel (nahe Kante)
        for tf_name, zones in ((sd["ltf_name"], sd["ltf"]), (sd["htf_name"], sd["htf"])):
            for z in zones:
                if z.direction == opp and z.broken_at is None and z.touched_at is None:
                    lab = "Supply" if bull else "Demand"
                    cands.append((z.bottom if bull else z.top,
                                  f"{lab} (POI)" if tf_name == sd["ltf_name"] else f"{tf_name}-{lab} (POI)"))
    for b in struct.breaks:
        if b.direction != opp:
            continue
        ob = smc.order_block_for(df, b, b.swing_idx)
        if ob and not any((c[k] > ob.top) if bull else (c[k] < ob.bottom) for k in range(b.idx + 1, last + 1)):
            cands.append((ob.bottom if bull else ob.top, f"{'Bear' if bull else 'Bull'}-OB (POI)"))
    cands += extra or []
    cands = sorted((x for x in cands if (x[0] >= leg_ext if bull else x[0] <= leg_ext)),
                   key=lambda x: x[0], reverse=not bull)
    out = []
    for p, src in cands:
        if not out:
            if abs(p - entry) / risk >= s_cfg["min_rr"]:
                out.append((p, src))
        elif abs(p - out[-1][0]) > 0.1 * a_last:
            out.append((p, src))
        if len(out) == 3:
            break
    return out


def _setup(symbol, df, htf_struct, htf_fvgs, cfg, direction, tf_names):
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

        # Ziele: Liquidität + gegenläufige POIs
        leg_ext = max(highs[sw.idx:last + 1]) if bull else min(lows[sw.idx:last + 1])
        tps = _targets(df, struct, htf_struct, htf_fvgs, cfg, bull, entry, risk, leg_ext, tf_names[1])
        if not tps:
            continue
        tp1 = tps[0][0]
        tp2 = tps[1][0] if len(tps) > 1 else None
        tp3 = tps[2][0] if len(tps) > 2 else None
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
        sd_a = _sd_hit(cfg, df, direction, zone.top, zone.bottom, sw.idx)
        if sd_a:
            score += 10 if sd_a == tf_names[1] else 7
            reasons.append(f"Zone liegt in frischer {'Demand' if bull else 'Supply'}-Zone ({sd_a})")
        kz_a = _in_killzone(df["time"].iloc[sw.idx], s_cfg["killzones_utc"])
        if kz_a:
            score += 5
            reasons.append("Sweep in einer Killzone (London/NY)")

        min_score = s_cfg.get("counter_min_score", 65) if counter else s_cfg["min_score"]
        if score < min_score - s_cfg.get("_slack", 0):
            continue
        feats = {"modell": "Sweep", "tf": tf_names[0], "trend": "gegen" if counter else "mit", "struktur": kind,
                 "zone": "FVG" if gaps else "OB", "price_action": bool(pa), "equal_level": bool(eq),
                 "killzone": bool(kz_a), "sd_zone": sd_a or "keine", "symbol": symbol,
                 "richtung": "LONG" if bull else "SHORT"}

        sweep_time = df["time"].iloc[sw.idx]
        return Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT",
            status="ENTRY ERREICHT" if touched else "LIMIT",
            entry=entry, sl=sl, tp1=tp1, tp2=tp2, tp3=tp3, tp_src=[x[1] for x in tps], rr=round(rr, 2), score=min(score, 100),
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            trend_mode="GEGEN TREND" if counter else "MIT TREND", structure=kind,
            reasons=reasons, sweep_time=sweep_time, features=feats,
            key=f"{symbol}|{direction}|{sweep_time.isoformat()}",
        )
    return None


def _setup_retrace(symbol, df, htf_struct, htf_fvgs, cfg, direction, tf_names):
    """Modell B: Impuls (Displacement + FVG) aus einem Tief → erster Rücklauf in die Ursprungs-Zone.
    Kein Strukturbruch nötig – ein BOS/CHoCH/MSS im Impuls gibt nur Bonuspunkte."""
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
    imp_min = s_cfg.get("retrace_min_impulse_atr", 4.0)
    imp_bars = s_cfg.get("retrace_max_bars", 12)
    edge = s_cfg.get("retrace_entry", "edge") == "edge"
    # gespiegelte Sicht für Short: "ext" = Extrem in Trade-Richtung
    fav = (lambda k: h[k]) if bull else (lambda k: -l[k])       # je größer, desto weiter im Impuls
    adv = (lambda k: l[k]) if bull else (lambda k: -h[k])       # Gegenseite (Tiefs bei Long)

    struct = smc.market_structure(df, n)
    fvgs = [g for g in smc.find_fvgs(df) if g.direction == direction]
    breaks = [b for b in struct.breaks if b.direction == direction]
    origins = [s for s in struct.swings if s.kind == ("low" if bull else "high") and s.idx >= last - s_cfg["lookback"]]
    prior = [s for s in struct.swings if s.kind == ("low" if bull else "high")]

    for sw in reversed(origins):  # jüngster Ursprung zuerst
        org = sw.idx
        org_px = l[org] if bull else h[org]
        # 1) Impuls: innerhalb imp_bars Kerzen >= imp_min ATR vom Ursprung weg
        ic = next((k for k in range(org + 1, min(org + imp_bars, last) + 1)
                   if abs((h[k] if bull else l[k]) - org_px) >= imp_min * a[org]), None)
        if ic is None:
            continue
        if not any(org <= g.idx <= ic + 1 for g in fvgs):
            continue  # kein Displacement ohne Imbalance
        # 2) Zone = Order Block: letzte Gegenkerze am Ursprung (bis 5 Kerzen davor), sonst die Ursprungskerze
        ob = next((k for k in range(org, max(org - 5, 0) - 1, -1) if (c[k] < o[k] if bull else c[k] > o[k])), org)
        top = h[ob] if bull else max(h[ob], h[org])
        bot = min(l[ob], l[org]) if bull else l[ob]
        after = range(ic + 1, last + 1)
        if any((c[k] < bot) if bull else (c[k] > top) for k in after):
            continue  # Zone gebrochen
        buf = s_cfg["sl_buffer_atr"] * a[org]
        sl = bot - buf if bull else top + buf   # SL immer hinter Ursprung/OB = strukturelle Invalidierung

        # Entry-Zonen-Kandidaten: FVGs aus dem Impuls (zuerst die, die der Rücklauf zuerst erreicht), dann der OB
        zone_mode = s_cfg.get("retrace_zone", "auto")
        fvg_ce = s_cfg.get("entry_mode", "ce") == "ce"
        peak = max(range(org, last + 1), key=fav)
        zones = []
        if zone_mode in ("auto", "fvg"):
            imp = [g for g in fvgs if org <= g.idx <= peak and ((g.bottom >= bot) if bull else (g.top <= top))]
            imp.sort(key=lambda g: g.top if bull else -g.bottom, reverse=True)
            for g in imp:
                ent = g.ce if fvg_ce else (g.top if bull else g.bottom)
                zones.append(("FVG", g.top, g.bottom, ent, max(ic, g.idx + 1) + 1))
        if zone_mode in ("auto", "ob"):
            zones.append(("Order Block", top, bot, (top if bull else bot) if edge else (top + bot) / 2, ic + 1))

        pick = None
        zone_note = ""
        ob_entry = (top if bull else bot) if edge else (top + bot) / 2
        min_l = lambda i: l[i:last + 1].min() if bull else -h[i:last + 1].max()
        for zk, ztop, zbot, entry, z_from in zones:
            z_after = range(z_from, last + 1)
            touch_idx = next((k for k in z_after if (l[k] <= entry if bull else h[k] >= entry)), None)
            leg_end = touch_idx if touch_idx is not None else last
            leg_idx = max(range(org, leg_end + 1), key=fav)
            leg_ext = h[leg_idx] if bull else l[leg_idx]
            if touch_idx is None and last - leg_idx < 2:
                break  # Impuls läuft noch – später erneut prüfen
            # FVG nur im Discount (Long) / Premium (Short) des Impulses – sonst zu nah am Hoch, SL zu weit
            if zk == "FVG" and abs(entry - org_px) > s_cfg.get("retrace_fvg_max_pos", 0.5) * abs(leg_ext - org_px):
                continue
            # Auto: hält das FVG wahrscheinlich, oder läuft der Kurs eher bis in den OB?
            if zk == "FVG" and zone_mode == "auto":
                imp_x = abs(leg_ext - org_px) / a[org]
                has_brk = any(org < b.idx <= leg_end for b in breaks)
                big_gap = (ztop - zbot) >= 0.5 * a[org]
                # unberührte Liquidität (Swing-Tiefs) zwischen FVG und OB zieht den Kurs meist tiefer
                liq = [x for x in struct.swings if x.kind == ("low" if bull else "high") and x.confirmed_at <= last
                       and ((top < x.price < entry) if bull else (entry < x.price < bot))
                       and ((min_l(x.idx + 1) > x.price) if bull else (min_l(x.idx + 1) > -x.price))]
                pro = [t for t, ok in (("starker Impuls", imp_x >= 1.5 * imp_min), ("mit HTF-Trend", aligned),
                                       ("Strukturbruch im Impuls", has_brk), ("großes FVG", big_gap)) if ok]
                prob = len(pro) - (2 if liq else 0)
                if prob < s_cfg.get("retrace_fvg_min_conf", 3):
                    why = "Liquidität zwischen FVG und OB" if liq else "zu wenig Bestätigung"
                    zone_note = (f"FVG {zbot:.6g} – {ztop:.6g} übersprungen ({why}) → "
                                 f"Kurs läuft wahrscheinlich bis in den OB")
                    continue
                zone_note = (f"FVG gewählt ({', '.join(pro)}) – Alternativ-Entry: OB-Kante {ob_entry:.6g}")
            risk = abs(entry - sl)
            if risk <= 0 or ((entry <= sl) if bull else (entry >= sl)):
                continue
            tps = _targets(df, struct, htf_struct, htf_fvgs, cfg, bull, entry, risk, leg_ext, tf_names[1])
            if not tps:
                continue  # CRV reicht nicht → nächste (tiefere) Zone
            if touch_idx is not None and (max(h[touch_idx:]) >= tps[0][0] if bull else min(l[touch_idx:]) <= tps[0][0]):
                continue  # schon gelaufen
            pick = (zk, ztop, zbot, entry, touch_idx, leg_end, leg_ext, risk, tps)
            break
        if pick is None:
            continue
        zk, ztop, zbot, entry, touch_idx, leg_end, leg_ext, risk, tps = pick
        tp1 = tps[0][0]
        tp2 = tps[1][0] if len(tps) > 1 else None
        tp3 = tps[2][0] if len(tps) > 2 else None

        # 3) Konfluenzen
        brk = next((b for b in reversed(breaks) if org < b.idx <= leg_end), None)
        kind = brk.kind if brk else "Displacement"
        if kind == "CHoCH" and smc.has_displacement(df, org, brk.idx, direction, s_cfg.get("displacement_atr", 1.3)):
            kind = "MSS"
        imp_atr = abs(leg_ext - org_px) / a[org]
        disc = (entry <= org_px + 0.5 * (leg_ext - org_px)) if bull else (entry >= org_px - 0.5 * (org_px - leg_ext))
        htf_poi = any(g.mitigated_at is None and g.direction == direction and g.bottom <= top and g.top >= bot
                      for g in htf_fvgs)
        # Sweep am Ursprung: früheres Swing-Level unterschritten, Close innerhalb von 2 Kerzen wieder darüber
        swept = any(org - 50 <= s.idx < org and adv(org) < (s.price if bull else -s.price)
                    and any((c[k] > s.price) if bull else (c[k] < s.price) for k in range(org, min(org + 3, last + 1)))
                    for s in prior)
        kz = _in_killzone(df["time"].iloc[org], s_cfg["killzones_utc"])
        ote_lo, ote_hi = s_cfg.get("ote_zone", [0.62, 0.79])
        retr = abs(leg_ext - entry) / max(abs(leg_ext - org_px), 1e-12)
        in_ote = ote_lo <= retr <= ote_hi
        sd_b = _sd_hit(cfg, df, direction, max(ztop, top), min(zbot, bot), org)

        if s_cfg.get("retrace_require_poi", False) and not (htf_poi or swept):
            continue
        counter = not aligned
        if counter and not (htf_poi or swept):
            continue

        score = 20 + (20 if aligned else 0) + {"MSS": 15, "CHoCH": 12, "BOS": 10, "Displacement": 6}[kind] \
            + (12 if imp_atr >= 1.5 * imp_min else 6) + (10 if disc else 0) + (10 if htf_poi else 0) \
            + (8 if swept else 0) + (5 if kz else 0) + ((10 if sd_b == tf_names[1] else 7) if sd_b else 0) \
            + (5 if in_ote else 0)
        if score < (s_cfg.get("counter_min_score", 55) if counter else s_cfg["min_score"]) - s_cfg.get("_slack", 0):
            continue
        feats = {"modell": "Retracement", "tf": tf_names[0], "trend": "gegen" if counter else "mit", "struktur": kind,
                 "zone": "FVG" if zk == "FVG" else "OB", "sweep": bool(swept), "htf_fvg": bool(htf_poi),
                 "killzone": bool(kz), "discount": bool(disc), "starker_impuls": bool(imp_atr >= 1.5 * imp_min),
                 "sd_zone": sd_b or "keine", "ote": bool(in_ote),
                 "symbol": symbol, "richtung": "LONG" if bull else "SHORT"}

        reasons = [f"HTF-Bias ({tf_names[1]}) {word}" if aligned
                   else f"⚠️ Gegen den HTF-Bias ({tf_names[1]} {'bärisch' if bull else 'bullisch'})",
                   f"Impuls {imp_atr:.1f}× ATR mit FVG" + (f", {kind} @ {brk.level:.6g}" if brk else " (noch ohne Strukturbruch)"),
                   (f"Rücklauf in Order Block {bot:.6g} – {top:.6g} (Entry an der {'Kante' if edge else '50 %-Linie'})"
                    if zk == "Order Block" else
                    f"Rücklauf ins FVG {zbot:.6g} – {ztop:.6g} (Entry {'50 % / CE' if fvg_ce else 'an der Kante'}), "
                    f"Order Block {bot:.6g} – {top:.6g} darunter schützt den SL")]
        if zone_note:
            reasons.append(zone_note)
        if swept:
            reasons.append(f"Liquidity Sweep am Ursprung ({'SSL' if bull else 'BSL'})")
        if htf_poi:
            reasons.append(f"Zone liegt in einem {tf_names[1]}-FVG")
        if sd_b:
            reasons.append(f"Zone liegt in frischer {'Demand' if bull else 'Supply'}-Zone ({sd_b})")
        if in_ote:
            reasons.append(f"Entry liegt in der OTE-Zone ({retr * 100:.0f} % Retracement)")
        if disc:
            reasons.append(f"Zone im {'Discount' if bull else 'Premium'} des Impulses")
        if kz:
            reasons.append("Ursprung in einer Killzone (London/NY)")

        t0 = df["time"].iloc[org]
        return Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT",
            status="ENTRY ERREICHT" if touch_idx is not None else "LIMIT",
            entry=entry, sl=sl, tp1=tp1, tp2=tp2, tp3=tp3, tp_src=[x[1] for x in tps], rr=round(abs(tp1 - entry) / risk, 2), score=min(score, 100),
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            trend_mode="GEGEN TREND" if counter else "MIT TREND", structure=kind, model=f"Retracement ({'FVG' if zk == 'FVG' else 'OB'})",
            reasons=reasons, sweep_time=t0, features=feats, key=f"{symbol}|{direction}|R|{t0.isoformat()}",
        )
    return None


def _setup_ote(symbol, df, htf_struct, htf_fvgs, cfg, direction, tf_names):
    """Modell C – OTE (Optimal Trade Entry, ICT): Impuls vom Swing-Tief mit Strukturbruch,
    dann Rücklauf in die Fibonacci-Zone 62–79 % (Sweet Spot 70,5 %). SL hinter dem Ursprung (100 %),
    Ziele: Liquidität/POIs und die Fib-Extensions −27 % / −62 %."""
    s_cfg = cfg["strategy"]
    if not s_cfg.get("ote_model", True):
        return None
    bull = direction == "bull"
    word = "bullisch" if bull else "bärisch"
    last = len(df) - 1
    a = smc.atr(df).values
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    allow_counter = s_cfg.get("counter_trend", True)
    aligned = htf_struct.trend == direction
    if not aligned and not allow_counter:
        return None
    lo_f, hi_f = s_cfg.get("ote_zone", [0.62, 0.79])
    ent_f = s_cfg.get("ote_entry", 0.705)
    min_imp = s_cfg.get("ote_min_impulse_atr", 2.0)
    fav = (lambda k: h[k]) if bull else (lambda k: -l[k])
    adv = (lambda k: l[k]) if bull else (lambda k: -h[k])

    struct = smc.market_structure(df, s_cfg["swing_length"])
    fvgs = [g for g in smc.find_fvgs(df) if g.direction == direction]
    breaks = [b for b in struct.breaks if b.direction == direction]
    origins = [x for x in struct.swings if x.kind == ("low" if bull else "high") and x.idx >= last - s_cfg["lookback"]]
    prior = [x for x in struct.swings if x.kind == ("low" if bull else "high")]

    for sw in reversed(origins):
        org = sw.idx
        L = l[org] if bull else h[org]
        brk = next((b for b in breaks if b.idx > org), None)
        if brk is None:
            continue  # OTE nur nach Strukturbruch
        peak, touch, dead = org, None, False
        for k in range(org + 1, last + 1):
            if (c[k] < L) if bull else (c[k] > L):
                dead = True
                break
            if fav(k) > fav(peak):
                peak = k
                continue
            if k <= brk.idx:
                continue
            H = h[peak] if bull else l[peak]
            ent = H - ent_f * (H - L)
            if (l[k] <= ent) if bull else (h[k] >= ent):
                touch = k
                break
        if dead or peak < brk.idx:
            continue
        H = h[peak] if bull else l[peak]
        rng = abs(H - L)
        if rng < min_imp * a[org]:
            continue
        if touch is None and last - peak < 2:
            continue  # Hoch noch nicht bestätigt
        sgn = 1 if bull else -1
        entry = H - sgn * ent_f * rng
        z_top, z_bot = (H - lo_f * rng, H - hi_f * rng) if bull else (H + hi_f * rng, H + lo_f * rng)
        buf = s_cfg["sl_buffer_atr"] * a[org]
        sl = L - buf if bull else L + buf
        risk = abs(entry - sl)
        if touch is not None and any((l[k] <= sl) if bull else (h[k] >= sl) for k in range(touch, last + 1)):
            continue  # SL schon getroffen
        ext = [(H + sgn * 0.27 * rng, "Fib −0.27"), (H + sgn * 0.62 * rng, "Fib −0.62")]
        tps = _targets(df, struct, htf_struct, htf_fvgs, cfg, bull, entry, risk, H, tf_names[1], extra=ext)
        if not tps:
            continue
        tp1 = tps[0][0]
        if touch is not None and (max(h[touch:]) >= tp1 if bull else min(l[touch:]) <= tp1):
            continue

        kind = brk.kind
        if kind == "CHoCH" and smc.has_displacement(df, org, brk.idx, direction, s_cfg.get("displacement_atr", 1.3)):
            kind = "MSS"
        fvg_in = any(org <= g.idx <= peak and g.bottom <= z_top and g.top >= z_bot for g in fvgs)
        htf_poi = any(g.mitigated_at is None and g.direction == direction and g.bottom <= z_top and g.top >= z_bot
                      for g in htf_fvgs)
        swept = any(org - 50 <= x.idx < org and adv(org) < (x.price if bull else -x.price)
                    and any((c[k] > x.price) if bull else (c[k] < x.price) for k in range(org, min(org + 3, last + 1)))
                    for x in prior)
        kz = _in_killzone(df["time"].iloc[org], s_cfg["killzones_utc"])
        sd_c = _sd_hit(cfg, df, direction, z_top, z_bot, org)
        counter = not aligned
        if counter and not (swept or htf_poi):
            continue
        score = 20 + (20 if aligned else 0) + {"MSS": 15, "CHoCH": 12, "BOS": 10}[kind] + (10 if fvg_in else 0) \
            + (10 if htf_poi else 0) + (8 if swept else 0) + (5 if kz else 0) \
            + ((10 if sd_c == tf_names[1] else 7) if sd_c else 0)
        if score < (s_cfg.get("counter_min_score", 55) if counter else s_cfg["min_score"]) - s_cfg.get("_slack", 0):
            continue

        reasons = [f"HTF-Bias ({tf_names[1]}) {word}" if aligned
                   else f"⚠️ Gegen den HTF-Bias ({tf_names[1]} {'bärisch' if bull else 'bullisch'})",
                   f"Impuls {rng / a[org]:.1f}× ATR mit {kind} @ {brk.level:.6g}",
                   f"OTE-Zone {min(z_top, z_bot):.6g} – {max(z_top, z_bot):.6g} ({lo_f * 100:.0f}–{hi_f * 100:.0f} %), "
                   f"Entry am Sweet Spot {ent_f * 100:.1f} %",
                   f"SL hinter dem Ursprung (100 %) {L:.6g}"]
        if fvg_in:
            reasons.append("FVG liegt in der OTE-Zone")
        if swept:
            reasons.append(f"Liquidity Sweep am Ursprung ({'SSL' if bull else 'BSL'})")
        if htf_poi:
            reasons.append(f"OTE-Zone liegt in einem {tf_names[1]}-FVG")
        if sd_c:
            reasons.append(f"OTE-Zone in frischer {'Demand' if bull else 'Supply'}-Zone ({sd_c})")
        if kz:
            reasons.append("Ursprung in einer Killzone (London/NY)")
        feats = {"modell": "OTE", "tf": tf_names[0], "trend": "gegen" if counter else "mit", "struktur": kind,
                 "fvg_in_ote": bool(fvg_in), "sweep": bool(swept), "htf_fvg": bool(htf_poi), "killzone": bool(kz),
                 "sd_zone": sd_c or "keine", "symbol": symbol, "richtung": "LONG" if bull else "SHORT"}
        t0 = df["time"].iloc[org]
        return Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT",
            status="ENTRY ERREICHT" if touch is not None else "LIMIT",
            entry=entry, sl=sl, tp1=tp1, tp2=tps[1][0] if len(tps) > 1 else None,
            tp3=tps[2][0] if len(tps) > 2 else None, tp_src=[x[1] for x in tps],
            rr=round(abs(tp1 - entry) / risk, 2), score=min(score, 100),
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            trend_mode="GEGEN TREND" if counter else "MIT TREND", structure=kind, model="OTE (Fib 62–79 %)",
            reasons=reasons, sweep_time=t0, features=feats, key=f"{symbol}|{direction}|O|{t0.isoformat()}",
        )
    return None


def _setup_breaker(symbol, df, htf_struct, htf_fvgs, cfg, direction, tf_names):
    """Modell D – Breaker / Mitigation Block (ICT), nur auf den in bb_tfs genannten Charts (Standard 15m).
    Bärisch (bullisch gespiegelt): Swing-Tief, danach Swing-Hoch, dann Close unter das Swing-Tief (MSS).
    Höheres Hoch als das vorige (Liquidität geholt) = BREAKER, tieferes Hoch = MITIGATION.
    Zone = letzte aufwärts schließende Kerze am Swing-Hoch (Körper). Entry beim Retest der Zone,
    SL über dem Swing-Hoch. Ungültig, sobald ein Close die Zone durchbricht."""
    s_cfg = cfg["strategy"]
    if not s_cfg.get("bb_model", True) or tf_names[0] not in s_cfg.get("bb_tfs", ["15m"]):
        return None
    bull = direction == "bull"
    last = len(df) - 1
    a = smc.atr(df).values
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    aligned = htf_struct.trend == direction
    if not aligned and not s_cfg.get("counter_trend", True):
        return None
    n = s_cfg.get("bb_swing_len", 5)
    look = s_cfg.get("bb_candle_lookback", 6)
    wicks = s_cfg.get("bb_use_wicks", False)
    by_conf = {}
    for sw in smc.find_swings(df, n):
        by_conf.setdefault(sw.confirmed_at, []).append(sw)
    # Zustand wie im TradingView-Indikator, Kerze für Kerze
    sh1 = sh0 = sl1 = sl0 = None
    sh_broken = sl_broken = True
    blocks = []
    for k in range(last + 1):
        for sw in by_conf.get(k, []):
            if sw.kind == "high":
                sh0, sh1, sh_broken = sh1, sw, False
            else:
                sl0, sl1, sl_broken = sl1, sw, False
        if not bull and not sl_broken and sl1 and sh1 and sh0 and c[k] < sl1.price and sh1.idx > sl1.idx:
            sl_broken = True
            for i in range(sh1.idx, max(-1, sh1.idx - look - 1), -1):
                if c[i] > o[i]:
                    blocks.append((k, i, sh1, sh1.price > sh0.price))
                    break
        if bull and not sh_broken and sh1 and sl1 and sl0 and c[k] > sh1.price and sl1.idx > sh1.idx:
            sh_broken = True
            for i in range(sl1.idx, max(-1, sl1.idx - look - 1), -1):
                if c[i] < o[i]:
                    blocks.append((k, i, sl1, sl1.price < sl0.price))
                    break
    for brk, ci, piv, breaker in reversed(blocks):
        if brk < last - s_cfg["lookback"]:
            break
        top = h[ci] if wicks else max(o[ci], c[ci])
        bot = l[ci] if wicks else min(o[ci], c[ci])
        if any((c[k] < bot) if bull else (c[k] > top) for k in range(brk + 1, last + 1)):
            continue  # Zone durchbrochen = ungültig
        mid = (top + bot) / 2
        entry = mid if s_cfg.get("bb_entry", "mid") == "mid" else (top if bull else bot)
        buf = s_cfg["sl_buffer_atr"] * a[brk]
        sl = piv.price - buf if bull else piv.price + buf
        risk = abs(entry - sl)
        if risk <= 0:
            continue
        touch = next((k for k in range(brk + 1, last + 1) if ((l[k] <= entry) if bull else (h[k] >= entry))), None)
        if touch is not None and any((l[k] <= sl) if bull else (h[k] >= sl) for k in range(touch, last + 1)):
            continue
        leg = max(h[piv.idx:last + 1]) if bull else min(l[piv.idx:last + 1])
        struct = smc.market_structure(df, s_cfg["swing_length"])
        tps = _targets(df, struct, htf_struct, htf_fvgs, cfg, bull, entry, risk, leg, tf_names[1])
        if not tps:
            continue
        tp1 = tps[0][0]
        if touch is not None and (max(h[touch:]) >= tp1 if bull else min(l[touch:]) <= tp1):
            continue
        kind = "MSS" if smc.has_displacement(df, piv.idx, brk, direction, s_cfg.get("displacement_atr", 1.3)) else "CHoCH"
        htf_poi = any(g.mitigated_at is None and g.direction == direction and g.bottom <= top and g.top >= bot
                      for g in htf_fvgs)
        kz = _in_killzone(df["time"].iloc[brk], s_cfg["killzones_utc"])
        sd_c = _sd_hit(cfg, df, direction, top, bot, piv.idx)
        counter = not aligned
        if counter and not (breaker or htf_poi):
            continue
        score = 25 + (20 if aligned else 0) + (15 if breaker else 10) + (5 if kind == "MSS" else 0) \
            + (10 if htf_poi else 0) + (5 if kz else 0) + ((10 if sd_c == tf_names[1] else 7) if sd_c else 0)
        if score < (s_cfg.get("counter_min_score", 55) if counter else s_cfg["min_score"]) - s_cfg.get("_slack", 0):
            continue
        name = "Breaker" if breaker else "Mitigation"
        word = "bullisch" if bull else "bärisch"
        reasons = [f"HTF-Bias ({tf_names[1]}) {word}" if aligned
                   else f"⚠️ Gegen den HTF-Bias ({tf_names[1]} {'bärisch' if bull else 'bullisch'})",
                   f"{name} Block {word}: " + ("Liquidität am vorigen Swing geholt, dann " if breaker
                                               else "Failure Swing (kein neues Extrem), dann ") + f"{kind}",
                   f"Zone {bot:.6g} – {top:.6g}, Entry {'Mitte' if entry == mid else 'Kante'} {entry:.6g}",
                   f"SL hinter dem Swing-{'Tief' if bull else 'Hoch'} {piv.price:.6g}"]
        if htf_poi:
            reasons.append(f"Zone liegt in einem {tf_names[1]}-FVG")
        if sd_c:
            reasons.append(f"Zone in frischer {'Demand' if bull else 'Supply'}-Zone ({sd_c})")
        if kz:
            reasons.append("Strukturbruch in einer Killzone (London/NY)")
        feats = {"modell": name, "tf": tf_names[0], "trend": "gegen" if counter else "mit", "struktur": kind,
                 "htf_fvg": bool(htf_poi), "killzone": bool(kz), "sd_zone": sd_c or "keine",
                 "symbol": symbol, "richtung": "LONG" if bull else "SHORT"}
        t0 = df["time"].iloc[brk]
        return Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT",
            status="ENTRY ERREICHT" if touch is not None else "LIMIT",
            entry=entry, sl=sl, tp1=tp1, tp2=tps[1][0] if len(tps) > 1 else None,
            tp3=tps[2][0] if len(tps) > 2 else None, tp_src=[x[1] for x in tps],
            rr=round(abs(tp1 - entry) / risk, 2), score=min(score, 100),
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            trend_mode="GEGEN TREND" if counter else "MIT TREND", structure=kind, model=f"{name} Block",
            reasons=reasons, sweep_time=t0, features=feats, key=f"{symbol}|{direction}|B|{t0.isoformat()}",
        )
    return None


def _setup_flow(symbol, df, htf_struct, htf_fvgs, cfg, direction, tf_names, model):
    """Ablaufmodelle (ICT), getestet 11.08.–09.12. (BTC/XRP/ETH/SOL, mit TP1-Teilgewinn 1,5 R):
     • Silver Bullet (5m, nur London-Fenster sb_windows_utc): Swing-Liquidität geholt → MSS → FVG im Fenster.
       169 Trades, 49 %, +31,0 R.
     • Unicorn (15m, Killzone): Swing-Liquidität geholt → MSS über das Swing-Hoch; Breaker (letzte Aufwärtskerze
       am gebrochenen Hoch) und FVG überlappen → Entry in der Überlappung. 96 Trades, 52 %, +32,1 R.
    Long beschrieben, Short gespiegelt. SL hinter dem Extrem nach dem Sweep."""
    s_cfg = cfg["strategy"]
    key_cfg = {"Silver Bullet": ("sb_model", "sb_tfs", ["5m"]), "Unicorn": ("unicorn_model", "unicorn_tfs", ["15m"])}[model]
    if not s_cfg.get(key_cfg[0], False) or tf_names[0] not in s_cfg.get(key_cfg[1], key_cfg[2]):
        return None
    bull = direction == "bull"
    sg = 1 if bull else -1
    last = len(df) - 1
    a = smc.atr(df).values
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    times = pd.to_datetime(df["time"], utc=True)
    hour = (times.dt.hour + times.dt.minute / 60).values
    swings = smc.find_swings(df, s_cfg["swing_length"])
    fv = {}
    for g in smc.find_fvgs(df):
        if g.direction == direction:
            fv.setdefault(g.idx, []).append(g)
    maxb = {"1m": 30, "5m": 20}.get(tf_names[0], 16)
    look = s_cfg.get("lookback", 60)
    wins = s_cfg.get("sb_windows_utc", [[8, 9]])
    in_win = lambda k: any(x <= hour[k] < y for x, y in wins)
    refs = sorted([x for x in swings if x.kind == ("high" if bull else "low")], key=lambda x: x.confirmed_at)
    # Sweep-Ereignisse: erstes Unter-/Überschreiten eines bestätigten Swings (max. 60 Kerzen alt)
    events = set()
    for sw in swings:
        if sw.kind != ("low" if bull else "high"):
            continue
        for i in range(sw.confirmed_at + 1, min(len(df), sw.idx + 60)):
            if (l[i] < sw.price) if bull else (h[i] > sw.price):
                if i >= last - look - maxb:
                    events.add(i)
                break
    aligned = htf_struct.trend == direction
    best = None
    for i in sorted(events):
        ref = None
        for x in refs:
            if x.confirmed_at <= i:
                ref = x
        if ref is None:
            continue
        ext = l[i] if bull else h[i]
        j = None
        for k in range(i, min(len(df), i + maxb)):
            ext = min(ext, l[k]) if bull else max(ext, h[k])
            if (c[k] > ref.price) if bull else (c[k] < ref.price):
                j = k
                break
        if j is None:
            continue
        gaps = [g for q in range(i, j + 2) for g in fv.get(q, [])]
        if not gaps:
            continue
        g = gaps[-1]
        t = max(j, g.idx + 1)
        if t > last or t < last - look:
            continue
        if g.mitigated_at is not None and g.mitigated_at <= last:
            continue
        entry, ztop, zbot = g.ce, g.top, g.bottom
        if model == "Unicorn":
            ks = [k for k in range(ref.idx, max(0, ref.idx - 4), -1) if ((c[k] > o[k]) if bull else (c[k] < o[k]))]
            if not ks:
                continue
            k = ks[0]
            ztop, zbot = min(max(o[k], c[k]), g.top), max(min(o[k], c[k]), g.bottom)
            if ztop <= zbot:
                continue
            entry = (ztop + zbot) / 2
        else:
            if not (in_win(g.idx + 1) and in_win(t)):
                continue
        if any(((l[k] <= entry) if bull else (h[k] >= entry)) for k in range(g.idx + 2, last + 1)):
            continue  # Entry schon erreicht → nur frische Limit-Setups
        sl = ext - sg * s_cfg["sl_buffer_atr"] * a[i]
        min_risk = max(s_cfg.get("min_sl_atr", 1.0) * a[last], entry * s_cfg.get("min_sl_pct", 0.25) / 100)
        if abs(entry - sl) < min_risk:
            sl = entry - sg * min_risk
        risk = abs(entry - sl)
        st = smc.market_structure(df, s_cfg["swing_length"])
        leg = max(h[i:last + 1]) if bull else min(l[i:last + 1])
        tps = _targets(df, st, htf_struct, htf_fvgs, cfg, bull, entry, risk, leg, tf_names[1])
        if not tps:
            continue
        kz = _in_killzone(times.iloc[i], s_cfg["killzones_utc"])
        word = "bullisch" if bull else "bärisch"
        reasons = [f"{model} {word}",
                   f"Liquidität {'unter Swing-Tief' if bull else 'über Swing-Hoch'} geholt @ {times.iloc[i]:%H:%M} UTC",
                   f"MSS {'über' if bull else 'unter'} {ref.price:.6g}",
                   (f"Breaker + FVG überlappen {zbot:.6g} – {ztop:.6g}" if model == "Unicorn"
                    else f"FVG {zbot:.6g} – {ztop:.6g} im Silver-Bullet-Fenster")]
        if aligned:
            reasons.insert(0, f"HTF-Bias ({tf_names[1]}) {word}")
        if kz:
            reasons.append("Sweep in einer Killzone (London/NY)")
        feats = {"modell": model, "tf": tf_names[0], "trend": "mit" if aligned else "gegen", "zone": "FVG",
                 "killzone": bool(kz), "symbol": symbol, "richtung": "LONG" if bull else "SHORT"}
        t0 = times.iloc[i]
        tag = "SB" if model == "Silver Bullet" else "U"
        best = Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT", status="LIMIT",
            entry=entry, sl=sl, tp1=tps[0][0], tp2=tps[1][0] if len(tps) > 1 else None,
            tp3=tps[2][0] if len(tps) > 2 else None, tp_src=[x[1] for x in tps],
            rr=round(abs(tps[0][0] - entry) / risk, 2), score=75,
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            trend_mode="MIT TREND" if aligned else "GEGEN TREND", structure="MSS", model=model,
            reasons=reasons, sweep_time=t0, features=feats, key=f"{symbol}|{direction}|{tag}|{t0.isoformat()}",
        )
    return best   # jüngstes gültiges Setup


def _near_tp1(x: Signal, s_cfg: dict):
    """Näheres TP1 (tp1_rr, z. B. 1,5 R) als Teilgewinn; danach SL auf Entry.
    Die bisherigen Ziele TP1/TP2 werden zu TP2/TP3. Mehr Trades enden im Plus oder bei ±0."""
    k = s_cfg.get("tp1_rr")
    if not k or x.miss_level is not None:
        return
    risk = abs(x.entry - x.sl)
    if abs(x.tp1 - x.entry) <= k * risk * 1.05:
        x.miss_level = x.tp1
        return
    sg = 1 if x.direction == "LONG" else -1
    x.miss_level = x.tp1
    tps = [(x.entry + sg * k * risk, f"Teilgewinn {k:g} R")] + \
          [(t, src) for t, src in zip((x.tp1, x.tp2), x.tp_src + [""] * 2) if t]
    x.tp1, x.tp2, x.tp3 = (tps + [(None, "")] * 3)[0][0], (tps + [(None, "")] * 3)[1][0], (tps + [(None, "")] * 3)[2][0]
    x.tp_src = [src for _, src in tps]
    x.rr = round(k, 2)


def analyze(symbol: str, ltf_df: pd.DataFrame, htf_df: pd.DataFrame, cfg: dict, tf: dict | None = None,
            learn: dict | None = None) -> list[Signal]:
    """tf = ein Eintrag aus cfg["timeframes"] (ltf, htf, optional min_score / counter_min_score / only_limit).
    learn = Lern-Modell aus learner.build(): passt Scores anhand der bisherigen Trade-Ergebnisse an."""
    import learner
    tf = tf or {"ltf": cfg["ltf"], "htf": cfg["htf"]}
    s_cfg = dict(cfg["strategy"])
    for k in ("min_score", "counter_min_score"):
        if k in tf:
            s_cfg[k] = tf[k]
    active = bool(learn and learn.get("active"))
    if active:
        s_cfg["_slack"] = learn["max_adjust"]  # Setups knapp unter der Schwelle können durch Lernen aufrücken
        s_cfg["retrace_fvg_min_conf"] = s_cfg.get("retrace_fvg_min_conf", 3) + learn.get("fvg_conf_delta", 0)
    cfg = {**cfg, "strategy": s_cfg}
    htf_struct = smc.market_structure(htf_df, s_cfg["htf_swing_length"])
    htf_fvgs = smc.find_fvgs(htf_df)
    names = (tf["ltf"], tf["htf"])
    if s_cfg.get("supply_demand", True):
        sd_kw = dict(depart_atr=s_cfg.get("sd_depart_atr", 1.3), base_atr=s_cfg.get("sd_base_atr", 1.0),
                     base_max=s_cfg.get("sd_base_max", 4))
        s_cfg["_sd"] = {"ltf": smc.find_sd_zones(ltf_df, **sd_kw), "htf": smc.find_sd_zones(htf_df, **sd_kw),
                        "htf_df": htf_df, "ltf_name": names[0], "htf_name": names[1]}
    out = []
    for direction in ("bull", "bear"):
        cands = [_setup(symbol, ltf_df, htf_struct, htf_fvgs, cfg, direction, names)]
        if s_cfg.get("retrace_model", True):
            cands.append(_setup_retrace(symbol, ltf_df, htf_struct, htf_fvgs, cfg, direction, names))
        cands.append(_setup_ote(symbol, ltf_df, htf_struct, htf_fvgs, cfg, direction, names))
        cands.append(_setup_breaker(symbol, ltf_df, htf_struct, htf_fvgs, cfg, direction, names))
        cands.append(_setup_flow(symbol, ltf_df, htf_struct, htf_fvgs, cfg, direction, names, "Silver Bullet"))
        cands.append(_setup_flow(symbol, ltf_df, htf_struct, htf_fvgs, cfg, direction, names, "Unicorn"))
        cands = [x for x in cands if x and not (tf.get("only_limit") and x.status != "LIMIT")]
        # killzone_only / trend_only: true = für alle Modelle, oder eine Liste von Modellen (z.B. [OTE])
        def _rule(key, x):
            v = tf.get(key)
            return v is True or (isinstance(v, list) and x.features.get("modell", "").lower() in {m.lower() for m in v})
        # killzone_only: nur Setups aus den Killzones (London/NY)
        cands = [x for x in cands if not _rule("killzone_only", x) or x.features.get("killzone") is True]
        # trend_only: nur Setups MIT dem HTF-Trend
        cands = [x for x in cands if not _rule("trend_only", x) or x.features.get("trend") == "mit"]
        if tf.get("models"):  # nur die für diesen Timeframe freigegebenen Modelle
            allow = {m.lower() for m in tf["models"]}
            cands = [x for x in cands if x.features.get("modell", "").lower() in allow]
        final = []
        atr_last = float(smc.atr(ltf_df).values[-1])
        for x in cands:
            # Mindest-SL-Abstand: zu enge Stops (v.a. auf 1m) werden vom Rauschen ausgestoppt
            min_risk = max(s_cfg.get("min_sl_atr", 1.0) * atr_last, x.entry * s_cfg.get("min_sl_pct", 0.25) / 100)
            if abs(x.entry - x.sl) < min_risk:
                long = x.direction == "LONG"
                x.sl = x.entry - min_risk if long else x.entry + min_risk
                tps = [(t, src) for t, src in zip((x.tp1, x.tp2, x.tp3), x.tp_src + [""] * 3) if t]
                tps = [(t, src) for t, src in tps if abs(t - x.entry) / min_risk >= s_cfg["min_rr"]]
                if not tps:
                    continue
                x.tp1, x.tp2, x.tp3 = (tps + [(None, "")] * 3)[0][0], (tps + [(None, "")] * 3)[1][0], (tps + [(None, "")] * 3)[2][0]
                x.tp_src = [src for _, src in tps]
                x.rr = round(abs(x.tp1 - x.entry) / min_risk, 2)
                x.reasons.append(f"SL auf Mindestabstand erweitert ({min_risk / x.entry * 100:.2f} %)")
            need = s_cfg.get("counter_min_score", 55) if x.trend_mode == "GEGEN TREND" else s_cfg["min_score"]
            if active:
                adj, why = learner.adjust(x.features, learn)
                x.score = max(0, min(100, x.score + adj))
                if adj:
                    x.reasons.append(f"🧠 Lern-Anpassung {adj:+d}: {why}")
            if x.score >= need:
                _near_tp1(x, s_cfg)
                final.append(x)
        if final:  # pro Richtung nur das stärkste Setup senden
            best = max(final, key=lambda x: x.score)
            best.key = f"{names[0]}|{best.key}"
            out.append(best)
    return out
