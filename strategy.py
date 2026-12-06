"""SMC-Setup-Logik (Multi-Timeframe).

Modell (Long – Short spiegelbildlich):
 1. HTF-Bias bullisch (letzter Strukturbruch auf dem 4h nach oben)
 2. LTF: Sell-Side-Liquidität wird gesweept (Wick unter Swing-Tief, Close zurück darüber)
 3. Danach Market Structure Shift: CHoCH/BOS nach oben mit Displacement
 4. Im Impuls bleibt ein unmitigiertes bullisches FVG (optional + Order Block) zurück
 5. Entry: Limit im FVG (50 % = Consequent Encroachment), SL unter dem Sweep-Wick
 6. Ziele: nächste Buy-Side-Liquidität (Swing-Hochs) – nur wenn CRV >= min_rr
"""
from dataclasses import dataclass, field

import pandas as pd

import smc


@dataclass
class Signal:
    symbol: str
    direction: str        # "LONG" | "SHORT"
    status: str           # "LIMIT" (warten auf Retrace) | "ENTRY ERREICHT"
    entry: float
    sl: float
    tp1: float
    tp2: float | None
    rr: float
    score: int
    htf_bias: str
    ltf: str
    htf: str
    reasons: list = field(default_factory=list)
    sweep_time: pd.Timestamp | None = None
    key: str = ""


def _in_killzone(ts: pd.Timestamp, zones) -> bool:
    return any(a <= ts.hour < b for a, b in zones)


def _setup(symbol, df, htf_df, htf_struct, cfg, direction, tf_names):
    s_cfg = cfg["strategy"]
    bull = direction == "bull"
    n = s_cfg["swing_length"]
    lookback = s_cfg["lookback"]
    last = len(df) - 1
    a = smc.atr(df).values

    struct = smc.market_structure(df, n)
    sweeps = [s for s in smc.find_sweeps(df, struct.swings)
              if s.side == ("sell" if bull else "buy") and s.idx >= last - lookback]
    fvgs = [g for g in smc.find_fvgs(df) if g.direction == direction]
    breaks = [b for b in struct.breaks if b.direction == direction]

    close_now = df["close"].iloc[-1]
    highs, lows = df["high"].values, df["low"].values

    for sw in reversed(sweeps):  # jüngster Sweep zuerst
        brk = next((b for b in breaks if sw.idx < b.idx <= sw.idx + 20), None)
        if brk is None:
            continue

        gaps = [g for g in fvgs if sw.idx <= g.idx <= brk.idx + 2 and g.mitigated_at is None]
        ob = smc.order_block_for(df, brk, sw.idx)
        if not gaps and ob is None:
            continue

        reasons = [f"Liquidity Sweep {'unter Swing-Tief' if bull else 'über Swing-Hoch'} @ {sw.level:.6g}",
                   f"{brk.kind} {'bullisch' if bull else 'bärisch'} @ {brk.level:.6g}"]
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

        # SL hinter das Extrem des Moves (Sweep-Wick oder tieferes Tief vor dem Bruch)
        buf = s_cfg["sl_buffer_atr"] * a[sw.idx]
        if bull:
            sl = min(lows[sw.idx:brk.idx + 1]) - buf
        else:
            sl = max(highs[sw.idx:brk.idx + 1]) + buf
        if (entry <= sl) if bull else (entry >= sl):
            continue
        risk = abs(entry - sl)

        after = range(brk.idx + 1, last + 1)
        # Invalidierung: SL nach dem Strukturbruch schon getroffen
        if any((lows[k] <= sl) if bull else (highs[k] >= sl) for k in after):
            continue
        touched = any((lows[k] <= entry) if bull else (highs[k] >= entry) for k in after)

        # Liquiditätsziele: Swing-Hochs (Long) bzw. -Tiefs (Short) jenseits des Entrys
        kind = "high" if bull else "low"
        pool = {s.price for s in struct.swings if s.kind == kind and s.confirmed_at <= last}
        pool |= {s.price for s in htf_struct.swings if s.kind == kind}
        leg_extreme = max(highs[sw.idx:last + 1]) if bull else min(lows[sw.idx:last + 1])
        pool.add(leg_extreme)
        targets = sorted(p for p in pool if (p > entry if bull else p < entry))
        if not bull:
            targets.reverse()
        targets = [t for t in targets if abs(t - entry) / risk >= s_cfg["min_rr"]]
        if not targets:
            continue
        tp1 = targets[0]
        tp2 = targets[1] if len(targets) > 1 else None
        # Setup abgelaufen, wenn TP1 nach Entry-Berührung schon erreicht wurde
        if touched and (max(highs[brk.idx:]) >= tp1 if bull else min(lows[brk.idx:]) <= tp1):
            continue
        rr = abs(tp1 - entry) / risk

        # ---- Scoring (0–100) ----
        score = 20  # Sweep + Strukturbruch sind Pflicht
        aligned = htf_struct.trend == direction
        if aligned:
            score += 25
            reasons.insert(0, f"HTF-Bias ({tf_names[1]}) {'bullisch' if bull else 'bärisch'}")
        score += 15 if brk.kind == "CHoCH" else 8
        score += 15 if gaps else 8
        if ob_confluence:
            score += 10
        rng = smc.dealing_range(htf_struct)
        if rng:
            mid = (rng[0] + rng[1]) / 2
            if (entry < mid) if bull else (entry > mid):
                score += 10
                reasons.append(f"Entry im {'Discount' if bull else 'Premium'} der HTF-Range")
        if _in_killzone(df["time"].iloc[sw.idx], s_cfg["killzones_utc"]):
            score += 5
            reasons.append("Sweep in einer Killzone (London/NY)")

        sweep_time = df["time"].iloc[sw.idx]
        return Signal(
            symbol=symbol, direction="LONG" if bull else "SHORT",
            status="ENTRY ERREICHT" if touched else "LIMIT",
            entry=entry, sl=sl, tp1=tp1, tp2=tp2, rr=round(rr, 2), score=min(score, 100),
            htf_bias=htf_struct.trend, ltf=tf_names[0], htf=tf_names[1],
            reasons=reasons, sweep_time=sweep_time,
            key=f"{symbol}|{direction}|{sweep_time.isoformat()}",
        )
    return None


def analyze(symbol: str, ltf_df: pd.DataFrame, htf_df: pd.DataFrame, cfg: dict) -> list[Signal]:
    s_cfg = cfg["strategy"]
    htf_struct = smc.market_structure(htf_df, s_cfg["htf_swing_length"])
    out = []
    for direction in ("bull", "bear"):
        if s_cfg["require_htf_alignment"] and htf_struct.trend != direction:
            continue
        sig = _setup(symbol, ltf_df, htf_df, htf_struct, cfg, direction, (cfg["ltf"], cfg["htf"]))
        if sig and sig.score >= s_cfg["min_score"]:
            out.append(sig)
    return out
