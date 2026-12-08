"""Smart Money Concepts – Erkennung der Bausteine.

Swings, Marktstruktur (BOS / CHoCH), Fair Value Gaps, Order Blocks,
Liquiditäts-Sweeps und Premium/Discount.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Swing:
    idx: int
    price: float
    kind: str            # "high" | "low"
    confirmed_at: int    # erst ab diesem Index bekannt (kein Look-Ahead)


@dataclass
class StructureBreak:
    idx: int             # Kerze, deren Schlusskurs das Level bricht
    level: float
    swing_idx: int
    direction: str       # "bull" | "bear"
    kind: str            # "BOS" | "CHoCH"


@dataclass
class FVG:
    idx: int             # mittlere Kerze (Displacement)
    top: float
    bottom: float
    direction: str       # "bull" | "bear"
    mitigated_at: int | None = None

    @property
    def ce(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class OrderBlock:
    idx: int
    top: float
    bottom: float
    direction: str


@dataclass
class Sweep:
    idx: int
    level: float
    swing_idx: int
    extreme: float       # Wick-Extrem der Sweep-Kerze
    side: str            # "sell" = SSL unter Tiefs geholt (bullisch), "buy" = BSL über Hochs (bärisch)


@dataclass
class Structure:
    swings: list = field(default_factory=list)
    breaks: list = field(default_factory=list)
    trend: str = "neutral"  # "bull" | "bear" | "neutral"


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    # Wilder-RMA wie TradingViews ta.atr – damit Bot und Indikator dieselben Schwellen nutzen
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def find_swings(df: pd.DataFrame, n: int) -> list[Swing]:
    h, l = df["high"].values, df["low"].values
    out = []
    for i in range(n, len(df) - n):
        win_h, win_l = h[i - n:i + n + 1], l[i - n:i + n + 1]
        if h[i] == win_h.max() and np.argmax(win_h) == n:
            out.append(Swing(i, h[i], "high", i + n))
        if l[i] == win_l.min() and np.argmin(win_l) == n:
            out.append(Swing(i, l[i], "low", i + n))
    return out


def market_structure(df: pd.DataFrame, n: int) -> Structure:
    """BOS = Bruch in Trendrichtung, CHoCH = erster Bruch gegen den bisherigen Trend.
    Ein Bruch zählt nur bei SCHLUSSKURS jenseits des Swing-Levels."""
    swings = find_swings(df, n)
    c = df["close"].values
    by_conf: dict[int, list[Swing]] = {}
    for s in swings:
        by_conf.setdefault(s.confirmed_at, []).append(s)

    last_high = last_low = None
    trend = "neutral"
    breaks = []
    for i in range(len(df)):
        for s in by_conf.get(i, []):
            if s.kind == "high":
                last_high = s
            else:
                last_low = s
        if last_high and c[i] > last_high.price:
            kind = "BOS" if trend == "bull" else "CHoCH"
            breaks.append(StructureBreak(i, last_high.price, last_high.idx, "bull", kind))
            trend, last_high = "bull", None
        elif last_low and c[i] < last_low.price:
            kind = "BOS" if trend == "bear" else "CHoCH"
            breaks.append(StructureBreak(i, last_low.price, last_low.idx, "bear", kind))
            trend, last_low = "bear", None
    return Structure(swings, breaks, trend)


def find_fvgs(df: pd.DataFrame, min_size_atr: float = 0.1) -> list[FVG]:
    h, l = df["high"].values, df["low"].values
    a = atr(df).values
    out = []
    for i in range(2, len(df)):
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) >= min_size_atr * a[i]:
            out.append(FVG(i - 1, l[i], h[i - 2], "bull"))
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) >= min_size_atr * a[i]:
            out.append(FVG(i - 1, l[i - 2], h[i], "bear"))
    # Mitigation: FVG gilt als "gefüllt", wenn der Preis es komplett durchläuft
    for g in out:
        for j in range(g.idx + 2, len(df)):
            if (g.direction == "bull" and l[j] <= g.bottom) or (g.direction == "bear" and h[j] >= g.top):
                g.mitigated_at = j
                break
    return out


def order_block_for(df: pd.DataFrame, brk: StructureBreak, start: int) -> OrderBlock | None:
    """Letzte gegenläufige Kerze vor dem Impuls, der die Struktur gebrochen hat."""
    o, c, h, l = (df[k].values for k in ("open", "close", "high", "low"))
    seg = range(start, brk.idx + 1)
    if brk.direction == "bull":
        origin = min(seg, key=lambda k: l[k])
        for k in range(origin, max(start, origin - 5) - 1, -1):
            if c[k] < o[k]:
                return OrderBlock(k, h[k], l[k], "bull")
    else:
        origin = max(seg, key=lambda k: h[k])
        for k in range(origin, max(start, origin - 5) - 1, -1):
            if c[k] > o[k]:
                return OrderBlock(k, h[k], l[k], "bear")
    return None


def find_sweeps(df: pd.DataFrame, swings: list[Swing], max_age: int = 50) -> list[Sweep]:
    """Wick über/unter ein früheres Swing-Level, Schlusskurs wieder zurück = Liquidität geholt."""
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    out = []
    for s in swings:
        taken = False
        for i in range(s.confirmed_at + 1, min(len(df), s.idx + max_age)):
            if taken:
                break
            if s.kind == "low" and l[i] < s.price:
                taken = True
                if c[i] > s.price:
                    out.append(Sweep(i, s.price, s.idx, l[i], "sell"))
            elif s.kind == "high" and h[i] > s.price:
                taken = True
                if c[i] < s.price:
                    out.append(Sweep(i, s.price, s.idx, h[i], "buy"))
    return sorted(out, key=lambda x: x.idx)


def dealing_range(struct: Structure) -> tuple[float, float] | None:
    """Letztes bestätigtes Swing-Hoch und -Tief → Range für Premium/Discount."""
    highs = [s for s in struct.swings if s.kind == "high"]
    lows = [s for s in struct.swings if s.kind == "low"]
    if not highs or not lows:
        return None
    return lows[-1].price, highs[-1].price


# ───────────── Price Action & Liquiditäts-Details ─────────────

def price_action(df: pd.DataFrame, i: int, direction: str) -> list[str]:
    """Bestätigungsmuster an der Sweep-Kerze (i) bzw. der Kerze danach."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    pats = []
    rng, body = h[i] - l[i], abs(c[i] - o[i])
    if rng > 0:
        if direction == "bull":
            wick = min(o[i], c[i]) - l[i]
            if wick >= 2 * body and wick >= 0.5 * rng and c[i] >= l[i] + 0.5 * rng:
                pats.append("Pin Bar (Ablehnung)")
        else:
            wick = h[i] - max(o[i], c[i])
            if wick >= 2 * body and wick >= 0.5 * rng and c[i] <= h[i] - 0.5 * rng:
                pats.append("Pin Bar (Ablehnung)")
    for j in (i, i + 1):
        if 1 <= j < len(df):
            if direction == "bull" and c[j] > o[j] and c[j - 1] < o[j - 1] and c[j] >= o[j - 1] and o[j] <= c[j - 1]:
                pats.append("Bullish Engulfing")
                break
            if direction == "bear" and c[j] < o[j] and c[j - 1] > o[j - 1] and c[j] <= o[j - 1] and o[j] >= c[j - 1]:
                pats.append("Bearish Engulfing")
                break
    return pats


def has_displacement(df: pd.DataFrame, start: int, end: int, direction: str, atr_mult: float) -> bool:
    """Starke Impulskerze (Körper >= atr_mult × ATR) in Richtung des Moves."""
    o, c = df["open"].values, df["close"].values
    a = atr(df).values
    for k in range(max(start, 0), min(end, len(df) - 1) + 1):
        body = (c[k] - o[k]) if direction == "bull" else (o[k] - c[k])
        if body >= atr_mult * a[k]:
            return True
    return False


def is_equal_level(swings: list[Swing], sweep: Sweep, kind: str, tol: float, lookback: int = 50) -> bool:
    """Equal Lows/Highs: ein weiteres Swing-Level fast auf gleicher Höhe = mehr Liquidität."""
    return any(s.kind == kind and s.idx != sweep.swing_idx and sweep.swing_idx - lookback <= s.idx < sweep.swing_idx
               and abs(s.price - sweep.level) <= tol for s in swings)


# ───────────── Supply & Demand ─────────────

@dataclass
class SDZone:
    idx: int               # Abflug-Kerze (Departure)
    time: pd.Timestamp
    top: float
    bottom: float
    direction: str         # "bull" = Demand, "bear" = Supply
    touched_at: int | None = None   # erste Rückkehr in die Zone (danach nicht mehr "frisch")
    broken_at: int | None = None    # Schlusskurs jenseits der Zone = ungültig


def find_sd_zones(df: pd.DataFrame, depart_atr: float = 1.5, base_atr: float = 1.0, base_max: int = 4) -> list[SDZone]:
    """Supply/Demand nach Base + Abflug: 1–base_max kleine Kerzen (Range <= base_atr × ATR),
    danach eine starke Kerze (Körper >= depart_atr × ATR).
    Demand (Abflug nach oben): Zone = höchster Kerzenkörper der Base bis tiefstes Tief.
    Supply (Abflug nach unten): tiefster Körper der Base bis höchstes Hoch."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    a = atr(df).values
    t = df["time"]
    out = []
    for i in range(1, len(df)):
        body = c[i] - o[i]
        if abs(body) < depart_atr * a[i]:
            continue
        n = 0
        while n < base_max and i - n - 1 >= 0 and (h[i - n - 1] - l[i - n - 1]) <= base_atr * a[i - n - 1]:
            n += 1
        if n == 0:
            continue
        base = range(i - n, i)
        if body > 0:
            z = SDZone(i, t.iloc[i], max(max(o[k], c[k]) for k in base), min(l[k] for k in base), "bull")
        else:
            z = SDZone(i, t.iloc[i], max(h[k] for k in base), min(min(o[k], c[k]) for k in base), "bear")
        if out and out[-1].direction == z.direction and i - out[-1].idx <= 3:
            continue  # gleiche Bewegung, Zone schon erfasst
        for j in range(i + 1, len(df)):
            if z.touched_at is None and ((l[j] <= z.top) if z.direction == "bull" else (h[j] >= z.bottom)):
                z.touched_at = j
            if (c[j] < z.bottom) if z.direction == "bull" else (c[j] > z.top):
                z.broken_at = j
                break
        out.append(z)
    return out
