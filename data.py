"""Kursdaten (OHLCV) von öffentlichen Börsen-APIs laden – kein API-Key nötig."""
import pandas as pd
import requests

_TF_BYBIT = {"1m": "1", "3m": "3", "5m": "5", "15m": "15", "30m": "30", "1h": "60",
             "2h": "120", "4h": "240", "6h": "360", "12h": "720", "1d": "D"}
_TF_OKX = {"1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H",
           "2h": "2H", "4h": "4H", "6h": "6H", "12h": "12H", "1d": "1D"}

_TF_KRAKEN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}

COLS = ["time", "open", "high", "low", "close", "volume"]


def _frame(rows):
    df = pd.DataFrame(rows, columns=COLS)
    df["time"] = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    for c in COLS[1:]:
        df[c] = df[c].astype(float)
    return df.sort_values("time").reset_index(drop=True)


def fetch_ohlcv(exchange: str, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    """Liefert nur ABGESCHLOSSENE Kerzen (die laufende Kerze wird entfernt)."""
    ex = exchange.lower()
    if ex == "binance":
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params={"symbol": symbol, "interval": timeframe, "limit": limit + 1},
                         timeout=15)
        r.raise_for_status()
        rows = [k[:6] for k in r.json()]
    elif ex == "bybit":
        r = requests.get("https://api.bybit.com/v5/market/kline",
                         params={"category": "linear", "symbol": symbol,
                                 "interval": _TF_BYBIT[timeframe], "limit": limit + 1},
                         timeout=15)
        r.raise_for_status()
        rows = [k[:6] for k in r.json()["result"]["list"]]
    elif ex == "okx":
        inst = symbol.replace("USDT", "-USDT") if "-" not in symbol else symbol
        r = requests.get("https://www.okx.com/api/v5/market/candles",
                         params={"instId": inst, "bar": _TF_OKX[timeframe], "limit": min(limit + 1, 300)},
                         timeout=15)
        r.raise_for_status()
        rows = [k[:6] for k in r.json()["data"]]
    elif ex == "kraken":
        pair = symbol.replace("BTC", "XBT", 1) if symbol.startswith("BTC") else symbol
        r = requests.get("https://api.kraken.com/0/public/OHLC",
                         params={"pair": pair, "interval": _TF_KRAKEN[timeframe]}, timeout=15)
        r.raise_for_status()
        j = r.json()
        if j.get("error"):
            raise ValueError(f"Kraken: {j['error']}")
        key = next(k for k in j["result"] if k != "last")
        rows = [[int(k[0]) * 1000, k[1], k[2], k[3], k[4], k[6]] for k in j["result"][key]][-(limit + 1):]
    else:
        raise ValueError(f"Unbekannte Börse: {exchange}")

    df = _frame(rows)
    return df.iloc[:-1].reset_index(drop=True)  # laufende Kerze verwerfen


FALLBACK_ORDER = ["binance", "kraken", "okx", "bybit"]


def fetch_with_fallback(exchange: str, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    """Probiert zuerst die eingestellte Börse, dann automatisch die anderen."""
    order = [exchange] + [e for e in FALLBACK_ORDER if e != exchange]
    errors = []
    for ex in order:
        try:
            df = fetch_ohlcv(ex, symbol, timeframe, limit)
            if len(df) >= 100:
                return df
            errors.append(f"{ex}: zu wenig Kerzen")
        except Exception as e:  # nächste Börse versuchen
            errors.append(f"{ex}: {str(e)[:80]}")
    raise RuntimeError(" | ".join(errors))


def fetch_range(symbol: str, timeframe: str, start, end) -> pd.DataFrame:
    """Historische Kerzen von Binance zwischen start und end (pd.Timestamp, UTC) – für den Backtest.
    Nur abgeschlossene Kerzen."""
    s_ms, e_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    rows = []
    while s_ms < e_ms:
        r = requests.get("https://data-api.binance.vision/api/v3/klines",
                         params={"symbol": symbol, "interval": timeframe, "startTime": s_ms,
                                 "endTime": e_ms, "limit": 1000}, timeout=20)
        r.raise_for_status()
        part = [k[:6] for k in r.json()]
        if not part:
            break
        rows += part
        s_ms = int(part[-1][0]) + 1
        if len(part) < 1000:
            break
    if not rows:
        raise RuntimeError(f"Binance: keine historischen Daten für {symbol} {timeframe}")
    df = _frame(rows).drop_duplicates("time").reset_index(drop=True)
    return df
