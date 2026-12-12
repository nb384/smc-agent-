"""Kursdaten (OHLCV) von öffentlichen Börsen-APIs laden – kein API-Key nötig."""
import pandas as pd
import requests

_TF_BYBIT = {"1m": "1", "3m": "3", "5m": "5", "15m": "15", "30m": "30", "1h": "60",
             "2h": "120", "4h": "240", "6h": "360", "12h": "720", "1d": "D"}
_TF_OKX = {"1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H",
           "2h": "2H", "4h": "4H", "6h": "6H", "12h": "12H", "1d": "1D"}

_TF_KRAKEN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}

COLS = ["time", "open", "high", "low", "close", "volume"]

# Binance USDⓈ-M Futures (Perpetual, z.B. BTCUSDT.P in TradingView). Ist die Futures-API nicht erreichbar
# (Binance sperrt sie für manche Server-Standorte), wird automatisch auf Binance Spot zurückgefallen.
FAPI = "https://fapi.binance.com/fapi/v1/klines"
SPOT = "https://data-api.binance.vision/api/v3/klines"
DEFAULT_EXCHANGE = "binance"   # wird vom Agenten auf cfg["exchange"] gesetzt (für fetch_range im Backtest)
_noted = set()
LAST_SOURCE = None
ERRORS = {}   # letzter Fehler je Quelle (wird in state.json vermerkt)   # zuletzt genutzte Kursquelle (wird in state.json vermerkt)
_down = {}   # Quelle → Zahl der Fehlschläge in diesem Lauf (nach 3 Fehlern wird sie übersprungen)


def _note(msg):
    """Hinweis nur einmal pro Lauf ins Protokoll schreiben."""
    if msg not in _noted:
        _noted.add(msg)
        print(msg, flush=True)


def _frame(rows):
    df = pd.DataFrame(rows, columns=COLS)
    df["time"] = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    for c in COLS[1:]:
        df[c] = df[c].astype(float)
    return df.sort_values("time").reset_index(drop=True)


def fetch_ohlcv(exchange: str, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    """Liefert nur ABGESCHLOSSENE Kerzen (die laufende Kerze wird entfernt)."""
    ex = exchange.lower()
    if ex == "binance_futures":
        r = requests.get(FAPI, params={"symbol": symbol, "interval": timeframe, "limit": limit + 1}, timeout=15)
        r.raise_for_status()
        rows = [k[:6] for k in r.json()]
    elif ex == "binance":
        r = requests.get(SPOT,
                         params={"symbol": symbol, "interval": timeframe, "limit": limit + 1},
                         timeout=15)
        r.raise_for_status()
        rows = [k[:6] for k in r.json()]
    elif ex == "okx_swap":  # OKX USDT-Perpetual (BTC-USDT-SWAP)
        inst = symbol.replace("USDT", "-USDT-SWAP")
        r = requests.get("https://www.okx.com/api/v5/market/candles",
                         params={"instId": inst, "bar": _TF_OKX[timeframe], "limit": min(limit + 1, 300)},
                         timeout=15)
        r.raise_for_status()
        j = r.json()
        if j.get("code") not in ("0", 0):
            raise ValueError(f"OKX: {j.get('msg')}")
        rows = [k[:6] for k in j["data"]]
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


FALLBACK_ORDER = ["binance_futures", "okx_swap", "bybit", "binance", "kraken", "okx"]
FUTURES = ("binance_futures", "okx_swap", "bybit")   # Perpetuals; nur genutzt, wenn exchange eine davon ist


def fetch_with_fallback(exchange: str, symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    """Probiert zuerst die eingestellte Börse, dann automatisch die anderen."""
    order = [exchange] + [e for e in FALLBACK_ORDER if e != exchange and not
                          (e in FUTURES and exchange not in FUTURES)]
    errors = []
    for ex in order:
        if _down.get(ex, 0) >= 3 and ex != order[-1]:
            errors.append(f"{ex}: übersprungen")
            continue
        try:
            df = fetch_ohlcv(ex, symbol, timeframe, limit)
            if len(df) >= 100:
                global LAST_SOURCE
                LAST_SOURCE = ex
                if ex != exchange:
                    _note(f"⚠️ Kursdaten: {exchange} nicht erreichbar ({' | '.join(errors)[:160]}) → nutze {ex}")
                else:
                    _note(f"📡 Kursdaten: {ex}")
                return df
            errors.append(f"{ex}: zu wenig Kerzen")
        except Exception as e:  # nächste Börse versuchen
            _down[ex] = _down.get(ex, 0) + 1
            ERRORS[ex] = str(e)[:120]
            errors.append(f"{ex}: {str(e)[:80]}")
    raise RuntimeError(" | ".join(errors))


def fetch_range(symbol: str, timeframe: str, start, end) -> pd.DataFrame:
    """Historische Kerzen von Binance zwischen start und end (pd.Timestamp, UTC) – für den Backtest.
    Futures, wenn exchange = binance_futures (sonst/bei Sperre Spot). Nur abgeschlossene Kerzen."""
    if DEFAULT_EXCHANGE == "binance_futures" and _down.get("binance_futures", 0) < 3:
        try:
            df = _fetch_range(FAPI, symbol, timeframe, start, end, 1500)
            _note("📡 Backtest-Daten: binance_futures")
            return df
        except Exception as e:
            _down["binance_futures"] = _down.get("binance_futures", 0) + 1
            _note(f"⚠️ Backtest-Daten: binance_futures nicht erreichbar ({str(e)[:120]}) → nutze Binance Spot")
    return _fetch_range(SPOT, symbol, timeframe, start, end, 1000)


def _fetch_range(url, symbol, timeframe, start, end, page):
    s_ms, e_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    rows = []
    while s_ms < e_ms:
        r = requests.get(url, params={"symbol": symbol, "interval": timeframe, "startTime": s_ms,
                                      "endTime": e_ms, "limit": page}, timeout=20)
        r.raise_for_status()
        part = [k[:6] for k in r.json()]
        if not part:
            break
        rows += part
        s_ms = int(part[-1][0]) + 1
        if len(part) < page:
            break
    if not rows:
        raise RuntimeError(f"Binance: keine historischen Daten für {symbol} {timeframe}")
    df = _frame(rows).drop_duplicates("time").reset_index(drop=True)
    return df
