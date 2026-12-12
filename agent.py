"""SMC Trading Agent – scannt Krypto-Märkte und schickt Smart-Money-Signale.

Start:
    python agent.py            # Dauerbetrieb (scannt alle scan_interval Sekunden)
    python agent.py --once     # einmal scannen und beenden (z.B. für Cron)
    python agent.py --test     # Testnachricht an Telegram senden
    python agent.py --daily    # Tagesstatistik sofort senden
    python agent.py --backtest --duration 50   # 50 Min. vergangene Tage backtesten
"""
import argparse
import subprocess
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

import data
from data import fetch_with_fallback
from notifier import Notifier
from strategy import analyze
import tracker
import learner
import stats
import backtest

BASE = Path(__file__).parent
STATE_FILE = BASE / "state.json"


def load_env():
    env = BASE / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {"sent": {}}


def save_state(state: dict):
    # nur die letzten 500 Signale merken
    state["sent"] = dict(sorted(state["sent"].items(), key=lambda kv: kv[1])[-500:])
    STATE_FILE.write_text(json.dumps(state, indent=2))


def scan(cfg: dict, notifier: Notifier, state: dict, morning: bool = True) -> int:
    sent = 0
    failed = []
    tfs = cfg.get("timeframes") or [{"ltf": cfg["ltf"], "htf": cfg["htf"]}]
    learn = learner.build(state, cfg)
    if learn["active"]:
        print(f"🧠 Lernen aktiv: {learn['n']} Trades, {len(learn['deltas'])} Merkmale angepasst")
    signals_on = stats.signal_hours(cfg)
    if signals_on and morning:
        msg = backtest.night_summary(state, cfg)   # erster Scan am Morgen: Ergebnis des Nacht-Backtests
        if msg:
            notifier.send_text(msg)
            state["bt_night"] = {}
    for sym in cfg["symbols"]:
        cache = {}
        for tf in (tfs if signals_on else []):   # außerhalb der Setup-Zeit keine neuen Signale, nur Tracking
            try:
                for t in (tf["ltf"], tf["htf"]):
                    if t not in cache:
                        cache[t] = fetch_with_fallback(cfg["exchange"], sym, t, 300)
            except Exception as e:
                print(f"[{sym} {tf['ltf']}] Daten-Fehler: {e}")
                failed.append(f"{sym} {tf['ltf']}: {str(e)[:150]}")
                continue
            for sig in analyze(sym, cache[tf["ltf"]], cache[tf["htf"]], cfg, tf, learn):
                if sig.key in state["sent"]:
                    continue
                # kein zweites Signal für dieselbe Zone: läuft schon ein Trade in gleicher Richtung mit ähnlichem Entry?
                risk = abs(sig.entry - sig.sl)
                if any(p["symbol"] == sym and p["long"] == (sig.direction == "LONG") and abs(p["entry"] - sig.entry) <= risk
                       for p in state.get("open", {}).values()):
                    state["sent"][sig.key] = datetime.now(timezone.utc).isoformat()
                    print(f"[{sym}] Doppeltes Setup übersprungen ({sig.ltf} {sig.model} @ {sig.entry:.6g})")
                    continue
                msg_id = notifier.send(sig)
                state["sent"][sig.key] = datetime.now(timezone.utc).isoformat()
                tracker.register(state, sig, float(cache[tf["ltf"]]["close"].iloc[-1]), msg_id, cfg)
                stats.log(state, "signal", {"symbol": sym, "ltf": sig.ltf})
                sent += 1
        # laufende Trades prüfen (Zone nah? Entry? TP / SL?) – neue Signale starten ab der nächsten Kerze
        try:
            tracker.update(state, sym, cache, fetch_with_fallback, cfg, notifier)
        except Exception as e:
            print(f"[{sym}] Tracking-Fehler: {e}")
    # Lern-Bericht alle x abgeschlossenen Trades
    every = cfg.get("learning", {}).get("report_every", 10)
    n_closed = state.get("closed_total", 0)
    if every and n_closed >= state.get("last_report_n", 0) + every:
        notifier.send_text(learner.report(state, cfg))
        state["last_report_n"] = n_closed
    # Tagesstatistik einmal am Tag
    if stats.due(state, cfg):
        notifier.send_text(stats.report(state))
        stats.mark_sent(state)
    if failed:
        _alert_data_error(notifier, state, failed)
    save_state(state)
    return sent


def _alert_data_error(notifier: Notifier, state: dict, failed: list):
    """Bei Datenproblemen höchstens alle 6 Stunden eine Warnung schicken."""
    now = datetime.now(timezone.utc)
    last = state.get("last_error_alert")
    if last and (now - datetime.fromisoformat(last)).total_seconds() < 6 * 3600:
        return
    notifier.send_text("⚠️ <b>SMC Agent: keine Kursdaten</b>\n" + "\n".join(f"• {f}" for f in failed[:5]))
    state["last_error_alert"] = now.isoformat()


def main():
    ap = argparse.ArgumentParser(description="SMC Krypto Trading Agent")
    ap.add_argument("--once", action="store_true", help="einmal scannen und beenden")
    ap.add_argument("--test", action="store_true", help="Telegram-Testnachricht senden")
    ap.add_argument("--report", action="store_true", help="Lern-Bericht an Telegram senden")
    ap.add_argument("--backtest", action="store_true", help="Backtest jetzt laufen lassen (mit --duration)")
    ap.add_argument("--daily", action="store_true", help="Tagesstatistik jetzt an Telegram senden")
    ap.add_argument("--duration", type=float, default=0, help="Dauerbetrieb für x Minuten, dann beenden (GitHub)")
    ap.add_argument("--git", action="store_true", help="state.json nach jeder Änderung committen/pushen")
    ap.add_argument("--config", default=str(BASE / "config.yaml"))
    args = ap.parse_args()

    load_env()
    cfg = yaml.safe_load(Path(args.config).read_text())
    data.DEFAULT_EXCHANGE = cfg.get("exchange", "binance")  # Backtest nutzt dieselbe Kursquelle
    notifier = Notifier(cfg)

    if args.test:
        notifier.send_text("✅ <b>SMC Agent</b> ist verbunden – Signale kommen hier an.")
        return

    if args.git:
        git_refresh()   # neuesten Stand holen (ein wartender GitHub-Lauf hat sonst eine alte state.json)
    state = load_state()
    if args.report:
        notifier.send_text(learner.report(state, cfg))
        return
    if args.daily:
        notifier.send_text(stats.report(state))
        return
    tfs = cfg.get("timeframes") or [{"ltf": cfg["ltf"], "htf": cfg["htf"]}]
    print(f"SMC Agent gestartet – {len(cfg['symbols'])} Märkte, "
          f"{', '.join(t['htf'] + '/' + t['ltf'] for t in tfs)}, Börse: {cfg['exchange']}")
    start = time.time()
    interval = cfg.get("scan_interval", 60)
    while True:
        t0 = time.time()
        try:
            n = scan(cfg, notifier, state, morning=not args.backtest)
            print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  Scan fertig – {n} neue(s) Signal(e)", flush=True)
        except Exception as e:  # ein Fehler soll den Dauerbetrieb nicht beenden
            print(f"Scan-Fehler: {e}", flush=True)
            if args.once:
                raise
        # Nacht: freie Zeit für den Backtest nutzen (oder Modus --backtest)
        if (args.backtest or not stats.signal_hours(cfg)) and cfg.get("backtest", {}).get("enabled", True):
            left = args.duration * 60 - (time.time() - start) if args.duration else 1e9
            if left > 5 * 60:
                run_backtest_unit(cfg, state)
        if data.LAST_SOURCE and (state.get("datenquelle") != data.LAST_SOURCE
                                 or state.get("datenquelle_fehler") != data.ERRORS):
            state["datenquelle"] = data.LAST_SOURCE  # sichtbar in state.json: binance_futures oder Rückfall
            state["datenquelle_fehler"] = dict(data.ERRORS)
            save_state(state)
        if args.git:
            git_sync(state)
        if args.once:
            break
        if args.duration and time.time() - start + interval > args.duration * 60:
            print("Laufzeit erreicht – der nächste GitHub-Lauf übernimmt.")
            break
        time.sleep(max(5, interval - (time.time() - t0)))
    if args.backtest:  # manueller Backtest: Ergebnis direkt schicken
        msg = backtest.night_summary(state, cfg)
        if msg:
            notifier.send_text(msg.replace("Nacht-Backtest", "Backtest").replace(" Ab 6 Uhr kommen wieder Setups.", ""))
            state["bt_night"] = {}
            save_state(state)
            if args.git:
                git_sync(state)


def run_backtest_unit(cfg: dict, state: dict):
    unit = backtest.next_unit(state, cfg)
    if not unit:
        return
    try:
        backtest.run_unit(state, cfg, *unit)
    except Exception as e:
        print(f"Backtest-Fehler {unit[0]} {unit[1]['ltf']}: {e}")
        # Tag überspringen, damit ein Datenfehler den Backtest nicht dauerhaft blockiert
        k = f"{unit[0]}|{unit[1]['ltf']}"
        bt = state["bt"]
        bt["cursor"][k] = (datetime.fromisoformat(bt["cursor"][k]) - timedelta(days=1)).isoformat()
        bt["days"][k] = bt["days"].get(k, 0) + 1
    save_state(state)


def _git(*a):
    return subprocess.run(["git", *a], cwd=BASE, capture_output=True, text=True)


def git_refresh():
    """Beim Start den aktuellen Stand von GitHub holen. Ein Lauf, der in der Warteschlange stand,
    hat sonst die state.json von dem Zeitpunkt, als er angestoßen wurde (bis zu 1 Std. alt)."""
    if _git("fetch", "origin", "main").returncode == 0:
        _git("reset", "--hard", "FETCH_HEAD")
        print("Aktueller Stand von GitHub geladen.")


def git_sync(state: dict):
    """state.json sichern (offene Trades, Lern-Daten), nur wenn sich etwas geändert hat."""
    _git("add", "state.json")
    if _git("diff", "--cached", "--quiet").returncode == 0:
        return
    _git("commit", "-m", "Signale aktualisiert")
    for _ in range(3):
        _git("fetch", "origin", "main")
        if _git("rebase", "FETCH_HEAD").returncode != 0:
            # Konflikt bei state.json: es läuft immer nur ein Bot – sein Stand ist der aktuelle.
            # Andere Dateien (z. B. neu hochgeladener Code) bleiben so, wie sie auf GitHub sind.
            _git("rebase", "--abort")
            _git("reset", "--hard", "FETCH_HEAD")
            save_state(state)
            _git("add", "state.json")
            _git("commit", "-m", "Signale aktualisiert")
        if _git("push", "origin", "HEAD:main").returncode == 0:
            return
        time.sleep(3)
    print("⚠️  state.json konnte nicht gepusht werden – nächster Versuch beim nächsten Scan.")


if __name__ == "__main__":
    main()
