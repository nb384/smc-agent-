"""SMC Trading Agent – scannt Krypto-Märkte und schickt Smart-Money-Signale.

Start:
    python agent.py            # Dauerbetrieb (scannt alle scan_interval Sekunden)
    python agent.py --once     # einmal scannen und beenden (z.B. für Cron)
    python agent.py --test     # Testnachricht an Telegram senden
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from data import fetch_with_fallback
from notifier import Notifier
from strategy import analyze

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


def scan(cfg: dict, notifier: Notifier, state: dict) -> int:
    sent = 0
    failed = []
    for sym in cfg["symbols"]:
        try:
            ltf = fetch_with_fallback(cfg["exchange"], sym, cfg["ltf"], 300)
            htf = fetch_with_fallback(cfg["exchange"], sym, cfg["htf"], 300)
        except Exception as e:
            print(f"[{sym}] Daten-Fehler: {e}")
            failed.append(f"{sym}: {str(e)[:150]}")
            continue
        for sig in analyze(sym, ltf, htf, cfg):
            if sig.key in state["sent"]:
                continue
            notifier.send(sig)
            state["sent"][sig.key] = datetime.now(timezone.utc).isoformat()
            sent += 1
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
    ap.add_argument("--config", default=str(BASE / "config.yaml"))
    args = ap.parse_args()

    load_env()
    cfg = yaml.safe_load(Path(args.config).read_text())
    notifier = Notifier(cfg)

    if args.test:
        notifier.send_text("✅ <b>SMC Agent</b> ist verbunden – Signale kommen hier an.")
        return

    state = load_state()
    print(f"SMC Agent gestartet – {len(cfg['symbols'])} Märkte, {cfg['htf']}/{cfg['ltf']}, Börse: {cfg['exchange']}")
    while True:
        t0 = time.time()
        n = scan(cfg, notifier, state)
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  Scan fertig – {n} neue(s) Signal(e)")
        if args.once:
            break
        time.sleep(max(5, cfg["scan_interval"] - (time.time() - t0)))


if __name__ == "__main__":
    main()
