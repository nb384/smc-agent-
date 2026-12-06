"""Signal-Versand: Konsole + Telegram."""
import os

import requests


def _fmt(p: float) -> str:
    return f"{p:,.2f}" if p >= 100 else f"{p:.4f}" if p >= 1 else f"{p:.6f}"


def format_signal(sig) -> str:
    arrow = "🟢 LONG" if sig.direction == "LONG" else "🔴 SHORT"
    risk_pct = abs(sig.entry - sig.sl) / sig.entry * 100
    lines = [
        f"{arrow}  <b>{sig.symbol}</b>   ({sig.ltf} Entry / {sig.htf} Bias)",
        f"Status: <b>{sig.status}</b>   Score: <b>{sig.score}/100</b>",
        "",
        f"Entry:  <code>{_fmt(sig.entry)}</code>",
        f"SL:     <code>{_fmt(sig.sl)}</code>  ({risk_pct:.2f} %)",
        f"TP1:    <code>{_fmt(sig.tp1)}</code>  (CRV {sig.rr})",
    ]
    if sig.tp2:
        rr2 = abs(sig.tp2 - sig.entry) / abs(sig.entry - sig.sl)
        lines.append(f"TP2:    <code>{_fmt(sig.tp2)}</code>  (CRV {rr2:.2f})")
    lines += ["", "<b>Konfluenzen:</b>"] + [f"• {r}" for r in sig.reasons]
    lines += ["", "<i>Keine Anlageberatung. Risiko pro Trade begrenzen.</i>"]
    return "\n".join(lines)


class Notifier:
    def __init__(self, cfg: dict):
        n = cfg.get("notify", {})
        self.console = n.get("console", True)
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.telegram = n.get("telegram", True) and bool(self.token and self.chat_id)
        if n.get("telegram", True) and not self.telegram:
            print("⚠️  Telegram nicht konfiguriert (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID fehlen) – nur Konsole.")

    def send_text(self, text: str):
        if self.console:
            import re
            print(re.sub(r"</?[a-z]+>", "", text) + "\n" + "-" * 50)
        if self.telegram:
            try:
                r = requests.post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                                  json={"chat_id": self.chat_id, "text": text, "parse_mode": "HTML",
                                        "disable_web_page_preview": True}, timeout=15)
                if not r.ok:
                    print(f"Telegram-Fehler: {r.status_code} {r.text[:200]}")
            except requests.RequestException as e:
                print(f"Telegram nicht erreichbar: {e}")

    def send(self, sig):
        self.send_text(format_signal(sig))
