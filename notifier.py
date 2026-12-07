"""Signal-Versand: Konsole + Telegram."""
import os
import re

import requests


def _fmt(p: float) -> str:
    return f"{p:,.2f}" if p >= 100 else f"{p:.4f}" if p >= 1 else f"{p:.6f}"


def format_signal(sig) -> str:
    arrow = "🟢 LONG" if sig.direction == "LONG" else "🔴 SHORT"
    risk_pct = abs(sig.entry - sig.sl) / sig.entry * 100
    counter = getattr(sig, "trend_mode", "MIT TREND") == "GEGEN TREND"
    mode = "⚠️ <b>GEGEN TREND</b>" if counter else "✅ <b>MIT TREND</b>"
    lines = [
        f"{arrow}  <b>{sig.symbol}</b>   ({sig.ltf} Entry / {sig.htf} Bias)",
        f"{mode} · {getattr(sig, 'structure', '')} · {getattr(sig, 'model', '')}",
        f"Status: <b>{sig.status}</b>   Score: <b>{sig.score}/100</b>",
        "",
        f"Entry:  <code>{_fmt(sig.entry)}</code>",
        f"SL:     <code>{_fmt(sig.sl)}</code>  ({risk_pct:.2f} %)",
    ]
    src = list(getattr(sig, "tp_src", []) or [])
    risk = abs(sig.entry - sig.sl)
    for n, tp in enumerate((sig.tp1, sig.tp2, getattr(sig, "tp3", None)), 1):
        if tp:
            tag = f" · {src[n - 1]}" if len(src) >= n else ""
            lines.append(f"TP{n}:    <code>{_fmt(tp)}</code>  (CRV {abs(tp - sig.entry) / risk:.2f}){tag}")
    lines += ["", "<b>Konfluenzen:</b>"] + [f"• {r}" for r in sig.reasons]
    if counter:
        lines += ["", "💡 <i>Gegen-Trend: kleinere Position, TP1 sichern, SL danach auf Entry.</i>"]
    lines += ["", "<i>Keine Anlageberatung. Risiko pro Trade begrenzen.</i>"]
    return "\n".join(lines)


_TOKEN_RE = re.compile(r"\d{6,}:[A-Za-z0-9_-]{30,}")


def _clean_token(raw: str | None) -> str | None:
    """Holt den echten Token heraus – auch wenn Leerzeichen, Zeilenumbrüche,
    'bot' davor oder die ganze BotFather-Nachricht mitkopiert wurden."""
    if not raw:
        return None
    m = _TOKEN_RE.search(raw)
    if m:
        if m.group(0) != raw:
            print("ℹ️  Token enthielt zusätzliche Zeichen – wurde automatisch bereinigt.")
        return m.group(0)
    print(f"⚠️  Token hat ein ungültiges Format ({len(raw.strip())} Zeichen, "
          f"Doppelpunkt vorhanden: {':' in raw}). Erwartet: Ziffern, ':' und ca. 35 Zeichen.")
    return raw.strip()


def _clean_chat_id(raw: str | None) -> str | None:
    if not raw:
        return None
    m = re.search(r"-?\d{5,}", raw)
    return m.group(0) if m else raw.strip()


class Notifier:
    def __init__(self, cfg: dict):
        n = cfg.get("notify", {})
        self.console = n.get("console", True)
        self.token = _clean_token(os.getenv("TELEGRAM_BOT_TOKEN"))
        self.chat_id = _clean_chat_id(os.getenv("TELEGRAM_CHAT_ID"))
        self.telegram = n.get("telegram", True) and bool(self.token and self.chat_id)
        if n.get("telegram", True) and not self.telegram:
            missing = [k for k, v in (("TELEGRAM_BOT_TOKEN", self.token), ("TELEGRAM_CHAT_ID", self.chat_id)) if not v]
            print(f"⚠️  Telegram nicht konfiguriert (fehlt: {', '.join(missing)}) – nur Konsole.")

    def send_text(self, text: str, reply_to=None):
        """Schickt die Nachricht; gibt die Telegram-message_id zurück (für Antworten auf das Signal)."""
        if self.console:
            print(re.sub(r"</?[a-z]+>", "", text) + "\n" + "-" * 50)
        if self.telegram:
            payload = {"chat_id": self.chat_id, "text": text, "parse_mode": "HTML",
                       "disable_web_page_preview": True}
            if reply_to:
                payload["reply_to_message_id"] = reply_to
                payload["allow_sending_without_reply"] = True
            try:
                r = requests.post(f"https://api.telegram.org/bot{self.token}/sendMessage", json=payload, timeout=15)
                if not r.ok:
                    print(f"Telegram-Fehler: {r.status_code} {r.text[:200]}")
                    return None
                return r.json().get("result", {}).get("message_id")
            except requests.RequestException as e:
                print(f"Telegram nicht erreichbar: {e}")
        return None

    def send(self, sig):
        return self.send_text(format_signal(sig))
