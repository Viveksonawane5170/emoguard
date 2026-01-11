# api_handler.py

import requests
from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

def send_telegram_alert(message: str) -> bool:
    """
    Sends alert to Telegram.
    Returns True if success else False.
    """
    if not TELEGRAM_BOT_TOKEN or "PASTE" in TELEGRAM_BOT_TOKEN:
        print("[WARN] Telegram token not set. Alert not sent.")
        return False

    if not TELEGRAM_CHAT_ID or "PASTE" in TELEGRAM_CHAT_ID:
        print("[WARN] Telegram chat id not set. Alert not sent.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}

    try:
        res = requests.post(url, data=payload, timeout=8)
        return res.status_code == 200
    except Exception as e:
        print("Telegram API error:", e)
        return False


def send_alert(message: str) -> bool:
    """
    Main alert function.
    You can add SMS/Email later.
    """
    return send_telegram_alert(message)
