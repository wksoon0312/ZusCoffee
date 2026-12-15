import os
import requests


def send(message: str) -> None:
    """Post to Discord via webhook. Prints to console if no webhook is set (dry run)."""
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        print(message)
        return
    # Discord limit is 2000 chars per message
    for i in range(0, len(message), 1900):
        r = requests.post(url, json={"content": message[i:i + 1900]}, timeout=15)
        r.raise_for_status()
