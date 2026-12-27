import json
import os
import re
from datetime import datetime, timezone

import requests


def send(message: str) -> None:
    """Post the report to Discord as a .md file. Prints if no webhook is set."""
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        print(message)
        return
    # name the file after the report's first line
    title = message.strip().split("\n")[0].split("(")[0]
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "report"
    name = f"{slug}-{datetime.now(timezone.utc):%Y-%m-%d}.md"

    requests.post(url, data={"payload_json": json.dumps({"content": title.strip()})},
                  files={"files[0]": (name, message.encode("utf-8"), "text/markdown")},
                  timeout=30).raise_for_status()
