import json
import os
import re
from datetime import datetime, timezone

import requests


def send(message: str) -> None:
    """Post to Discord and attach the same report as a .md file. Prints if no webhook is set."""
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        print(message)
        return
    # name the file after the report's first line
    title = message.strip().split("\n")[0].split("(")[0]
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "report"
    name = f"{slug}-{datetime.now(timezone.utc):%Y-%m-%d}.md"

    # Discord limit is 2000 chars per message: split on lines and keep code blocks closed
    chunks, cur, in_code = [], "", False
    for line in message.split("\n"):
        line = line[:1800]
        if cur and len(cur) + len(line) > 1900:
            chunks.append(cur + ("```" if in_code else ""))
            cur = "```\n" if in_code else ""
        cur += line + "\n"
        if line.startswith("```"):
            in_code = not in_code
    chunks.append(cur)

    for chunk in chunks:
        requests.post(url, json={"content": chunk}, timeout=15).raise_for_status()
    requests.post(url, data={"payload_json": json.dumps({"content": "📎 Copy/download"})},
                  files={"files[0]": (name, message.encode("utf-8"), "text/markdown")},
                  timeout=30).raise_for_status()
