"""Compare your logged live trades (data/trades.csv) with the backtest. Run monthly."""
import json
import pathlib

import pandas as pd

from .notify import send

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    p = ROOT / "data" / "trades.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    if t.empty:
        return
    t["R"] = (t["exit"] - t["entry"]) / (t["entry"] - t["stop"])
    board = json.loads((ROOT / "data" / "scoreboard.json").read_text())["setups"]
    lines = ["**🧾 Live vs backtest**", "```", f"{'SETUP':<15}{'N':>4}{'LIVE_R':>8}{'BT_OOS_R':>9}  NOTE"]
    for name, g in t.groupby("setup"):
        live, bt = g["R"].mean(), board.get(name, {}).get("oos", {}).get("expectancy", float("nan"))
        note = "too few trades" if len(g) < 10 else ("DRIFTING: pause/review" if live <= 0 < bt else "ok")
        lines.append(f"{name:<15}{len(g):>4}{live:>+8.2f}{bt:>+9.2f}  {note}")
    lines += ["```", "_Need 30+ live trades before drawing conclusions._"]
    send("\n".join(lines))


if __name__ == "__main__":
    main()
