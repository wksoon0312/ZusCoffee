"""Daily digest: validated setups -> trade tickets with historical odds, plus open-position checks."""
import csv
import json
import math
import pathlib
from datetime import datetime, timezone

import pandas as pd
import yaml

from .data import earnings_within, fetch
from .indicators import atr, rsi
from .notify import send
from .risk import risk_table
from .setups import EXITS, REGISTRY, ema_up

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_scoreboard():
    p = ROOT / "data" / "scoreboard.json"
    return json.loads(p.read_text()) if p.exists() else {"setups": {}}


def load_positions():
    p = ROOT / "data" / "positions.csv"
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("symbol")]


def make_ticket(sym, name, df, sc, acct, odds, check_earnings=True):
    ex = sc["exit"]
    close = float(df["Close"].iloc[-1])
    risk = ex["atr_stop_mult"] * float(atr(df).iloc[-1])
    stop, target = close - risk, close + ex["reward_risk"] * risk
    shares = math.floor(acct["equity"] * acct["risk_pct"] / 100 / risk)
    shares = min(shares, math.floor(acct["equity"] * acct["max_position_pct"] / 100 / close))
    oos = odds["oos"].get("expectancy", 0)
    a = odds["all"]
    goal = "sell on EMA cross down" if name in EXITS else f"target {target:.2f}"
    t = (f"🟢 **{sym}** | {name}\n"
         f"   odds: {a['win_rate']:.0f}% win | {a['expectancy']:+.2f}R all, {oos:+.2f}R OOS | "
         f"{a['n']} trades | avg hold {a['avg_hold']:.0f}d\n"
         f"   ref {close:.2f} (use a limit near this) | stop {stop:.2f} | {goal} | "
         f"max hold {ex['max_hold']}d | size {shares} sh")
    if shares < 1:
        t += "\n   ⚠️ position size < 1 share at your risk settings"
    if check_earnings and earnings_within(sym):
        t += "\n   ⚠️ earnings within 5 days: consider skipping"
    return t


def position_flags(positions, data, cfg):
    lines = []
    for p in positions:
        df = data.get(p["symbol"])
        if df is None:
            continue
        entry, stop = float(p["entry"]), float(p["stop"])
        target = float(p.get("target") or "inf")  # leave blank for ema_cross
        close, low, high = float(df["Close"].iloc[-1]), float(df["Low"].iloc[-1]), float(df["High"].iloc[-1])
        flag = ""
        if low <= stop:
            flag = " 🚨 STOP HIT"
        elif high >= target:
            flag = " 🎯 TARGET HIT"
        elif p.get("setup") in EXITS and bool(EXITS[p["setup"]](df, {}).iloc[-1]):
            flag = " 🔻 EMA SELL"
        else:
            mh = cfg["setups"].get(p.get("setup", ""), {}).get("exit", {}).get("max_hold")
            if mh and p.get("entry_date"):
                held = int((df.index > pd.Timestamp(p["entry_date"])).sum())
                if held >= int(mh):
                    flag = f" ⏰ TIME STOP ({held}d held)"
        lines.append(f"{p['symbol']} ({p.get('setup', '?')}): {close:.2f} ({(close / entry - 1) * 100:+.1f}%){flag}")
    return lines


def ema_signal(df):
    up = ema_up(df)
    now = bool(up.iloc[-1])
    if now != bool(up.iloc[-2]):
        return "BUY" if now else "SELL"
    return "IN" if now else "OUT"


def build_message(cfg, data, board, positions, check_earnings=True) -> str:
    asof = max(df.index[-1] for df in data.values()).date()
    out = [f"**📊 US Daily Digest** (data as of {asof})", ""]

    tickets, skipped = [], []
    for name, sc in cfg["setups"].items():
        if not sc.get("enabled", True):
            continue
        odds = board["setups"].get(name)
        if not odds or not odds["passed"]:
            skipped.append(name)
            continue
        for sym, df in data.items():
            if len(df) > 210 and bool(REGISTRY[name](df, sc.get("params", {})).iloc[-1]):
                tickets.append(make_ticket(sym, name, df, sc, cfg["account"], odds, check_earnings))

    out.append("**Trade tickets**")
    out += tickets if tickets else ["No signals from validated setups today."]
    if skipped:
        out.append(f"_Not validated (no tickets): {', '.join(skipped)}_")

    pos_lines = position_flags(positions, data, cfg)
    if pos_lines:
        out += ["", "**Open positions**"] + pos_lines

    out += ["", "```", f"{'SYM':<6}{'CLOSE':>9}{'vsMA200':>9}{'RSI14':>7}{'EMA':>6}"]
    for s, df in data.items():
        if len(df) < 205:
            continue
        c = df["Close"]
        out.append(f"{s:<6}{c.iloc[-1]:>9.2f}{(c.iloc[-1] / c.rolling(200).mean().iloc[-1] - 1) * 100:>8.1f}%"
                   f"{rsi(c).iloc[-1]:>7.0f}{ema_signal(df):>6}")
    out += ["```", risk_table(cfg, data, board, positions, position_flags),
            "_Information only, not financial advice._"]
    return "\n".join(out)


def main():
    cfg = yaml.safe_load((ROOT / "config" / "watchlist.yml").read_text())
    data = fetch(cfg["symbols"], period="2y")
    if not data:
        send("⚠️ Digest failed: no data fetched.")
        return
    msg = build_message(cfg, data, load_scoreboard(), load_positions())
    asof = max(df.index[-1] for df in data.values()).date()
    now_et = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    exp = pd.offsets.BDay().rollback((now_et - pd.Timedelta(hours=16, minutes=30)).normalize()).date()
    if asof < exp:
        msg += f"\n⚠️ STALE DATA: latest bar {asof}, expected {exp}"
    msg += f"\n_generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC_"
    send(msg)


if __name__ == "__main__":
    main()
