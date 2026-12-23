"""Weekly research: backtest every setup on the watchlist, split in-sample / out-of-sample,
decide which setups pass, write data/scoreboard.json and post it to Discord."""
import json
import pathlib
from datetime import datetime, timezone

import pandas as pd
import yaml

from .backtest import simulate, stats
from .data import earnings_dates, fetch
from .filters import baseline_mask, make_context, signal
from .notify import send

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "scoreboard.json"


def drop_earnings(trades: list, dates: list) -> list:
    """Remove trades whose entry..exit window contains an earnings date."""
    if not dates:
        return trades
    ds = pd.DatetimeIndex(dates)
    return [t for t in trades if not ((ds >= t["entry_date"]) & (ds <= t["exit_date"])).any()]


def run_research(cfg: dict, data: dict, earnings: dict = None) -> dict:
    rc, fl = cfg["research"], cfg.get("filters", {})
    earnings = earnings or {}
    ctx = make_context(cfg, data)
    first = min(df.index[0] for df in data.values())
    last = max(df.index[-1] for df in data.values())
    split = first + (last - first) * (1 - rc["oos_fraction"])
    desc = []
    if fl.get("regime", {}).get("enabled"):
        desc.append(f"regime SPY>MA{fl['regime'].get('ma_period', 200)}")
    if fl.get("relative_strength", {}).get("enabled"):
        desc.append(f"RS vs SPY {fl['relative_strength'].get('lookback', 63)}d")
    if earnings:
        desc.append("earnings excluded")
    board = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "split_date": str(split.date()), "filters": ", ".join(desc) or "none", "setups": {}}

    for name, sc in cfg["setups"].items():
        rows, base_rows = [], []
        for sym, df in data.items():
            ed = earnings.get(sym, [])
            rows += drop_earnings(
                simulate(df, signal(name, sym, df, sc, ctx), sc["exit"], rc["cost_pct"], sym), ed)
            # baseline: enter on every bar (when flat), same exits, same regime filter.
            base_rows += drop_earnings(
                simulate(df, baseline_mask(df, ctx), sc["exit"], rc["cost_pct"], sym), ed)
        t = pd.DataFrame(rows)
        base_exp = float(pd.DataFrame(base_rows)["R"].mean()) if base_rows else 0.0
        if t.empty:
            board["setups"][name] = {"all": {"n": 0}, "is": {"n": 0}, "oos": {"n": 0},
                                     "baseline_exp": base_exp, "passed": False, "reasons": ["no trades"]}
            continue
        t = t.sort_values("entry_date")
        s_all = stats(t)
        s_is, s_oos = stats(t[t["entry_date"] < split]), stats(t[t["entry_date"] >= split])

        reasons = []
        if s_all["n"] < rc["min_trades"]:
            reasons.append(f"only {s_all['n']} trades (<{rc['min_trades']})")
        if s_oos["n"] < rc["min_oos_trades"]:
            reasons.append(f"only {s_oos['n']} OOS trades (<{rc['min_oos_trades']})")
        if s_is.get("expectancy", 0) <= 0:
            reasons.append("in-sample expectancy <= 0")
        if s_oos.get("expectancy", 0) <= 0:
            reasons.append("OOS expectancy <= 0")
        edge = rc.get("min_edge_vs_baseline", 0.10)
        if s_all["expectancy"] < base_exp + edge:
            reasons.append(f"does not beat always-in baseline ({base_exp:+.2f}R) by {edge}R")
        if s_all["tstat"] < rc["min_tstat"]:
            reasons.append(f"t-stat {s_all['tstat']:.1f} < {rc['min_tstat']}")
        board["setups"][name] = {"all": s_all, "is": s_is, "oos": s_oos,
                                 "baseline_exp": base_exp, "passed": not reasons, "reasons": reasons}
    return board


def format_board(board: dict) -> str:
    lines = [f"**🔬 Weekly Research** (OOS starts {board['split_date']})",
             f"_Filters: {board.get('filters', 'none')}_", "```",
             f"{'SETUP':<15}{'N':>5}{'WIN%':>6}{'EXP':>7}{'BASE':>7}{'OOS_N':>6}{'OOS_EXP':>8}{'T':>5}  RESULT"]
    for name, b in board["setups"].items():
        a, o = b["all"], b["oos"]
        if a["n"] == 0:
            lines.append(f"{name:<15}{0:>5}  no trades")
            continue
        lines.append(f"{name:<15}{a['n']:>5}{a['win_rate']:>6.0f}{a['expectancy']:>+7.2f}{b['baseline_exp']:>+7.2f}"
                     f"{o['n']:>6}{o.get('expectancy', 0):>+8.2f}{a['tstat']:>5.1f}  "
                     f"{'PASS' if b['passed'] else 'fail'}")
    lines.append("```")
    for name, b in board["setups"].items():
        if not b["passed"] and b["reasons"]:
            lines.append(f"- {name}: {'; '.join(b['reasons'])}")
    lines.append("_EXP = avg R per trade after costs; BASE = same exits entering on every bar (same regime). "
                 "Backtests are not promises._")
    return "\n".join(lines)


def main():
    cfg = yaml.safe_load((ROOT / "config" / "watchlist.yml").read_text())
    data = fetch(cfg["symbols"], period=cfg["research"]["period"])
    if not data:
        send("⚠️ Research failed: no data fetched.")
        return
    earnings = {}
    if cfg.get("filters", {}).get("earnings_exclude_in_backtest"):
        earnings = {s: earnings_dates(s) for s in data}
        if not any(earnings.values()):
            print("[warn] no earnings dates fetched; earnings exclusion inactive")
            earnings = {}
    board = run_research(cfg, data, earnings)
    OUT.write_text(json.dumps(board, indent=2))
    send(format_board(board))


if __name__ == "__main__":
    main()
