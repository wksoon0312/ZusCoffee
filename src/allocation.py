"""Tactical allocation: month-end market score -> target mix, daily TA decides if each asset is held.
Paper only. Run: python -m src.allocation"""
import json
import pathlib

import pandas as pd
import yaml

from .data import fetch
from .indicators import atr
from .notify import send

ROOT = pathlib.Path(__file__).resolve().parent.parent
SLEEVES = ("stocks", "gold", "bonds")


def scores(data, cfg):
    """Daily 0-3 score."""
    stock, gold, bond = (data[cfg["assets"][s]]["Close"] for s in SLEEVES)
    idx = stock.index.intersection(gold.index).intersection(bond.index)
    stock, gold, bond = stock[idx], gold[idx], bond[idx]
    vix = data[cfg["vix"]]["Close"].reindex(idx).ffill()
    n = cfg["momentum_days"]
    mom = stock.pct_change(n)
    s = ((stock > stock.rolling(cfg["ma_period"]).mean()).astype(int)
         + ((mom > bond.pct_change(n)) & (mom > gold.pct_change(n))).astype(int)
         + (vix < cfg["vix_below"]).astype(int))
    return s.iloc[max(cfg["ma_period"], n):]


def month_end(score):
    """Last score of each completed month."""
    m = score.groupby(score.index.to_period("M")).tail(1)
    last = score.index[-1]
    if (last + pd.offsets.BDay(1)).month == last.month:  # month still running
        m = m.iloc[:-1]
    return m


def ta_state(df, cfg, vol_mult=None):
    """1 = hold, 0 = cash. In on a breakout above MA, out on MA break or ATR stop."""
    c = df["Close"]
    ma = c.rolling(cfg["ma_period"]).mean()
    buy = (c > ma) & (c > df["High"].rolling(cfg["breakout_days"]).max().shift())
    if vol_mult:
        buy &= df["Volume"] > vol_mult * df["Volume"].rolling(cfg["breakout_days"]).mean()
    a = atr(df)
    state, stop, out = 0, 0.0, []
    for price, avg, go, rng in zip(c, ma, buy, a):
        if state and (price < avg or price <= stop):
            state = 0
        elif not state and go:
            state, stop = 1, price - cfg["atr_stop_mult"] * rng
        out.append(state)
    return pd.Series(out, index=c.index)


def perf(ret, weights, cost_pct):
    """Weights decided at a close apply from the next day. Cost is per round trip."""
    w = weights.shift().fillna(0)
    cost = w.diff().abs().sum(axis=1) * cost_pct / 100 / 2
    eq = (1 + (w * ret).sum(axis=1) - cost).cumprod()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"cagr": (eq.iloc[-1] ** (1 / years) - 1) * 100,
            "max_dd": (eq / eq.cummax() - 1).min() * 100}


def run(cfg, data):
    score = scores(data, cfg)
    idx = score.index
    monthly = month_end(score)
    table = {int(k): v for k, v in cfg["weights"].items()}
    target = pd.DataFrame([table[int(v)] for v in monthly], index=monthly.index, columns=list(SLEEVES)) / 100
    target = target.reindex(idx).ffill().dropna()
    idx = target.index

    state = pd.DataFrame({s: ta_state(data[cfg["assets"][s]], cfg,
                                      cfg.get("stock_vol_mult") if s == "stocks" else None)
                          for s in SLEEVES}).reindex(idx).ffill().fillna(0)
    held = target * state
    ret = pd.DataFrame({s: data[cfg["assets"][s]]["Close"].reindex(idx).pct_change() for s in SLEEVES}).fillna(0)
    bench = pd.DataFrame({"stocks": 0.6, "gold": 0.0, "bonds": 0.4}, index=idx)

    return {"asof": str(idx[-1].date()), "score_date": str(monthly.index[-1].date()),
            "score": int(monthly.iloc[-1]), "test_from": str(idx[0].date()),
            "target": {s: float(target[s].iloc[-1]) for s in SLEEVES},
            "hold": {s: float(held[s].iloc[-1]) for s in SLEEVES},
            "backtest": {"score + TA": perf(ret, held, cfg["cost_pct"]),
                         "score only": perf(ret, target, cfg["cost_pct"]),
                         "60/40": perf(ret, bench, cfg["cost_pct"])}}


def message(r, cfg, equity):
    lines = [f"**⚖️ Allocation (paper)** data {r['asof']} | score {r['score']}/3 on {r['score_date']}", "```",
             f"{'ASSET':<10}{'TARGET':>7}{'HOLD NOW':>10}{'USD':>8}"]
    for s in SLEEVES:
        lines.append(f"{cfg['assets'][s]:<10}{r['target'][s]:>7.0%}{r['hold'][s]:>10.0%}{r['hold'][s] * equity:>8.0f}")
    lines.append(f"{'CASH':<10}{'':>7}{1 - sum(r['hold'].values()):>10.0%}{(1 - sum(r['hold'].values())) * equity:>8.0f}")
    lines += ["", f"Backtest from {r['test_from']}", f"{'':<12}{'CAGR':>7}{'MAXDD':>8}"]
    for k, v in r["backtest"].items():
        lines.append(f"{k:<12}{v['cagr']:>6.1f}%{v['max_dd']:>7.1f}%")
    lines += ["```", "_Backtests are not promises. Not financial advice._"]
    return "\n".join(lines)


def main():
    cfg = yaml.safe_load((ROOT / "config" / "allocation.yml").read_text())
    acct = yaml.safe_load((ROOT / "config" / "watchlist.yml").read_text())["account"]
    symbols = [cfg["assets"][s] for s in SLEEVES] + [cfg["vix"]]
    data = fetch(symbols, period="max")
    if len(data) < len(symbols):
        send("⚠️ Allocation failed: missing data.")
        return
    r = run(cfg, data)
    (ROOT / "data" / "allocation.json").write_text(json.dumps(r, indent=2))
    send(message(r, cfg, acct["equity"]))


if __name__ == "__main__":
    main()
