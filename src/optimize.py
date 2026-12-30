"""Plan A: maximum-Sharpe weights, shown beside minimum-variance and a brute-force grid, tested walk-forward.
Paper only. Posts to Discord (prints if no webhook). Run: python -m src.optimize"""
import itertools

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

from .notify import send

ASSETS = ["SPY", "SCHD", "IEF", "GLD", "BIL"]
CASH = "BIL"                                   # cash proxy with history back to 2007
CAPS = {"SPY": .5, "SCHD": .5, "IEF": .5, "GLD": .5, "BIL": .2}
WHT = {"SPY": .30, "SCHD": .30}                # US dividend withholding (Malaysian investor)
BENCH = {"SPY": .4, "GLD": .3, "IEF": .3}
WINDOW = 60          # months used to fit
SHRINK = 0.5         # pull non-cash mean returns toward their average
COST_PCT = 0.10      # round trip, same convention as allocation.py
STEP = 5             # grid step, % of portfolio


def fetch_returns():
    """Monthly total returns after withholding, completed months only."""
    cols = {}
    for s in ASSETS:
        df = yf.Ticker(s).history(period="max", auto_adjust=False).dropna(subset=["Close"])
        if df.empty:
            raise RuntimeError(f"no data for {s}")
        df.index = df.index.tz_localize(None)
        prev = df["Close"].shift()
        daily = (df["Close"] + df["Dividends"] * (1 - WHT.get(s, 0))) / prev - 1
        cols[s] = daily.iloc[1:]
    d = pd.DataFrame(cols).dropna()
    m = (1 + d).groupby(d.index.to_period("M")).prod() - 1
    last = d.index[-1]
    if (last + pd.offsets.BDay(1)).month == last.month:   # month still running
        m = m.iloc[:-1]
    return m


def estimate(r):
    mu = r.mean()
    risky = [s for s in r.columns if s != CASH]
    mu[risky] = (1 - SHRINK) * mu[risky] + SHRINK * mu[risky].mean()
    return mu, r.cov()


def solve(r, kind):
    """kind: 'sharpe' or 'minvar'. Long only, fully invested, capped."""
    mu, cov = estimate(r)
    m, C = mu.values * 12, cov.values * 12
    rf = m[list(r.columns).index(CASH)]

    def minvar(w):
        return w @ C @ w * 100

    def neg_sharpe(w):
        return -(w @ m - rf) / np.sqrt(w @ C @ w)

    bounds = [(0, CAPS[s]) for s in r.columns]
    x0 = np.full(len(r.columns), 1 / len(r.columns))
    res = minimize(neg_sharpe if kind == "sharpe" else minvar, x0, bounds=bounds, method="SLSQP",
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    if not res.success:
        raise RuntimeError(f"optimiser failed: {res.message}")
    return pd.Series(res.x.clip(0), index=r.columns)


def grid(columns):
    """Every mix in STEP% increments that adds to 100%. No caps."""
    n = 100 // STEP
    mixes = [c for c in itertools.product(range(n + 1), repeat=len(columns) - 1) if sum(c) <= n]
    return np.array([(*c, n - sum(c)) for c in mixes]) / n


def solve_grid(r, mixes):
    """Brute force: the mix with the highest Sharpe on the actual past returns (no shrinkage).
    Ties go to the mix with the least cash."""
    excess = mixes @ r.values.T - r[CASH].values      # one row per mix, one column per month
    sd = excess.std(axis=1, ddof=1)
    ok = sd > 1e-8                                    # 100% cash has no Sharpe
    sharpe = np.full(len(mixes), -np.inf)
    sharpe[ok] = excess[ok].mean(axis=1) / sd[ok]
    ties = np.flatnonzero(sharpe >= sharpe.max() - 1e-9)
    best = ties[np.argmin(mixes[ties, list(r.columns).index(CASH)])]
    return pd.Series(mixes[best], index=r.columns)


def walk_forward(r, pick):
    """Fit on the past WINDOW months only, hold for the next month."""
    rets, prev = [], pd.Series(0.0, index=r.columns)
    for i in range(WINDOW, len(r)):
        w = pick(r.iloc[i - WINDOW:i])
        cost = (w - prev).abs().sum() * COST_PCT / 100 / 2
        rets.append(w @ r.iloc[i] - cost)
        prev = w
    return pd.Series(rets, index=r.index[WINDOW:])


def perf(ret, cash):
    eq = np.r_[1.0, (1 + ret).cumprod()]
    ex = ret - cash.loc[ret.index]
    return {"return": (eq[-1] ** (12 / len(ret)) - 1) * 100,
            "vol": ret.std() * np.sqrt(12) * 100,
            "sharpe": ex.mean() / ex.std() * np.sqrt(12),
            "max_dd": (eq / np.maximum.accumulate(eq) - 1).min() * 100}


def report(r):
    if len(r) < WINDOW + 24:
        raise RuntimeError("not enough history")
    mixes = grid(r.columns)
    bench = pd.Series(BENCH).reindex(r.columns).fillna(0)
    picks = {"max sharpe": lambda h: solve(h, "sharpe"),
             "min variance": lambda h: solve(h, "minvar"),
             f"grid {STEP}%": lambda h: solve_grid(h, mixes),
             "fixed 40/30/30": lambda h: bench}
    now = pd.DataFrame({k: f(r.iloc[-WINDOW:]) for k, f in picks.items()})
    res = pd.DataFrame({k: perf(walk_forward(r, f), r[CASH]) for k, f in picks.items()}).T
    return "\n".join([
        f"**🧮 Optimiser (paper)** data to {r.index[-1]}", "```",
        f"Weights % (fit on last {WINDOW} months; grid tried {len(mixes)} mixes)", (now * 100).round(0).to_string(), "",
        f"Walk-forward from {r.index[WINDOW]}, after costs and withholding",
        res.round(2).to_string(), "```", "_Backtests are not promises. Not financial advice._"])


def main():
    try:
        msg = report(fetch_returns())
    except Exception as e:
        send(f"⚠️ Optimiser failed: {e}")
        raise
    send(msg)


if __name__ == "__main__":
    main()
