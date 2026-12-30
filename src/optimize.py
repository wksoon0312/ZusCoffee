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
MIN_FIT = 60         # fewest months before the first fit; the window then keeps growing
PERIODS = [(2017, 2019), (2020, 2022), (2023, 2026)]   # sub-periods for the win rule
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
    """Refit each January on all months up to the previous December, hold for that year
    (rebalanced monthly). Returns (monthly out-of-sample returns, weights by year)."""
    rets, weights, prev = {}, {}, pd.Series(0.0, index=r.columns)
    for year in sorted(set(r.index.year)):
        hist = r[r.index.year < year]
        if len(hist) < MIN_FIT:
            continue
        w = weights[year] = pick(hist)
        for month, row in r[r.index.year == year].iterrows():
            rets[month] = w @ row - (w - prev).abs().sum() * COST_PCT / 100 / 2
            prev = w
    return pd.Series(rets), weights


def perf(ret, cash):
    eq = np.r_[1.0, (1 + ret).cumprod()]
    ex = ret - cash.loc[ret.index]
    return {"return": (eq[-1] ** (12 / len(ret)) - 1) * 100,
            "vol": ret.std() * np.sqrt(12) * 100,
            "sharpe": ex.mean() / ex.std() * np.sqrt(12),
            "max_dd": (eq / np.maximum.accumulate(eq) - 1).min() * 100}


def report(r):
    mixes = grid(r.columns)
    bench = pd.Series(BENCH).reindex(r.columns).fillna(0)
    equal = pd.Series(1 / len(r.columns), index=r.columns)
    picks = {"max sharpe": lambda h: solve(h, "sharpe"),
             "min variance": lambda h: solve(h, "minvar"),
             f"grid {STEP}%": lambda h: solve_grid(h, mixes),
             "fixed 40/30/30": lambda h: bench,
             "equal weight": lambda h: equal}
    runs = {k: walk_forward(r, f) for k, f in picks.items()}
    test = runs["fixed 40/30/30"][0]
    if len(test) < 24:
        raise RuntimeError("not enough history")

    year = test.index[-1].year                      # weights chosen for the latest test year
    if r.index[-1].month == 12:                     # year complete: show next year's weights
        year += 1
        now = pd.DataFrame({k: f(r) for k, f in picks.items()})
    else:
        now = pd.DataFrame({k: w[year] for k, (_, w) in runs.items()})
    res = pd.DataFrame({k: perf(x, r[CASH]) for k, (x, _) in runs.items()}).T

    sub = {}
    for a, b in PERIODS:
        sub[f"{a}-{b % 100}"] = {k: perf(x[(x.index.year >= a) & (x.index.year <= b)], r[CASH])["sharpe"]
                                 for k, (x, _) in runs.items()
                                 if ((x.index.year >= a) & (x.index.year <= b)).sum() >= 12}
    sub = pd.DataFrame(sub).dropna(axis=1, how="all")

    verdict = []
    for k in list(picks)[:3]:
        wins = int((sub.loc[k] > sub.loc["fixed 40/30/30"]).sum())
        ok = res.loc[k, "sharpe"] > res.loc["fixed 40/30/30", "sharpe"] and wins > sub.shape[1] / 2
        verdict.append(f"{k}: {'WIN' if ok else 'no win'} (ahead in {wins}/{sub.shape[1]} periods)")

    return "\n".join([
        f"**🧮 Optimiser (paper)** data to {r.index[-1]}", "```",
        f"Weights % for {year} (fit on all data to Dec {year - 1})", (now * 100).round(0).to_string(), "",
        f"Out of sample {test.index[0]} to {test.index[-1]}, after costs and withholding",
        res.round(2).to_string(), "", "Sharpe by sub-period", sub.round(2).to_string(), "",
        "Win = higher Sharpe than 40/30/30 overall and in most periods", *verdict,
        "```", "_Backtests are not promises. Not financial advice._"])


def main():
    try:
        msg = report(fetch_returns())
    except Exception as e:
        send(f"⚠️ Optimiser failed: {e}")
        raise
    send(msg)


if __name__ == "__main__":
    main()
