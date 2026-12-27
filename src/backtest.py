import numpy as np
import pandas as pd

from .indicators import atr


def simulate(df: pd.DataFrame, mask: pd.Series, ex: dict, cost_pct: float = 0.0, symbol: str = "",
             out: pd.Series = None):
    """Trade simulation for one symbol. Results are in R multiples (1R = initial risk).
    Signal at close -> enter next open. Stop = entry - k*ATR, target = entry + rr*risk,
    time stop after max_hold bars. If stop and target both fall in one bar, stop wins (conservative).
    Gaps fill at the open. `out` is an optional sell signal: exit at the next open.
    One position at a time per symbol."""
    a = atr(df).values
    o, h, l, c = (df[x].values for x in ("Open", "High", "Low", "Close"))
    m = mask.fillna(False).values
    n, idx = len(df), df.index
    x = out.values if out is not None else np.zeros(n, bool)
    max_hold = int(ex["max_hold"])
    trades, i = [], 0
    while i < n - 1:
        if not m[i] or np.isnan(a[i]):
            i += 1
            continue
        entry = o[i + 1]
        risk = ex["atr_stop_mult"] * a[i]
        if risk <= 0 or entry <= 0:
            i += 1
            continue
        stop, target = entry - risk, entry + ex["reward_risk"] * risk
        last, exit_px, j = min(n - 1, i + max_hold), None, i + 1
        for j in range(i + 1, last + 1):
            if l[j] <= stop:
                exit_px = min(stop, o[j])
                break
            if h[j] >= target:
                exit_px = max(target, o[j])
                break
            if x[j] and j < n - 1:
                exit_px, j = o[j + 1], j + 1
                break
            if j == last and last - i == max_hold:
                exit_px = c[j]
        if exit_px is None:  # trade still open at end of data: ignore
            break
        r = (exit_px - entry) / risk - (cost_pct / 100) * entry / risk
        trades.append({"symbol": symbol, "entry_date": idx[i + 1], "exit_date": idx[j],
                       "R": r, "hold": j - i})
        i = j
    return trades


def stats(trades: pd.DataFrame) -> dict:
    n = len(trades)
    if n == 0:
        return {"n": 0}
    r = trades["R"]
    wins, losses = r[r > 0], r[r <= 0]
    sd = r.std(ddof=1) if n > 1 else 0.0
    cum = r.cumsum()
    pf = wins.sum() / abs(losses.sum()) if losses.sum() < 0 else None
    return {
        "n": int(n),
        "win_rate": float((r > 0).mean() * 100),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "expectancy": float(r.mean()),
        "profit_factor": None if pf is None else float(pf),
        "tstat": float(r.mean() / (sd / np.sqrt(n))) if sd > 0 else 0.0,
        "max_dd_R": float((cum - cum.cummax()).min()),
        "avg_hold": float(trades["hold"].mean()),
    }
