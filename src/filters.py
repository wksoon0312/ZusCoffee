"""Market-level filters shared by research and digest, so backtest and live use identical logic."""
import pandas as pd

from .setups import REGISTRY


def make_context(cfg: dict, data: dict) -> dict:
    fl = cfg.get("filters", {})
    sym = fl.get("spy_symbol", "SPY")
    return {"spy": data.get(sym), "spy_sym": sym,
            "regime": fl.get("regime", {}), "rs": fl.get("relative_strength", {})}


def _on(df: pd.DataFrame, s: pd.Series) -> pd.Series:
    return s.reindex(df.index, method="ffill").fillna(False).astype(bool)


def regime_series(ctx: dict):
    """Bool Series on SPY's index: SPY close > its MA. None if disabled or SPY missing."""
    r = ctx["regime"]
    if not r.get("enabled") or ctx["spy"] is None:
        return None
    c = ctx["spy"]["Close"]
    return c > c.rolling(r.get("ma_period", 200)).mean()


def regime_for(df: pd.DataFrame, ctx: dict) -> pd.Series:
    s = regime_series(ctx)
    return pd.Series(True, index=df.index) if s is None else _on(df, s)


def rs_for(df: pd.DataFrame, ctx: dict, sym: str) -> pd.Series:
    r = ctx["rs"]
    if not r.get("enabled") or ctx["spy"] is None or sym == ctx["spy_sym"]:
        return pd.Series(True, index=df.index)
    lb = int(r.get("lookback", 63))
    spy_c = ctx["spy"]["Close"].reindex(df.index, method="ffill")
    return (df["Close"].pct_change(lb) > spy_c.pct_change(lb)).fillna(False)


def signal(name: str, sym: str, df: pd.DataFrame, sc: dict, ctx: dict) -> pd.Series:
    """Setup signal AND regime AND relative strength."""
    s = REGISTRY[name](df, sc.get("params", {})).fillna(False)
    return s & regime_for(df, ctx) & rs_for(df, ctx, sym)


def baseline_mask(df: pd.DataFrame, ctx: dict) -> pd.Series:
    """Baseline = enter every bar, but only inside the same regime, so the setup is compared fairly."""
    return regime_for(df, ctx)
