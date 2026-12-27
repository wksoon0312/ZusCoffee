"""Each setup returns a boolean Series: True on days where the entry signal fires at the close.
Entry is assumed at the NEXT day's open. Exits (stop/target/time) are shared, see backtest.py."""
import pandas as pd

from .indicators import rsi


def _ema_ok(df: pd.DataFrame, p: dict) -> pd.Series:
    """Optional short/medium trend filter: close above EMA(ema_period). Off if not set."""
    e = p.get("ema_period")
    if not e:
        return pd.Series(True, index=df.index)
    c = df["Close"]
    return c > c.ewm(span=int(e), adjust=False).mean()


def ma200_cross(df: pd.DataFrame, p: dict) -> pd.Series:
    c = df["Close"]
    ma = c.rolling(p.get("ma_period", 200)).mean()
    return (c > ma) & (c.shift() <= ma.shift()) & _ema_ok(df, p)


def rsi2_pullback(df: pd.DataFrame, p: dict) -> pd.Series:
    c = df["Close"]
    ma = c.rolling(p.get("ma_period", 200)).mean()
    return (c > ma) & (rsi(c, p.get("rsi_period", 2)) < p.get("rsi_below", 10)) & _ema_ok(df, p)


def breakout20(df: pd.DataFrame, p: dict) -> pd.Series:
    c = df["Close"]
    n = p.get("lookback", 20)
    ma = c.rolling(p.get("ma_period", 200)).mean()
    prior_high = df["High"].rolling(n).max().shift()
    strong_vol = df["Volume"] > p.get("vol_mult", 1.5) * df["Volume"].rolling(n).mean()
    return (c > prior_high) & strong_vol & (c > ma) & _ema_ok(df, p)

def _ema_up(df):
    c = df["Close"]
    return c.ewm(span=10, adjust=False).mean() > c.rolling(20).mean()


def ema_cross(df, p):
    up = _ema_up(df)
    return up & ~up.shift(fill_value=False)


EXITS = {"ema_cross": lambda df, p: ~_ema_up(df)}


REGISTRY = {
    "ma200_cross": ma200_cross,
    "rsi2_pullback": rsi2_pullback,
    "breakout20": breakout20,
    "ema_cross": ema_cross
}
