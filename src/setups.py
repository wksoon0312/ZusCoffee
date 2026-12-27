"""Each setup returns a boolean Series: True on days where the entry signal fires at the close.
Entry is assumed at the NEXT day's open. Stop/target/time exits are in backtest.py;
EXITS adds a signal-based sell for setups that need one."""
import pandas as pd

from .indicators import rsi


def ma200_cross(df: pd.DataFrame, p: dict) -> pd.Series:
    c = df["Close"]
    ma = c.rolling(p.get("ma_period", 200)).mean()
    return (c > ma) & (c.shift() <= ma.shift())


def rsi2_pullback(df: pd.DataFrame, p: dict) -> pd.Series:
    c = df["Close"]
    ma = c.rolling(p.get("ma_period", 200)).mean()
    return (c > ma) & (rsi(c, p.get("rsi_period", 2)) < p.get("rsi_below", 10))


def breakout20(df: pd.DataFrame, p: dict) -> pd.Series:
    c = df["Close"]
    n = p.get("lookback", 20)
    ma = c.rolling(p.get("ma_period", 200)).mean()
    prior_high = df["High"].rolling(n).max().shift()
    strong_vol = df["Volume"] > p.get("vol_mult", 1.5) * df["Volume"].rolling(n).mean()
    return (c > prior_high) & strong_vol & (c > ma)


def ema_up(df: pd.DataFrame) -> pd.Series:
    """True while EMA10 is above SMA20."""
    c = df["Close"]
    return c.ewm(span=10, adjust=False).mean() > c.rolling(20).mean()


def ema_cross(df: pd.DataFrame, p: dict) -> pd.Series:
    up = ema_up(df)
    return up & ~up.shift(fill_value=True)


REGISTRY = {
    "ma200_cross": ma200_cross,
    "rsi2_pullback": rsi2_pullback,
    "breakout20": breakout20,
    "ema_cross": ema_cross,
}

EXITS = {"ema_cross": lambda df, p: ~ema_up(df)}
