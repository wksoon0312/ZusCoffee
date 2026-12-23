import pandas as pd
import yfinance as yf


def fetch(symbols, period="2y"):
    """Daily adjusted OHLCV per symbol. Skips symbols that fail."""
    out = {}
    for s in symbols:
        try:
            df = yf.Ticker(s).history(period=period, interval="1d", auto_adjust=True)
            df = df.dropna(subset=["Close"])
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            if len(df):
                out[s] = df
        except Exception as e:
            print(f"[warn] {s}: {e}")
    return out


def earnings_within(symbol: str, days: int = 5) -> bool:
    """Best effort: True if earnings fall within `days`. False if unknown (ETFs, errors)."""
    try:
        cal = yf.Ticker(symbol).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if not dates:
            return False
        today = pd.Timestamp.today().normalize()
        return any(0 <= (pd.Timestamp(d) - today).days <= days for d in dates)
    except Exception:
        return False


def earnings_dates(symbol: str, limit: int = 48) -> list:
    """Best effort historical + upcoming earnings dates (naive, normalized). [] if unknown (ETFs, errors)."""
    try:
        ed = yf.Ticker(symbol).get_earnings_dates(limit=limit)
        if ed is None or ed.empty:
            return []
        idx = ed.index
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        return list(idx.normalize())
    except Exception:
        return []
