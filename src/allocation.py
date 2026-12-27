"""Asset allocation from market sentiment and macro data. No TA timing (that lives in the digest).
Paper only. Run: python -m src.allocation"""
import io
import json
import pathlib

import pandas as pd
import requests
import yaml

from .data import fetch
from .notify import send

ROOT = pathlib.Path(__file__).resolve().parent.parent
SLEEVES = ("stocks", "gold", "bonds")
BASE = ["trend", "momentum", "vix"]
FRED = {"yield_curve": "T10Y3M", "credit": "BAA10Y", "unemployment": "UNRATE", "inflation": "CPIAUCSL"}


def fred(series):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True, na_values=".")
    return df.iloc[:, 0].dropna()


def macro_signal(name, s):
    """1 = favourable for stocks. Dated by when the figure was roughly public."""
    if name == "yield_curve":
        good, lag = s > 0, pd.offsets.BDay(1)
    elif name == "credit":
        good, lag = s < s.rolling(252).mean(), pd.offsets.BDay(1)
        good = good[251:]
    else:
        m = s.resample("MS").last().ffill()
        if name == "unemployment":
            good = (m <= m.shift(3))[3:]
        else:  # inflation slowing: yearly rate below that of 3 months earlier
            yoy = m.pct_change(12)
            good = (yoy < yoy.shift(3))[15:]
        lag = pd.Timedelta(days=45)  # released the following month
    good = good.astype(int)
    good.index = good.index + lag
    return good[~good.index.duplicated(keep="last")]


def signals(data, macro, cfg):
    stock, gold, bond = (data[cfg["assets"][s]]["Close"] for s in SLEEVES)
    idx = stock.index.intersection(gold.index).intersection(bond.index)
    stock, gold, bond = stock[idx], gold[idx], bond[idx]
    n = cfg["momentum_days"]
    mom = stock.pct_change(n)
    out = pd.DataFrame({
        "trend": (stock > stock.rolling(cfg["ma_period"]).mean()).astype(int),
        "momentum": ((mom > bond.pct_change(n)) & (mom > gold.pct_change(n))).astype(int),
        "vix": (data[cfg["vix"]]["Close"].reindex(idx).ffill() < cfg["vix_below"]).astype(int),
    }).iloc[max(cfg["ma_period"], n):]
    for name, s in macro.items():
        out[name] = macro_signal(name, s).reindex(out.index, method="ffill")
    return out.dropna()  # same test period for every version


def month_end(df):
    """Last row of each completed month."""
    m = df.groupby(df.index.to_period("M")).tail(1)
    last = df.index[-1]
    if (last + pd.offsets.BDay(1)).month == last.month:  # month still running
        m = m.iloc[:-1]
    return m


def weights(sig, names, cfg):
    """Share of favourable signals, scaled to a 0-3 level, then looked up in the table."""
    level = (month_end(sig)[names].mean(axis=1) * 3 + 0.5).astype(int)
    table = {int(k): v for k, v in cfg["weights"].items()}
    w = pd.DataFrame([table[v] for v in level], index=level.index, columns=list(SLEEVES)) / 100
    w["stocks"] = w["stocks"].clip(upper=cfg.get("max_stock_pct", 80) / 100)  # excess stays in cash
    return level, w.reindex(sig.index).ffill().dropna()


def perf(ret, w, cost_pct):
    """Weights decided at a close apply from the next day. Cost is per round trip."""
    w = w.shift().fillna(0)
    cost = w.diff().abs().sum(axis=1) * cost_pct / 100 / 2
    eq = (1 + (w * ret.loc[w.index]).sum(axis=1) - cost).cumprod()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    return {"cagr": (eq.iloc[-1] ** (1 / years) - 1) * 100,
            "max_dd": (eq / eq.cummax() - 1).min() * 100}


def run(cfg, data, macro):
    sig = signals(data, macro, cfg)
    use = BASE + list(cfg.get("use_macro") or [])
    level, target = weights(sig, use, cfg)
    idx = target.index
    ret = pd.DataFrame({s: data[cfg["assets"][s]]["Close"].reindex(sig.index).pct_change()
                        for s in SLEEVES}).fillna(0)

    versions = {"base score": BASE, **{f"+ {n}": BASE + [n] for n in macro}}
    if len(macro) > 1:
        versions["+ all macro"] = BASE + list(macro)
    test = {k: perf(ret, weights(sig, v, cfg)[1], cfg["cost_pct"]) for k, v in versions.items()}
    for k, mix in (("fixed 40/30/30", (0.4, 0.3, 0.3)), ("60/40", (0.6, 0.0, 0.4))):
        test[k] = perf(ret, pd.DataFrame([mix] * len(idx), index=idx, columns=list(SLEEVES)), cfg["cost_pct"])

    last = sig.loc[level.index[-1]]
    return {"asof": str(idx[-1].date()), "score_date": str(level.index[-1].date()),
            "level": int(level.iloc[-1]), "using": use, "test_from": str(idx[0].date()),
            "signals": {n: int(last[n]) for n in sig.columns},
            "target": {s: float(target[s].iloc[-1]) for s in SLEEVES},
            "backtest": test}


def message(r, cfg, equity):
    lines = [f"**⚖️ Allocation (paper)** data {r['asof']} | level {r['level']}/3 on {r['score_date']}", "```",
             f"{'ASSET':<8}{'TARGET':>7}{'USD':>8}"]
    for s in SLEEVES:
        lines.append(f"{cfg['assets'][s]:<8}{r['target'][s]:>7.0%}{r['target'][s] * equity:>8.0f}")
    cash = max(0.0, 1 - sum(r["target"].values()))
    lines.append(f"{'CASH':<8}{cash:>7.0%}{cash * equity:>8.0f}")
    lines += ["", "Signals (* = used in the target)"]
    for n, v in r["signals"].items():
        lines.append(f"{n + ('*' if n in r['using'] else ''):<15}{'good' if v else 'bad':>5}")
    lines += ["", f"Backtest from {r['test_from']}", f"{'':<16}{'CAGR':>7}{'MAXDD':>8}"]
    for k, v in r["backtest"].items():
        lines.append(f"{k:<16}{v['cagr']:>6.1f}%{v['max_dd']:>7.1f}%")
    lines += ["```", "_Backtests are not promises. Not financial advice._"]
    return "\n".join(lines)


def main():
    cfg = yaml.safe_load((ROOT / "config" / "allocation.yml").read_text())
    acct = yaml.safe_load((ROOT / "config" / "watchlist.yml").read_text())["account"]
    symbols = [cfg["assets"][s] for s in SLEEVES] + [cfg["vix"]]
    data = fetch(symbols, period="max")
    if len(data) < len(symbols):
        send("⚠️ Allocation failed: missing price data.")
        return
    macro = {}
    for name, series in FRED.items():
        try:
            macro[name] = fred(series)
        except Exception as e:
            print(f"[warn] {series}: {e}")
    if set(cfg.get("use_macro") or []) - set(macro):
        send("⚠️ Allocation failed: missing macro data.")
        return
    r = run(cfg, data, macro)
    (ROOT / "data" / "allocation.json").write_text(json.dumps(r, indent=2))
    send(message(r, cfg, acct["equity"]))


if __name__ == "__main__":
    main()
