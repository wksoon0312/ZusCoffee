"""Offline smoke test with synthetic prices. Run: python -m tests.smoke"""
import copy
import json
import numpy as np
import pandas as pd
import yaml

from src.backtest import simulate
from src import research, digest

cfg = yaml.safe_load(open("config/watchlist.yml"))


def synth(seed, n=2500, drift=0.0):
    r = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + r.normal(drift, 0.012, n))
    o = np.r_[c[0], c[:-1]] * (1 + r.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + abs(r.normal(0, 0.004, n)))
    l = np.minimum(o, c) * (1 - abs(r.normal(0, 0.004, n)))
    v = r.integers(8e5, 1.2e6, n) * (1 + 2 * (r.random(n) > 0.95))
    idx = pd.bdate_range(end="2026-12-14", periods=n)
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)


# 1) engine correctness on a hand-made bar sequence
idx = pd.bdate_range("2026-01-01", periods=30)
base = np.full(30, 100.0)
df = pd.DataFrame({"Open": base, "High": base + 1, "Low": base - 1, "Close": base, "Volume": 1e6}, index=idx)
df.loc[idx[20], "High"] = 110      # target hit (risk ~ 2*ATR~4 -> target ~ +8 at rr 2)
mask = pd.Series(False, index=idx); mask[idx[18]] = True
t = simulate(df, mask, {"atr_stop_mult": 2.0, "reward_risk": 2.0, "max_hold": 10}, 0.0, "X")
print("engine trade:", t[0]["R"].round(2), "hold", t[0]["hold"])
assert len(t) == 1 and abs(t[0]["R"] - 2.0) < 1e-6

# 2) research + digest, strict thresholds (random data should FAIL everything)
data = {s: synth(i) for i, s in enumerate(cfg["symbols"])}
board = research.run_research(cfg, data)
print(research.format_board(board))
assert not any(b["passed"] for b in board["setups"].values()), "random data should not pass strict bar"

# 3) force-pass path with loose thresholds to exercise tickets
loose = copy.deepcopy(cfg)
loose["research"].update(min_trades=5, min_oos_trades=1, min_tstat=-99)
b2 = research.run_research(loose, data)
for b in b2["setups"].values():
    b["passed"] = True            # force
# make a fresh signal on the last bar for rsi2 test
d2 = {k: v.copy() for k, v in data.items()}
k = "QQQ"; d2[k].iloc[-3:, d2[k].columns.get_loc("Close")] *= [0.97, 0.94, 0.9]
msg = digest.build_message(loose, d2, b2, [
    {"symbol": "SPY", "setup": "rsi2_pullback", "entry_date": "2026-12-01", "entry": "100", "stop": "90", "target": "120", "shares": "5"}
], check_earnings=False)
print(msg[:1800])
