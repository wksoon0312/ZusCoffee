"""Risk layer: one signal (BUY/SELL/HOLD/WAIT) and a position size per symbol."""
import math

from .indicators import atr
from .setups import REGISTRY


def risk_table(cfg, data, board, positions, position_flags):
    acct = cfg["account"]
    equity = acct["equity"]
    # budgets left after what you already hold
    risk_left = equity * acct.get("max_open_risk_pct", 5.0) / 100
    cash_left = equity
    for p in positions:
        entry, stop, qty = float(p["entry"]), float(p["stop"]), float(p["shares"])
        risk_left -= max(entry - stop, 0) * qty
        cash_left -= entry * qty

    # setups that are enabled AND passed research
    live = {n: sc for n, sc in cfg["setups"].items()
            if sc.get("enabled", True) and board["setups"].get(n, {}).get("passed")}
    lines = ["**Risk table**", "```", f"{'SYM':<6}{'SIGNAL':<7}{'SH':>5}{'CLOSE':>9}{'STOP':>9}"]

    for sym, df in data.items():
        close = float(df["Close"].iloc[-1])
        held = [p for p in positions if p["symbol"] == sym]
        if held:
            for p in held:
                flag = " ".join(position_flags([p], data, cfg))
                sell = any(k in flag for k in ("STOP HIT", "TARGET HIT", "TIME STOP", "EMA SELL"))
                lines.append(f"{sym:<6}{'SELL' if sell else 'HOLD':<7}{float(p['shares']):>5.0f}"
                             f"{close:>9.2f}{float(p['stop']):>9.2f}")
            continue

        fired = [sc for n, sc in live.items()
                 if len(df) > 210 and REGISTRY[n](df, sc.get("params", {})).iloc[-1]]
        mult = fired[0]["exit"]["atr_stop_mult"] if fired else 2.0
        dist = mult * float(atr(df).iloc[-1])
        if not dist > 0:
            continue
        per_trade = equity * acct["risk_pct"] / 100
        cap = equity * acct["max_position_pct"] / 100
        signal = "WAIT"
        if fired:
            qty = max(0, math.floor(min(per_trade / dist, cap / close,
                                        risk_left / dist, cash_left / close)))
            signal = "BUY" if qty else "SKIP"
            risk_left -= qty * dist
            cash_left -= qty * close
        else:  # size you would use if a signal fired
            qty = math.floor(min(per_trade / dist, cap / close))
        lines.append(f"{sym:<6}{signal:<7}{qty:>5}{close:>9.2f}{close - dist:>9.2f}")

    lines += ["```", f"Risk budget left after today's BUYs: ${max(risk_left, 0):.0f}"]
    return "\n".join(lines)
