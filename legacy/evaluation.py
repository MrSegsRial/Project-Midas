"""Time splits and cash accounting. No calls to any broker."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, precision_recall_fscore_support

LABELS = ["SELL", "WAIT", "BUY"]


def block(df, lo, hi, good):
    ix = np.arange(lo, hi)
    if hi < len(df):
        ix = ix[df.target_end.iloc[ix].to_numpy() < df.index[hi]]
    return ix[good[ix]]


def splits(df, base, seq):
    n = len(df)
    if n < 2000 or df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError("Need at least 2000 ordered unique rows")
    if not (df.target_end > df.index).all():
        raise ValueError("Invalid target end")
    dt = df.index.to_series()
    good = (
        (dt - dt.shift(seq - 1)) == pd.Timedelta(minutes=base * (seq - 1))
    ).to_numpy()

    def part(lo, hi):
        return block(df, int(n * lo), int(n * hi), good)

    blocks = [part(a, b) for a, b in [(0, 0.60), (0.60, 0.72), (0.72, 0.85), (0.85, 1)]]
    folds = [
        (part(0, a), part(a, b)) for a, b in [(0.36, 0.48), (0.48, 0.60), (0.60, 0.72)]
    ]
    if min(map(len, blocks + [i for pair in folds for i in pair])) < 50:
        raise ValueError("Too few contiguous rows for purged folds")
    return blocks, folds


def metrics(y, p):
    pred = p.argmax(axis=1)
    precision, recall, _, counts = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2], zero_division=0
    )
    conf = p.max(axis=1)
    correct = pred == y
    ece = 0.0
    for k in range(10):
        member = np.minimum((conf * 10).astype(int), 9) == k
        if member.any():
            ece += member.mean() * abs(correct[member].mean() - conf[member].mean())
    return {
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(recall[counts > 0].mean()),
        "log_loss": float(log_loss(y, p, labels=[0, 1, 2])),
        "ece_10": float(ece),
        "brier": float(np.square(p - np.eye(3)[y]).sum(axis=1).mean()),
        "precision": dict(zip(LABELS, precision.tolist())),
        "recall": dict(zip(LABELS, recall.tolist())),
        "counts": counts.tolist(),
    }


def simulate(o, signal, cost, spot):
    """Record a decision once, reserve the slot until exit and settle only at exit."""
    scheduled = np.zeros(len(o), dtype=int)
    records = []
    free = None
    for i, (t, row) in enumerate(zip(o.index, o.itertuples())):
        side = int(signal[i])
        if not side or (side < 0 and spot) or (free is not None and t < free):
            continue
        if not t < row.entry_time < row.target_end:
            raise ValueError("Invalid fill timestamps")
        pnl = side * row.target_return - cost
        if pnl <= -1:
            raise ValueError("Loss exceeds account equity")
        records.append(
            [
                t,
                row.entry_time,
                row.target_end,
                side,
                row.entry_price,
                row.exit_price,
                pnl,
            ]
        )
        scheduled[i] = side
        free = row.target_end
    ledger = pd.DataFrame(
        records,
        columns=[
            "decision",
            "entry",
            "exit",
            "side",
            "entry_price",
            "exit_price",
            "net_return",
        ],
    )
    ix = o.index.union(pd.DatetimeIndex(ledger.exit)) if records else o.index
    realized = pd.Series(0.0, index=ix)
    if records:
        realized.loc[ledger.exit] = ledger.net_return.values
    equity = (1 + realized).cumprod()
    dd = equity / equity.cummax().clip(lower=1) - 1
    daily = equity.resample("D").last().ffill()
    r = daily / daily.shift(fill_value=1) - 1
    downside = -realized[realized < 0].sum()
    result = {
        "trades": len(records),
        "net_return": float(equity.iloc[-1] - 1),
        "max_drawdown": float(dd.min()),
        "daily_sharpe": float(np.sqrt(365) * r.mean() / r.std())
        if len(r) > 1 and r.std() > 0
        else None,
        "profit_factor": float(realized[realized > 0].sum() / downside)
        if downside > 0
        else None,
    }
    curve = pd.DataFrame({"equity": equity, "drawdown": dd, "pnl": realized})
    return result, ledger, curve, scheduled
