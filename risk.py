"""Unlevered paper simulation. Paths use observed high/low minutes up to, excluding, exit."""

import numpy as np
import pandas as pd

from evaluation import metrics
from study import NAMES, REGIMES, cost


def probabilities(frame, name, raw=False):
    return frame[
        [name + ("_raw_" if raw else "_") + str(i) for i in range(3)]
    ].to_numpy(float)


def decision_table(frame, probs, threshold):
    y = frame.y.to_numpy()
    conf = probs.max(1)
    pred = probs.argmax(1)
    out = {}
    for t in sorted({0.0, 0.45, threshold, 0.65}):
        accepted = conf >= t
        out[f"{t:.4f}"] = {
            "coverage": float(accepted.mean()),
            "directional": int((accepted & (pred != 1)).sum()),
            "selective_accuracy": float((y[accepted] == pred[accepted]).mean())
            if accepted.any()
            else None,
        }
    return out


def paths(frame, minute, actions, spot, hold=False):
    # Decide using probabilities only. Occupy a single slot through the exit.
    rows = []
    free = -1
    times = frame.index.asi8
    ends = frame.target_end.array.asi8
    if hold:
        chosen = frame.iloc[[0]].copy()
        chosen["target_end"] = frame.target_end.iloc[-1]
        chosen["exit_price"] = frame.exit_price.iloc[-1]
        chosen["side"] = 1
    else:
        for i in np.flatnonzero(actions):
            if (spot and actions[i] < 0) or times[i] < free:
                continue
            rows.append(i)
            free = ends[i]
        chosen = frame.iloc[rows].copy()
        chosen["side"] = actions[rows]
    if chosen.empty:
        return []
    starts = minute.index.get_indexer(chosen.entry_time)
    stops = minute.index.get_indexer(chosen.target_end)
    if (starts < 0).any() or (stops <= starts).any():
        raise ValueError("Missing entry or exit")
    if not np.all(
        stops - starts
        == (chosen.target_end - chosen.entry_time).dt.total_seconds().to_numpy() / 60
    ):
        raise ValueError("Incomplete trade path")
    lo = minute.low.to_numpy()
    hi = minute.high.to_numpy()
    op = minute.open.to_numpy()
    trades = []
    for r, a, z in zip(chosen.itertuples(), starts, stops):
        if r.Index >= r.entry_time or (op[a], op[z]) != (r.entry_price, r.exit_price):
            raise ValueError("Execution mismatch")
        side = r.side
        favorable = side * ((hi if side == 1 else lo)[a:z] / op[a] - 1)
        adverse = side * ((lo if side == 1 else hi)[a:z] / op[a] - 1)
        # Include the exit open, never the exit minute's high or low.
        gross = side * (op[z] / op[a] - 1)
        trades.append((r, float(gross), np.maximum.accumulate(favorable), adverse))
    return trades


def account(trades, fee, frame):
    cash = peak = 1.0
    worst = 0.0
    records = []
    for row, gross, fav, adv in trades:
        # Model half of the cost on entry. Favorable extreme first is conservative
        # when both extremes occur within the same minute.
        peaks = np.maximum(peak, cash * (1 + fav - fee / 2))
        troughs = cash * (1 + adv - fee / 2)
        if troughs.min() <= 0 or gross - fee <= -1:
            raise ValueError("Nonpositive equity")
        dd = float((troughs / peaks - 1).min())
        mae = float(min(0.0, adv.min() - fee / 2, gross - fee))
        cash *= 1 + gross - fee
        peak = max(cash, peaks[-1])
        dd = min(0.0, dd, cash / peak - 1)
        worst = min(worst, dd)
        records.append(
            {
                "decision": str(row.Index),
                "entry": str(row.entry_time),
                "exit": str(row.target_end),
                "side": int(row.side),
                "price": float(row.entry_price),
                "exit_price": float(row.exit_price),
                "gross": gross,
                "net": gross - fee,
                "equity": float(cash),
                "mae": mae,
                "drawdown": float(dd),
                "regime": row.regime,
            }
        )
    day_index = pd.date_range(
        frame.index[0].normalize(), frame.target_end.max().normalize(), freq="D"
    )
    daily = pd.Series(1.0, index=day_index)
    if records:
        x = pd.DataFrame(records)
        realized = pd.Series(x.equity.values, index=pd.to_datetime(x.exit, utc=True))
        daily = realized.resample("D").last().reindex(day_index).ffill().fillna(1.0)
    returns = daily / daily.shift(fill_value=1) - 1
    wins = sum(max(r["net"], 0) for r in records)
    losses = -sum(min(r["net"], 0) for r in records)
    # Last event in a day carries closing equity, deepest open drawdown is kept separately.
    dd_day = pd.Series(0.0, index=day_index)
    if records:
        for row in records:
            d = pd.Timestamp(row["exit"]).normalize()
            dd_day[d] = min(dd_day[d], row["drawdown"])
    summary = {
        "trades": len(records),
        "net_return": float(cash - 1),
        "max_drawdown": float(worst),
        "profit_factor": wins / losses if losses > 0 else None,
        "sharpe": float(returns.mean() / returns.std() * np.sqrt(365))
        if returns.std() > 1e-12
        else None,
        "worst_trade_mae": min([r["mae"] for r in records], default=0.0),
    }
    return summary, records, daily.to_list(), dd_day.to_list()


def evaluate(frame, minute, c, symbol):
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("Duplicate or unordered forecasts")
    fee = cost(c, symbol)
    spot = symbol in ("BTCUSDT", "ETHUSDT")
    cutoff = c["confidence"]
    y = frame.y.to_numpy()
    result = {
        "samples": len(frame),
        "start": str(frame.index.min()),
        "end": str(frame.index.max()),
        "always_wait": float((y == 1).mean()),
        "majority": float((frame.majority == y).mean()),
        "days": [
            str(d.date())
            for d in pd.date_range(
                frame.index[0].normalize(), frame.target_end.max().normalize(), freq="D"
            )
        ],
        "models": {},
        "baselines": {},
    }
    for name in NAMES + c.get("_extra", []):
        p = probabilities(frame, name)
        if name not in NAMES:
            p = p / p.sum(1, keepdims=True)
        unc = probabilities(frame, name, True) if name in NAMES else p
        conf = p.max(1)
        pred = p.argmax(1)
        act = np.where(conf >= cutoff, pred - 1, 0)
        trades = paths(frame, minute, act, spot)
        sim, ledger, equity, drawdown = account(trades, fee, frame)
        raw = metrics(y, unc / unc.sum(1, keepdims=True))
        measures = metrics(y, p)
        regimes = {}
        for k in REGIMES:
            mask = (frame.regime == k).to_numpy()
            group = [r for r in ledger if r["regime"] == k]
            if mask.any():
                regimes[k] = {
                    "samples": int(mask.sum()),
                    "accuracy": float((y[mask] == pred[mask]).mean()),
                    "coverage": float((conf[mask] >= cutoff).mean()),
                    "trades": len(group),
                    "net_return": float(np.prod([1 + r["net"] for r in group]) - 1),
                }
        if "_schema" in c:
            from sklearn.metrics import confusion_matrix, f1_score

            direct = act > 0 if spot else act != 0
            sim.update(
                win_rate=float(np.mean([r["net"] > 0 for r in ledger]))
                if ledger
                else None,
                holding_minutes=c["horizon"] * c.get("base", 15) if ledger else None,
                turnover=2 * len(ledger),
                exposure=len(ledger)
                * c["horizon"]
                * (60 * c.get("base", 15))
                / (frame.target_end.max() - frame.index.min()).total_seconds(),
            )
            nets = np.array([t["net"] for t in ledger])
            if len(nets):
                days = pd.Series(nets, index=[t["exit"][:10] for t in ledger])
                d = (days + 1).groupby(level=0).prod()
                sim.update(
                    active_utc_days=len(d),
                    excluding_best_trade=float(
                        np.delete(nets + 1, nets.argmax()).prod() - 1
                    ),
                    excluding_best_day=float(d.drop(d.idxmax()).prod() - 1),
                    average_win=float(nets[nets > 0].mean())
                    if (nets > 0).any()
                    else None,
                    average_loss=float(nets[nets < 0].mean())
                    if (nets < 0).any()
                    else None,
                )
            hit = pred == y
            directional = act != 0
            measures.update(
                argmax_counts=np.bincount(pred, minlength=3).tolist(),
                accepted_counts=np.bincount(pred[conf >= cutoff], minlength=3).tolist(),
                directional_coverage=float(directional.mean()),
                both_sides_sign_accuracy=float(
                    (
                        np.sign(frame.target_return.to_numpy()[directional])
                        == act[directional]
                    ).mean()
                )
                if directional.any()
                else None,
                macro_f1=float(
                    f1_score(
                        y, pred, labels=[0, 1, 2], average="macro", zero_division=0
                    )
                ),
            )
            blocks = np.array(
                [x.mean() for x in np.array_split(hit, max(1, len(hit) // 96))]
            )
            ci = (
                np.quantile(
                    np.random.default_rng(7).choice(blocks, (500, len(blocks))).mean(1),
                    [0.025, 0.975],
                ).tolist()
                if len(blocks) >= 5
                else None
            )
            measures.update(
                confusion=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
                f1=f1_score(
                    y, pred, labels=[0, 1, 2], average=None, zero_division=0
                ).tolist(),
                accuracy_interval=ci,
                directional_accuracy=float(
                    (
                        np.sign(frame.target_return.to_numpy()[direct]) == act[direct]
                    ).mean()
                )
                if direct.any()
                else None,
                executable_signals=int(direct.sum()),
                abstention_rate=float((conf < cutoff).mean()),
            )
        bins = []
        for i in range(10):
            mask = np.minimum((conf * 10).astype(int), 9) == i
            if mask.any():
                bins.append(
                    [
                        int(mask.sum()),
                        float(conf[mask].mean()),
                        float((pred[mask] == y[mask]).mean()),
                    ]
                )
        sensitivity = {
            k: account(trades, fee * m, frame)[0]["net_return"]
            for k, m in [("gross", 0.0), ("double", 2.0)]
        }
        unrestricted = account(paths(frame, minute, pred - 1, spot), fee, frame)[0]
        result["models"][name] = {
            "metrics": measures,
            "uncalibrated": raw,
            "confidence_bins": bins,
            "regimes": regimes,
            "coverage": float((conf >= cutoff).mean()),
            "wait": int(((pred == 1) & (conf >= cutoff)).sum()),
            "abstained": int((conf < cutoff).sum()),
            "abstention": decision_table(frame, p, cutoff),
            "cost_stress": sensitivity,
            "unfiltered": unrestricted,
            "simulation": sim,
            "ledger": ledger,
            "equity": equity,
            "drawdown": drawdown,
        }
    for k in ["Cash", "EMA 9/50"] + (["Buy and hold"] if spot else []):
        trades = (
            []
            if k == "Cash"
            else paths(
                frame, minute, frame.rule.to_numpy(int), spot, hold=k == "Buy and hold"
            )
        )
        sim, _, equity, _ = account(trades, fee, frame)
        result["baselines"][k] = {"simulation": sim, "equity": equity}
    return result
