"""Out-of-time policy selection, paired baseline tests and offline accounting."""

import numpy as np
import pandas as pd
from risk import account, paths
from .diagnose import diagnostic, executions


def bootstrap(t, values, seed, draws=1000, test=False):
    daily = (
        pd.DataFrame({"value": values}, index=t)
        .groupby(t.normalize())
        .value.agg(["sum", "size"])
        .values
    )
    if len(daily) < 14:
        return None
    n = len(daily)
    starts = np.random.default_rng(seed).integers(n, size=(draws, (n + 6) // 7))
    idx = ((starts[:, :, None] + np.arange(7)) % n).reshape(draws, -1)[:, :n]
    a, b = daily[idx].sum(1).T
    if test:
        # One-sided centered circular block bootstrap under zero advantage over WAIT.
        delta = float(np.mean(values))
        return (1 + int((a / b - delta >= delta).sum())) / (1 + draws)
    return np.percentile(a / b, [2.5, 97.5]).tolist()


def threshold(p, f, fee, spot):
    best = (0.0, 1.01)
    for cut in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
        a = (p.argmax(1) - 1) * (p.max(1) >= cut)
        ix = executions(f, a, spot)
        net = f.target_return.to_numpy()[ix] * a[ix] - fee
        if len(ix) and (net <= -1).any():
            continue
        best = max(best, (np.log1p(net).sum(), cut))
    return best[1]


def policy(p, f, fee, spot, group):
    # Choices use the dedicated policy block only. Unseen contexts inherit pooled cutoff.
    global_cut = threshold(p, f, fee, spot)
    result = {"default": global_cut}
    for key in np.unique(group):
        mask = group == key
        if mask.sum() >= 100:
            result[str(key)] = threshold(
                p[mask], f.iloc[np.flatnonzero(mask)], fee, spot
            )
    return result


def simulate(f, minute, actions, fee, spot, hold=False):
    trades = paths(f, minute, actions, spot, hold=hold)
    result, records, curve, _ = account(trades, fee, f)
    t = np.array([r["net"] for r in records])
    gross = np.array([r["gross"] for r in records])
    daily = np.diff(np.r_[1.0, curve]) / np.r_[1.0, curve[:-1]]
    downside = np.minimum(0, daily)
    days = {}
    for row in records:
        d = row["exit"][:10]
        days[d] = days.get(d, 1.0) * (1 + row["net"])
    duration = sum(
        (pd.Timestamp(r["exit"]) - pd.Timestamp(r["entry"])).total_seconds()
        for r in records
    )
    result.update(
        gross=float(np.prod(1 + gross) - 1),
        double_cost=float(np.prod(1 + gross - 2 * fee) - 1),
        expected_per_trade=float(t.mean()) if len(t) else None,
        win_rate=float((t > 0).mean()) if len(t) else None,
        sortino=float(daily.mean() * np.sqrt(365) / np.sqrt(np.mean(downside**2)))
        if downside.min() < 0
        else None,
        turnover=2 * len(t),
        days=len(days),
        exposure=float(duration / (f.target_end.max() - f.index[0]).total_seconds()),
        without_best_trade=float(np.prod(1 + np.sort(t)[:-1]) - 1),
        without_best_day=float(np.prod(sorted(days.values())[:-1]) - 1),
        sparse=len(days) < 30,
    )
    return result, records


def score_all(f, minute, models, actions, fee, spot, seed):
    y = f.y.to_numpy(int)
    r = f.target_return.to_numpy()
    out = {}
    ledgers = {}
    for name, p in models.items():
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-6):
            raise ValueError("probability")
        d = diagnostic(y, p, r)
        act = actions.get(name, (p.argmax(1) - 1) * (p.max(1) >= 0.55))
        sim, ledger = simulate(f, minute, act, fee, spot)
        ledgers[name] = ledger
        d.update(
            simulation=sim,
            signaled=int((act != 0).sum()),
            sell=int((act < 0).sum()),
            buy=int((act > 0).sum()),
            abstention=float((p.max(1) < 0.55).mean())
            if name not in actions
            else float((act == 0).mean()),
            accepted_sign_accuracy=float((act[act != 0] == np.sign(r[act != 0])).mean())
            if np.any(act)
            else None,
            regimes={},
        )
        for g, ix in f.groupby("regime").indices.items():
            selected = [v for v in ledger if v["regime"] == g]
            d["regimes"][g] = dict(
                n=len(ix),
                accuracy=float((y[ix] == p[ix].argmax(1)).mean()),
                trades=len(selected),
                net=float(np.prod([1 + v["net"] for v in selected]) - 1),
            )
        d["accuracy_minus_wait_ci"] = bootstrap(
            f.index, (p.argmax(1) == y).astype(int) - (y == 1).astype(int), seed
        )
        if name == "MIDAS":
            d["paired_p"] = bootstrap(
                f.index,
                (p.argmax(1) == y).astype(int) - (y == 1).astype(int),
                seed,
                5000,
                True,
            )
        if name in ("SCOUT", "ORACLE", "PROPHET", "MIDAS"):
            d["cutoffs"] = {}
            for cut in (0.45, 0.55, 0.65):
                sides = (p.argmax(1) - 1) * (p.max(1) >= cut)
                ids = executions(f, sides, spot)
                gross = r[ids] * sides[ids]
                d["cutoffs"][str(cut)] = dict(
                    trades=len(ids),
                    net=float(np.prod(1 + gross - fee) - 1),
                    gross=float(np.prod(1 + gross) - 1),
                    double=float(np.prod(1 + gross - 2 * fee) - 1),
                )
        out[name] = d
    # Random timing placebo with identical occupied trade count on a feasible grid.
    count = out["MIDAS"]["simulation"]["trades"]
    grid = executions(f, np.ones(len(f)), spot)
    rng = np.random.default_rng(seed)
    returns = []
    for _ in range(250):
        ix = rng.choice(grid, count, replace=False)
        signs = np.ones(count) if spot else rng.choice([-1, 1], count)
        returns.append(np.prod(1 + signs * r[ix] - fee) - 1)
    extra = dict(
        random_matched_net_p025_p50_p975=np.percentile(
            returns, [2.5, 50, 97.5]
        ).tolist(),
        cash=0.0,
    )
    if spot:
        try:
            extra["buy_hold"] = simulate(f, minute, np.ones(len(f)), fee, spot, True)[0]
        except ValueError as e:
            extra["buy_hold_unavailable"] = str(e)
    return out, ledgers, extra


def uncertainty(values, wrong):
    result = {}
    for name, z in values.items():
        s = pd.Series(z)
        result[name] = dict(
            correlation=float(np.corrcoef(z, wrong)[0, 1])
            if np.ptp(z) > 1e-10 and np.ptp(wrong) > 0
            else None,
            quartile_error=[
                float(wrong[ix].mean())
                for ix in np.array_split(s.argsort().to_numpy(), 4)
            ],
        )
    return result
