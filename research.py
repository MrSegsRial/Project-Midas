"""Fold-local diagnostics, auxiliary targets and development-only competitors."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from infer import scale_probability

TASKS = (
    "positive",
    "negative",
    "return",
    "magnitude",
    "volatility",
    "mae",
    "mfe",
    "q10",
    "q90",
)


def targets(b, y, h, delay, base=15):
    if not b.index.equals(y.index) or min(h, delay) < 1:
        raise ValueError("unaligned")
    first = delay + 1
    last = first + h
    dt = pd.Timedelta(minutes=base)
    end = y.index.to_series() + dt * (last - 1)
    valid = (
        (y.index.to_series().shift(-last) == end + dt)
        & (end == y.target_end)
        & (y.entry_time == y.index + delay * dt)
        & (y.entry_price == b.open.shift(-first))
        & (y.exit_price == b.open.shift(-last))
    )
    if (y.ready & ~valid).any():
        raise ValueError("incomplete future path")
    r = (y.exit_price / y.entry_price - 1) * 100
    if not np.allclose(r[y.ready], y.target_return[y.ready] * 100):
        raise ValueError("return mismatch")
    lo = b.low.rolling(h).min().shift(1 - last)
    hi = b.high.rolling(h).max().shift(1 - last)
    vol = (b.open.pct_change(fill_method=None) ** 2).rolling(h).sum().shift(-last).pow(
        0.5
    ) * 100
    return (
        pd.DataFrame(
            dict(
                positive=(r > 0).astype(float),
                negative=(r < 0).astype(float),
                return_=r,
                magnitude=r.abs(),
                volatility=vol,
                mae=(np.minimum(lo, y.exit_price) / y.entry_price - 1) * 100,
                mfe=(np.maximum(hi, y.exit_price) / y.entry_price - 1) * 100,
                q10=r,
                q90=r,
            )
        )
        .rename(columns={"return_": "return"})
        .where(valid)
    )


def sample_weights(y, fit, c):
    counts = np.bincount(y[fit], minlength=3)
    if not counts.all():
        raise ValueError("missing training class")
    weights = np.ones(3)
    if c.get("loss") in ("weighted", "balanced"):
        weights = len(fit) / (3 * counts)
    return weights * np.asarray(c.get("penalties", [1, 1, 1]))


def availability(raw, blocks):
    out = {}
    for label, ix in zip(("fit", "validation", "stack", "calibration", "test"), blocks):
        d = raw.iloc[ix]
        out[label] = {}
        for k, s in d.items():
            constant = s.fillna(0).nunique() <= 1
            kind = (
                "mask"
                if k.endswith("_missing")
                else "unavailable"
                if s.isna().all()
                else "flat"
                if constant
                else "observed"
            )
            out[label][k] = dict(
                kind=kind,
                constant=constant,
                missing_pct=round(float(100 * s.isna().mean()), 4),
                first=str(s.first_valid_index()),
                last=str(s.last_valid_index()),
            )
    out["monthly_coverage"] = raw.resample("MS").count().rename(index=str).to_dict()
    return out


def competitors(c, raw, arrays, x, y, blocks, df, temperature):
    fit, _, stack, cal, test = blocks

    def logistic(a, b):
        return LogisticRegression(C=0.1, max_iter=500).fit(a, b)

    result = {}
    if c.get("directional"):

        def binary(ids, cls):
            return logistic(x[ids], cls).predict_proba(x[test])[:, 1]

        move = binary(fit, y[fit] != 1)
        ids = fit[y[fit] != 1]
        bull = binary(ids, y[ids] == 2)
        result["TwoStage"] = np.stack([move * (1 - bull), 1 - move, move * bull], 1)
        down = binary(fit, y[fit] == 0)
        up = binary(fit, y[fit] == 2)
        sides = np.stack([down, np.maximum(0, 1 - up - down), up], 1)
        result["Separate"] = sides / sides.sum(1, keepdims=True)
    if c.get("ensembles"):
        reg = logistic(arrays[0], y[stack])
        result["Regularized"] = scale_probability(
            reg.predict_proba(arrays[2]),
            temperature(reg.predict_proba(arrays[1]), y[cal]),
        )
        stack_p = arrays[0].reshape(-1, 3, 3)
        test_p = arrays[2].reshape(-1, 3, 3)
        result["UnscaledStack"] = raw["MIDAS"][2]
        score = -np.log(stack_p[np.arange(len(stack)), :, y[stack]].clip(1e-12))
        regimes = df.regime.to_numpy()
        weights = []
        for name in np.unique(regimes[test]):
            mask = regimes[stack] == name
            loss = (score[mask].sum(0) + 100 * score.mean(0)) / (100 + mask.sum())
            w = np.exp(-loss)
            weights.append((name, w / w.sum()))
        w = np.stack([dict(weights)[k] for k in regimes[test]])
        result["RegimeMix"] = (w[:, :, None] * test_p).sum(1)
        result["Selector"] = test_p[np.arange(len(test)), w.argmax(1)]
        agreement = (
            1
            - np.abs(test_p - test_p.mean(1, keepdims=True))
            .sum(2)
            .mean(1, keepdims=True)
            / 2
        )
        result["Consensus"] = agreement * test_p.mean(1) + (1 - agreement) / 3
    return result
