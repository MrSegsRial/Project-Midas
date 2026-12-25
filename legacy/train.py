"""SCOUT walk-forward validation, optional sequence models, one held-out evaluation."""

import datetime
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluation import LABELS, metrics, simulate, splits
from features import predictors
from market import CRYPTO, ROOT, digest, write_json


def train(asset, epochs, cpu, baseline, cost_bps, max_hours, cfg, resume=None):
    if (
        not np.isfinite([cost_bps, max_hours]).all()
        or not 0 <= cost_bps < 10000
        or max_hours <= 0
        or epochs < 1
    ):
        raise ValueError("Invalid cost, deadline or epochs")
    start = time.monotonic()
    deadline = start + max_hours * 3600
    if baseline:
        cpu = True
    if not cpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --cpu or --baseline-only")
    path = ROOT / "prepared" / f"{asset}.parquet"
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["sha256"] != digest(path) or meta["asset"] != asset:
        raise ValueError("Wrong or damaged prepared dataset")
    df = pd.read_parquet(path)
    feat = predictors(df)
    if feat != meta["features"] or not feat:
        raise ValueError("Unexpected feature order")
    cost = cost_bps / 10000
    x = df[feat].to_numpy(dtype=np.float32)
    ret = df.target_return.to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(ret).all():
        raise ValueError("Invalid prepared values")
    y = np.where(ret > cost, 2, np.where(ret < -cost, 0, 1)).astype("int64")
    blocks, folds = splits(df, meta["base"], cfg["sequence"])
    fit, valid, stack, test = blocks
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(resume) if resume else Path("runs") / asset / stamp
    spec = {
        "data": meta,
        "config": cfg,
        "cost_bps": cost_bps,
        "cpu": cpu,
        "baseline": baseline,
        "epochs": epochs,
        "classes": LABELS,
        "xgboost": xgb.__version__,
    }
    if resume:
        if (out / "metrics.json").exists() or spec != json.loads(
            (out / "experiment.json").read_text()
        ):
            raise ValueError("Resume requires an incomplete matching experiment")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(spec, out / "experiment.json")
    print("Run", out, flush=True)

    def scout_for(idx):
        if time.monotonic() >= deadline:
            raise TimeoutError("SCOUT time budget exhausted")
        if len(np.unique(y[idx])) != 3:
            raise ValueError(
                "Need all classes in fitting history. Extend training dates."
            )
        model = xgb.XGBClassifier(
            n_estimators=cfg["scout_rounds"],
            max_depth=3,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cpu" if cpu else "cuda",
            random_state=cfg["seed"],
            n_jobs=2,
        )
        model.fit(x[idx], y[idx])
        if not cpu and '"device":"cuda' not in model.get_booster().save_config():
            raise RuntimeError("XGBoost did not use CUDA")
        return model

    walk = []
    for i, (tr, va) in enumerate(folds):
        scout = scout_for(tr)
        score = metrics(y[va], scout.predict_proba(x[va]))
        walk.append(
            {
                "train_rows": len(tr),
                "last_train_label": str(df.target_end.iloc[tr].max()),
                "start": str(df.index[va[0]]),
                "end": str(df.index[va[-1]]),
                "rows": len(va),
                "metrics": score,
            }
        )
        print(
            f"SCOUT fold {i + 1}/{len(folds)} validation loss {score['log_loss']:.4f}",
            flush=True,
        )
    # The last fold has exactly the prespecified final training set.
    assert np.array_equal(folds[-1][0], fit)
    scout.get_booster().save_model(out / "scout.ubj")
    joblib.dump(scout, out / "scout.joblib")
    models = {"SCOUT": (scout.predict_proba(x[stack]), scout.predict_proba(x[test]))}
    from score import export, score

    lite = export(scout.get_booster(), feat, out, x[test[-1]], cfg["confidence"])
    np.testing.assert_allclose(
        [score(lite, dict(zip(feat, v))) for v in x[test[-32:]]],
        models["SCOUT"][1][-32:],
        atol=2e-6,
    )
    scaler = None
    name = "SCOUT"
    if not baseline:
        from neural import fit_sequences

        scaler = StandardScaler().fit(x[fit])
        models.update(
            fit_sequences(
                scaler.transform(x), y, blocks, cfg, out, cpu, epochs, deadline
            )
        )
        if len(np.unique(y[stack])) < 3:
            raise ValueError("Ensemble fitting block needs all classes")
        ensemble = LogisticRegression(max_iter=500).fit(
            np.concatenate([v[0] for v in models.values()], axis=1), y[stack]
        )
        final = ensemble.predict_proba(
            np.concatenate([v[1] for v in models.values()], axis=1)
        )
        joblib.dump(ensemble, out / "midas.joblib")
        name = "MIDAS"
        models[name] = (None, final)
    joblib.dump(
        {
            "scaler": scaler,
            "features": feat,
            "seq": cfg["sequence"],
            "classes": LABELS,
            "cost_bps": cost_bps,
            "scout_input": "unscaled",
        },
        out / "preprocess.joblib",
    )
    final = models[name][1]
    output = df.iloc[test][
        [
            "open",
            "high",
            "low",
            "close",
            "entry_price",
            "entry_time",
            "exit_price",
            "target_return",
            "target_end",
        ]
    ].copy()
    for model, (_, pr) in models.items():
        for k, label in enumerate(LABELS):
            output[model + "_" + label.lower()] = pr[:, k]
    action = final.argmax(1) - 1
    output["confidence"] = final.max(axis=1)
    output["uncertainty"] = 1 - output.confidence
    action[output.confidence.to_numpy() < cfg["confidence"]] = 0
    output["signal"] = action
    spot = asset in CRYPTO
    sim, ledger, curve, executed = simulate(output, action, cost, spot)
    output["executed"] = executed
    output = output.join(curve)
    output.to_csv(out / "predictions.csv")
    ledger.to_csv(out / "trades.csv", index=False)
    curve.to_csv(out / "equity.csv")
    base = meta["base"]
    rule = np.sign(
        df[f"t{base}_ema50"].iloc[test] - df[f"t{base}_ema9"].iloc[test]
    ).to_numpy()
    technical = simulate(output, rule, cost, spot)[0]
    majority = int(np.bincount(y[fit], minlength=3).argmax())
    regime = df[f"t{base}_vol_ratio"].iloc[test].to_numpy() >= 1
    by_regime = {}
    for key, mask in [("high_vol", regime), ("low_vol", ~regime)]:
        if mask.any():
            by_regime[key] = {
                "rows": int(mask.sum()),
                "metrics": metrics(y[test][mask], final[mask]),
            }
    report = {
        "asset": asset,
        "synthetic": asset == "SYNTHETIC_TEST",
        "baseline_only": baseline,
        "rows": len(df),
        "features": len(feat),
        "fit": len(fit),
        "validation": len(valid),
        "ensemble": len(stack),
        "test": len(test),
        "test_start": str(output.index.min()),
        "test_end": str(output.index.max()),
        "last_exit_window": str(output.target_end.max()),
        "cost_round_trip_bps": cost_bps,
        "base": base,
        "horizon": meta["horizon"],
        "delay": meta["delay"],
        "confidence_cutoff": cfg["confidence"],
        "spot": spot,
        "metrics": {k: metrics(y[test], v[1]) for k, v in models.items()},
        "walk_forward": walk,
        "regimes": by_regime,
        "majority_accuracy": float((y[test] == majority).mean()),
        "majority_label": LABELS[majority],
        "no_trade_return": 0.0,
        "buy_hold_return": float(
            output.exit_price.iloc[-1] / output.entry_price.iloc[0] - 1 - cost
        )
        if spot
        else None,
        "ema_rule": technical,
        "simulated_trades": sim["trades"],
        "simulated_return": sim["net_return"],
        "max_drawdown": sim["max_drawdown"],
        "daily_sharpe": sim["daily_sharpe"],
        "profit_factor": sim["profit_factor"],
    }
    from report import render

    render(df, output, report, out, name, curve)
    write_json(report, out / "metrics.json")
    print(
        f"{name} accuracy {report['metrics'][name]['accuracy']:.2%}, majority {report['majority_accuracy']:.2%}. {sim['trades']} simulated trades, {sim['net_return']:.2%} net."
    )
    print("Open", out / "dashboard.html")
    return out
