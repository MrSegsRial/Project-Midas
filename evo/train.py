"""One immutable development job. No test outcomes supplied to fitting functions."""

import os

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss
from engine import Progress, hardware, trees, temperature, recommend
from market import digest, write_json, write_parquet
from study import signature
from infer import scale_probability, softmax
from score import export
from .data import load
from .net import fit_net
from .portable import Portable, joint, DIRECTION, RANGE
from .evaluate import policy, score_all, uncertainty
from .diagnose import executions

TIERS = {
    "micro": 24,
    "tiny": 68,
    "small": 132,
    "medium": 232,
    "large": 360,
    "experimental": 560,
}
ROOT = Path("runs/evolution/jobs")


def verify(job):
    hashes = json.loads((job / "receipt.json").read_text())
    for key, value in hashes.items():
        if (
            not (job / key).resolve().is_relative_to(job.resolve())
            or digest(job / key) != value
        ):
            raise ValueError("job changed " + key)
    return hashes


def config_id(c):
    sources = [
        Path(p)
        for p in [
            "engine.py",
            "infer.py",
            "risk.py",
            "neural.py",
            "research.py",
            "study.py",
            "features.py",
            "atlas.py",
            "score.py",
            "ascension.py",
            "evolution.py",
            "market.py",
            "evaluation.py",
        ]
    ] + sorted(p for p in Path("evo").glob("*.py") if p.name != "web.py")
    return signature([c, [digest(p) for p in sources if p.exists()]])


def setup(c, hw, n, rows):
    if (
        c["tier"] not in TIERS
        or c["oracle"] not in ["linear", "lstm", "gru", "tcn", "transformer"]
        or c["prophet"] not in ("transformer", "gru", "lstm", "tcn", "linear")
    ):
        raise ValueError("architecture")
    if c["smoke"]:
        c.update(
            tier="micro", epochs=1, batch=min(c["batch"], 64), rounds=6, tree_patience=2
        )
    w = c["width"] = TIERS[c["tier"]]
    if (
        min(
            c[k]
            for k in (
                "batch",
                "accumulate",
                "layers",
                "attention",
                "epochs",
                "patience",
                "lr",
                "clip",
                "rounds",
                "barrier_bp",
                "fixed_bp",
                "factor",
            )
        )
        <= 0
        or c["optimizer"] not in ("Adam", "AdamW")
        or c["schedule"] not in ("cosine", "plateau", "constant")
        or c["regression"] not in ("huber", "mse", "mae", "quantile")
        or not set(c["weights"]) <= set(DIRECTION + RANGE)
        or len(c["penalty"]) != 3
        or min(c["penalty"]) <= 0
        or min(c["warmup"], c["decay"]) < 0
        or w % c["attention"]
        or not 0 <= c["smoothing"] < 1
        or not 0 <= c["dropout"] < 1
        or c["loss"] not in ("standard", "weighted", "balanced", "cost", "focal")
        or min(c["embargo"], c["half_life"], c["months"], c["replay"]) < 0
        or not 0 < c["correlation"] <= 1
        or any(v <= 0 for v in c["weights"].values())
    ):
        raise ValueError("settings")
    c["amp"] = bool(hw["fp16"] and c["amp"])
    mem = recommend(
        dict(c, ORACLE=w, PROPHET=w, heads=c["attention"]),
        n,
        rows,
        hw.get("free_MiB", 8192) * 2**20,
    )
    if not c["smoke"] and hw["device"] == "cuda":
        if not mem["batch"]:
            raise MemoryError("VRAM estimate exceeds capacity")
        c["batch"] = mem["batch"]
    return mem


def train(c, cpu, deadline, rate=0.0, spent=0.0):
    start = time.monotonic()
    c = dict(c)
    c["device"] = "cpu" if cpu else "cuda"
    torch.set_num_threads(c["threads"])
    hw = hardware(c["device"])
    if hw["device"] == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x, t, f, b, context, blocks, fee, minute, report = load(c)
    fit, val, stack, cal, pol, test = blocks
    plan = setup(c, hw, x.shape[1], len(x))
    warm = None
    if c["transfer"] != "full":
        warm = ROOT / c["parent"]
        verify(warm)
        prior = json.loads((warm / "dataset.json").read_text())
        if (
            prior["features"] != report["features"]
            or prior["market"] != report["market"]
            or pd.Timestamp(prior["blocks"]["validation"]["last_target"])
            >= f.index[val[0]]
            or c["transfer"] not in ("warm", "fine")
        ):
            raise ValueError("warm start requires same schema and earlier validation")
        c["parent_sha"] = digest(warm / "receipt.json")
    job = ROOT / (c["name"] + "-" + config_id(dict(c, dataset=report["version"]))[:14])
    job.mkdir(parents=True, exist_ok=True)
    if (job / "receipt.json").exists():
        verify(job)
        print("Verified and skipped", job)
        return job
    print(job, plan, flush=True)
    write_json(c, job / "spec.json")
    write_json(report, job / "dataset.json")
    ctx = Progress(job, c["device"], 1)
    ctx.start = start
    ctx.stop = deadline
    event = ctx.event
    ctx.event = lambda *a, **kw: event(
        *a, estimated_usd=spent + (time.monotonic() - start) * rate / 3600, **kw
    )
    ctx.begin(job.name)
    ctx.check()
    y = t["class"].fillna(1).to_numpy(int)
    if any(len(np.unique(y[ii])) != 3 for ii in (fit, stack)):
        raise ValueError("missing class")
    names = report["features"]
    wt = np.ones(len(x))
    if c["half_life"]:
        wt[fit] = 2 ** (
            (f.index[fit] - f.index[fit[-1]]).total_seconds() / 86400 / c["half_life"]
        )
    if c["loss"] in ("balanced", "weighted"):
        wt[fit] *= len(fit) / (3 * np.bincount(y[fit])[y[fit]])
    if c["loss"] == "cost":
        wt[fit] *= np.asarray(c["penalty"])[y[fit]]
    wt[fit] /= wt[fit].mean()
    scaler = StandardScaler().fit(x[fit])
    if warm:
        with np.load(warm / "bundle/weights.npz", allow_pickle=False) as archive:
            scaler.mean_, scaler.scale_ = archive["mean"], archive["std"]
    xs = scaler.transform(x)
    weights = dict(mean=scaler.mean_, std=scaler.scale_)
    tree_info, tree, _ = trees(
        dict(c, _weights=wt[fit]), x, y, blocks, job, ctx, c["rounds"]
    )
    all_ids = np.concatenate(blocks[1:])
    parts = np.split(
        np.arange(len(all_ids)), np.cumsum(list(map(len, blocks[1:])))[:-1]
    )
    vi, si, ci, pi, ti = parts
    import xgboost as xgb

    def tree_predict(xx):
        probs = tree.predict(xgb.DMatrix(xx, nthread=c["threads"])).astype(float)
        return probs / probs.sum(1, keepdims=True)

    raw = {"SCOUT": tree_predict(x[all_ids])}
    heads = {}
    signals = {}
    training = {"SCOUT": tree_info}
    for name in ("ORACLE", "PROPHET"):
        spec, w, values, stats = fit_net(name, c, xs, t, blocks, job, ctx, wt, warm)
        if c["name"] == "0-smoke":
            restored = fit_net(name, c, xs, t, blocks, job, ctx, wt, warm)
            for key, v in values.items():
                np.testing.assert_allclose(restored[2][key], v, atol=2e-5, rtol=0)
            stats["restored"] = True
        raw[name] = joint(values)
        signals[name] = values
        heads[name] = spec
        training[name] = stats
        weights.update(w)
    o, g = signals["ORACLE"], signals["PROPHET"]
    matrix = np.column_stack(list(raw.values()))
    # All meta-estimators see only predictions on a held-out chronological block.
    stacker = LogisticRegression(C=0.25, max_iter=500).fit(matrix[si], y[stack])
    weights.update(coef=stacker.coef_, intercept=stacker.intercept_)
    raw["MIDAS"] = stacker.predict_proba(matrix)
    temps = {k: temperature(p[ci], y[cal]) for k, p in raw.items()}
    calibrated = {k: scale_probability(p, temps[k]) for k, p in raw.items()}
    bundle = job / "bundle"
    bundle.mkdir(exist_ok=True)
    export(tree, names, bundle, x[test[-1]], 0.55)
    write_json(
        dict(
            features=names,
            seq=c["seq"],
            base=c["base"],
            layers=c["layers"],
            attention=c["attention"],
            order=["SELL", "WAIT", "BUY"],
            heads=heads,
            temp=temps,
        ),
        bundle / "model.json",
    )
    np.savez_compressed(bundle / "weights.npz", **weights)
    model = Portable(bundle)
    parity = 0.0
    for pos in np.linspace(0, len(test) - 1, 24, dtype=int):
        idx = test[pos]
        sl = slice(idx - c["seq"] + 1, idx + 1)
        window = x[sl]
        times = f.index[sl].asi8 // 10**9
        pred, aux = model.predict(window, names, times)
        for k, z in pred.items():
            ref = calibrated[k][ti[pos]]
            np.testing.assert_allclose(z, ref, atol=2e-5, rtol=0)
            parity = max(parity, float(abs(z - ref).max()))
        for k, items in aux.items():
            for key, v in items.items():
                np.testing.assert_allclose(
                    v, signals[k][key][ti[pos]], atol=2e-5, rtol=0
                )
    write_json(
        dict(window=window.tolist(), names=names, times=times.tolist()),
        bundle / "example.json",
    )
    ctx.event("MIDAS", "verified", max_error=parity)
    # Fixed validation and context-specific blends.
    cube = matrix.reshape(-1, 3, 3)
    disagree = cube.std(1).mean(1)
    p = calibrated["MIDAS"]
    entropy = -(p * np.log(p.clip(1e-12))).sum(1)
    ct = context.iloc[all_ids]
    regime = f.regime.iloc[all_ids].to_numpy()
    losses = np.array(
        [log_loss(y[val], cube[vi, i], labels=[0, 1, 2]) for i in range(3)]
    )
    avg = cube.mean(1)
    mix = avg.copy()
    for key in np.unique(regime):
        ix = si[regime[si] == key]
        if len(ix) >= 50:
            local = [
                log_loss(y[all_ids[ix]], cube[ix, j], labels=[0, 1, 2])
                for j in range(3)
            ]
            mix[regime == key] = np.einsum(
                "ijk,j->ik", cube[regime == key], softmax(-np.array(local))
            )
    meta = np.column_stack(
        [
            matrix,
            disagree,
            entropy,
            o["return"],
            g["volatility"],
            g["mae"],
            g["mfe"],
            ct[
                ["economic", "quality", "atr", "high", "strong_up", "strong_down"]
            ].fillna(-1),
        ]
    )
    # Entropy for meta training must precede calibration. Recompute it on raw experts.
    meta[:, 10] = -(avg * np.log(avg.clip(1e-12))).sum(1)
    boosted = HistGradientBoostingClassifier(
        max_iter=20,
        max_leaf_nodes=7,
        l2_regularization=5,
        early_stopping=False,
        random_state=c["seed"],
    ).fit(meta[si], y[stack])
    best_expert = cube[si][np.arange(len(si)), :, y[stack]].argmax(1)
    gating = MLPClassifier(
        hidden_layer_sizes=(12,), max_iter=200, alpha=0.5, random_state=c["seed"]
    ).fit(meta[si], best_expert)
    gate = np.zeros((len(meta), 3))
    if len(gating.classes_) > 1:
        gate[:, gating.classes_] = gating.predict_proba(meta)
    else:
        gate[:, gating.classes_[0]] = 1
    logit = lambda: LogisticRegression(C=0.01, max_iter=500)
    linear = logit().fit(xs[fit], y[fit])
    moved = fit[y[fit] != 1]
    movement = logit().fit(xs[fit], y[fit] != 1).predict_proba(xs[all_ids])[:, 1]
    direction = logit().fit(xs[moved], y[moved] == 2).predict_proba(xs[all_ids])[:, 1]
    baseline = joint(dict(move=movement, up=direction))
    forest = ExtraTreesClassifier(
        n_estimators=12,
        max_depth=6,
        min_samples_leaf=20,
        n_jobs=c["threads"],
        random_state=c["seed"],
    ).fit(x[fit], y[fit])
    competitors = dict(
        Average=avg,
        Weighted=np.einsum("ijk,j->ik", cube, softmax(-losses)),
        Regime=mix,
        Boosted=boosted.predict_proba(meta),
        Gate=(gate[:, :, None] * cube).sum(1),
        Agreement=avg * (1 - disagree[:, None]) + disagree[:, None] / 3,
        Independent=baseline,
        Linear=linear.predict_proba(xs[all_ids]),
        Forest=forest.predict_proba(x[all_ids]),
    )
    all_p = {**calibrated, **competitors}
    tests = {k: v[ti] for k, v in all_p.items()}
    tests["Raw"] = raw["MIDAS"][ti]
    spot = c["asset"].endswith("USDT")
    # Conditional means include the neutral band. Subtract the full round trip once.
    means = np.array([f.target_return.iloc[fit[y[fit] == i]].mean() for i in range(3)])
    expected = 0.5 * (p @ means + o["return"] / 100)
    side = np.where(expected < 0, -1, 1)
    net = side * expected - fee
    policy_key = np.array(
        [
            f"{r}|{a}|{e}"
            for r, a, e in zip(regime, disagree > np.median(disagree[vi]), ct.economic)
        ]
    )
    cuts = policy(p[pi], f.iloc[pol], fee, spot, policy_key[pi])
    cutoff = np.array([cuts.get(k, cuts["default"]) for k in policy_key[ti]])
    actions = {
        "Dynamic": np.where(p[ti].max(1) >= cutoff, p[ti].argmax(1) - 1, 0),
        "Value": np.where(net[ti] > 0, side[ti], 0),
    }
    tests.update(Dynamic=p[ti], Value=p[ti])
    one = np.eye(3)
    for name, action in dict(
        Wait=np.zeros(len(test), int),
        Majority=np.full(len(test), np.bincount(y[fit]).argmax() - 1),
        EMA=f.rule.iloc[test].to_numpy(int),
        Momentum=np.sign(b.close.diff(4).iloc[test]).to_numpy(int),
        Volatility=np.where(ct.high.to_numpy()[ti], 1, 0),
    ).items():
        tests[name] = one[action + 1]
    frame = f.iloc[test].copy()
    frame["y"] = y[test]
    mins = pd.read_parquet(
        minute,
        filters=[
            ("time", ">=", frame.index[0]),
            ("time", "<=", frame.target_end.max()),
        ],
    )
    ctx.check()
    metrics, ledger, baselines = score_all(
        frame, mins, tests, actions, fee, spot, c["seed"]
    )
    qlo = np.minimum(g["q10"], g["q90"])
    qhi = np.maximum(g["q10"], g["q90"])
    actual = t["return"].to_numpy()[test]
    errors = (p[ti].argmax(1) != y[test]).astype(float)
    forecasts = dict(
        coverage80=float(((actual >= qlo[ti]) & (actual <= qhi[ti])).mean()),
        width_pct=float((qhi[ti] - qlo[ti]).mean()),
        crossing=float((g["q10"][ti] > g["q90"][ti]).mean()),
    )
    for tag, vals in signals.items():
        for k, v in vals.items():
            truth = t[k].to_numpy()[test]
            mask = np.isfinite(truth)
            if mask.any():
                delta = v[ti][mask] - truth[mask]
                forecasts[tag + "_" + k] = dict(
                    n=int(mask.sum()),
                    mae=float(abs(delta).mean()),
                    mse=float(np.mean(delta**2)),
                )
        forecasts[tag + "_direction_all"] = float(
            ((vals["up"][ti] > 0.5) == (actual > 0)).mean()
        )
        mask = y[test] != 1
        forecasts[tag + "_direction_on_moves"] = (
            float(((vals["up"][ti][mask] > 0.5) == (actual[mask] > 0)).mean())
            if mask.any()
            else None
        )
    ood = np.mean(abs(xs[all_ids]) > 3, axis=1)
    unc = uncertainty(
        dict(
            entropy=entropy[ti],
            disagreement=disagree[ti],
            interval=qhi[ti] - qlo[ti],
            ood=ood[ti],
        ),
        errors,
    )
    pred = pd.DataFrame(index=frame.index)
    data = dict(
        gross_estimate=expected[ti],
        long_net=expected[ti] - fee,
        cost=fee,
        actual=frame.target_return,
        regime=frame.regime,
        target_end=frame.target_end,
        y=y[test],
        vote_spread=disagree[ti],
        entropy=entropy[ti],
        ood=ood[ti],
        q10=qlo[ti],
        q90=qhi[ti],
        threshold=cutoff,
        **actions,
    )
    for k, v in tests.items():
        for j in range(3):
            data[k + "_" + str(j)] = v[:, j]
    for tag, vals in signals.items():
        for k, v in vals.items():
            data[tag + "_" + k] = v[ti]
    for k in ct:
        data["context_" + k] = ct[k].to_numpy()[ti]
    a = actions["Value"]
    executed = executions(frame, a, spot)
    reason = np.where(
        a == 0,
        "Estimated edge below round-trip cost",
        np.where(
            spot & (a < 0),
            "Downward forecast, spot cash only",
            "Occupied until existing exit",
        ),
    ).astype(object)
    reason[executed] = np.where(
        a[executed] > 0,
        "Simulated BUY, positive net estimate",
        "Simulated SELL, positive net estimate",
    )
    data["decision"] = reason
    pred = pd.DataFrame(data, index=frame.index)
    write_parquet(pred, job / "predictions.parquet")
    write_json(ledger, job / "trades.json")
    # Permute blocks inside validation only, no feature selection on their performance.
    rng = np.random.default_rng(c["seed"])
    importance = {}
    gain = tree.get_score(importance_type="gain")
    for key in sorted(gain, key=gain.get, reverse=True)[:10]:
        j = int(key[1:])
        v = x[val].copy()
        v[:, j] = v[np.roll(np.arange(len(v)), rng.integers(8, len(v) - 8)), j]
        importance[names[j]] = float(
            log_loss(y[val], tree_predict(v), labels=[0, 1, 2]) - losses[0]
        )
    # Post-fit baselines compare a separate linear head for each future quantity.
    separate = {}
    for field in [
        "return",
        "magnitude",
        "volatility",
        "mae",
        "mfe",
        "upper_time",
        "lower_time",
    ]:
        truth = t[field].to_numpy()
        ix = fit[np.isfinite(truth[fit])]
        check = test[np.isfinite(truth[test])]
        if len(ix) and len(check):
            ridge = Ridge(alpha=100).fit(xs[ix], truth[ix])
            separate[field] = float(abs(ridge.predict(xs[check]) - truth[check]).mean())
    result = dict(
        independent_mae=separate,
        id=job.name,
        created=pd.Timestamp.now(tz="UTC").isoformat(),
        settings=c,
        hardware=hw,
        plan=plan,
        training=training,
        parity=parity,
        models=metrics,
        baselines=baselines,
        thresholds=cuts,
        forecast=forecasts,
        uncertainty=unc,
        permutation=importance,
        seconds=time.monotonic() - start,
        validation_loss=float(log_loss(y[pol], p[pi], labels=[0, 1, 2])),
        validation_ece=__import__("evaluation").metrics(y[pol], p[pi])["ece_10"],
        validation_wait=float((y[pol] == 1).mean()),
        validation_majority_logloss=float(
            -np.log((np.bincount(y[fit]) / len(fit))[y[pol]]).mean()
        ),
        validation_brier=float(((p[pi] - one[y[pol]]) ** 2).sum(1).mean()),
        dataset_version=report["version"],
        version=signature(
            [
                digest(bundle / k)
                for k in ("model.json", "weights.npz", "scout-lite.json")
            ]
        ),
    )
    write_json(result, job / "report.json")
    from .display import replay

    replay(job, b, pred, ledger, c)
    ctx.event("ALL", "complete", accuracy=metrics["MIDAS"]["accuracy"])
    write_json(
        {
            q.relative_to(job).as_posix(): digest(q)
            for q in job.rglob("*")
            if q.is_file() and q.suffix not in (".pt", ".ubj", ".part")
        },
        job / "receipt.json",
    )
    return job
