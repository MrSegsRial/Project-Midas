"""Train, stack and temperature-scale a single disjoint test fold."""

import os

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import json
import subprocess
import time
from datetime import UTC, datetime

import numpy as np
import torch
import xgboost as xgb
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import predictors
from infer import Bundle, scale_probability
from market import digest, write_json, write_parquet
from neural import sequence
from score import export
from study import NAMES, cost, labels, split


def hardware(device):
    info = {
        "torch": str(torch.__version__),
        "xgboost": xgb.__version__,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
    }
    if device not in ("cpu", "cuda"):
        raise ValueError("device")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info.update(tf32=False, fp16=False)
    if device == "cuda":
        if not torch.cuda.is_available() or not xgb.build_info().get("USE_CUDA"):
            raise RuntimeError("CUDA-enabled Torch and XGBoost required")
        torch.cuda.set_device(0)
        x = torch.ones((16, 16), device="cuda")
        if not (x @ x == 16).all():
            raise RuntimeError("CUDA float32 probe failed")
        free, total = torch.cuda.mem_get_info()
        info.update(
            gpu=torch.cuda.get_device_name(0),
            cuda=torch.version.cuda,
            capability=list(torch.cuda.get_device_capability()),
            free_MiB=free // 2**20,
            total_MiB=total // 2**20,
        )
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                y = x @ x
                info["fp16"] = y.dtype == torch.float16 and bool((y == 16).all())
        except RuntimeError as exc:
            info["fp16_error"] = str(exc)
        if not info["fp16"]:
            print("FP16 unavailable, using FP32")
    return info


def recommend(c, n, rows, free):
    # Conservative activation estimate, not an allocator guarantee.
    width = max(c["ORACLE"], c["PROPHET"])
    t = c["seq"]
    per = 4 * c["layers"] * t * (32 * width + 4 * c["heads"] * t + 2 * n)
    fixed = rows * (n + 16) * 4 + 32 * c["layers"] * width * (12 * width + n)
    batch = max(0, min(c["batch"], int((free * 0.65 - fixed) // per)))
    return dict(batch=batch, estimate_MiB=round((fixed + batch * per) / 2**20, 2))


class Progress:
    def __init__(self, out, device, minutes):
        self.out = out
        self.device = device
        self.start = time.monotonic()
        self.stop = self.start + minutes * 60
        self.context = ""
        self.current = 0
        self.total = 0
        self.completed_cost = 0.0
        self.work = 0.0
        self.schedule = {}
        self.last_checkpoint = None

    def begin(self, fold):
        self.context = fold
        self.current += 1
        self.fold_start = time.monotonic()
        self.last_checkpoint = None
        self.event("ALL", "starting fold")

    def finish(self):
        seconds = time.monotonic() - self.fold_start
        units = self.schedule.pop(self.context)
        if seconds > 0.25:
            self.completed_cost += seconds
            self.work += units
        self.event("ALL", "fold complete")

    def check(self):
        if time.monotonic() >= self.stop:
            raise TimeoutError(
                "Soft deadline reached. Re-run the same launcher to resume at the last saved epoch."
            )

    def event(self, model, status, **details):
        row = dict(
            utc=datetime.now(UTC).isoformat(),
            fold=self.context,
            model=model,
            status=status,
            elapsed_s=round(time.monotonic() - self.start, 1),
            **details,
        )
        if self.total:
            row["fold_number"] = f"{self.current}/{self.total}"
        if "checkpoint" in row:
            self.last_checkpoint = row["checkpoint"]
        if self.last_checkpoint and "checkpoint" not in row:
            row["last_checkpoint"] = self.last_checkpoint
        if self.work > 0 and self.schedule:
            # Approximate remaining time from observed seconds per fitted row.
            active = (
                time.monotonic() - self.fold_start
                if self.context in self.schedule
                else 0.0
            )
            row["run_eta_s"] = round(
                max(
                    0.0,
                    sum(self.schedule.values()) * self.completed_cost / self.work
                    - active,
                ),
                1,
            )
        if self.device == "cuda":
            row.update(
                allocated_MiB=round(torch.cuda.memory_allocated() / 2**20, 1),
                peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            )
            try:
                row["gpu_pct_memory_MiB"] = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                    text=True,
                ).strip()
            except (OSError, subprocess.SubprocessError):
                row["gpu_pct_memory_MiB"] = "unavailable"
        print(
            self.context,
            model,
            status,
            " ".join(
                f"{k}={v}"
                for k, v in row.items()
                if k not in ["utc", "model", "fold", "status"]
            ),
            flush=True,
        )
        with (self.out / "progress.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        write_json(row, self.out / "status.json")


def temperature(p, y):
    def nll(t):
        a = scale_probability(p, t)
        return -np.log(a[np.arange(len(y)), y].clip(1e-12)).mean()

    result = minimize_scalar(nll, method="bounded", bounds=(0.5, 4))
    if not result.success:
        raise ValueError("Temperature fit failed")
    return float(result.x)


def trees(c, x, y, blocks, out, tracker, rounds, bench=False):
    fit, val, *rest = blocks
    path = out / f"scout-{rounds}.ubj"
    meta = path.with_suffix(".json")
    tracker.check()
    if path.exists() and meta.exists():
        m = xgb.Booster()
        m.load_model(path)
        result = json.loads(meta.read_text())
    else:
        start = time.monotonic()
        params = {
            "max_depth": c["depth"],
            "eta": c["tree_lr"],
            "subsample": c.get("subsample", 0.85),
            "min_child_weight": c.get("min_child_weight", 1),
            "alpha": c.get("l1", 0),
            "lambda": c.get("l2", 1),
            "colsample_bytree": c.get("colsample", 0.8),
            "seed": c["seed"],
            "objective": "multi:softprob",
            "num_class": 3,
            "tree_method": "hist",
            "nthread": 2,
            "device": tracker.device,
        }
        wt = c.get("_weights")
        if "_class" in c and (
            c.get("loss") in ("weighted", "balanced") or "penalties" in c
        ):
            wt = c["_class"][y[fit]] * (1 if wt is None else wt)
        stop = c.get("tree_patience")
        m = xgb.train(
            params,
            xgb.DMatrix(x[fit], label=y[fit], weight=wt),
            num_boost_round=rounds,
            verbose_eval=False,
            evals=[(xgb.DMatrix(x[val], label=y[val]), "validation")] if stop else [],
            early_stopping_rounds=stop,
        )
        if stop:
            m = m[: m.best_iteration + 1]
        if tracker.device == "cuda" and '"device":"cuda' not in m.save_config():
            raise RuntimeError("SCOUT fell back to CPU")
        pv = m.predict(xgb.DMatrix(x[val]))
        loss = float(-np.log(np.maximum(pv[np.arange(len(val)), y[val]], 1e-12)).mean())
        result = {
            "model": "SCOUT",
            "rounds": rounds,
            "trees": 3 * m.num_boosted_rounds(),
            "seconds": time.monotonic() - start,
            "validation_loss": loss,
        }
        m.save_model(path)
        write_json(result, meta)
    tracker.event(
        "SCOUT",
        "saved",
        rounds=rounds,
        checkpoint=path.name,
        validation_loss=result["validation_loss"],
    )
    if bench:
        return result
    return result, m, [m.predict(xgb.DMatrix(x[ii])) for ii in rest]


def seal(folder):
    files = [
        folder / "predictions.parquet",
        folder / "done.json",
        *[
            folder / "bundle" / f
            for f in ("model.json", "weights.npz", "scout-lite.json", "example.json")
        ],
    ]
    hashes = {f.relative_to(folder).as_posix(): digest(f) for f in files}
    receipt = folder / "hashes.json"
    if receipt.exists():
        if json.loads(receipt.read_text()) != hashes:
            raise ValueError(
                f"Changed completed outputs in {folder}. Restore or use a fresh job directory."
            )
    else:
        write_json(hashes, receipt)


def run_fold(c, asset, df, left, right, out, tracker, trial):
    out.mkdir(parents=True, exist_ok=True)
    tracker.context = f"{asset}/{left}"
    if (out / "done.json").exists():
        seal(out)
        tracker.event("ALL", "using completed fold")
        return
    blocks = c.get("_blocks") or split(df, left, right)
    fit, _val, stack, cal, test = blocks
    feature_names = c.get("_columns") or predictors(df)
    x = df[feature_names].to_numpy(dtype="float32")
    y = labels(df, cost(c, asset))
    if c.get("vol_threshold", 0):
        band = np.maximum(
            cost(c, asset),
            c["vol_threshold"]
            * df.close.pct_change(fill_method=None)
            .rolling(32)
            .std()
            .fillna(0)
            .to_numpy()
            * np.sqrt(c["horizon"]),
        )
        y = labels(df, band)
    from research import sample_weights

    c["_class"] = sample_weights(y, fit, c)
    for ix in (fit, stack):
        if len(np.unique(y[ix])) != 3:
            raise ValueError("Training requires all three labels in fit and stacking")
    timing = []
    tree_info, tree, pr = trees(c, x, y, blocks, out, tracker, c["rounds"])
    timing.append(tree_info)
    raw = {"SCOUT": pr}
    norm = StandardScaler().fit(x[fit])
    xs = norm.transform(x)
    weights = {"mean": norm.mean_, "scale": norm.scale_}
    if trial:
        timing.append(
            trees(c, x, y, blocks, out, tracker, max(1, c["rounds"] // 2), True)
        )
    for n in ["ORACLE", "PROPHET"]:
        r, w, p = sequence(
            n,
            c,
            xs,
            y,
            blocks,
            c.get(n, c["width"]),
            1 if trial else c["epochs"],
            out,
            tracker,
        )
        timing.append(r)
        raw[n] = p
        weights.update({n + "." + k: v for k, v in w.items()})
        if trial and c["compare_width"] != c["width"]:
            timing.append(
                sequence(n, c, xs, y, blocks, c["compare_width"], 1, out, tracker, True)
            )
    stack_input = [np.column_stack([raw[n][i] for n in NAMES[:3]]) for i in range(3)]
    model = LogisticRegression(C=c["stack_C"], max_iter=500).fit(
        stack_input[0], y[stack]
    )
    raw["MIDAS"] = [
        None,
        model.predict_proba(stack_input[1]),
        model.predict_proba(stack_input[2]),
    ]
    weights.update(coef=model.coef_, intercept=model.intercept_)
    temps = {n: temperature(raw[n][1], y[cal]) for n in NAMES}
    scoring = {n: scale_probability(raw[n][2], temps[n]) for n in NAMES}
    dest = out / "bundle"
    dest.mkdir(exist_ok=True)
    export(tree, feature_names, dest, x[test[-1]], c["confidence"])
    write_json(
        {
            "asset": asset,
            "features": feature_names,
            "seq": c["seq"],
            "layers": c.get("layers", 2),
            "heads": c.get("heads", 4),
            "schema": c.get("_schema", "v0.3"),
            "temperature": temps,
            "confidence": c["confidence"],
            "order": ["SELL", "WAIT", "BUY"],
            "test": [left, right],
            "base": c["base"],
            "delay": c["delay"],
            "horizon": c["horizon"],
            "example_time": str(df.index[test[-1]]),
        },
        dest / "model.json",
    )
    np.savez_compressed(dest / "weights.npz", **weights)

    def window(i):
        return x[i - c["seq"] + 1 : i + 1]

    write_json(window(test[-1]).tolist(), dest / "example.json")
    bundle = Bundle(dest)
    errors = {k: 0.0 for k in NAMES}
    sample = np.linspace(0, len(test) - 1, 24, dtype=int)
    start = time.perf_counter()
    for j in sample:
        check = bundle.predict(window(test[j]))
        for name in NAMES:
            if (
                not np.isfinite(check[name]).all()
                or not np.isfinite(scoring[name][j]).all()
            ):
                raise ValueError("nonfinite parity")
            errors[name] = max(
                errors[name], float(np.abs(check[name] - scoring[name][j]).max())
            )
    latency = (time.perf_counter() - start) * 1000 / len(sample)
    if max(errors.values()) > 2e-5:
        raise RuntimeError(f"Portable export mismatch {errors}")
    pred = df.iloc[test][
        [
            "regime",
            "entry_time",
            "target_end",
            "entry_price",
            "exit_price",
            "target_return",
            "close",
        ]
    ].copy()
    pred["y"] = y[test]
    pred["fold"] = left
    pred["rule"] = np.sign(
        df[f"t{c['base']}_ema50"].iloc[test] - df[f"t{c['base']}_ema9"].iloc[test]
    )
    for name in NAMES:
        for j in range(3):
            pred[f"{name}_{j}"] = scoring[name][:, j]
            pred[f"{name}_raw_{j}"] = raw[name][2][:, j]
    if "_schema" in c:
        errors_val = np.array([r["validation_loss"] for r in timing])
        blend = np.exp(-errors_val)
        blend /= blend.sum()
        for method, alpha in [("Average", np.ones(3) / 3), ("Weighted", blend)]:
            for j in range(3):
                pred[f"{method}_{j}"] = sum(
                    a * raw[n][2][:, j] for a, n in zip(alpha, NAMES[:3])
                )
        pred["disagreement"] = np.stack([raw[n][2] for n in NAMES[:3]]).std(0).mean(1)
    if c.get("insight"):
        from research import competitors

        for name, probs in competitors(
            c, raw, stack_input, xs, y, blocks, df, temperature
        ).items():
            c["_extra"].append(name)
            for j in range(3):
                pred[f"{name}_{j}"] = probs[:, j]
    pred["majority"] = np.bincount(y[fit]).argmax()
    write_parquet(pred, out / "predictions.parquet")
    cuts = {
        k: {
            "rows": len(idx),
            "first": str(df.index[idx[0]]),
            "last": str(df.index[idx[-1]]),
            "last_label": str(df.target_end.iloc[idx].max()),
        }
        for k, idx in zip(["fit", "validation", "stack", "calibration", "test"], blocks)
    }
    result = {
        "asset": asset,
        "fold": left,
        "blocks": cuts,
        "benchmark": timing,
        "class_counts": {
            k: np.bincount(y[idx], minlength=3).tolist() for k, idx in zip(cuts, blocks)
        },
        "stack_coefficients": model.coef_.tolist(),
        "stack_intercept": model.intercept_.tolist(),
        "gain": {
            feature_names[int(k[1:])]: v
            for k, v in tree.get_score(importance_type="gain").items()
        },
        "temperatures": temps,
        "export_error": errors,
        "portable_ms": latency,
    }
    write_json(result, out / "done.json")
    seal(out)
    tracker.event(
        "MIDAS", "exported", parity_max=max(errors.values()), test_rows=len(test)
    )
