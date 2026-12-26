"""Read only aggregate reports and numeric forecasts. Never extract or unpickle."""

import hashlib, io, json, sys, zipfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def audit(path):
    with zipfile.ZipFile(path) as z:
        if len(set(z.namelist())) != len(z.namelist()):
            raise ValueError("duplicate members")
        for key in z.namelist():
            if not key.endswith("/predictions.parquet"):
                continue
            prefix = key[: -len("predictions.parquet")]

            def read(name):
                member = z.getinfo(prefix + name)
                if member.file_size > 64 * 1024**2:
                    raise ValueError("oversized member")
                return z.read(member)

            def obj(name):
                return json.loads(read(name + ".json"))

            c = obj("spec")["config"]
            if c["asset"] != "BTCUSDT":
                raise ValueError("BTC spot audit only")
            report = obj("report")
            blob = read("predictions.parquet")
            digest = hashlib.sha256(blob).hexdigest()
            if (
                prefix + "hashes.json" in z.namelist()
                and digest != obj("hashes")["predictions.parquet"]
            ):
                raise ValueError("hash")
            table = pq.ParquetFile(io.BytesIO(blob))
            if table.metadata.num_rows > 500000:
                raise ValueError("row limit")
            f = table.read().to_pandas(ignore_metadata=True).set_index("time")
            assert (
                f.index.is_monotonic_increasing
                and f.index.is_unique
                and f.target_end.max().year < 2026
            )
            fee = sum(c["costs_bps"][c["asset"]].values()) / 10000
            r = (f.exit_price / f.entry_price - 1).to_numpy()
            np.testing.assert_allclose(r, f.target_return, atol=1e-10)
            y = np.select([r < -fee, r > fee], [0, 2], 1)
            np.testing.assert_array_equal(y, f.y)
            print(
                prefix,
                digest,
                len(f),
                f.index[0],
                f.index[-1],
                np.bincount(y),
                len(report["constant_fit_features"]),
            )
            print(
                "model accuracy balanced | argmax & accepted S W B | SELL recall | N win gross net double | raw accepted S W B"
            )
            for name, rep in report["models"].items():

                def probs(k):
                    return f[[k + "_" + str(j) for j in range(3)]].to_numpy(float)

                p = probs(name)
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                a = p.argmax(1)
                accepted = p.max(1) >= c["confidence"]
                cm = np.bincount(y * 3 + a, minlength=9).reshape(3, 3)
                recall = cm.diagonal() / cm.sum(1)
                trades = []
                free = f.index[0]
                for i in np.where(accepted & (a == 2))[0]:
                    if f.index[i] >= free:
                        trades.append(r[i])
                        free = f.target_end.iloc[i]
                t = np.array(trades)
                gross, net, double = [np.prod(1 + t - m * fee) - 1 for m in [0, 1, 2]]
                acc = (y == a).mean()
                win = np.mean(t > fee) if len(t) else np.nan
                sim = rep["simulation"]
                np.testing.assert_allclose(
                    [acc, recall.mean(), net, len(t), win],
                    [
                        rep["metrics"]["accuracy"],
                        rep["metrics"]["balanced_accuracy"],
                        sim["net_return"],
                        sim["trades"],
                        sim["win_rate"] if len(t) else np.nan,
                    ],
                    atol=1e-9,
                )
                raw = probs(name + "_raw") if name + "_raw_0" in f else p
                print(
                    name,
                    round(acc * 100, 3),
                    round(recall.mean() * 100, 3),
                    cm.sum(0),
                    np.bincount(a[accepted], minlength=3),
                    round(recall[0] * 100, 2),
                    len(t),
                    np.round([win * 100, gross * 100, net * 100, double * 100], 3),
                    np.bincount(
                        raw.argmax(1)[raw.max(1) >= c["confidence"]], minlength=3
                    ),
                )
            if prefix + "done.json" in z.namelist():
                d = obj("done")
                print(
                    "temperature",
                    d["temperatures"],
                    "max error",
                    max(d["export_error"].values()),
                )
                for model in d["benchmark"][1:]:
                    print(
                        model["model"],
                        np.round(
                            [
                                [h["train_loss"], h["validation_loss"]]
                                for h in model["history"]
                            ],
                            4,
                        ).tolist(),
                    )


if __name__ == "__main__":
    for path in sys.argv[1:]:
        audit(path)
