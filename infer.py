"""NumPy-only CPU inference on completed feature windows, without PyTorch or XGBoost."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import json
import time
from pathlib import Path

import numpy as np

from score import score

MODELS = ("SCOUT", "ORACLE", "PROPHET", "MIDAS")


def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def scale_probability(p, temp):
    return softmax(np.log(np.maximum(np.asarray(p, dtype=float), 1e-12)) / temp)


def dense(x, w, key):
    return x @ w[key + ".weight"].T + w[key + ".bias"]


def oracle(x, w, layers=2, logits=False):
    # PyTorch LSTM stores gates in input, forget, candidate, output order.
    for layer in range(layers):

        def param(name, layer=layer):
            return w[f"lstm.{name}_l{layer}"]

        inputs = x @ param("weight_ih").T + param("bias_ih") + param("bias_hh")
        hidden = np.zeros(param("weight_hh").shape[1], np.float32)
        cell = hidden.copy()
        rows = []
        for inp in inputs:
            if len(inp) == 3 * len(hidden):
                # PyTorch GRU resets only the recurrent contribution to the candidate.
                recurrent = param("weight_hh") @ hidden
                bias = param("bias_hh")
                reset, update, _ = np.split(
                    1 / (1 + np.exp(-np.clip(inp + recurrent, -60, 60))), 3
                )
                candidate = np.tanh(
                    np.split(inp - bias, 3)[2]
                    + reset * np.split(recurrent + bias, 3)[2]
                )
                hidden = (1 - update) * candidate + update * hidden
                rows.append(hidden)
                continue
            gates = inp + param("weight_hh") @ hidden
            i, f, _, o = np.split(1 / (1 + np.exp(-np.clip(gates, -60, 60))), 4)
            cell = f * cell + i * np.tanh(np.split(gates, 4)[2])
            hidden = o * np.tanh(cell)
            rows.append(hidden)
        x = np.stack(rows)
    z = x[-1]
    if "norm.weight" in w:
        z = (z - z.mean()) / np.sqrt(z.var() + 1e-5) * w["norm.weight"] + w["norm.bias"]
    output = dense(z, w, "head")
    return output if logits else softmax(output)


def prophet(x, w, layers=2, count=4, logits=False):
    x = dense(x, w, "proj") + w["pos"][0]
    length, width = x.shape
    for i in range(layers):
        stem = f"enc.layers.{i}."

        def norm(z, key, stem=stem):
            y = (z - z.mean(-1, keepdims=True)) / np.sqrt(
                z.var(-1, keepdims=True) + 1e-5
            )
            return y * w[stem + key + ".weight"] + w[stem + key + ".bias"]

        a = stem + "self_attn."
        qkv = x @ w[a + "in_proj_weight"].T + w[a + "in_proj_bias"]
        q, k, v = qkv.reshape(length, 3, count, width // count).transpose(1, 2, 0, 3)
        heads = (
            softmax((q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(width // count)))
            @ v
        )
        x = norm(
            x
            + dense(heads.transpose(1, 0, 2).reshape(length, width), w, a + "out_proj"),
            "norm1",
        )
        x = norm(
            x
            + dense(np.maximum(0, dense(x, w, stem + "linear1")), w, stem + "linear2"),
            "norm2",
        )
    output = dense(x[-1], w, "head")
    return output if logits else softmax(output)


class Bundle:
    def __init__(self, path):
        path = Path(path)
        self.meta = json.loads((path / "model.json").read_text())
        if self.meta.get("order", list(("SELL", "WAIT", "BUY"))) != [
            "SELL",
            "WAIT",
            "BUY",
        ]:
            raise ValueError("invalid class order")
        self.tree = json.loads((path / "scout-lite.json").read_text())
        with np.load(path / "weights.npz", allow_pickle=False) as weights:
            self.weights = {k: weights[k] for k in weights.files}
        self.networks = {
            n: {
                k[len(n) + 1 :]: v
                for k, v in self.weights.items()
                if k.startswith(n + ".")
            }
            for n in MODELS[1:3]
        }

    def named(self, features, window, times, schema):
        if (
            list(features) != self.meta["features"]
            or schema != self.meta.get("schema", "v0.3")
            or len(times) != self.meta["seq"]
            or not np.all(
                np.diff(np.array(times, dtype="int64"))
                == 60 * self.meta.get("base", 15)
            )
        ):
            raise ValueError("schema or decision continuity mismatch")
        return self.predict(window)

    def predict(self, window):
        data = np.asarray(window, dtype=np.float32)
        m = self.meta
        if data.shape != (m["seq"], len(m["features"])) or not np.isfinite(data).all():
            raise ValueError(
                "Supply one contiguous finite window in the exact model.json feature order"
            )
        w = self.weights
        x = ((data - w["mean"]) / w["scale"]).astype(np.float32)
        base = [
            score(self.tree, dict(zip(m["features"], data[-1]))),
            oracle(x, self.networks["ORACLE"], m.get("layers", 2)),
            prophet(x, self.networks["PROPHET"], m.get("layers", 2), m.get("heads", 4)),
        ]
        base.append(softmax(w["coef"] @ np.concatenate(base) + w["intercept"]))
        return {
            n: scale_probability(p, m["temperature"][n]) for n, p in zip(MODELS, base)
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument(
        "--input", type=Path, help="JSON array of consecutive feature vectors"
    )
    p.add_argument("--repeat", type=int, default=50)
    a = p.parse_args()
    if not 0 < a.repeat:
        p.error("Choose positive repeats")
    model = Bundle(a.bundle)
    row = json.loads((a.input or a.bundle / "example.json").read_text())
    x = np.asarray(row, dtype=np.float32)
    model.predict(x)
    start = time.perf_counter()
    for _ in range(a.repeat):
        result = model.predict(x)
    ms = (time.perf_counter() - start) * 1000 / a.repeat
    print("Offline feature replay |", model.meta["asset"], "| SELL WAIT BUY")
    for k, v in result.items():
        action = (
            ["SELL", "WAIT", "BUY"][v.argmax()]
            if v.max() >= model.meta["confidence"]
            else "ABSTAIN"
        )
        print(k, np.round(v, 5), action)
    print(f"{ms:.3f} ms per window, four models, excludes features and loading")


if __name__ == "__main__":
    main()
