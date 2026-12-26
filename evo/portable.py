"""NumPy replay of the primary specialist stack, including auxiliary forecasts."""

from pathlib import Path
import json
import numpy as np
from infer import oracle, prophet, dense, score, scale_probability, softmax

BINARY = ("move", "up", "expand", "upper", "lower")
DIRECTION = ("move", "up", "return")
RANGE = (
    "move",
    "up",
    "magnitude",
    "volatility",
    "expand",
    "mae",
    "mfe",
    "upper",
    "lower",
    "upper_time",
    "lower_time",
    "q10",
    "q90",
)


def decode(z, names, mean, scale):
    z = np.array(z, dtype=float)
    out = {}
    for j, k in enumerate(names):
        out[k] = (
            1 / (1 + np.exp(-np.clip(z[..., j], -60, 60)))
            if k in BINARY
            else z[..., j] * scale[j] + mean[j]
        )
    return out


def joint(values):
    m, u = values["move"], values["up"]
    return np.stack([m * (1 - u), 1 - m, m * u], axis=-1)


def convolution(x, w, layers):
    for i in range(layers):
        k = f"net.{i}"
        z = np.pad(x, ((2 * (2**i), 0), (0, 0)))
        x = np.maximum(
            0,
            sum(
                z[j * 2**i : j * 2**i + len(x)] @ w[k + ".weight"][:, :, j].T
                for j in range(3)
            )
            + w[k + ".bias"],
        )
    return dense(x[-1], w, "head")


class Portable:
    def __init__(self, root):
        root = Path(root)
        self.info = json.loads((root / "model.json").read_text())
        if self.info["order"] != ["SELL", "WAIT", "BUY"]:
            raise ValueError("class order")
        self.tree = json.loads((root / "scout-lite.json").read_text())
        with np.load(root / "weights.npz", allow_pickle=False) as f:
            self.w = dict(f)

    def predict(self, window, names, times):
        m = self.info
        w = self.w
        z = np.array(window, dtype="float32")
        if (
            list(names) != m["features"]
            or z.shape != (m["seq"], len(names))
            or len(times) != len(z)
            or not np.isfinite(z).all()
            or not np.all(np.diff(times) == 60 * m["base"])
        ):
            raise ValueError("schema or gap")
        x = ((z - w["mean"]) / w["std"]).astype("float32")
        results = {"SCOUT": np.array(score(self.tree, dict(zip(names, z[-1]))))}
        aux = {}
        for tag, config in m["heads"].items():
            weights = {
                k.split("/", 1)[1]: v for k, v in w.items() if k.startswith(tag + "/")
            }
            kind = config["kind"]
            if kind == "transformer":
                v = prophet(x, weights, m["layers"], m["attention"], True)
            elif kind == "tcn":
                v = convolution(x, weights, m["layers"])
            elif kind == "linear":
                v = dense(x[-1], weights, "head")
            else:
                v = oracle(x, weights, m["layers"], True)
            aux[tag] = decode(v, config["tasks"], config["mean"], config["scale"])
            results[tag] = joint(aux[tag])
        raw = np.concatenate(list(results.values()))
        results["MIDAS"] = softmax(raw @ w["coef"].T + w["intercept"])
        return {k: scale_probability(v, m["temp"][k]) for k, v in results.items()}, aux


if __name__ == "__main__":
    import sys, time, statistics

    root = Path(sys.argv[1])
    model = Portable(root)
    example = json.loads((root / "example.json").read_text())
    samples = []
    for i in range(21):
        start = time.perf_counter()
        p, a = model.predict(**example)
        samples.append(1e3 * (time.perf_counter() - start))
    print("SELL WAIT BUY", p, a)
    print(
        "ms median, P95",
        np.percentile(samples[1:], [50, 95]),
        "bytes",
        sum(f.stat().st_size for f in root.iterdir()),
    )
