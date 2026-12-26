"""Time a saved historical example, excluding data downloads and network I/O."""

from infer import Bundle, oracle, prophet, score
from pathlib import Path
import time, json, sys
import numpy as np


def measure(path):
    b = Bundle(path)
    payload = json.loads((path / "example.json").read_text())
    m = b.meta

    def prep():
        return np.asarray(payload, dtype=np.float32)

    data = prep()
    x = ((data - b.weights["mean"]) / b.weights["scale"]).astype("float32")
    tests = {
        "vectorize": prep,
        "SCOUT": lambda: score(b.tree, dict(zip(m["features"], data[-1]))),
        "ORACLE": lambda: oracle(x, b.networks["ORACLE"], m.get("layers", 2)),
        "PROPHET": lambda: prophet(
            x, b.networks["PROPHET"], m.get("layers", 2), m.get("heads", 4)
        ),
        "all": lambda: b.predict(prep()),
    }
    result = {"bytes": sum(p.stat().st_size for p in path.iterdir())}
    for name, fn in tests.items():
        t = []
        fn()
        for _ in range(40):
            start = time.perf_counter()
            fn()
            t.append(1000 * (time.perf_counter() - start))
        result[name] = np.percentile(t, [50, 95]).tolist()
    try:
        import resource

        result["peak_KiB_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:
        pass
    print(json.dumps(result))


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
