import csv
import json
import unittest
from pathlib import Path

import numpy as np

from score import score


class Lightweight(unittest.TestCase):
    def test_historical_inference(self):
        path = Path(__file__).parent / "examples" / "BTCUSDT"
        model = json.loads((path / "scout-lite.json").read_text())
        row = json.loads((path / "historical-row.json").read_text())
        with (path / "predictions.csv").open() as f:
            native = list(csv.DictReader(f))[-1]
        probs = score(model, row)
        np.testing.assert_allclose(
            probs,
            [float(native["SCOUT_" + k]) for k in ["sell", "wait", "buy"]],
            atol=2e-6,
        )
        row.pop(next(iter(row)))
        with self.assertRaises(ValueError):
            score(model, row)
