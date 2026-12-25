import unittest

import numpy as np
import pandas as pd

from midas import bars, clean, dataset, simulate_data


class Tests(unittest.TestCase):
    def test_timestamp_units(self):
        df = pd.DataFrame(
            {
                "timestamp": [1704067200000, 1704067260000000],
                "open": [1, 1],
                "high": [2, 2],
                "low": [0.5, 0.5],
                "close": [1, 1],
            }
        )
        out = clean(df)
        self.assertEqual((out.index[1] - out.index[0]).total_seconds(), 60)

    def test_bad_duplicate(self):
        df = pd.DataFrame(
            {
                "timestamp": [1704067200000] * 2,
                "open": [1, 2],
                "high": [3, 3],
                "low": [0.5, 0.5],
                "close": [1, 1],
            }
        )
        with self.assertRaises(ValueError):
            clean(df)

    def test_closed_bar(self):
        raw = simulate_data(1)
        b = bars(raw, 5)
        self.assertEqual(b.index[0], raw.index[0] + pd.Timedelta(minutes=5))
        self.assertEqual(b.close.iloc[0], raw.close.iloc[4])
        self.assertNotIn(b.index[0], bars(raw.drop(raw.index[2]), 5).index)

    def test_no_future_features(self):
        raw = simulate_data(70)
        a = dataset(raw, 15, 4)
        t = a.index[len(a) // 2]
        altered = raw.copy()
        altered.loc[altered.index >= t, ["open", "high", "low", "close"]] *= 2
        b = dataset(altered, 15, 4)
        features = [
            c for c in a if c.startswith(("t15_", "t30_", "t60_", "t240_", "hour_"))
        ]
        np.testing.assert_allclose(
            a.loc[t, features].to_numpy(float), b.loc[t, features].to_numpy(float)
        )


if __name__ == "__main__":
    unittest.main()
