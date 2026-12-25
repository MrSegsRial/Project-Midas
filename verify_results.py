"""Independent replay of shipped predictions, realized trades and intratrade drawdowns."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from infer import Bundle
from market import digest
from study import NAMES, config, cost, signature


def verify(base=Path("results"), snapshots=Path("snapshots")):
    c = config()
    for mode in ["trial", "walk"]:
        root = base / mode
        spec = json.loads((root / "spec.json").read_text())
        assert signature(spec["config"]) == signature(c)
        scorecard = json.loads((root / "comparison.json").read_text())
        ledger = pd.read_csv(root / "trades.csv")
        for symbol in c["assets"]:
            snap = snapshots / mode / symbol
            manifest = json.loads((snap / "manifest.json").read_text())
            assert spec["data"][symbol] == digest(snap / "frame.parquet")
            assert manifest["minute_sha256"] == digest(snap / "minute.parquet")
            frame = pd.read_parquet(snap / "frame.parquet")
            ticks = pd.read_parquet(snap / "minute.parquet")
            data = scorecard["assets"][symbol]
            total = 0
            for f in data["folds"]:
                folder = root / symbol / f["fold"]
                for path, checksum in json.loads(
                    (folder / "hashes.json").read_text()
                ).items():
                    assert digest(folder / path) == checksum
                blocks = [
                    f["blocks"][k]
                    for k in ["fit", "validation", "stack", "calibration", "test"]
                ]
                for i in range(4):
                    assert blocks[i]["last_label"] < blocks[i + 1]["first"]
                bundle = Bundle(folder / "bundle")
                df = pd.read_parquet(folder / "predictions.parquet")
                total += len(df)
                for i in np.linspace(0, len(df) - 1, 9, dtype=int):
                    row = df.iloc[i]
                    x = (
                        frame.loc[: row.name, bundle.meta["features"]]
                        .tail(c["seq"])
                        .values
                    )
                    result = bundle.predict(x)
                    for name in NAMES:
                        np.testing.assert_allclose(
                            result[name],
                            [row[f"{name}_{j}"] for j in range(3)],
                            atol=2e-5,
                        )
            assert total == data["groups"]["All"]["samples"]
            fee = cost(c, symbol)
            for name in NAMES:
                trades = ledger.loc[(ledger.asset == symbol) & (ledger.model == name)]
                stats = data["groups"]["All"]["models"][name]["simulation"]
                assert len(trades) == stats["trades"]
                equity = peak = 1.0
                dd = 0.0
                free = None
                for trade in trades.itertuples():
                    a, z = pd.Timestamp(trade.entry), pd.Timestamp(trade.exit)
                    assert free is None or pd.Timestamp(trade.decision) >= free
                    free = z
                    price = ticks.at[a, "open"]
                    assert (
                        price == trade.price and ticks.at[z, "open"] == trade.exit_price
                    )
                    assert z - a == pd.Timedelta(minutes=c["base"] * c["horizon"])
                    if symbol == "BTCUSDT":
                        assert trade.side == 1
                    bars = ticks.loc[a:z].iloc[:-1]
                    assert len(bars) == c["base"] * c["horizon"]
                    for tick in bars.itertuples():
                        hi, lo = sorted(
                            [
                                trade.side * (tick.high - price) / price,
                                trade.side * (tick.low - price) / price,
                            ],
                            reverse=True,
                        )
                        peak = max(peak, equity * (1 + hi - fee / 2))
                        dd = min(dd, equity * (1 + lo - fee / 2) / peak - 1)
                    equity *= 1 + trade.side * (trade.exit_price - price) / price - fee
                    peak = max(peak, equity)
                    dd = min(dd, equity / peak - 1)
                    assert abs(equity - trade.equity) < 1e-10
                np.testing.assert_allclose(
                    [equity - 1, dd],
                    [stats["net_return"], stats["max_drawdown"]],
                    atol=1e-10,
                )
            print(
                mode,
                symbol,
                total,
                "forecast rows checked, exports and transaction paths verified",
            )


if __name__ == "__main__":
    verify()
