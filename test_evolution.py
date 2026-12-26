"""Offline deterministic invariants. No provider calls or rented hardware."""

import hashlib, json, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch, Mock
import pandas as pd
import numpy as np
import torch
import chronos, evolution, features, import7
from evo import data, net, train, web, inventory
from evo.diagnose import restore, executions
from evo.evaluate import bootstrap, threshold
from evo.portable import convolution, joint
from engine import temperature
from infer import scale_probability
from test_insight import sample
from contextlib import chdir

CFG = json.loads(Path("evolution.json").read_text())
BASE = CFG["defaults"]


class Data(unittest.TestCase):
    def test_causal_groups(self):
        b = sample()
        groups = data.GROUPS[:-1]
        x = data.advanced(b, b, groups)
        y = data.advanced(b[:741], b[:741], groups)
        pd.testing.assert_frame_equal(x[:741], y)
        pd.testing.assert_frame_equal(data.condition(b)[:741], data.condition(b[:741]))
        with self.assertRaises(ValueError):
            data.advanced(b, b, ["volume"], False)

    def test_missing_economic(self):
        b = sample()
        x = pd.DataFrame(
            dict(
                s_until_min=[np.nan, 15],
                s_since_min=[np.nan, 66],
                s_prior_event_rms15=[np.nan, 0.12],
                s_policy_direction=[1, 0],
                s_CPI_change=[np.nan, 0.1],
                s_CPI_missing=[1, 0],
            ),
            index=b.index[:2],
        ).reindex(b.index)
        y = data.advanced(b, x, ["economic"])
        self.assertTrue(np.isnan(y.e_economic_upcoming.iloc[0]))
        self.assertEqual(y.e_economic_upcoming.iloc[1], 1)
        self.assertEqual(y.e_economic_recent.iloc[1], 0)

    def test_timezones(self):
        b = sample(4)
        b.index = pd.to_datetime(
            [
                "2024-03-08 12:00",
                "2024-03-08 13:00",
                "2024-03-11 12:00",
                "2024-03-11 13:00",
            ],
            utc=True,
        )
        self.assertEqual(
            data.advanced(b, b, ["clock"]).e_clock_ny_open.tolist(), [0, 1, 1, 0]
        )

    def test_train_only_selection(self):
        x = pd.DataFrame(dict(a=range(40), b=range(40), c=[0] * 30 + [1] * 10))
        keep, report = data.choose(x, np.arange(30))
        self.assertEqual(keep, ["a"])
        self.assertEqual(report["constant"], ["c"])
        self.assertEqual(report["redundant"], {"b": "a"})

    def test_objectives(self):
        b = sample()
        for minutes in data.HORIZONS:
            h = minutes // 15
            y = features.targets(b, 15, h, 1)
            y["ready"] = y.entry_price.notna()
            t, _ = data.objectives(b, y, h, BASE, 0.0022)
            ids = t.move == 1
            self.assertTrue(t.up[~ids].isna().all())
            np.testing.assert_array_equal(t.up[ids], y.target_return[ids] > 0)
            np.testing.assert_allclose(t["return"][ids], y.target_return[ids] * 100)
            self.assertTrue(t.tail(h + 2).isna().all().all())
            self.assertTrue((t.upper_time.dropna() <= minutes).all())
            self.assertTrue(t.upper_time[t.upper == 0].isna().all())
            self.assertTrue((t.mae[ids] <= t["return"][ids]).all())

    def test_temporal_integrity(self):
        b = sample()
        y = features.targets(b, 15, 4, 1)
        y["ready"] = y.entry_price.notna()
        y.iloc[89, y.columns.get_loc("exit_price")] += 1
        with self.assertRaises(ValueError):
            data.objectives(b, y, 4, BASE, 0.0022)

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as td, chdir(td):
            p = Path("data/raw/BTCUSDT/2024-01.parquet")
            p.parent.mkdir(parents=True)
            sample(8).to_parquet(p)
            chronos.save(
                p.with_suffix(".json"),
                dict(
                    rows=8,
                    start="2024-01-01T00:00Z",
                    end="2024-02-01T00:00Z",
                    absent_minutes=0,
                    parquet_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                ),
            )
            self.assertEqual(inventory.inventory()["BTCUSDT"]["rows"], 8)
            p.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                inventory.inventory()


class Model(unittest.TestCase):
    def test_factorization(self):
        np.testing.assert_allclose(joint(dict(move=0.4, up=0.75)), [0.1, 0.6, 0.3])
        p = np.array([[0.1, 0.6, 0.3], [0.8, 0.1, 0.1], [0.2, 0.3, 0.5]])
        out = scale_probability(p, temperature(p, np.arange(3)))
        np.testing.assert_array_equal(p.argmax(1), out.argmax(1))
        np.testing.assert_allclose(out.sum(1), 1)

    def test_masked_gradient(self):
        z = torch.zeros((2, 2), requires_grad=True)
        y = torch.tensor([[0.0, float("nan")], [1.0, 1.0]])
        net.objective(z, y, torch.ones(2), ["move", "up"], BASE).backward()
        self.assertEqual(z.grad[0, 1], 0)
        self.assertLess(z.grad[1, 1], 0)

    def test_tcn(self):
        c = dict(BASE, width=12)
        m = net.make("tcn", 4, c, 3).eval()
        x = torch.randn(8, 4)
        y = convolution(x.numpy(), {k: v.numpy() for k, v in m.state_dict().items()}, 2)
        np.testing.assert_allclose(y, m(x[None]).detach().numpy()[0], atol=1e-6)

    def test_checkpoint(self):
        c = dict(BASE, width=12, epochs=1, batch=8, amp=False)
        x = np.random.default_rng(42).normal(size=(104, 4)).astype("float32")
        t = pd.DataFrame(
            {
                "move": x[:, 0] > 0,
                "up": np.where(x[:, 0] > 0, x[:, 1] > 0, np.nan),
                "return": x[:, 2],
            }
        )
        ctx = Mock(device="cpu")
        with tempfile.TemporaryDirectory() as td:

            def run():
                return net.fit_net(
                    "ORACLE",
                    c,
                    x,
                    t,
                    [np.arange(8, 72), np.arange(72, 104)],
                    Path(td),
                    ctx,
                    np.ones(104),
                )

            a = run()
            b = run()
            for k, v in a[2].items():
                np.testing.assert_array_equal(v, b[2][k])
            c["epochs"] = 2
            self.assertEqual(len(run()[3]["history"]), 2)
            self.assertIn("restored", [a.args[1] for a in ctx.event.call_args_list])

    def test_memory_and_optimizer(self):
        with self.assertRaises(MemoryError):
            train.setup(
                dict(BASE, smoke=False),
                dict(device="cuda", fp16=True, free_MiB=1),
                200,
                50000,
            )
        with self.assertRaises(ValueError):
            train.setup(dict(BASE, smoke=True, optimizer="bad"), {}, 100, 100)

    def test_policy_and_blocks(self):
        b = sample(100)
        b["target_return"] = -0.003
        b["target_end"] = b.index + pd.Timedelta(minutes=75)
        p = np.tile([0.05, 0.05, 0.9], (100, 1))
        self.assertGreater(threshold(p, b, 0.0022, True), 1)
        self.assertFalse(len(executions(b, -np.ones(100))))
        self.assertEqual(len(executions(b, np.ones(100))), 20)
        self.assertIsNone(bootstrap(b.index, np.zeros(100), 1))
        self.assertEqual(evolution.holm({"a": 0.02, "b": 0.03}), {"a": 0.04, "b": 0.04})

    def test_queue(self):
        jobs = evolution.tasks(CFG, [1, 2])
        self.assertEqual(jobs[1]["config"]["match"], 96)
        self.assertEqual(evolution.estimate(jobs, CFG)["active_usd"], 0)
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(evolution, "QUEUE", Path(td) / "queue.json"),
            patch.object(evolution, "checked") as verified,
            patch.object(evolution, "report"),
        ):
            evolution.queue_run(
                dict(jobs=[dict(state="done", job="verified", config={})]), CFG
            )
            verified.assert_called_once_with("verified")


class Lifecycle(unittest.TestCase):
    def test_archive_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i, part in enumerate([b"abc", b"def"]):
                (root / f"INSIGHT_RESULTS.zip.part{i}").write_bytes(part)
            self.assertEqual(
                restore(root, hashlib.sha256(b"abcdef").hexdigest()).read_bytes(),
                b"abcdef",
            )
            with self.assertRaises(ValueError):
                restore(root, "bad")

    def test_drift_and_approval(self):
        frame = pd.DataFrame(
            {
                "MIDAS_0": 0.1,
                "MIDAS_1": 0.3,
                "MIDAS_2": 0.6,
                "context_high": False,
                "ood": 0.0,
                "actual": np.r_[np.ones(50), -np.ones(50)],
                "y": [2] * 50 + [0] * 50,
            }
        )
        self.assertEqual(chronos.drift(frame)["directional_accuracy"]["delta"], -1)
        cfg = CFG["chronos"]
        self.assertFalse(chronos.due(cfg, 100, True))
        self.assertTrue(chronos.due(dict(cfg, schedule="drift"), 0, True))
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(chronos, "ROOT", Path(td)),
        ):
            for i, name in enumerate(("A", "B")):
                d = Path(td) / "jobs" / name
                chronos.save(
                    d / "report.json",
                    dict(
                        settings=dict(BASE, smoke=False),
                        created="2025-09-01T00:00:00+00:00",
                        version=name,
                        validation_loss=0.95 - i * 0.01,
                        validation_ece=0.04,
                        validation_majority_logloss=1.04,
                    ),
                )
                chronos.save(
                    d / "dataset.json",
                    dict(source="same", blocks=dict(policy={"rows": 100})),
                )
                frame.to_parquet(d / "predictions.parquet")
                chronos.save(
                    d / "receipt.json",
                    {
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in d.iterdir()
                    },
                )
                with self.assertRaises(ValueError):
                    chronos.review("promote", name, cfg)
                self.assertEqual(
                    chronos.review("promote", name, cfg, True)["champion"], name
                )
            self.assertEqual(chronos.review("rollback", None, cfg)["champion"], "A")
            (d / "report.json").write_text("{}")
            with self.assertRaises(ValueError):
                chronos.checked("B")

    def test_import_and_web(self):
        with tempfile.TemporaryDirectory() as td, patch.object(web, "ROOT", Path(td)):
            root = Path(td)
            name = "0-smoke-1234567890abcd"
            zpath = root / "test.zip"
            for corrupt in [False, True]:
                with zipfile.ZipFile(zpath, "w") as z:
                    h = {}
                    for k in import7.FILES:
                        raw = json.dumps({"id": name}).encode()
                        z.writestr("jobs/" + name + "/" + k, raw)
                        h[k] = hashlib.sha256(raw).hexdigest()
                    if corrupt:
                        h["../bad"] = "1"
                    z.writestr("jobs/" + name + "/receipt.json", json.dumps(h))
                if corrupt:
                    with self.assertRaises(ValueError):
                        import7.install(zpath, root)
                else:
                    self.assertEqual(import7.install(zpath, root), 1)
                    self.assertIn(name, web.payload()["jobs"])
                    self.assertEqual(web.payload("../../bad"), {})

    @unittest.skipUnless(
        Path("runs/sentinel/training/BTCUSDT/manifest.json").exists(),
        "requires migrated snapshot",
    )
    def test_purging_and_matching(self):
        results = []
        for seq in (8, 64):
            x, t, y, b, _, blocks, _, _, report = data.load(
                dict(BASE, smoke=True, seq=seq, match=64)
            )
            for left, right in zip(blocks, blocks[1:]):
                self.assertLess(
                    y.target_end.iloc[left].max(),
                    b.index[right[0]] - pd.Timedelta(minutes=15),
                )
            results.append(blocks[-1])
            self.assertFalse(set(t.columns) & set(report["features"]))
        np.testing.assert_array_equal(*results)


if __name__ == "__main__":
    unittest.main()
