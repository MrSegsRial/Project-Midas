"""Compact sequence models with resumable complete-epoch checkpoints."""

import json
import shutil
import subprocess
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from evaluation import metrics
from market import atomic


class Windows(Dataset):
    def __init__(self, x, y, idx, seq):
        self.x, self.y, self.idx, self.seq = x, y, idx, seq

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        return torch.from_numpy(self.x[i - self.seq + 1 : i + 1]), int(self.y[i])


class Oracle(nn.Module):
    def __init__(self, n, w, seq):
        super().__init__()
        self.lstm = nn.LSTM(n, w, 2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(w, 3)

    def forward(self, z):
        return self.head(self.lstm(z)[0][:, -1])


class Prophet(nn.Module):
    def __init__(self, n, w, seq):
        super().__init__()
        self.proj = nn.Linear(n, w)
        self.pos = nn.Parameter(torch.zeros(1, seq, w))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(w, 4, w * 2, dropout=0.1, batch_first=True), 2
        )
        self.head = nn.Linear(w, 3)

    def forward(self, z):
        return self.head(self.enc(self.proj(z) + self.pos)[:, -1])


def resource_stats(device):
    if device.type != "cuda":
        return {}
    stats = {"peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 2)}
    if shutil.which("nvidia-smi"):
        try:
            stats["gpu_utilization_pct_and_memory_MiB"] = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                timeout=4,
                text=True,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return stats


def fit_sequences(x, y, blocks, cfg, out, cpu, epochs, deadline):
    fit, valid, stack, test = blocks
    device = torch.device("cpu" if cpu else "cuda")
    torch.set_num_threads(2)
    amp = not cpu
    seq = cfg["sequence"]

    def check():
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Training deadline reached. Resume from the last complete epoch with --resume RUN_DIRECTORY."
            )

    def loader(idx, shuffle=False):
        return DataLoader(
            Windows(x, y, idx, seq),
            batch_size=cfg["batch"],
            shuffle=shuffle,
            pin_memory=amp,
        )

    def predict(model, idx):
        chunks = []
        model.eval()
        with torch.inference_mode():
            for a, _ in loader(idx):
                check()
                chunks.append(model(a.to(device)).softmax(-1).cpu().numpy())
        return np.concatenate(chunks)

    predictions = {}
    for name, cls in [("ORACLE", Oracle), ("PROPHET", Prophet)]:
        check()
        torch.manual_seed(cfg["seed"])
        model = cls(x.shape[1], cfg["model_width"], seq).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0004)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        path = out / (name.lower() + ".resume.pt")
        bestpath = out / (name.lower() + ".pt")
        best, stale, start = float("inf"), 0, 0
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            scaler.load_state_dict(state["amp"])
            start, best, stale = state["epoch"], state["best"], state["stale"]
            torch.set_rng_state(state["rng"])
            if amp:
                torch.cuda.set_rng_state(state["cuda_rng"])
        for ep in range(start, epochs):
            if stale >= cfg["patience"]:
                break
            model.train()
            losses = []
            batches = loader(fit, True)
            for i, (a, b) in enumerate(batches):
                check()
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp
                ):
                    loss = nn.functional.cross_entropy(
                        model(a.to(device)), b.to(device)
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
                if i % 25 == 0:
                    print(name, ep + 1, f"{i + 1}/{len(batches)} batches", flush=True)
            ll = metrics(y[valid], predict(model, valid))["log_loss"]
            if not np.isfinite(ll):
                raise ValueError("Nonfinite loss")
            stale = stale + 1 if ll >= best else 0
            if ll < best:
                best = ll
                atomic(
                    bestpath,
                    lambda p, model=model, name=name: torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "name": name,
                            "seq": seq,
                            "width": cfg["model_width"],
                        },
                        p,
                    ),
                )
            state = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "amp": scaler.state_dict(),
                "epoch": ep + 1,
                "stale": stale,
                "best": best,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if amp else None,
            }
            atomic(path, lambda p, state=state: torch.save(state, p))
            line = json.dumps(
                dict(
                    model=name,
                    epoch=ep + 1,
                    train_loss=float(np.mean(losses)),
                    validation_loss=ll,
                    **resource_stats(device),
                )
            )
            with (out / "training.jsonl").open("a") as f:
                print(line, file=f)
            print(line, flush=True)
        model.load_state_dict(
            torch.load(bestpath, map_location=device, weights_only=True)["state_dict"]
        )
        predictions[name] = (predict(model, stack), predict(model, test))
    return predictions
