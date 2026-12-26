"""Small sequence models with complete-epoch restart."""

import time

import numpy as np
import torch
from torch import nn

from market import atomic


class Oracle(nn.Module):
    def __init__(self, n, w, seq, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            n, w, layers, batch_first=True, dropout=dropout if layers > 1 else 0
        )
        self.head = nn.Linear(w, 3)

    def forward(self, z):
        return self.head(self.lstm(z)[0][:, -1])


class Prophet(nn.Module):
    def __init__(self, n, w, seq, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(n, w)
        self.pos = nn.Parameter(torch.zeros(1, seq, w))
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                w, heads, w * 2, dropout=dropout, batch_first=True
            ),
            layers,
        )
        self.head = nn.Linear(w, 3)

    def forward(self, z):
        return self.head(self.enc(self.proj(z) + self.pos)[:, -1])


def sequence(name, c, x, y, blocks, width, epochs, out, tracker, benchmark=False):
    fit, valid, stack, cal, test = blocks
    device = tracker.device
    amp = device == "cuda" and c.get("amp", True)
    torch.manual_seed(c["seed"])
    model = (Oracle if name == "ORACLE" else Prophet)(
        x.shape[1],
        width,
        c["seq"],
        c.get("layers", 2),
        c.get("heads", 4),
        c.get("dropout", 0.1),
    ).to(device)
    tracker.event(
        name,
        "architecture",
        parameters=sum(p.numel() for p in model.parameters()),
        width=width,
        layers=c.get("layers", 2),
    )
    opt = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam}[
        c.get("optimizer", "AdamW")
    ](model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    schedule = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=c.get("decay", 1.0))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    seq = c["seq"]
    batch = c["batch"]
    inputs = torch.as_tensor(x, device=device, dtype=torch.float32)
    truth = torch.as_tensor(y, device=device)
    offsets = torch.arange(1 - seq, 1, device=device)

    weight = torch.ones(len(x), device=device)
    if "_weights" in c:
        weight[fit] = torch.as_tensor(c["_weights"], device=device, dtype=torch.float32)

    def batches(ids, shuffle=False):
        a = torch.as_tensor(ids, device=device)
        if shuffle:
            a = a[torch.randperm(len(a), device=device)]
        for idx in a.split(batch):
            tracker.check()
            yield inputs[idx[:, None] + offsets], truth[idx], weight[idx]

    @torch.inference_mode()
    def predict(idx):
        model.eval()
        return (
            torch.cat([model(a).softmax(1) for a, _, _ in batches(idx)]).cpu().numpy()
        )

    tag = f"{name}-{width}"
    path = out / f"{tag}.pt"
    best = float("inf")
    saved = None
    stale = 0
    done = 0
    seconds = 0.0
    history = []
    amp_steps = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        if "scheduler" in state:
            schedule.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["amp"])
        saved = state["saved"]
        best = state["loss"]
        stale = state["stale"]
        done = state["epoch"]
        seconds = state["seconds"]
        history = state["history"]
        amp_steps = state["amp_steps"]
        torch.set_rng_state(state["rng"])
        if amp:
            torch.cuda.set_rng_state(state["gpu_rng"])
        tracker.event(tag, "restored", checkpoint=path.name, epoch=done)
    for ep in range(done, epochs):
        if stale >= c["patience"]:
            break
        model.train()
        start = time.monotonic()
        losses = []
        steps = (len(fit) + batch - 1) // batch
        for i, (a, b, wt) in enumerate(batches(fit, True), 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(a)
                loss = (
                    nn.functional.cross_entropy(logits, b, reduction="none") * wt
                ).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            if amp and logits.dtype != torch.float16:
                raise RuntimeError("Expected float16 autocast output")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), c.get("clip", 1.0))
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if amp and scaler.get_scale() >= scale:
                amp_steps += 1
            losses.append(float(loss.detach()))
            if i == min(10, steps) or i % 50 == 0:
                tracker.event(
                    tag,
                    "training",
                    epoch=ep + 1,
                    epochs=epochs,
                    step=i,
                    steps=steps,
                    eta_seconds=round(
                        (time.monotonic() - start) / i * ((epochs - ep) * steps - i), 1
                    ),
                )
        schedule.step()
        vp = predict(valid)
        ll = float(
            -np.log(np.maximum(vp[np.arange(len(valid)), y[valid]], 1e-12)).mean()
        )
        if not np.isfinite(ll):
            raise ValueError("Nonfinite validation loss")
        stale = stale + 1 if ll >= best else 0
        if ll < best:
            best = ll
            saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        seconds += time.monotonic() - start
        history.append({"train_loss": float(np.mean(losses)), "validation_loss": ll})
        state = {
            "current": model.state_dict(),
            "scheduler": schedule.state_dict(),
            "opt": opt.state_dict(),
            "amp": scaler.state_dict(),
            "amp_steps": amp_steps,
            "saved": saved,
            "epoch": ep + 1,
            "stale": stale,
            "loss": best,
            "seconds": seconds,
            "history": history,
            "rng": torch.get_rng_state(),
            "gpu_rng": torch.cuda.get_rng_state() if amp else None,
        }
        atomic(path, lambda p, state=state: torch.save(state, p))
        tracker.event(
            tag,
            "saved",
            epoch=ep + 1,
            epochs=epochs,
            checkpoint=path.name,
            validation_accuracy=float((vp.argmax(1) == y[valid]).mean()),
            rows_per_second=round(len(fit) / (time.monotonic() - start), 1),
            **history[-1],
        )
    if amp and not amp_steps:
        raise RuntimeError("No successful AMP steps")
    model.load_state_dict(saved)
    report = {
        "model": name,
        "width": width,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": seconds,
        "epochs": len(history),
        "history": history,
        "validation_loss": best,
        "amp_steps": amp_steps,
    }
    if benchmark:
        return report
    return (
        report,
        {k: v.numpy() for k, v in saved.items()},
        [predict(ix) for ix in (stack, cal, test)],
    )
