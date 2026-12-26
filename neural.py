"""Small sequence models with complete-epoch restart."""

import time

import numpy as np
import torch
from torch import nn

from market import atomic


class Oracle(nn.Module):
    def __init__(self, n, w, seq, layers=2, heads=4, dropout=0.1, cfg=None):
        super().__init__()
        cfg = cfg or {}
        self.norm = nn.LayerNorm(w) if cfg.get("oracle_norm") else nn.Identity()
        self.lstm = (nn.GRU if cfg.get("cell") == "gru" else nn.LSTM)(
            n, w, layers, batch_first=True, dropout=dropout if layers > 1 else 0
        )
        self.head = nn.Linear(w, 3)

        self.aux = nn.Linear(w, len(cfg["tasks"])) if cfg.get("tasks") else None

    def forward(self, z, extra=False):
        v = self.norm(self.lstm(z)[0][:, -1])
        return (self.head(v), self.aux(v)) if extra else self.head(v)


class Prophet(nn.Module):
    def __init__(self, n, w, seq, layers=2, heads=4, dropout=0.1, cfg=None):
        super().__init__()
        self.proj = nn.Linear(n, w)
        cfg = cfg or {}
        pos = torch.zeros(1, seq, w)
        if cfg.get("position") == "sinusoidal":
            angle = torch.arange(seq)[:, None] * 10000 ** (-torch.arange(0, w, 2) / w)
            pos[0, :, 0::2] = angle.sin()
            pos[0, :, 1::2] = angle.cos()[:, : w // 2]
        self.pos = nn.Parameter(
            pos, requires_grad=cfg.get("position", "learned") == "learned"
        )
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                w, heads, w * 2, dropout=dropout, batch_first=True
            ),
            layers,
        )
        self.head = nn.Linear(w, 3)

        for layer in self.enc.layers:
            layer.self_attn.dropout = cfg.get("attention_dropout", dropout)
        self.aux = nn.Linear(w, len(cfg["tasks"])) if cfg.get("tasks") else None

    def forward(self, z, extra=False):
        v = self.enc(self.proj(z) + self.pos)[:, -1]
        return (self.head(v), self.aux(v)) if extra else self.head(v)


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
        c,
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

    tasks = c.get("tasks", {})
    target = (
        torch.as_tensor(c["_target"], dtype=torch.float32, device=device)
        if tasks
        else None
    )
    cls = torch.as_tensor(
        c.get("_class", [1, 1, 1]), device=device, dtype=torch.float32
    )

    def batches(ids, shuffle=False):
        a = torch.as_tensor(ids, device=device)
        if shuffle:
            if c.get("loss") == "balanced":
                a = a[torch.multinomial(cls[truth[a]], len(a), replacement=True)]
            else:
                a = a[torch.randperm(len(a), device=device)]
        for idx in a.split(batch):
            tracker.check()
            yield inputs[idx[:, None] + offsets], truth[idx], weight[idx], idx

    @torch.inference_mode()
    def predict(idx):
        model.eval()
        return (
            torch.cat([model(a).softmax(1) for a, _, _, _ in batches(idx)])
            .cpu()
            .numpy()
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
        if device == "cuda" and state.get("gpu_rng") is not None:
            torch.cuda.set_rng_state(state["gpu_rng"])
        tracker.event(tag, "restored", checkpoint=path.name, epoch=done)
    for ep in range(done, epochs):
        if stale >= c["patience"]:
            break
        model.train()
        start = time.monotonic()
        losses = []
        steps = (len(fit) + batch - 1) // batch
        for i, (a, b, wt, idx) in enumerate(batches(fit, True), 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                if tasks:
                    logits, aux = model(a, True)
                else:
                    logits = model(a)
                ce = nn.functional.cross_entropy(logits, b, reduction="none")
                if c.get("loss") == "focal":
                    ce = ce * (1 - torch.exp(-ce)) ** c.get("gamma", 2.0)
                if c.get("loss") != "balanced":
                    ce = ce * cls[b]
                loss = ce * c.get("classification_weight", 1.0)
                for j, (task, factor) in enumerate(tasks.items()):
                    v = aux[:, j].float()
                    actual = target[idx, j]
                    if task in ("positive", "negative"):
                        term = nn.functional.binary_cross_entropy_with_logits(
                            v, actual, reduction="none"
                        )
                    elif task in ("q10", "q90"):
                        q = 0.1 if task == "q10" else 0.9
                        term = torch.maximum(q * (actual - v), (q - 1) * (actual - v))
                    else:
                        term = nn.functional.smooth_l1_loss(v, actual, reduction="none")
                    loss = loss + factor * term
                loss = (loss * wt).mean()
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
            "gpu_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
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
    if tasks:
        model.eval()
        with torch.inference_mode():
            pred = torch.cat([model(a, True)[1] for a, _, _, _ in batches(test)])
            for j, t in enumerate(tasks):
                if t in ("positive", "negative"):
                    pred[:, j] = pred[:, j].sigmoid()
            report["auxiliary_mae"] = dict(
                zip(tasks, (pred - target[test]).abs().mean(0).tolist())
            )
            np.savez_compressed(
                out / (name + "-heads.npz"), **dict(zip(tasks, pred.cpu().numpy().T))
            )
    report["validation_deteriorated"] = history[-1]["validation_loss"] > best
    if benchmark:
        return report
    return (
        report,
        {k: v.numpy() for k, v in saved.items()},
        [predict(ix) for ix in (stack, cal, test)],
    )
