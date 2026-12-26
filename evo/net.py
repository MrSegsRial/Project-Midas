"""Trailing mini-batches and masked, fit-scaled multi-head objectives."""

import math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from market import atomic
from neural import Oracle, Prophet
from .portable import BINARY, DIRECTION, RANGE, decode, joint


class Temporal(nn.Module):
    def __init__(self, n, w, layers, drop):
        super().__init__()
        self.net = nn.ModuleList(
            nn.Conv1d(n if i == 0 else w, w, 3, dilation=2**i) for i in range(layers)
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x.transpose(1, 2)
        for i, m in enumerate(self.net):
            x = self.drop(F.relu(m(F.pad(x, (2 * 2**i, 0)))))
        return self.head(x[:, :, -1])


class Linear(nn.Module):
    def forward(self, x):
        return self.head(x[:, -1])


def make(kind, n, c, size):
    w = c["width"]
    if kind == "tcn":
        model = Temporal(n, w, c["layers"], c["dropout"])
    elif kind == "linear":
        model = Linear()
        w = n
    else:
        model = (Prophet if kind == "transformer" else Oracle)(
            n,
            w,
            c["seq"],
            c["layers"],
            c["attention"],
            c["dropout"],
            dict(cell=kind, position="sinusoidal"),
        )
    model.head = nn.Linear(w, size)
    return model


def normalize(t, fit, tasks):
    v = t[list(tasks)].to_numpy("float32")
    center = np.zeros(len(tasks))
    scale = np.ones(len(tasks))
    for j, k in enumerate(tasks):
        d = v[fit, j]
        d = d[np.isfinite(d)]
        if not len(d):
            raise ValueError("no fit observations for " + k)
        if k not in BINARY:
            center[j] = d.mean()
            scale[j] = max(1e-5, d.std())
        v[:, j] = (v[:, j] - center[j]) / scale[j]
    return v, center.tolist(), scale.tolist()


def objective(z, t, weight, tasks, c):
    z = z.float()
    total = z.new_zeros(())
    divisor = 0.0
    for i, k in enumerate(tasks):
        mask = torch.isfinite(t[:, i])
        u = z[:, i]
        v = torch.nan_to_num(t[:, i])
        if k in BINARY:
            target = v * (1 - c["smoothing"]) + 0.5 * c["smoothing"]
            term = F.binary_cross_entropy_with_logits(u, target, reduction="none")
            if c["loss"] == "focal":
                term = term * (1 - torch.exp(-term)) ** 2
        elif k in ("q10", "q90") or (k == "return" and c["regression"] == "quantile"):
            q = {"q10": 0.1, "q90": 0.9}.get(k, 0.5)
            term = torch.maximum(q * (v - u), (q - 1) * (v - u))
        else:
            term = {
                "mse": F.mse_loss,
                "mae": F.l1_loss,
                "huber": F.smooth_l1_loss,
                "quantile": F.smooth_l1_loss,
            }[c["regression"]](u, v, reduction="none")
        w = c["weights"].get(k, 1.0)
        total += w * (term * mask * weight).sum() / mask.sum().clamp(min=1)
        divisor += w
    return total / divisor


def fit_net(tag, c, x, t, blocks, out, ctx, sample_weight, warm=None):
    fit, val, *rest = blocks
    kind = c["oracle"] if tag == "ORACLE" else c["prophet"]
    tasks = (
        (DIRECTION if tag == "ORACLE" else RANGE)
        if not c["shared"]
        else tuple(dict.fromkeys(DIRECTION + RANGE))
    )
    a, mean, scale = normalize(t, fit, tasks)
    torch.manual_seed(c["seed"])
    dev = ctx.device
    model = make(kind, x.shape[1], c, len(tasks))
    if warm:
        with np.load(warm / "bundle/weights.npz", allow_pickle=False) as d:
            state = {
                k.split("/", 1)[1]: torch.as_tensor(d[k])
                for k in d.files
                if k.startswith(tag + "/") and not k.startswith(tag + "/head.")
            }
            missing = model.load_state_dict(state, strict=False)
            if (
                set(missing.missing_keys) != {"head.weight", "head.bias"}
                or missing.unexpected_keys
            ):
                raise ValueError("incompatible transfer")
        if c["transfer"] == "fine":
            for k, p in model.named_parameters():
                p.requires_grad_(k.startswith("head."))
    model = model.to(dev)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ctx.event(tag, "architecture", parameters=params, width=c["width"])
    opt = getattr(torch.optim, c["optimizer"])(
        model.parameters(), lr=c["lr"], weight_decay=c["decay"]
    )
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1, factor=0.5)
    amp = dev == "cuda" and c["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Keep the master matrix on CPU and move only gathered batches.
    offsets = np.arange(1 - c["seq"], 1)

    def batch(ids):
        return torch.from_numpy(x[ids[:, None] + offsets]).to(dev)

    def tensor(arr):
        return torch.as_tensor(arr, dtype=torch.float32, device=dev)

    def evaluate(ids):
        model.eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(ids), c["batch"]):
                ctx.check()
                outputs.append(model(batch(ids[start : start + c["batch"]])).cpu())
        z = torch.cat(outputs)
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite predictions")
        return z

    path = out / (tag + ".pt")
    history = []
    best = np.inf
    best_model = None
    stale = 0
    updates = 0
    if path.exists():
        st = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        plateau.load_state_dict(st["plateau"])
        scaler.load_state_dict(st["scaler"])
        history, best, best_model, stale, updates = [
            st[k] for k in ["history", "best", "best_model", "stale", "updates"]
        ]
        torch.set_rng_state(st["rng"])
        if dev == "cuda":
            torch.cuda.set_rng_state(st["cuda"])
        ctx.event(tag, "restored", epoch=len(history), checkpoint=path.name)
    for ep in range(len(history), c["epochs"]):
        if stale >= c["patience"]:
            break
        start = time.monotonic()
        model.train()
        rng = np.random.default_rng(c["seed"] + ep)
        wt = sample_weight
        if c["loss"] == "balanced":
            ids = rng.choice(fit, len(fit), p=wt[fit] / wt[fit].sum())
            wt = np.ones_like(wt)
        else:
            ids = rng.permutation(fit)
        if ep < c["warmup"]:
            opt.param_groups[0]["lr"] = c["lr"] * (ep + 1) / c["warmup"]
        elif c["schedule"] == "cosine":
            opt.param_groups[0]["lr"] = (
                0.5
                * c["lr"]
                * (
                    1
                    + math.cos(
                        math.pi * (ep - c["warmup"]) / max(1, c["epochs"] - c["warmup"])
                    )
                )
            )
        steps = math.ceil(len(ids) / c["batch"])
        acc = c["accumulate"]
        losses = []
        opt.zero_grad(set_to_none=True)
        for j, start_id in enumerate(range(0, len(ids), c["batch"])):
            ctx.check()
            ix = ids[start_id : start_id + c["batch"]]
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=amp):
                z = model(batch(ix))
            loss = objective(z, tensor(a[ix]), tensor(wt[ix]), tasks, c)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            scaler.scale(loss / min(acc, steps - (j // acc) * acc)).backward()
            losses.append(loss.detach())
            if (j + 1) % acc == 0 or j + 1 == steps:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(
                    model.parameters(), c["clip"], error_if_nonfinite=not amp
                )
                prev = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                updates += int(scaler.get_scale() >= prev)
                opt.zero_grad(set_to_none=True)
            if (j + 1) % 100 == 0:
                ctx.event(
                    tag,
                    "training",
                    step=j + 1,
                    steps=steps,
                    epoch=ep + 1,
                    eta_seconds=(time.monotonic() - start)
                    / (j + 1)
                    * (steps * (c["epochs"] - ep) - j - 1),
                )
        zv = evaluate(val)
        loss = float(
            objective(zv, torch.from_numpy(a[val]), torch.ones(len(val)), tasks, c)
        )
        if c["schedule"] == "plateau" and ep >= c["warmup"]:
            plateau.step(loss)
        if loss < best:
            best = loss
            best_model = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        row = dict(
            epoch=ep + 1,
            train_loss=float(torch.stack(losses).mean()),
            validation_loss=loss,
            lr=opt.param_groups[0]["lr"],
            rows_per_second=len(fit) / (time.monotonic() - start),
            best=best,
            overfit=stale > 0,
        )
        history.append(row)
        state = dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            plateau=plateau.state_dict(),
            scaler=scaler.state_dict(),
            history=history,
            best=best,
            best_model=best_model,
            stale=stale,
            updates=updates,
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if dev == "cuda" else None,
        )
        atomic(path, lambda p: torch.save(state, p))
        ctx.event(tag, "saved", checkpoint=path.name, **row)
    if updates == 0:
        raise ValueError("no parameter updates")
    model.load_state_dict(best_model)
    spec = dict(kind=kind, tasks=tasks, mean=mean, scale=scale)
    pred = decode(evaluate(np.concatenate([val] + rest)).numpy(), tasks, mean, scale)
    return (
        spec,
        {tag + "/" + k: v.numpy() for k, v in best_model.items()},
        pred,
        dict(
            parameters=params,
            history=history,
            amp=amp,
            updates=updates,
            best_epoch=1 + int(np.argmin([r["validation_loss"] for r in history])),
        ),
    )
