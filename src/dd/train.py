"""Training loop with per-epoch logging.

Per-epoch logging is not optional here: the report needs the *early-stopped* test error
(best epoch) alongside the *final* test error (end of training), and the difference between
the two is exactly what decides whether double descent is visible or masked.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F


def _autocast(enabled: bool):
    """torch.amp.autocast (>=2.0) with a fallback to torch.cuda.amp.autocast (older)."""
    try:
        return torch.amp.autocast("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=enabled)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / total, correct / total


def train_one(model, train_loader, test_loader, epochs: int, lr: float = 0.05,
              momentum: float = 0.9, weight_decay: float = 0.0, device="cuda",
              amp: bool = True, label_smoothing: float = 0.0, log_prefix: str = ""):
    """Train to completion and return a per-epoch history."""
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                          weight_decay=weight_decay, nesterov=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Only touch the CUDA-specific AMP objects when a CUDA device is actually in use:
    # constructing GradScaler("cuda") on a CPU-only box raises, which would break the
    # CPU smoke run used to validate the pipeline before the GPU session.
    use_amp = bool(amp) and device == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    except (AttributeError, RuntimeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None

    hist = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        run_loss, seen, correct = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with _autocast(use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            run_loss += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()
        sched.step()

        tr_loss, tr_acc = run_loss / seen, correct / seen
        te_loss, te_acc = evaluate(model, test_loader, device)
        hist.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc,
                         test_loss=te_loss, test_acc=te_acc,
                         lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"{log_prefix}ep{ep:3d} train {tr_loss:.3f}/{tr_acc:.4f} "
                  f"test {te_loss:.3f}/{te_acc:.4f} ({hist[-1]['sec']:.0f}s)", flush=True)
    return hist


def summarise(hist):
    """Final-epoch vs best-epoch (early-stopped) test metrics."""
    best = max(hist, key=lambda h: h["test_acc"])
    last = hist[-1]
    return dict(
        final_train_acc=last["train_acc"],
        final_train_loss=last["train_loss"],
        final_test_acc=last["test_acc"],
        final_test_loss=last["test_loss"],
        best_test_acc=best["test_acc"],
        best_test_loss=best["test_loss"],
        best_epoch=best["epoch"],
        epochs=len(hist),
        seconds=last["sec"],
    )
