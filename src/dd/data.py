"""CIFAR-10 loading with a fixed, class-balanced subset protocol.

The subsets are drawn once with a fixed seed and reused by every experiment, so the
width sweep and the sample-size sweep share the same underlying images.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def _tf(train: bool, augment: bool):
    if train and augment:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])
    return transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])


def balanced_subset(targets: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n class-balanced indices (n must be divisible by 10) drawn without replacement."""
    assert n % 10 == 0, "n must be a multiple of 10 for class balance"
    rng = np.random.default_rng(seed)
    per_class = n // 10
    idx = []
    for c in range(10):
        pool = np.flatnonzero(targets == c)
        idx.append(rng.choice(pool, size=per_class, replace=False))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


def loaders(root: str, n_train: int, seed: int = 0, batch: int = 128,
            workers: int = 2, augment: bool = False, n_test: int | None = None):
    """Return (train_loader, test_loader, info) for a class-balanced train subset.

    The test set is the official CIFAR-10 test split (optionally subsampled), and is
    never used for model selection — every capacity in the sweep sees the identical
    test split, which is what makes the test-error curve comparable across models.
    """
    tr = datasets.CIFAR10(root, train=True, download=True, transform=_tf(True, augment))
    te = datasets.CIFAR10(root, train=False, download=True, transform=_tf(False, False))

    idx = balanced_subset(np.asarray(tr.targets), n_train, seed)
    tr_sub = Subset(tr, idx.tolist())

    te_idx = np.arange(len(te))
    if n_test is not None and n_test < len(te):
        te_idx = np.random.default_rng(seed + 1).choice(te_idx, n_test, replace=False)
    te_sub = Subset(te, te_idx.tolist())

    return (
        DataLoader(tr_sub, batch_size=batch, shuffle=True, num_workers=workers,
                   pin_memory=True, drop_last=False,
                   persistent_workers=workers > 0),
        DataLoader(te_sub, batch_size=512, shuffle=False, num_workers=workers,
                   pin_memory=True),
        dict(n_train=len(tr_sub), n_test=len(te_sub), augment=augment),
    )
