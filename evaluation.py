"""Three-class forecast diagnostics."""

import numpy as np
from sklearn.metrics import log_loss, precision_recall_fscore_support

LABELS = ["SELL", "WAIT", "BUY"]


def metrics(y, p):
    pred = p.argmax(axis=1)
    precision, recall, _, counts = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2], zero_division=0
    )
    conf = p.max(axis=1)
    correct = pred == y
    ece = 0.0
    for k in range(10):
        member = np.minimum((conf * 10).astype(int), 9) == k
        if member.any():
            ece += member.mean() * abs(correct[member].mean() - conf[member].mean())
    return {
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(recall[counts > 0].mean()),
        "log_loss": float(log_loss(y, p, labels=[0, 1, 2])),
        "ece_10": float(ece),
        "brier": float(np.square(p - np.eye(3)[y]).sum(axis=1).mean()),
        "precision": dict(zip(LABELS, precision.tolist())),
        "recall": dict(zip(LABELS, recall.tolist())),
        "counts": counts.tolist(),
    }
