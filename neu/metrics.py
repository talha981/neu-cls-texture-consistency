"""Classification metrics from confusion matrices (rows = true, columns = predicted)."""
import numpy as np

from . import CLASSES

K = len(CLASSES)


def confusion(y, pred):
    return np.bincount(y * K + pred, minlength=K * K).reshape(K, K)


def scores(cm):
    """Works on one matrix (K, K) or a batch (B, K, K)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    predicted, actual = cm.sum(-2), cm.sum(-1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"accuracy": tp.sum(-1) / cm.sum((-2, -1)), "precision": precision, "recall": recall,
            "f1": f1, "macro_precision": precision.mean(-1), "macro_recall": recall.mean(-1),
            "macro_f1": f1.mean(-1)}
