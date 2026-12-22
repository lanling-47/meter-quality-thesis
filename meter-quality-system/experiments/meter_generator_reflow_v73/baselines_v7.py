"""Shared evaluation definitions from the original v7.0.2 public benchmarks."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
LABELS = np.arange(8)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def temperature(p, t):
    return softmax(np.log(p.clip(1e-12)) / t, axis=1)


def nll(p, y):
    return float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean())


def calibrate(p, y):
    r = minimize_scalar(lambda t: nll(temperature(p, t), y), method="bounded",
                        bounds=(0.2, 5.0), options={"xatol": 1e-8})
    require(r.success, "Failed to calibrate")
    return float(r.x)


def metrics(p, y):
    pred = p.argmax(1)
    order = np.argsort(-p, axis=1, kind="stable")
    rank = (order == y[:, None]).argmax(1) + 1
    hit = pred == y
    conf = p.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs((conf[bins == i] - hit[bins == i]).sum()) for i in range(10)) / len(y)
    pr, rec, f1, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)
    overall = dict(n=len(y), hits=int(hit.sum()), top1=float(hit.mean()), top2=float((rank <= 2).mean()),
                   top3=float((rank <= 3).mean()), mean_rank=float(rank.mean()), macro_f1=float(f1.mean()),
                   score=float((f1.mean() + hit.mean()) / 2), nll=nll(p, y), ece=float(ece),
                   brier=float(np.square(p - np.eye(8)[y]).sum(1).mean()),
                   comm_device_hits=int(cm[6, 6]), display_driver_hits=int(cm[7, 7]))
    by_class = [dict(support=int(support[i]), hits=int(cm[i, i]), predicted=int(cm[:, i].sum()),
                     top2_hits=int(((y == i) & (rank <= 2)).sum()), precision=float(pr[i]),
                     recall=float(rec[i]), f1=float(f1[i])) for i in LABELS]
    return overall, by_class, rank, cm
