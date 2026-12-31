"""Metric helpers: referral decision, calibration and bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
REFERRAL_THRESHOLD_GRADE = 2  # moderate or worse -> refer to an ophthalmologist


def referable(labels):
    return (np.asarray(labels) >= REFERRAL_THRESHOLD_GRADE).astype(int)


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def binary_operating_point(y_true, probs, threshold):
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "threshold": float(threshold),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
        "accuracy": acc,
        "confusion": [[tn, fp], [fn, tp]],
    }


def expected_calibration_error(probs, y_true, n_bins=10):
    """Top-label ECE over the predicted class."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        avg_conf = conf[mask].mean()
        ece += mask.mean() * abs(acc - avg_conf)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()),
                     "accuracy": float(acc), "confidence": float(avg_conf)})
    return float(ece), rows


def bootstrap_ci(y_true, probs, threshold, metric, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            op = binary_operating_point(y_true[idx], probs[idx], threshold)
            v = op[metric] if metric in op else None
        except Exception:  # noqa: BLE001
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def full_report(logits, labels, temperature=1.0, threshold=0.5):
    """Every number we report, computed once from raw logits."""
    labels = np.asarray(labels)
    probs = softmax(np.asarray(logits) / temperature)
    y_ref = referable(labels)
    p_ref = probs[:, REFERRAL_THRESHOLD_GRADE:].sum(axis=1)

    pred5 = probs.argmax(axis=1)
    cm5 = confusion_matrix(labels, pred5, labels=list(range(5)))
    cm5_pct = cm5 / np.maximum(1, cm5.sum(axis=1, keepdims=True))

    op = binary_operating_point(y_ref, p_ref, threshold)
    auc = float(roc_auc_score(y_ref, p_ref))
    auc_grade = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    ece, ece_rows = expected_calibration_error(probs, labels)

    # grade-level one-vs-rest sensitivity/specificity, for the confusion analysis
    per_grade = {}
    for g in range(5):
        yg = (labels == g).astype(int)
        if yg.sum() == 0:
            continue
        pg = probs[:, g]
        opg = binary_operating_point(yg, pg, 0.5)
        per_grade[GRADE_NAMES[g]] = {
            "n": int(yg.sum()),
            "sensitivity": opg["sensitivity"],
            "specificity": opg["specificity"],
            "auc": float(roc_auc_score(yg, pg)) if len(np.unique(yg)) > 1 else float("nan"),
        }

    return {
        "n": int(len(labels)),
        "class_counts": {GRADE_NAMES[g]: int((labels == g).sum()) for g in range(5)},
        "five_class": {
            "accuracy": float((pred5 == labels).mean()),
            "quadratic_weighted_kappa": float(cohen_kappa_score(labels, pred5, weights="quadratic")),
            "macro_auc_ovr": auc_grade,
            "confusion_matrix": cm5.tolist(),
            "confusion_matrix_normalised": cm5_pct.round(4).tolist(),
            "per_grade": per_grade,
        },
        "referral": {
            **op,
            "auc": auc,
            "prevalence": float(y_ref.mean()),
            "sensitivity_ci95": bootstrap_ci(y_ref, p_ref, threshold, "sensitivity"),
            "specificity_ci95": bootstrap_ci(y_ref, p_ref, threshold, "specificity"),
            "auc_ci95": _auc_ci(y_ref, p_ref),
        },
        "calibration": {"temperature": float(temperature), "ece_top_label": ece, "bins": ece_rows},
    }


def _auc_ci(y_true, probs, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], probs[idx]))
    if not vals:
        return [float("nan"), float("nan")]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
