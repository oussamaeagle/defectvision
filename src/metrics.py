"""Métriques : AUROC image et pixel, seuil choisi sans étiquettes de test, P/R/F1."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray, max_pixels: int = 4_000_000, seed: int = 0) -> float:
    """AUROC pixel sur l'ensemble des pixels du test (sous-échantillonnage uniforme
    au-delà de `max_pixels` pour tenir en mémoire ; l'estimation reste non biaisée)."""
    y = masks.reshape(-1).astype(bool)
    s = maps.reshape(-1).astype(np.float32)
    if y.size > max_pixels:
        idx = np.random.default_rng(seed).choice(y.size, max_pixels, replace=False)
        y, s = y[idx], s[idx]
    return float(roc_auc_score(y, s))


def threshold_from_good(good_values: np.ndarray, quantile: float) -> float:
    """Seuil = quantile des scores d'images (ou de pixels) « good » de VALIDATION.
    Aucune étiquette de test n'intervient."""
    good_values = np.asarray(good_values, dtype=np.float64).reshape(-1)
    if good_values.size == 0:
        raise ValueError("aucune valeur de validation")
    return float(np.quantile(good_values, quantile))


def detection_report(labels: np.ndarray, scores: np.ndarray, thr: float) -> dict:
    """Précision / rappel / F1 de la détection « défaut » au seuil donné."""
    labels = np.asarray(labels).astype(bool)
    pred = np.asarray(scores) > thr
    tp = int((pred & labels).sum())
    fp = int((pred & ~labels).sum())
    fn = int((~pred & labels).sum())
    tn = int((~pred & ~labels).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"threshold": float(thr), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1, "false_alarm_rate": fpr}
