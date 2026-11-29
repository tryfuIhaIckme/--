"""
Модуль калибровки вероятностей (Temperature Scaling), подбора порогов бинаризации
по PR-кривой и оценки OOD-отказа (Этап 3 / Exp-5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import precision_recall_curve


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=axis, keepdims=True)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """
    Expected Calibration Error (ECE) для мультиклассовых или бинарных вероятностей.

    Args:
        probs: (N, C) вероятности классов (для Softmax) или (N,) вероятности.
        targets: (N,) индексы классов (для Softmax) или бинарные метки 0/1.
    """
    if probs.ndim == 2:
        confidences = np.max(probs, axis=1)
        predictions = np.argmax(probs, axis=1)
        accuracies = (predictions == targets).astype(np.float64)
    else:
        confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
        predictions = (probs >= 0.5).astype(np.int64)
        accuracies = (predictions == targets).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature_component(logits: np.ndarray, targets: np.ndarray) -> float:
    """
    Подбор скалярной температуры T_comp > 0 минимизацией NLL (Cross-Entropy).
    """
    targets = targets.astype(np.int64)

    def nll_loss(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = logits / t
        probs = _softmax(scaled, axis=1)
        eps = 1e-12
        chosen = np.clip(probs[np.arange(len(targets)), targets], eps, 1.0)
        return float(-np.mean(np.log(chosen)))

    res = minimize(nll_loss, x0=np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def fit_temperature_defect(logits: np.ndarray, targets: np.ndarray) -> float:
    """
    Подбор скалярной температуры T_def > 0 минимизацией BCE на мульти-лейбл логитах (N, 4).
    """
    targets = targets.astype(np.float64)

    def bce_loss(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        probs = np.clip(_sigmoid(logits / t), 1e-12, 1.0 - 1e-12)
        loss = -(targets * np.log(probs) + (1.0 - targets) * np.log(1.0 - probs))
        return float(np.mean(loss))

    res = minimize(bce_loss, x0=np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def optimize_defect_thresholds(
    probs: np.ndarray,
    targets: np.ndarray,
    default_tau: float = 0.50,
) -> Tuple[List[float], List[float]]:
    """
    Подбор оптимального порога tau_k для каждого из 4 дефектов по максимуму F1 на PR-кривой.

    Returns:
        thresholds: список порогов [tau_0, ..., tau_3]
        best_f1s: список лучших F1 по каждому классу
    """
    num_classes = probs.shape[1]
    thresholds: List[float] = []
    best_f1s: List[float] = []

    for c in range(num_classes):
        y_true = targets[:, c].astype(np.int64)
        y_score = probs[:, c]

        if len(np.unique(y_true)) < 2:
            thresholds.append(default_tau)
            best_f1s.append(0.0)
            continue

        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_score)
        # precision/recall имеют длину len(pr_thresholds) + 1
        denom = precision[:-1] + recall[:-1]
        f1_scores = np.where(denom > 0, 2 * precision[:-1] * recall[:-1] / denom, 0.0)

        if len(f1_scores) == 0:
            thresholds.append(default_tau)
            best_f1s.append(0.0)
            continue

        best_idx = int(np.argmax(f1_scores))
        thresholds.append(float(np.clip(pr_thresholds[best_idx], 0.05, 0.95)))
        best_f1s.append(float(f1_scores[best_idx]))

    return thresholds, best_f1s


def evaluate_ood_abstention(
    comp_probs_id: np.ndarray,
    comp_probs_ood: np.ndarray,
    tau_ood: float = 0.55,
) -> Dict[str, float]:
    """
    Оценка работы порога отказа tau_ood на целевых (ID) и нерелевантных (OOD) кадрах.
    """
    id_max = np.max(comp_probs_id, axis=1)
    ood_max = np.max(comp_probs_ood, axis=1)

    id_false_rejection_rate = float(np.mean(id_max < tau_ood)) if len(id_max) else 0.0
    ood_rejection_rate = float(np.mean(ood_max < tau_ood)) if len(ood_max) else 0.0

    return {
        "tau_ood": float(tau_ood),
        "ood_rejection_rate": ood_rejection_rate,
        "id_false_rejection_rate": id_false_rejection_rate,
    }


@dataclass
class CalibrationResult:
    T_comp: float
    T_def: float
    tau: List[float]
    best_f1_per_class: List[float]
    ece_comp_before: float
    ece_comp_after: float
    ece_def_before: float
    ece_def_after: float


def run_calibration(
    comp_logits: np.ndarray,
    comp_targets: np.ndarray,
    def_logits: np.ndarray,
    def_targets: np.ndarray,
) -> CalibrationResult:
    """
    Полный цикл калибровки температур T_comp, T_def и порогов бинаризации tau.
    """
    comp_probs_before = _softmax(comp_logits, axis=1)
    ece_comp_before = compute_ece(comp_probs_before, comp_targets)

    t_comp = fit_temperature_component(comp_logits, comp_targets)
    comp_probs_after = _softmax(comp_logits / t_comp, axis=1)
    ece_comp_after = compute_ece(comp_probs_after, comp_targets)

    def_probs_before = _sigmoid(def_logits)
    ece_def_before = float(
        np.mean([compute_ece(def_probs_before[:, c], def_targets[:, c]) for c in range(def_logits.shape[1])])
    )

    t_def = fit_temperature_defect(def_logits, def_targets)
    def_probs_after = _sigmoid(def_logits / t_def)
    ece_def_after = float(
        np.mean([compute_ece(def_probs_after[:, c], def_targets[:, c]) for c in range(def_logits.shape[1])])
    )

    tau, best_f1s = optimize_defect_thresholds(def_probs_after, def_targets)

    return CalibrationResult(
        T_comp=t_comp,
        T_def=t_def,
        tau=tau,
        best_f1_per_class=best_f1s,
        ece_comp_before=ece_comp_before,
        ece_comp_after=ece_comp_after,
        ece_def_before=ece_def_before,
        ece_def_after=ece_def_after,
    )
