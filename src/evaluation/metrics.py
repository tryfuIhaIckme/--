"""
Метрики качества для мульти-лейбл дефектов и мультиклассовых конструкций (Этап 2/3):
  - Macro-F1 (основная метрика выбора)
  - Per-Class Precision / Recall
  - Balanced Accuracy
  - Subset Accuracy (Exact Match Ratio)
  - PR-AUC (mAP)
  - Score_selection для отбора архитектуры при Sim-to-Real переносе
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    defect_probs: np.ndarray,
    defect_targets: np.ndarray,
    comp_probs: np.ndarray,
    comp_targets: np.ndarray,
    defect_names: Sequence[str],
    thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """
    Вычисляет полный набор метрик по предсказаниям обеих голов.
    """
    if thresholds is None:
        tau = np.full(defect_probs.shape[1], 0.5, dtype=np.float64)
    else:
        tau = np.asarray(thresholds, dtype=np.float64)

    y_def_true = (defect_targets >= 0.5).astype(np.int64)
    y_def_pred = (defect_probs >= tau[None, :]).astype(np.int64)

    # Поклассовые Precision, Recall, F1
    prec, rec, f1_per_cls, _ = precision_recall_fscore_support(
        y_def_true,
        y_def_pred,
        average=None,
        zero_division=0,
    )
    macro_f1_defects = float(np.mean(f1_per_cls))

    # Subset Accuracy (Exact Match Ratio — стандарт CODEBRIM)
    exact_match = float(np.mean(np.all(y_def_true == y_def_pred, axis=1)))

    # PR-AUC (mAP) по классам дефектов
    ap_per_class: List[float] = []
    for c in range(y_def_true.shape[1]):
        if len(np.unique(y_def_true[:, c])) < 2:
            ap_per_class.append(0.0)
        else:
            ap_per_class.append(float(average_precision_score(y_def_true[:, c], defect_probs[:, c])))
    mean_ap = float(np.mean(ap_per_class))

    # Метрики по типу конструкции
    y_comp_true = comp_targets.astype(np.int64)
    y_comp_pred = np.argmax(comp_probs, axis=1)
    comp_labels = list(range(comp_probs.shape[1]))
    macro_f1_comp = float(
        f1_score(y_comp_true, y_comp_pred, labels=comp_labels, average="macro", zero_division=0)
    )
    if len(np.unique(y_comp_true)) < 2 and len(np.unique(y_comp_pred)) < 2:
        bal_acc_comp = 1.0 if np.all(y_comp_true == y_comp_pred) else 0.0
    else:
        bal_acc_comp = float(balanced_accuracy_score(y_comp_true, y_comp_pred))

    per_class = {}
    for idx, name in enumerate(defect_names):
        per_class[name] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1_per_cls[idx]), 4),
            "ap": round(float(ap_per_class[idx]), 4),
        }

    return {
        "macro_f1_defects": round(macro_f1_defects, 4),
        "macro_f1_components": round(macro_f1_comp, 4),
        "balanced_accuracy_components": round(bal_acc_comp, 4),
        "subset_accuracy_exact_match": round(exact_match, 4),
        "map_pr_auc": round(mean_ap, 4),
        "per_class_defects": per_class,
    }


def compute_selection_score(macro_f1_real: float, macro_f1_synth: float) -> float:
    """
    Целевой функционал отбора архитектуры (Exp-1):
      Score = Macro-F1_real - 0.5 * max(0, Macro-F1_synth - Macro-F1_real)
    Штрафует за большой разрыв между синтетикой и реальностью.
    """
    gap = max(0.0, macro_f1_synth - macro_f1_real)
    return float(macro_f1_real - 0.5 * gap)
