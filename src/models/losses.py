"""
Комбинированная функция потерь для двухголовой модели (Этап 2):
  L = L_BCE_defect(pos_weight) + 0.3 * L_CE_comp(label_smoothing=0.1)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def compute_pos_weights(
    defect_targets: np.ndarray,
    clip_range: Tuple[float, float] = (1.0, 8.0),
) -> torch.Tensor:
    """
    Вычисляет pos_weight = N_neg / N_pos для каждого класса дефектов
    и ограничивает значения диапазоном clip_range для стабильности градиентов.
    """
    targets = defect_targets.astype(np.float64)
    n_pos = np.sum(targets, axis=0)
    n_neg = targets.shape[0] - n_pos
    safe_pos = np.maximum(n_pos, 1.0)
    weights = np.where(n_pos > 0, n_neg / safe_pos, 1.0)
    weights = np.clip(weights, clip_range[0], clip_range[1])
    return torch.tensor(weights, dtype=torch.float32)


class MultiHeadLoss(nn.Module):
    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        component_weight: float = 0.3,
        component_label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.component_weight = component_weight
        self.register_buffer("pos_weight", pos_weight)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.ce = nn.CrossEntropyLoss(label_smoothing=component_label_smoothing)

    def forward(
        self,
        defect_logits: torch.Tensor,
        component_logits: torch.Tensor,
        defect_targets: torch.Tensor,
        component_targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            defect_logits: (B, 4) float
            component_logits: (B, 4) float
            defect_targets: (B, 4) float (0.0 или 1.0)
            component_targets: (B,) long (0..3)

        Returns:
            total_loss, defect_loss, component_loss
        """
        if self.pos_weight is not None and self.bce.pos_weight is not self.pos_weight:
            self.bce.pos_weight = self.pos_weight

        loss_def = self.bce(defect_logits, defect_targets.float())
        loss_comp = self.ce(component_logits, component_targets.long())
        total_loss = loss_def + self.component_weight * loss_comp
        return total_loss, loss_def, loss_comp
