"""
Двухголовая архитектура классификации строительных дефектов и типов конструкций.
"""

from __future__ import annotations

from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn


class MultiHeadDefectNet(nn.Module):
    """
    Backbone (timm) + две параллельные головы:
      - defect_head: 4 независимых логита (Sigmoid + BCE)
      - component_head: 4 логита типа конструкции (Softmax + CE)
    """

    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k_384",
        pretrained: bool = True,
        num_defects: int = 4,
        num_components: int = 4,
        drop_rate: float = 0.2,
        drop_path_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.num_defects = num_defects
        self.num_components = num_components

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,  # возвращает пулированный вектор признаков (B, D)
            drop_path_rate=drop_path_rate,
        )
        feature_dim: int = self.backbone.num_features

        self.dropout = nn.Dropout(p=drop_rate)
        self.defect_head = nn.Linear(feature_dim, num_defects)
        self.component_head = nn.Linear(feature_dim, num_components)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Тензор изображений (B, 3, 384, 384).

        Returns:
            defect_logits: (B, 4)
            component_logits: (B, 4)
        """
        features = self.backbone(x)
        features = self.dropout(features)
        defect_logits = self.defect_head(features)
        component_logits = self.component_head(features)
        return defect_logits, component_logits

    def get_gradcam_target_layer(self) -> nn.Module:
        """
        Возвращает последний пространственный блок признаков для расчета Grad-CAM.
        Поддерживает ConvNeXt, ResNet и Swin.
        """
        if hasattr(self.backbone, "stages"):
            # ConvNeXt / Swin (последняя стадия)
            return self.backbone.stages[-1]
        if hasattr(self.backbone, "layer4"):
            # ResNet
            return self.backbone.layer4
        raise AttributeError(
            f"Не удалось автоматически определить целевой слой Grad-CAM для {self.backbone_name}"
        )


def map_prediction_to_category(
    defect_flags: Dict[str, bool],
    component_label: str,
) -> list[str]:
    """
    Детерминированный маппинг выходов двух голов в исходные 6 категорий или intact_normal.
    """
    active_defects = [name for name, active in defect_flags.items() if active]
    if not active_defects:
        return ["intact_normal"]

    categories: list[str] = []
    for defect in active_defects:
        if defect == "rebar_exposure_corrosion":
            if component_label == "rc_slab":
                categories.append("Плиты покрытия из ЖБ: оголение и коррозия арматуры")
            elif component_label == "rc_beam":
                categories.append("Балки из ЖБ: оголение и коррозия арматуры")
            elif component_label == "rc_column":
                categories.append("Колонны из ЖБ: оголение и коррозия арматуры")
            else:
                categories.append(f"{component_label}: оголение и коррозия арматуры")
        elif defect == "poorly_vibrated_concrete":
            categories.append(f"{component_label}: недостаточно провибрированный бетон / раковины")
        elif defect == "brick_spalling_leschadki":
            categories.append("Стены из кирпича: разрушение лещадками")
        elif defect == "mortar_joint_pustoshovka":
            categories.append("Стены из кирпича: пустошовка кладки")
    return categories
