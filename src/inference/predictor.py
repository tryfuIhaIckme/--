"""
Инференс-конвейер (Этап 3): загрузка deployment_bundle (ONNX + safetensors + config),
тайловый прогон, калиброванная агрегация, OOD-отказ и Grad-CAM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from safetensors.torch import load_file

from src.inference.gradcam_viz import DefectGradCAM
from src.inference.tiler import AdaptiveTiler, TileBox
from src.models.multihead_net import MultiHeadDefectNet, map_prediction_to_category


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=axis, keepdims=True)


class DefectPredictor:
    def __init__(
        self,
        bundle_dir: str | Path,
        device: str = "cpu",
        enable_gradcam: bool = True,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.device = torch.device(device)

        config_path = self.bundle_dir / "inference_config.json"
        with config_path.open("r", encoding="utf-8") as f:
            self.config: Dict[str, Any] = json.load(f)

        self.defect_names: List[str] = self.config["classes"]["defects"]
        self.component_names: List[str] = self.config["classes"]["components"]
        self.t_comp: float = float(self.config["calibration"]["T_comp"])
        self.t_def: float = float(self.config["calibration"]["T_def"])
        self.tau: List[float] = [float(v) for v in self.config["calibration"]["tau"]]
        self.tau_ood: float = float(self.config["calibration"]["tau_ood"])
        self.gray_margin: float = float(self.config["calibration"]["gray_zone_margin"])

        prep = self.config["preprocessing"]
        self.tiler = AdaptiveTiler(
            input_size=int(prep["input_size"]),
            overlap=float(prep["tiling"]["overlap"]),
            mean=tuple(prep["mean"]),
            std=tuple(prep["std"]),
        )

        # Быстрый инференс через ONNX Runtime
        onnx_path = self.bundle_dir / "model.onnx"
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device.type == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.ort_session = ort.InferenceSession(str(onnx_path), providers=providers)

        # Опциональная PyTorch-модель для Grad-CAM
        self._torch_model: Optional[MultiHeadDefectNet] = None
        self._gradcam: Optional[DefectGradCAM] = None
        weights_path = self.bundle_dir / "model_weights.safetensors"
        if enable_gradcam and weights_path.exists():
            self._torch_model = MultiHeadDefectNet(
                backbone_name=self.config["model"]["backbone_name"],
                pretrained=False,
                num_defects=len(self.defect_names),
                num_components=len(self.component_names),
                drop_rate=0.0,
                drop_path_rate=0.0,
            ).to(self.device)
            state_dict = load_file(str(weights_path), device=str(self.device))
            self._torch_model.load_state_dict(state_dict, strict=True)
            self._torch_model.eval()
            self._gradcam = DefectGradCAM(self._torch_model)

    def close(self) -> None:
        if self._gradcam is not None:
            self._gradcam.close()

    def predict(
        self,
        image: Image.Image | str | Path,
        return_gradcam: bool = True,
    ) -> Tuple[Dict[str, Any], Optional[Image.Image]]:
        """
        Выполняет инференс на одном изображении произвольного разрешения.

        Returns:
            result: словарь с вероятностями, классами, флагом OOD и метаданными тайлов.
            overlay_image: PIL.Image с картой Grad-CAM (если активированы дефекты и включен Grad-CAM).
        """
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")

        batch_np, boxes = self.tiler.build_batch(image)

        # Прямой проход через ONNX Runtime
        defect_logits, comp_logits = self.ort_session.run(
            ["defect_logits", "component_logits"],
            {"input": batch_np},
        )

        # 1. Тип конструкции по глобальному кадру (tile 0)
        comp_probs = _softmax(comp_logits[0] / self.t_comp, axis=-1)
        comp_idx = int(np.argmax(comp_probs))
        comp_label = self.component_names[comp_idx]
        comp_conf = float(comp_probs[comp_idx])

        # 2. Вероятности дефектов по всем 5 тайлам (агрегация max)
        tile_defect_probs = _sigmoid(defect_logits / self.t_def)  # (5, 4)
        agg_defect_probs = np.max(tile_defect_probs, axis=0)  # (4,)
        winning_tiles = np.argmax(tile_defect_probs, axis=0)  # (4,)

        defect_probs_dict: Dict[str, float] = {}
        defect_flags: Dict[str, bool] = {}
        gray_zone_defects: List[str] = []

        for k, name in enumerate(self.defect_names):
            p = float(agg_defect_probs[k])
            t_k = self.tau[k]
            defect_probs_dict[name] = round(p, 4)
            defect_flags[name] = bool(p >= t_k)
            if abs(p - t_k) <= self.gray_margin:
                gray_zone_defects.append(name)

        # 3. Проверка OOD / неуверенности
        is_ood = comp_conf < self.tau_ood
        low_confidence = bool(is_ood or len(gray_zone_defects) > 0)

        categories = (
            ["unknown_ood"]
            if is_ood
            else map_prediction_to_category(defect_flags, comp_label)
        )

        # 4. Опциональный Grad-CAM для самого уверенного сработавшего дефекта
        overlay_image: Optional[Image.Image] = None
        gradcam_info: Optional[Dict[str, Any]] = None
        if return_gradcam and self._gradcam is not None and not is_ood:
            active_indices = [k for k, name in enumerate(self.defect_names) if defect_flags[name]]
            target_k = (
                max(active_indices, key=lambda idx: float(agg_defect_probs[idx]))
                if active_indices
                else int(np.argmax(agg_defect_probs))
            )
            win_tile_idx = int(winning_tiles[target_k])
            win_box: TileBox = boxes[win_tile_idx]
            tile_tensor = torch.from_numpy(batch_np[win_tile_idx : win_tile_idx + 1]).to(self.device)
            cam_map = self._gradcam.compute_tile_cam(tile_tensor, defect_index=target_k)
            overlay_image = self._gradcam.overlay_on_image(image, cam_map, win_box)
            gradcam_info = {
                "target_defect": self.defect_names[target_k],
                "winning_tile_index": win_tile_idx,
                "winning_tile_kind": win_box.kind,
                "winning_tile_box": [win_box.x1, win_box.y1, win_box.x2, win_box.y2],
            }

        result: Dict[str, Any] = {
            "component": {
                "label": comp_label,
                "confidence": round(comp_conf, 4),
                "probabilities": {
                    name: round(float(comp_probs[i]), 4)
                    for i, name in enumerate(self.component_names)
                },
            },
            "defects": {
                "probabilities": defect_probs_dict,
                "flags": defect_flags,
                "is_intact_normal": categories == ["intact_normal"],
                "winning_tiles": {
                    name: int(winning_tiles[k]) for k, name in enumerate(self.defect_names)
                },
                "per_tile_probabilities": [
                    {
                        "tile_index": int(b.index),
                        "tile_kind": b.kind,
                        "box": [b.x1, b.y1, b.x2, b.y2],
                        "probabilities": {
                            name: round(float(tile_defect_probs[b.index, k]), 4)
                            for k, name in enumerate(self.defect_names)
                        },
                    }
                    for b in boxes
                ],
            },
            "mapped_categories": categories,
            "uncertainty": {
                "low_confidence": low_confidence,
                "is_ood": is_ood,
                "gray_zone_defects": gray_zone_defects,
                "warning": (
                    "Низкая уверенность модели / Неизвестный тип конструкции — требуется верификация инженером."
                    if low_confidence
                    else None
                ),
            },
            "gradcam": gradcam_info,
        }
        return result, overlay_image
