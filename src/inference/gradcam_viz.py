"""
Модуль визуальной объяснимости (Grad-CAM) для MultiHeadDefectNet (Этап 3).
Вычисляет карту внимания по сработавшему тайлу и проецирует её на исходное фото.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.inference.tiler import TileBox
from src.models.multihead_net import MultiHeadDefectNet


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """
    Преобразует 2D-карту [0..1] в RGB-тепловую карту (H, W, 3) uint8 в стиле Jet.
    """
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


class DefectGradCAM:
    def __init__(self, model: MultiHeadDefectNet) -> None:
        self.model = model
        self.target_layer = model.get_gradcam_target_layer()
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output: Tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_output[0].detach()

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def compute_tile_cam(
        self,
        tile_tensor: torch.Tensor,
        defect_index: int,
    ) -> np.ndarray:
        """
        Вычисляет нормализованную карту Grad-CAM [0..1] размером (384, 384)
        для одного тайла (1, 3, 384, 384) и заданного индекса дефекта.
        """
        self.model.zero_grad(set_to_none=True)
        defect_logits, _ = self.model(tile_tensor)
        score = defect_logits[0, defect_index]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks не захватили активации или градиенты.")

        act = self._activations[0]  # (C, H, W) или (H, W, C) для Swin
        grad = self._gradients[0]

        if act.ndim == 3 and act.shape[0] not in (768, 384, 192, 96, 2048, 1024) and act.shape[-1] in (768, 384, 192, 96):
            # Swin-формат (H, W, C) -> (C, H, W)
            act = act.permute(2, 0, 1)
            grad = grad.permute(2, 0, 1)

        weights = torch.mean(grad, dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = torch.sum(weights * act, dim=0)  # (H, W)
        cam = F.relu(cam)

        cam_4d = cam.unsqueeze(0).unsqueeze(0)
        cam_resized = F.interpolate(
            cam_4d,
            size=(tile_tensor.shape[2], tile_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_resized.cpu().numpy()
        max_val = float(np.max(cam_np))
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        return np.clip(cam_np, 0.0, 1.0)

    @staticmethod
    def overlay_on_image(
        original_image: Image.Image,
        tile_cam: np.ndarray,
        tile_box: TileBox,
        alpha: float = 0.45,
    ) -> Image.Image:
        """
        Проецирует карту внимания тайла (384x384) на координаты исходного изображения.
        """
        base = np.asarray(original_image.convert("RGB"), dtype=np.float32)
        h_orig, w_orig = base.shape[:2]

        full_heatmap = np.zeros((h_orig, w_orig), dtype=np.float32)
        box_w = max(1, tile_box.x2 - tile_box.x1)
        box_h = max(1, tile_box.y2 - tile_box.y1)

        cam_pil = Image.fromarray((tile_cam * 255.0).astype(np.uint8), mode="L")
        cam_box = np.asarray(cam_pil.resize((box_w, box_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        full_heatmap[tile_box.y1 : tile_box.y2, tile_box.x1 : tile_box.x2] = cam_box

        jet_rgb = _apply_jet_colormap(full_heatmap).astype(np.float32)
        # Смешиваем сильнее там, где активация выше
        mask = (full_heatmap > 0.15)[..., None].astype(np.float32) * alpha
        blended = base * (1.0 - mask) + jet_rgb * mask
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
