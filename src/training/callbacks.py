"""
Механизмы контроля переобучения на рендер (Shortcut Learning) в процессе обучения:
  1. CanaryEarlyStopping — остановка по Macro-F1 на реальном сплите val_real_canary
  2. FrequencyPerturbationCheck — тест на зависимость от попиксельной резкости Cycles (JPEG + Blur)
  3. GradCAMAudit — сохранение тепловых карт на контрольных кадрах каждые N эпох
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageFilter

from src.inference.gradcam_viz import DefectGradCAM
from src.inference.tiler import TileBox
from src.models.multihead_net import MultiHeadDefectNet


class CanaryEarlyStopping:
    def __init__(self, patience: int = 6, shortcut_degradation_epochs: int = 3) -> None:
        self.patience = patience
        self.shortcut_degradation_epochs = shortcut_degradation_epochs
        self.best_canary_f1: float = -1.0
        self.no_improve_epochs: int = 0
        self.prev_synth_loss: Optional[float] = None
        self.prev_canary_f1: Optional[float] = None
        self.shortcut_streak: int = 0

    def step(self, canary_macro_f1: float, synth_val_loss: float) -> Dict[str, bool]:
        """
        Возвращает флаги:
          - is_best: достигнут новый максимум на val_real_canary
          - shortcut_warning: synth_loss падает, а canary_f1 деградирует N эпох подряд
          - should_stop: исчерпан patience на реальном канареечном сплите
        """
        is_best = canary_macro_f1 > self.best_canary_f1
        if is_best:
            self.best_canary_f1 = canary_macro_f1
            self.no_improve_epochs = 0
        else:
            self.no_improve_epochs += 1

        if self.prev_synth_loss is not None and self.prev_canary_f1 is not None:
            if synth_val_loss < self.prev_synth_loss and canary_macro_f1 < self.prev_canary_f1:
                self.shortcut_streak += 1
            else:
                self.shortcut_streak = 0

        self.prev_synth_loss = synth_val_loss
        self.prev_canary_f1 = canary_macro_f1

        shortcut_warning = self.shortcut_streak >= self.shortcut_degradation_epochs
        should_stop = self.no_improve_epochs >= self.patience
        return {
            "is_best": is_best,
            "shortcut_warning": shortcut_warning,
            "should_stop": should_stop,
        }


def apply_frequency_perturbation(
    images_batch: torch.Tensor,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    jpeg_quality: int = 70,
    blur_sigma: float = 1.0,
) -> torch.Tensor:
    """
    Применяет JPEG-сжатие (quality=70) + GaussianBlur (sigma=1.0) к нормализованному батчу
    для проверки чувствительности модели к высокочастотным артефактам рендера.
    """
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    perturbed: List[torch.Tensor] = []
    for img_t in images_batch.cpu():
        img_np = np.transpose(img_t.numpy(), (1, 2, 0))
        img_uint8 = np.clip((img_np * std_arr + mean_arr) * 255.0, 0, 255).astype(np.uint8)

        # JPEG encode/decode + GaussianBlur через PIL
        pil_img = Image.fromarray(img_uint8, mode="RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        dec_img = Image.open(buf).convert("RGB").filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        rgb = np.asarray(dec_img, dtype=np.float32) / 255.0

        norm = (rgb - mean_arr) / std_arr
        perturbed.append(torch.from_numpy(np.transpose(norm, (2, 0, 1))))

    return torch.stack(perturbed, dim=0)


def save_gradcam_audit_panel(
    model: MultiHeadDefectNet,
    image_paths: Sequence[str],
    output_dir: Path,
    epoch: int,
    device: torch.device,
    input_size: int = 384,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> None:
    """
    Генерирует и сохраняет карты Grad-CAM для контрольной панели изображений каждые N эпох.
    """
    if not image_paths:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    model.eval()
    cam_engine = DefectGradCAM(model)
    try:
        for idx, path_str in enumerate(image_paths):
            orig = Image.open(path_str).convert("RGB")
            resized = orig.resize((input_size, input_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            norm = (arr - mean_arr) / std_arr
            tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1))).unsqueeze(0).to(device)

            with torch.no_grad():
                def_logits, _ = model(tensor)
                top_defect = int(torch.argmax(def_logits[0]).item())

            cam_map = cam_engine.compute_tile_cam(tensor, defect_index=top_defect)
            w, h = orig.size
            overlay = cam_engine.overlay_on_image(
                orig, cam_map, TileBox(index=0, kind="audit", x1=0, y1=0, x2=w, y2=h)
            )
            overlay.save(output_dir / f"epoch_{epoch:03d}_sample_{idx:02d}_def_{top_defect}.png")
    finally:
        cam_engine.close()
