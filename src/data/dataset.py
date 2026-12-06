"""
Dataset, аугментации Albumentations с физическими ограничениями,
Fourier Domain Adaptation (FDA) и WeightedRandomSampler (Этап 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


def apply_fda(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    beta: float = 0.08,
) -> np.ndarray:
    """
    Fourier Domain Adaptation (FDA): заменяет низкочастотную амплитудную компоненту
    синтетического рендера (src_rgb) спектром случайного реального фото (ref_rgb)
    без искажения высокочастотной геометрии дефектов.
    """
    h, w = src_rgb.shape[:2]
    ref_resized = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    src_f = src_rgb.astype(np.float32)
    ref_f = ref_resized.astype(np.float32)

    fft_src = np.fft.fft2(src_f, axes=(0, 1))
    fft_ref = np.fft.fft2(ref_f, axes=(0, 1))

    amp_src, pha_src = np.abs(fft_src), np.angle(fft_src)
    amp_ref = np.abs(fft_ref)

    amp_src_shift = np.fft.fftshift(amp_src, axes=(0, 1))
    amp_ref_shift = np.fft.fftshift(amp_ref, axes=(0, 1))

    b = max(1, int(np.floor(min(h, w) * beta)))
    cy, cx = h // 2, w // 2
    y1, y2 = max(0, cy - b), min(h, cy + b)
    x1, x2 = max(0, cx - b), min(w, cx + b)

    amp_src_shift[y1:y2, x1:x2] = amp_ref_shift[y1:y2, x1:x2]
    amp_merged = np.fft.ifftshift(amp_src_shift, axes=(0, 1))

    fft_merged = amp_merged * np.exp(1j * pha_src)
    img_out = np.fft.ifft2(fft_merged, axes=(0, 1))
    img_out = np.real(img_out)
    return np.clip(img_out, 0, 255).astype(np.uint8)


def build_train_transforms(
    input_size: int = 384,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """
    Аугментации для обучения:
      - VerticalFlip ОТКЛЮЧЕН (сохраняем гравитационную ориентацию потеков и теней)
      - HueShift ограничен +-5 (защита рыжего спектра коррозии)
      - Имитация сенсора смартфона (JPEG-сжатие, MotionBlur, шум)
    """
    return A.Compose(
        [
            A.RandomResizedCrop(size=(input_size, input_size), scale=(0.6, 1.0), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.Perspective(scale=(0.02, 0.06), p=0.4),
            A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(16, 32),
                hole_width_range=(16, 32),
                p=0.3,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
            A.HueSaturationValue(
                hue_shift_limit=5,
                sat_shift_limit=15,
                val_shift_limit=15,
                p=0.4,
            ),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.02, 0.08), p=1.0),
                    A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.4), p=1.0),
                ],
                p=0.4,
            ),
            A.ImageCompression(quality_range=(55, 95), p=0.6),
            A.MotionBlur(blur_limit=5, p=0.3),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def build_eval_transforms(
    input_size: int = 384,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> A.Compose:
    """Детерминированный препроцессинг для валидации/теста патчей."""
    return A.Compose(
        [
            A.Resize(height=input_size, width=input_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


@dataclass
class PatchSample:
    image_path: str
    defect_targets: List[float]  # [4] бинарные метки 0/1
    component_target: int        # 0..3
    is_synthetic: bool = True
    group_id: str = "default"


class DefectPatchDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[PatchSample],
        transform: Optional[Callable] = None,
        fda_real_paths: Optional[Sequence[str]] = None,
        fda_prob: float = 0.35,
        fda_beta_limit: float = 0.08,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.transform = transform
        self.fda_real_paths = list(fda_real_paths) if fda_real_paths else []
        self.fda_prob = fda_prob
        self.fda_beta_limit = fda_beta_limit
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        img = np.asarray(Image.open(sample.image_path).convert("RGB"), dtype=np.uint8)

        # Применяем FDA только к синтетическим кадрам при наличии пула реальных фото
        if (
            sample.is_synthetic
            and self.fda_real_paths
            and self.rng.random() < self.fda_prob
        ):
            ref_path = self.fda_real_paths[int(self.rng.integers(0, len(self.fda_real_paths)))]
            ref_img = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.uint8)
            beta = float(self.rng.uniform(0.02, self.fda_beta_limit))
            img = apply_fda(img, ref_img, beta=beta)

        if self.transform is not None:
            augmented = self.transform(image=img)
            tensor_img = augmented["image"]
        else:
            tensor_img = torch.from_numpy(np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1)))

        return {
            "image": tensor_img,
            "defect_targets": torch.tensor(sample.defect_targets, dtype=torch.float32),
            "component_target": torch.tensor(sample.component_target, dtype=torch.long),
            "is_synthetic": sample.is_synthetic,
            "image_path": sample.image_path,
        }


def build_weighted_sampler(samples: Sequence[PatchSample]) -> WeightedRandomSampler:
    """
    Стратифицированный сэмплер: повышает вероятность выбора кадров с редкими дефектами
    (например, poorly_vibrated_concrete).
    """
    targets = np.array([s.defect_targets for s in samples], dtype=np.float64)
    class_counts = np.maximum(np.sum(targets, axis=0), 1.0)
    inv_freq = 1.0 / class_counts

    sample_weights = np.ones(len(samples), dtype=np.float64)
    for i, row in enumerate(targets):
        active = row > 0.5
        if np.any(active):
            sample_weights[i] = float(np.max(inv_freq[active]))
        else:
            # Вес для intact_normal пропорционален средней частоте
            sample_weights[i] = float(np.median(inv_freq))

    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(samples),
        replacement=True,
    )
