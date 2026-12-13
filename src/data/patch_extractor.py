"""
Экстрактор патчей из high-res рендеров (Этап 1):
  - Извлекает глобальный кадр (LongestMaxSize(384) + PadIfNeeded)
  - Извлекает локальные патчи (по маскам дефектов или сеткой 2x2)
  - Вычисляет мульти-лейбл вектор [4] по порогу видимости пикселей alpha_min >= 0.3%
  - Отбирает Hard Negative патчи по карте Weathering без дефектов
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.data.indexer import RenderSceneRecord


def _load_mask_indices(mask_path: Path) -> np.ndarray:
    """Читает маску (H, W) или (H, W, C) и возвращает одноканальную карту индексов."""
    arr = np.asarray(Image.open(mask_path))
    if arr.ndim == 3:
        return arr[:, :, 0]
    return arr


def compute_defect_vector_from_mask(
    mask_crop: Optional[np.ndarray],
    pass_cfg: Dict[str, int],
    visibility_threshold: float = 0.003,
) -> List[float]:
    """
    Вычисляет бинарный вектор [rebar_exposure_corrosion, poorly_vibrated_concrete,
    brick_spalling_leschadki, mortar_joint_pustoshovka] по доле пикселей в кропе.
    """
    if mask_crop is None:
        return [0.0, 0.0, 0.0, 0.0]

    total_px = float(mask_crop.size)
    if total_px <= 0:
        return [0.0, 0.0, 0.0, 0.0]

    def _ratio(pid: int) -> float:
        return float(np.sum(mask_crop == pid)) / total_px

    spall_r = _ratio(pass_cfg["concrete_spalling"])
    rebar_r = _ratio(pass_cfg["exposed_rebar_rust"])
    vibrated_r = _ratio(pass_cfg["poorly_vibrated_concrete"])
    leschadki_r = _ratio(pass_cfg["brick_spalling_leschadki"])
    pustoshovka_r = _ratio(pass_cfg["mortar_joint_pustoshovka"])

    y_rebar = 1.0 if (rebar_r >= visibility_threshold and (spall_r >= visibility_threshold or rebar_r >= visibility_threshold)) else 0.0
    y_vibrated = 1.0 if vibrated_r >= visibility_threshold else 0.0
    y_leschadki = 1.0 if leschadki_r >= visibility_threshold else 0.0
    y_pustoshovka = 1.0 if pustoshovka_r >= visibility_threshold else 0.0

    return [y_rebar, y_vibrated, y_leschadki, y_pustoshovka]


def _save_global_view(img: Image.Image, out_path: Path, size: int = 384) -> None:
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (124, 116, 104))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    canvas.save(out_path)


def extract_patches_for_scene(
    record: RenderSceneRecord,
    patches_dir: Path,
    pass_cfg: Dict[str, int],
    patch_size: int = 384,
    visibility_threshold: float = 0.003,
    fallback_defect_vector: Optional[List[float]] = None,
) -> List[Dict[str, object]]:
    """
    Нарезает глобальный вид + локальные патчи из одного high-res рендера.
    Возвращает список строк для manifest.parquet.
    """
    patches_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(record.rgb_path).convert("RGB")
    w, h = img.size

    mask_full = _load_mask_indices(record.mask_path) if record.mask_path else None
    weather_full = (
        np.asarray(Image.open(record.weathering_path).convert("L"))
        if record.weathering_path
        else None
    )

    rows: List[Dict[str, object]] = []
    prefix = f"{record.scene_id}_{record.camera_id}"

    # 1. Глобальный вид
    global_path = patches_dir / f"{prefix}_global.png"
    _save_global_view(img, global_path, size=patch_size)
    if mask_full is not None:
        global_vec = compute_defect_vector_from_mask(mask_full, pass_cfg, visibility_threshold)
    elif fallback_defect_vector is not None:
        global_vec = list(fallback_defect_vector)
    else:
        global_vec = [0.0, 0.0, 0.0, 0.0]
    rows.append(
        {
            "image_path": str(global_path),
            "scene_id": record.scene_id,
            "camera_id": record.camera_id,
            "group_id": record.group_id,
            "patch_kind": "global",
            "component_target": record.component_target,
            "rebar_exposure_corrosion": global_vec[0],
            "poorly_vibrated_concrete": global_vec[1],
            "brick_spalling_leschadki": global_vec[2],
            "mortar_joint_pustoshovka": global_vec[3],
            "is_synthetic": True,
        }
    )

    # 2. Локальные кропы 2x2 с перекрытием 20% (высокое разрешение -> 384x384)
    span = 0.6
    cw, ch = max(1, int(round(w * span))), max(1, int(round(h * span)))
    coords: List[Tuple[int, int, int, int]] = [
        (0, 0, cw, ch),
        (max(0, w - cw), 0, w, ch),
        (0, max(0, h - ch), cw, h),
        (max(0, w - cw), max(0, h - ch), w, h),
    ]

    for idx, (x1, y1, x2, y2) in enumerate(coords, start=1):
        crop_img = img.crop((x1, y1, x2, y2)).resize((patch_size, patch_size), Image.Resampling.BILINEAR)
        crop_path = patches_dir / f"{prefix}_tile_{idx}.png"
        crop_img.save(crop_path)

        mask_crop = mask_full[y1:y2, x1:x2] if mask_full is not None else None
        if mask_crop is not None:
            vec = compute_defect_vector_from_mask(mask_crop, pass_cfg, visibility_threshold)
        elif fallback_defect_vector is not None:
            vec = list(fallback_defect_vector)
        else:
            vec = [0.0, 0.0, 0.0, 0.0]
        weather_mean = (
            float(np.mean(weather_full[y1:y2, x1:x2])) / 255.0
            if weather_full is not None
            else 0.0
        )

        rows.append(
            {
                "image_path": str(crop_path),
                "scene_id": record.scene_id,
                "camera_id": record.camera_id,
                "group_id": record.group_id,
                "patch_kind": f"tile_{idx}",
                "weathering_score": round(weather_mean, 4),
                "component_target": record.component_target,
                "rebar_exposure_corrosion": vec[0],
                "poorly_vibrated_concrete": vec[1],
                "brick_spalling_leschadki": vec[2],
                "mortar_joint_pustoshovka": vec[3],
                "is_synthetic": True,
            }
        )

    return rows
