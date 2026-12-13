"""
Индексатор сцен (Этап 1):
Сканирует директорию с рендерами, поддерживает как целевой контракт
  scene_XXX_cam_YYY_{rgb,mask,depth,normals,weathering}.{png,exr}
так и тестовый формат из Render_Test (Column_Image.png, Column_Mask.png, ...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

SCENE_RGB_RE = re.compile(
    r"^(?P<stem>scene_\d+_cam_\d+)_rgb(?:_(?P<frame>\d+))?\.png$",
    re.IGNORECASE,
)
TEST_RGB_RE = re.compile(r"^(?P<prefix>[a-zA-Z0-9]+)_Image\.png$", re.IGNORECASE)

PREFIX_TO_COMPONENT = {
    "slab": 0,
    "beam": 1,
    "column": 2,
    "brick": 3,
    "wall": 3,
}


@dataclass
class RenderSceneRecord:
    scene_id: str
    camera_id: str
    group_id: str
    component_target: int
    rgb_path: Path
    mask_path: Optional[Path] = None
    depth_path: Optional[Path] = None
    normals_path: Optional[Path] = None
    weathering_path: Optional[Path] = None


def _infer_component_from_name(name: str) -> int:
    low = name.lower()
    for key, idx in PREFIX_TO_COMPONENT.items():
        if key in low:
            return idx
    return 2  # fallback: rc_column


def scan_render_directory(root_dir: Path) -> List[RenderSceneRecord]:
    """
    Находит все RGB-рендеры и связывает с ними доступные пассы (mask, depth, normals, weathering).
    """
    records: List[RenderSceneRecord] = []
    for rgb_path in sorted(root_dir.rglob("*.png")):
        fname = rgb_path.name
        parent = rgb_path.parent

        m_scene = SCENE_RGB_RE.match(fname)
        if m_scene:
            stem = m_scene.group("stem")
            frame = m_scene.group("frame")
            parts = stem.split("_")
            scene_id = "_".join(parts[:2])
            cam_id = f"{'_'.join(parts[2:4])}_{frame}" if frame else "_".join(parts[2:4])

            def _opt(suffix: str) -> Optional[Path]:
                p = parent / f"{stem}_{suffix}"
                return p if p.exists() else None

            records.append(
                RenderSceneRecord(
                    scene_id=scene_id,
                    camera_id=cam_id,
                    group_id=scene_id,
                    component_target=_infer_component_from_name(str(rgb_path)),
                    rgb_path=rgb_path,
                    mask_path=_opt("mask.png"),
                    depth_path=_opt("depth.exr"),
                    normals_path=_opt("normals.exr") or _opt("normals.png"),
                    weathering_path=_opt("weathering.png"),
                )
            )
            continue

        m_test = TEST_RGB_RE.match(fname)
        if m_test:
            prefix = m_test.group("prefix")

            def _opt_test(suffix: str) -> Optional[Path]:
                p = parent / f"{prefix}_{suffix}"
                return p if p.exists() else None

            records.append(
                RenderSceneRecord(
                    scene_id=f"test_{prefix.lower()}",
                    camera_id="cam_001",
                    group_id=f"test_{prefix.lower()}",
                    component_target=_infer_component_from_name(prefix),
                    rgb_path=rgb_path,
                    mask_path=_opt_test("Mask.png"),
                    depth_path=_opt_test("Depth.exr"),
                    normals_path=_opt_test("Normals.exr") or _opt_test("Normal_Preview.png"),
                    weathering_path=_opt_test("Weathering.png"),
                )
            )

    return records


def assign_group_splits(
    group_ids: List[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, str]:
    """
    Zero Data Leakage Protocol: разбиение строго по group_id (scene_id),
    чтобы разные ракурсы одной сцены не попадали в train и val/test.
    """
    import numpy as np

    unique_groups = sorted(set(group_ids))
    if len(unique_groups) == 1:
        return {unique_groups[0]: "train"}

    rng = np.random.default_rng(seed)
    shuffled = list(unique_groups)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0

    mapping: Dict[str, str] = {}
    for i, gid in enumerate(shuffled):
        if i < n_train:
            mapping[gid] = "train"
        elif i < n_train + n_val:
            mapping[gid] = "val_synth"
        else:
            mapping[gid] = "test_synth"
    return mapping
