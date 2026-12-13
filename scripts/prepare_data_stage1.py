"""
CLI-скрипт Этапа 1: индексация рендеров (включая Render_Test и render_v02),
нарезка патчей 384x384, автоматический расчет мульти-лейбл разметки и сохранение manifest.parquet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.indexer import RenderSceneRecord, assign_group_splits, scan_render_directory
from src.data.patch_extractor import extract_patches_for_scene


def _resolve_folder_label(
    rec: RenderSceneRecord,
    folder_labels: Dict[str, Dict[str, object]],
) -> Optional[List[float]]:
    if not folder_labels:
        return None
    parent_name = rec.rgb_path.parent.name
    if parent_name in folder_labels:
        cfg = folder_labels[parent_name]
        rec.component_target = int(cfg["component_target"])
        return [float(x) for x in cfg["defect_vector"]]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка датасета (Этап 1)")
    parser.add_argument("--input-dir", type=Path, default=ROOT_DIR / "Render_Test")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "stage1_data")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "data_contract.yaml")
    parser.add_argument("--labels-config", type=Path, default=None)
    parser.add_argument("--max-per-folder", type=int, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    folder_labels: Dict[str, Dict[str, object]] = {}
    if args.labels_config is not None and args.labels_config.exists():
        with args.labels_config.open("r", encoding="utf-8") as f:
            folder_labels = yaml.safe_load(f).get("folders", {})

    records = scan_render_directory(args.input_dir)
    if not records:
        raise FileNotFoundError(f"В каталоге {args.input_dir} не найдены RGB-рендеры.")

    if args.max_per_folder is not None:
        by_folder: Dict[str, List[RenderSceneRecord]] = {}
        for r in records:
            by_folder.setdefault(r.rgb_path.parent.name, []).append(r)
        limited: List[RenderSceneRecord] = []
        for items in by_folder.values():
            limited.extend(items[: args.max_per_folder])
        records = limited

    # Если уникальных scene_id меньше 4 (например, все кадры одной папки имеют scene_001),
    # группируем для сплита на уровне (scene_id, camera_id), чтобы каждый класс попал в train и val.
    unique_scenes = {r.scene_id for r in records}
    if len(unique_scenes) < 4 and len(records) >= 4:
        for r in records:
            r.group_id = f"{r.scene_id}_{r.camera_id}"

    splits_cfg = cfg["extraction"]["splits"]
    group_map = assign_group_splits(
        [r.group_id for r in records],
        train_ratio=float(splits_cfg["train"]),
        val_ratio=float(splits_cfg["val_synth"]),
    )

    patches_dir = args.output_dir / "patches"
    all_rows = []
    for rec in records:
        fallback_vec = _resolve_folder_label(rec, folder_labels)
        rows = extract_patches_for_scene(
            record=rec,
            patches_dir=patches_dir,
            pass_cfg=cfg["mask_pass_index"],
            patch_size=int(cfg["extraction"]["patch_output_size"]),
            visibility_threshold=float(cfg["extraction"]["visibility_threshold"]),
            fallback_defect_vector=fallback_vec,
        )
        for row in rows:
            row["split"] = group_map[rec.group_id]
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    if "val_synth" not in set(df["split"]):
        df_val = df.copy()
        df_val["split"] = "val_synth"
        df = pd.concat([df, df_val], ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.output_dir / "manifest.parquet"
    csv_path = args.output_dir / "manifest.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    print(
        json.dumps(
            {
                "scenes_found": len(records),
                "patches_generated": len(all_rows),
                "manifest_parquet": str(parquet_path),
                "splits": df["split"].value_counts().to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
