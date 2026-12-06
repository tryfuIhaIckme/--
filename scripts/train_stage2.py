"""
CLI-скрипт запуска Этапа 2 (Two-Stage Fine-Tuning + LLRD + Anti-Shortcut-Learning).
Поддерживает:
  - --manifest <path/to/manifest.parquet|csv> для обучения на подготовленном датасете
  - --smoke-test для проверки всего обучающего контура на Render_Test/Column_Image.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import (
    DefectPatchDataset,
    PatchSample,
    build_eval_transforms,
    build_train_transforms,
    build_weighted_sampler,
)
from src.models.losses import MultiHeadLoss, compute_pos_weights
from src.models.multihead_net import MultiHeadDefectNet
from src.training.trainer import TwoStageTrainer

DEFECT_NAMES = [
    "rebar_exposure_corrosion",
    "poorly_vibrated_concrete",
    "brick_spalling_leschadki",
    "mortar_joint_pustoshovka",
]


def _samples_from_manifest(manifest_path: Path) -> tuple[List[PatchSample], List[PatchSample], List[PatchSample]]:
    if manifest_path.suffix == ".parquet":
        df = pd.read_parquet(manifest_path)
    else:
        df = pd.read_csv(manifest_path)

    def _to_samples(sub: pd.DataFrame) -> List[PatchSample]:
        items: List[PatchSample] = []
        for _, row in sub.iterrows():
            items.append(
                PatchSample(
                    image_path=str(row["image_path"]),
                    defect_targets=[float(row[c]) for c in DEFECT_NAMES],
                    component_target=int(row["component_target"]),
                    is_synthetic=bool(row.get("is_synthetic", True)),
                    group_id=str(row.get("group_id", "default")),
                )
            )
        return items

    train_s = _to_samples(df[df["split"] == "train"])
    val_synth_s = _to_samples(df[df["split"] == "val_synth"])
    val_canary_s = _to_samples(df[df["split"] == "val_real_canary"])
    return train_s, val_synth_s, val_canary_s


def _build_smoke_samples() -> tuple[List[PatchSample], List[PatchSample], List[PatchSample]]:
    sample_img = str(ROOT_DIR / "Render_Test" / "Column_Image.png")
    train_s = [
        PatchSample(sample_img, [0.0, 1.0, 0.0, 0.0], 2, is_synthetic=True, group_id="smoke_0"),
        PatchSample(sample_img, [1.0, 0.0, 0.0, 0.0], 2, is_synthetic=True, group_id="smoke_1"),
        PatchSample(sample_img, [0.0, 0.0, 0.0, 0.0], 2, is_synthetic=True, group_id="smoke_2"),
        PatchSample(sample_img, [0.0, 0.0, 1.0, 0.0], 3, is_synthetic=True, group_id="smoke_3"),
    ]
    val_synth_s = [
        PatchSample(sample_img, [0.0, 1.0, 0.0, 0.0], 2, is_synthetic=True, group_id="smoke_v0"),
        PatchSample(sample_img, [0.0, 0.0, 0.0, 0.0], 2, is_synthetic=True, group_id="smoke_v1"),
    ]
    val_canary_s = [
        PatchSample(sample_img, [0.0, 1.0, 0.0, 0.0], 2, is_synthetic=False, group_id="smoke_c0"),
        PatchSample(sample_img, [0.0, 0.0, 0.0, 0.0], 2, is_synthetic=False, group_id="smoke_c1"),
    ]
    return train_s, val_synth_s, val_canary_s


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск обучения Этапа 2")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "train_default.yaml")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs" / "stage2_train")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(int(cfg["training"]["seed"]))
    np.random.seed(int(cfg["training"]["seed"]))

    if args.smoke_test:
        train_s, val_synth_s, val_canary_s = _build_smoke_samples()
        cfg["training"]["phase1"]["epochs"] = 1
        cfg["training"]["phase2"]["epochs"] = 2
        cfg["training"]["phase2"]["warmup_epochs"] = 1
        cfg["data"]["batch_size"] = 2
        cfg["data"]["num_workers"] = 0
        cfg["callbacks"]["gradcam_audit_every_n_epochs"] = 2
    elif args.manifest is not None:
        train_s, val_synth_s, val_canary_s = _samples_from_manifest(args.manifest)
    else:
        raise ValueError("Укажите --manifest <путь> или запустите с флагом --smoke-test.")

    input_size = int(cfg["data"]["input_size"])
    mean = tuple(cfg["data"]["mean"])
    std = tuple(cfg["data"]["std"])

    train_ds = DefectPatchDataset(
        samples=train_s,
        transform=build_train_transforms(input_size, mean, std),
        fda_real_paths=[s.image_path for s in val_canary_s] if val_canary_s else None,
        fda_prob=float(cfg["data"]["fda_prob"]),
        fda_beta_limit=float(cfg["data"]["fda_beta_limit"]),
    )
    val_synth_ds = DefectPatchDataset(
        samples=val_synth_s,
        transform=build_eval_transforms(input_size, mean, std),
    )
    val_canary_ds = (
        DefectPatchDataset(
            samples=val_canary_s,
            transform=build_eval_transforms(input_size, mean, std),
        )
        if val_canary_s
        else None
    )

    batch_size = int(cfg["data"]["batch_size"])
    num_workers = int(cfg["data"]["num_workers"])
    sampler = build_weighted_sampler(train_s) if cfg["data"].get("use_weighted_sampler", True) else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_synth_loader = DataLoader(val_synth_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    val_canary_loader = (
        DataLoader(val_canary_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        if val_canary_ds is not None
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = cfg["model"]
    model = MultiHeadDefectNet(
        backbone_name=model_cfg["backbone_name"],
        pretrained=bool(model_cfg["pretrained"]) and not args.no_pretrained,
        num_defects=int(model_cfg["num_defects"]),
        num_components=int(model_cfg["num_components"]),
        drop_rate=float(model_cfg["drop_rate"]),
        drop_path_rate=float(model_cfg["drop_path_rate"]),
    )

    def_targets_arr = np.array([s.defect_targets for s in train_s], dtype=np.float64)
    pos_weight = compute_pos_weights(def_targets_arr, tuple(cfg["loss"]["pos_weight_clip"]))
    criterion = MultiHeadLoss(
        pos_weight=pos_weight,
        component_weight=float(cfg["loss"]["component_weight"]),
        component_label_smoothing=float(cfg["loss"]["component_label_smoothing"]),
    )

    trainer = TwoStageTrainer(
        model=model,
        criterion=criterion,
        cfg=cfg,
        defect_names=DEFECT_NAMES,
        device=device,
        output_dir=args.output_dir,
    )
    audit_paths = [val_canary_s[0].image_path] if val_canary_s else None
    summary = trainer.fit(
        train_loader=train_loader,
        val_synth_loader=val_synth_loader,
        val_canary_loader=val_canary_loader,
        gradcam_audit_paths=audit_paths,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
