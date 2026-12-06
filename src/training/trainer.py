"""
Двухфазный контур обучения (Two-Stage Fine-Tuning + LLRD) (Этап 2):
  - Фаза 1 (Head Warmup): бэкбон заморожен, обучаются только головы (lr=1e-3).
  - Фаза 2 (Discriminative Fine-Tuning): stem и stage1 заморожены,
    stage2..4 и головы обучаются с послойным затуханием LLRD + AdamW + CosineAnnealingLR.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_classification_metrics
from src.models.losses import MultiHeadLoss
from src.models.multihead_net import MultiHeadDefectNet
from src.training.callbacks import (
    CanaryEarlyStopping,
    apply_frequency_perturbation,
    save_gradcam_audit_panel,
)


def _is_no_decay(param_name: str, param: torch.Tensor) -> bool:
    return param.ndim <= 1 or param_name.endswith(".bias") or "norm" in param_name.lower()


def configure_phase1_head_warmup(
    model: MultiHeadDefectNet,
    lr_heads: float = 1e-3,
    weight_decay: float = 0.05,
) -> AdamW:
    """Фаза 1: замораживает весь backbone, обучает только defect_head и component_head."""
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.defect_head.parameters():
        p.requires_grad = True
    for p in model.component_head.parameters():
        p.requires_grad = True

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_no_decay(name, param):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return AdamW(
        [
            {"params": decay_params, "lr": lr_heads, "weight_decay": weight_decay},
            {"params": no_decay_params, "lr": lr_heads, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
    )


def configure_phase2_llrd(
    model: MultiHeadDefectNet,
    llrd_cfg: Dict[str, float],
    weight_decay: float = 0.05,
) -> Tuple[AdamW, Dict[str, int]]:
    """
    Фаза 2: stem и stage1 остаются замороженными (lr=0.0).
    Размораживаются stage2, stage3, stage4 и головы с индивидуальными lr.
    """
    for p in model.parameters():
        p.requires_grad = False

    lr_heads = float(llrd_cfg["heads"])
    lr_stage4 = float(llrd_cfg["stage4"])
    lr_stage3 = float(llrd_cfg["stage3"])
    lr_stage2 = float(llrd_cfg["stage2"])

    groups_map: Dict[Tuple[float, float], List[torch.Tensor]] = {}
    layer_counts: Dict[str, int] = {"frozen": 0, "stage2": 0, "stage3": 0, "stage4": 0, "heads": 0}

    for name, param in model.named_parameters():
        # Определяем группу слоя для ConvNeXt / Swin / ResNet
        if name.startswith("defect_head.") or name.startswith("component_head."):
            lr = lr_heads
            bucket = "heads"
        elif "stages.1." in name or "layers.1." in name or "layer2." in name:
            lr = lr_stage2
            bucket = "stage2"
        elif "stages.2." in name or "layers.2." in name or "layer3." in name:
            lr = lr_stage3
            bucket = "stage3"
        elif (
            "stages.3." in name
            or "layers.3." in name
            or "layer4." in name
            or "backbone.norm" in name
            or "backbone.head" in name
        ):
            lr = lr_stage4
            bucket = "stage4"
        else:
            # stem, stages.0 (Stage 1), conv1, layer1 остаются замороженными
            param.requires_grad = False
            layer_counts["frozen"] += 1
            continue

        param.requires_grad = True
        layer_counts[bucket] += 1
        wd = 0.0 if _is_no_decay(name, param) else weight_decay
        groups_map.setdefault((lr, wd), []).append(param)

    param_groups = [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in groups_map.items()
    ]
    optimizer = AdamW(param_groups, betas=(0.9, 0.999))
    return optimizer, layer_counts


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 2,
    min_lr: float = 1e-6,
) -> LambdaLR:
    """Линейный разогрев + CosineAnnealing по эпохам."""
    base_lrs = [group["lr"] for group in optimizer.param_groups]

    def make_lr_lambda(base_lr: float):
        min_ratio = min_lr / max(base_lr, 1e-12)

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(max(1, warmup_epochs))
            progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return min_ratio + (1.0 - min_ratio) * cosine

        return lr_lambda

    return LambdaLR(optimizer, lr_lambda=[make_lr_lambda(lr) for lr in base_lrs])


class TwoStageTrainer:
    def __init__(
        self,
        model: MultiHeadDefectNet,
        criterion: MultiHeadLoss,
        cfg: Dict[str, Any],
        defect_names: Sequence[str],
        device: torch.device,
        output_dir: Path,
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion.to(device)
        self.cfg = cfg
        self.defect_names = list(defect_names)
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        mp = cfg["training"].get("mixed_precision", "no")
        self.use_amp = device.type == "cuda" and mp in ("bf16", "fp16")
        self.amp_dtype = torch.bfloat16 if mp == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and mp == "fp16"))
        self.grad_clip = float(cfg["training"].get("grad_clip_norm", 1.0))

    def _train_one_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        self.model.train()
        total_loss_sum, def_loss_sum, comp_loss_sum = 0.0, 0.0, 0.0
        n_steps = 0

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            def_targets = batch["defect_targets"].to(self.device, non_blocking=True)
            comp_targets = batch["component_target"].to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                def_logits, comp_logits = self.model(images)
                loss, loss_def, loss_comp = self.criterion(def_logits, comp_logits, def_targets, comp_targets)

            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(optimizer)
            self.scaler.update()

            total_loss_sum += float(loss.item())
            def_loss_sum += float(loss_def.item())
            comp_loss_sum += float(loss_comp.item())
            n_steps += 1

        denom = max(1, n_steps)
        return {
            "loss": round(total_loss_sum / denom, 4),
            "loss_defect": round(def_loss_sum / denom, 4),
            "loss_component": round(comp_loss_sum / denom, 4),
        }

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        perturb_freq: bool = False,
    ) -> Dict[str, Any]:
        self.model.eval()
        loss_sum = 0.0
        n_steps = 0
        all_def_probs, all_def_targets = [], []
        all_comp_probs, all_comp_targets = [], []

        for batch in loader:
            images = batch["image"]
            if perturb_freq:
                images = apply_frequency_perturbation(images)
            images = images.to(self.device, non_blocking=True)
            def_targets = batch["defect_targets"].to(self.device, non_blocking=True)
            comp_targets = batch["component_target"].to(self.device, non_blocking=True)

            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                def_logits, comp_logits = self.model(images)
                loss, _, _ = self.criterion(def_logits, comp_logits, def_targets, comp_targets)

            loss_sum += float(loss.item())
            n_steps += 1
            all_def_probs.append(torch.sigmoid(def_logits).cpu().numpy())
            all_def_targets.append(def_targets.cpu().numpy())
            all_comp_probs.append(torch.softmax(comp_logits, dim=-1).cpu().numpy())
            all_comp_targets.append(comp_targets.cpu().numpy())

        def_probs_np = np.concatenate(all_def_probs, axis=0)
        def_targets_np = np.concatenate(all_def_targets, axis=0)
        comp_probs_np = np.concatenate(all_comp_probs, axis=0)
        comp_targets_np = np.concatenate(all_comp_targets, axis=0)

        metrics = compute_classification_metrics(
            defect_probs=def_probs_np,
            defect_targets=def_targets_np,
            comp_probs=comp_probs_np,
            comp_targets=comp_targets_np,
            defect_names=self.defect_names,
        )
        metrics["loss"] = round(loss_sum / max(1, n_steps), 4)
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_synth_loader: DataLoader,
        val_canary_loader: Optional[DataLoader] = None,
        gradcam_audit_paths: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        train_cfg = self.cfg["training"]
        cb_cfg = self.cfg["callbacks"]
        history: List[Dict[str, Any]] = []

        # === ФАЗА 1: Head Warmup ===
        p1_epochs = int(train_cfg["phase1"]["epochs"])
        opt_p1 = configure_phase1_head_warmup(
            self.model,
            lr_heads=float(train_cfg["phase1"]["lr_heads"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )
        for epoch in range(1, p1_epochs + 1):
            tr_stats = self._train_one_epoch(train_loader, opt_p1)
            val_synth_stats = self.evaluate(val_synth_loader)
            val_canary_stats = self.evaluate(val_canary_loader) if val_canary_loader else None

            record = {
                "phase": 1,
                "epoch": epoch,
                "train": tr_stats,
                "val_synth": val_synth_stats,
                "val_canary": val_canary_stats,
            }
            history.append(record)
            print(
                f"[Phase 1 | Epoch {epoch}/{p1_epochs}] "
                f"train_loss={tr_stats['loss']} | "
                f"val_synth_f1={val_synth_stats['macro_f1_defects']}"
                + (
                    f" | canary_f1={val_canary_stats['macro_f1_defects']}"
                    if val_canary_stats
                    else ""
                )
            )

        # === ФАЗА 2: Discriminative Fine-Tuning + LLRD ===
        p2_cfg = train_cfg["phase2"]
        p2_epochs = int(p2_cfg["epochs"])
        opt_p2, layer_counts = configure_phase2_llrd(
            self.model,
            llrd_cfg=p2_cfg["llrd"],
            weight_decay=float(train_cfg["weight_decay"]),
        )
        print(f"LLRD распределение тензоров параметров: {layer_counts}")

        scheduler = build_cosine_warmup_scheduler(
            opt_p2,
            total_epochs=p2_epochs,
            warmup_epochs=int(p2_cfg["warmup_epochs"]),
            min_lr=float(p2_cfg["min_lr"]),
        )
        early_stopper = CanaryEarlyStopping(
            patience=int(cb_cfg["canary_patience"]),
            shortcut_degradation_epochs=int(cb_cfg["shortcut_degradation_epochs"]),
        )
        best_weights_path = self.output_dir / "best_model_weights.safetensors"
        audit_every = int(cb_cfg.get("gradcam_audit_every_n_epochs", 5))

        for epoch in range(1, p2_epochs + 1):
            tr_stats = self._train_one_epoch(train_loader, opt_p2)
            scheduler.step()

            val_synth_stats = self.evaluate(val_synth_loader)
            val_canary_stats = self.evaluate(val_canary_loader) if val_canary_loader else None

            monitor_f1 = (
                val_canary_stats["macro_f1_defects"]
                if val_canary_stats is not None
                else val_synth_stats["macro_f1_defects"]
            )
            es_flags = early_stopper.step(
                canary_macro_f1=float(monitor_f1),
                synth_val_loss=float(val_synth_stats["loss"]),
            )

            if es_flags["is_best"]:
                save_file(self.model.state_dict(), str(best_weights_path))

            if gradcam_audit_paths and audit_every > 0 and (epoch % audit_every == 0):
                save_gradcam_audit_panel(
                    model=self.model,
                    image_paths=gradcam_audit_paths,
                    output_dir=self.output_dir / "gradcam_audit",
                    epoch=epoch,
                    device=self.device,
                )

            record = {
                "phase": 2,
                "epoch": epoch,
                "train": tr_stats,
                "val_synth": val_synth_stats,
                "val_canary": val_canary_stats,
                "early_stopping": es_flags,
            }
            history.append(record)

            print(
                f"[Phase 2 | Epoch {epoch}/{p2_epochs}] "
                f"train_loss={tr_stats['loss']} | "
                f"val_synth_f1={val_synth_stats['macro_f1_defects']}"
                + (
                    f" | canary_f1={val_canary_stats['macro_f1_defects']}"
                    if val_canary_stats
                    else ""
                )
                + (" [BEST]" if es_flags["is_best"] else "")
                + (" [SHORTCUT WARNING]" if es_flags["shortcut_warning"] else "")
            )

            if es_flags["should_stop"]:
                print(f"Early Stopping на эпохе {epoch}: исчерпан patience={early_stopper.patience}.")
                break

        # Финальный Frequency Perturbation Check на val_synth
        clean_synth = self.evaluate(val_synth_loader, perturb_freq=False)
        pert_synth = self.evaluate(val_synth_loader, perturb_freq=True)
        freq_drop = float(clean_synth["macro_f1_defects"] - pert_synth["macro_f1_defects"])

        summary = {
            "best_weights_path": str(best_weights_path),
            "best_monitor_macro_f1": round(early_stopper.best_canary_f1, 4),
            "frequency_perturbation_check": {
                "clean_macro_f1": clean_synth["macro_f1_defects"],
                "perturbed_macro_f1": pert_synth["macro_f1_defects"],
                "drop": round(freq_drop, 4),
                "warning": freq_drop > float(cb_cfg.get("freq_check_max_drop", 0.10)),
            },
            "history": history,
        }
        with (self.output_dir / "training_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary
