"""
Сборка самодостаточного каталога deployment_bundle/ (Этап 3):
  - model.onnx (динамический батч, opset 17)
  - model_weights.safetensors
  - inference_config.json
С проверкой численной эквивалентности PyTorch vs ONNX и замером латентности.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from safetensors.torch import load_file, save_file

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.multihead_net import MultiHeadDefectNet


def export_bundle(
    config_path: Path,
    output_dir: Path,
    checkpoint_path: Optional[Path] = None,
    pretrained_backbone: bool = False,
    calibration_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    if calibration_override:
        cfg["calibration"].update(calibration_override)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = cfg["model"]
    input_size = int(cfg["preprocessing"]["input_size"])

    model = MultiHeadDefectNet(
        backbone_name=model_cfg["backbone_name"],
        pretrained=pretrained_backbone and checkpoint_path is None,
        num_defects=int(model_cfg["num_defects"]),
        num_components=int(model_cfg["num_components"]),
        drop_rate=0.0,
        drop_path_rate=0.0,
    )

    if checkpoint_path is not None:
        if checkpoint_path.suffix == ".safetensors":
            state_dict = load_file(str(checkpoint_path), device="cpu")
        else:
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
            state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=True)

    model.eval()

    # 1. Сохранение весов safetensors для Grad-CAM
    safetensors_path = output_dir / "model_weights.safetensors"
    save_file(model.state_dict(), str(safetensors_path))

    # 2. Экспорт в ONNX с динамическим размером батча
    onnx_path = output_dir / "model.onnx"
    dummy_input = torch.randn(5, 3, input_size, input_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["defect_logits", "component_logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "defect_logits": {0: "batch_size"},
            "component_logits": {0: "batch_size"},
        },
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # 3. Сохранение inference_config.json
    config_out_path = output_dir / "inference_config.json"
    with config_out_path.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    # 4. Проверка эквивалентности PyTorch vs ONNX Runtime и замер латентности
    with torch.no_grad():
        pt_def, pt_comp = model(dummy_input)
        pt_def_np = pt_def.numpy()
        pt_comp_np = pt_comp.numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_def_np, ort_comp_np = session.run(
        ["defect_logits", "component_logits"],
        {"input": dummy_input.numpy()},
    )

    max_diff_def = float(np.max(np.abs(pt_def_np - ort_def_np)))
    max_diff_comp = float(np.max(np.abs(pt_comp_np - ort_comp_np)))

    # Замер среднего времени прогона батча из 5 тайлов на CPU
    timings_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        session.run(["defect_logits", "component_logits"], {"input": dummy_input.numpy()})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "bundle_dir": str(output_dir),
        "onnx_path": str(onnx_path),
        "safetensors_path": str(safetensors_path),
        "config_path": str(config_out_path),
        "max_abs_diff_defect": max_diff_def,
        "max_abs_diff_component": max_diff_comp,
        "cpu_batch5_latency_ms": round(float(np.mean(timings_ms)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт модели в deployment_bundle/")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "configs" / "inference_default.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "deployment_bundle",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--pretrained-backbone", action="store_true")
    args = parser.parse_args()

    report = export_bundle(
        config_path=args.config,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        pretrained_backbone=args.pretrained_backbone,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
