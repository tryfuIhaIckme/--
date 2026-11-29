"""
Демонстрация и сквозная проверка Этапа 3:
  1. Проверка калибровки (Temperature Scaling, PR-пороги, OOD-оценка).
  2. Экспорт deployment_bundle/ (ONNX + safetensors + inference_config.json).
  3. Инференс DefectPredictor + Grad-CAM на Render_Test/Column_Image.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.export_bundle import export_bundle
from src.evaluation.calibrate import evaluate_ood_abstention, run_calibration
from src.inference.predictor import DefectPredictor


def _calibration_self_check() -> dict:
    rng = np.random.default_rng(42)
    n = 200
    comp_targets = rng.integers(0, 4, size=n)
    comp_logits = rng.normal(0.0, 1.0, size=(n, 4))
    comp_logits[np.arange(n), comp_targets] += 2.5

    def_targets = (rng.random((n, 4)) > 0.7).astype(np.float64)
    def_logits = rng.normal(-1.0, 1.0, size=(n, 4)) + def_targets * 3.0

    cal = run_calibration(comp_logits, comp_targets, def_logits, def_targets)
    ood_logits = rng.normal(0.0, 0.3, size=(50, 4))

    def _softmax(x: np.ndarray) -> np.ndarray:
        s = np.exp(x - np.max(x, axis=1, keepdims=True))
        return s / np.sum(s, axis=1, keepdims=True)

    ood_stats = evaluate_ood_abstention(
        comp_probs_id=_softmax(comp_logits / cal.T_comp),
        comp_probs_ood=_softmax(ood_logits / cal.T_comp),
        tau_ood=0.55,
    )
    return {
        "T_comp": round(cal.T_comp, 4),
        "T_def": round(cal.T_def, 4),
        "tau": [round(v, 4) for v in cal.tau],
        "ece_comp_before": round(cal.ece_comp_before, 4),
        "ece_comp_after": round(cal.ece_comp_after, 4),
        "ece_def_before": round(cal.ece_def_before, 4),
        "ece_def_after": round(cal.ece_def_after, 4),
        "ood_check": ood_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Сквозной тест Этапа 3")
    parser.add_argument(
        "--image",
        type=Path,
        default=ROOT_DIR / "Render_Test" / "Column_Image.png",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=ROOT_DIR / "deployment_bundle",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "outputs" / "stage3_demo",
    )
    parser.add_argument("--pretrained-backbone", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("1/3 Проверка калибровки (Temperature Scaling + PR-пороги + OOD)...")
    cal_report = _calibration_self_check()
    print(json.dumps(cal_report, ensure_ascii=False, indent=2))

    print("2/3 Экспорт deployment_bundle/ (ONNX + safetensors + config)...")
    export_report = export_bundle(
        config_path=ROOT_DIR / "configs" / "inference_default.yaml",
        output_dir=args.bundle_dir,
        pretrained_backbone=args.pretrained_backbone,
        calibration_override={
            "T_comp": cal_report["T_comp"],
            "T_def": cal_report["T_def"],
            "tau": cal_report["tau"],
        },
    )
    print(json.dumps(export_report, ensure_ascii=False, indent=2))

    print(f"3/3 Инференс и Grad-CAM на {args.image}...")
    predictor = DefectPredictor(bundle_dir=args.bundle_dir, device="cpu", enable_gradcam=True)
    try:
        result, overlay = predictor.predict(args.image, return_gradcam=True)
    finally:
        predictor.close()

    pred_path = args.output_dir / "prediction.json"
    with pred_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if overlay is not None:
        overlay_path = args.output_dir / "gradcam_overlay.png"
        overlay.save(overlay_path)
        print(f"Grad-CAM сохранен: {overlay_path}")

    print(f"Результат инференса сохранен: {pred_path}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
