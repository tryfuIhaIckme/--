"""
Единая точка входа для управления ML-системой CG-2027:
  python manage.py ui                         # Запуск веб-интерфейса Streamlit
  python manage.py prepare --input-dir ...    # Этап 1: подготовка патчей и manifest.parquet
  python manage.py train [--smoke-test]       # Этап 2: обучение Two-Stage + LLRD
  python manage.py export                     # Этап 3: сборка deployment_bundle/
  python manage.py predict <path_to_image>    # Инференс + Grad-CAM для одного фото
  python manage.py test                       # Запуск pytest по всем этапам
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> int:
    return subprocess.call(cmd, cwd=str(ROOT_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Управление ML-системой CG-2027")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ui", help="Запустить веб-интерфейс Streamlit")

    p_prep = sub.add_parser("prepare", help="Этап 1: индексация и нарезка патчей")
    p_prep.add_argument("--input-dir", default="Render_Test")
    p_prep.add_argument("--output-dir", default="outputs/stage1_data")

    p_train = sub.add_parser("train", help="Этап 2: обучение модели")
    p_train.add_argument("--manifest", default="outputs/stage1_data/manifest.parquet")
    p_train.add_argument("--smoke-test", action="store_true")
    p_train.add_argument("--no-pretrained", action="store_true")

    p_exp = sub.add_parser("export", help="Этап 3: экспорт в deployment_bundle/")
    p_exp.add_argument("--checkpoint", default="outputs/stage2_train/best_model_weights.safetensors")

    p_pred = sub.add_parser("predict", help="Инференс и Grad-CAM на одном изображении")
    p_pred.add_argument("image", help="Путь к изображению")
    p_pred.add_argument("--bundle-dir", default="deployment_bundle")
    p_pred.add_argument("--out-dir", default="outputs/cli_predict")

    sub.add_parser("test", help="Запустить автотесты (pytest)")

    args = parser.parse_args()

    if args.command == "ui":
        raise SystemExit(_run([sys.executable, "-m", "streamlit", "run", "app.py"]))

    if args.command == "prepare":
        raise SystemExit(
            _run(
                [
                    sys.executable,
                    "scripts/prepare_data_stage1.py",
                    "--input-dir",
                    args.input_dir,
                    "--output-dir",
                    args.output_dir,
                ]
            )
        )

    if args.command == "train":
        cmd = [sys.executable, "scripts/train_stage2.py"]
        if args.smoke_test:
            cmd.append("--smoke-test")
        else:
            cmd.extend(["--manifest", args.manifest])
        if args.no_pretrained:
            cmd.append("--no-pretrained")
        raise SystemExit(_run(cmd))

    if args.command == "export":
        cmd = [sys.executable, "scripts/export_bundle.py"]
        if Path(args.checkpoint).exists():
            cmd.extend(["--checkpoint", args.checkpoint])
        raise SystemExit(_run(cmd))

    if args.command == "predict":
        sys.path.insert(0, str(ROOT_DIR))
        from src.inference.predictor import DefectPredictor

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        predictor = DefectPredictor(bundle_dir=args.bundle_dir, device="cpu", enable_gradcam=True)
        try:
            result, overlay = predictor.predict(args.image, return_gradcam=True)
        finally:
            predictor.close()

        with (out_dir / "prediction.json").open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        if overlay is not None:
            overlay.save(out_dir / "gradcam_overlay.png")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0)

    if args.command == "test":
        raise SystemExit(_run([sys.executable, "-m", "pytest"]))


if __name__ == "__main__":
    main()
