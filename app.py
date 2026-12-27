"""
Интерактивный веб-интерфейс диагностики, подготовки данных, обучения и тестирования
ML-системы классификации повреждений строительных конструкций (CG-2027).

Запуск:
    streamlit run app.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference.predictor import DefectPredictor
from src.inference.tiler import AdaptiveTiler

st.set_page_config(
    page_title="CG-2027 · Детекция повреждений конструкций",
    page_icon="🏗️",
    layout="wide",
)

DEFECT_LABELS_RU = {
    "rebar_exposure_corrosion": "Разрушение защитного слоя (и/или оголение арматуры)",
    "poorly_vibrated_concrete": "Раковины / непровибрированный бетон",
    "brick_spalling_leschadki": "Разрушение кирпича лещадками",
    "mortar_joint_pustoshovka": "Пустошовка кирпичной кладки",
}

COMPONENT_LABELS_RU = {
    "rc_slab": "ЖБ плита покрытия",
    "rc_beam": "ЖБ балка",
    "rc_column": "ЖБ колонна",
    "brick_wall": "Кирпичная стена",
}


@st.cache_resource
def load_predictor(
    bundle_dir: str,
    device: str,
    enable_gradcam: bool,
    bundle_mtime: float = 0.0,
) -> DefectPredictor:
    _ = bundle_mtime
    return DefectPredictor(bundle_dir=bundle_dir, device=device, enable_gradcam=enable_gradcam)


def _draw_tile_grid_preview(image: Image.Image, per_tile_info: List[Dict[str, Any]], winning_tile: int | None) -> Image.Image:
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    colors = ["#00B4D8", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]
    for item in per_tile_info:
        idx = item["tile_index"]
        if idx == 0:
            continue
        x1, y1, x2, y2 = item["box"]
        width = 8 if idx == winning_tile else 3
        color = "#FF0033" if idx == winning_tile else colors[idx % len(colors)]
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=color, width=width)
    return vis


def _run_subprocess(cmd: List[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True)
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, output.strip()


def render_sidebar() -> tuple[Path, str, bool]:
    st.sidebar.title("⚙️ Параметры модели")
    bundle_dir = Path(
        st.sidebar.text_input("Каталог deployment_bundle", value=str(ROOT_DIR / "deployment_bundle"))
    )
    device = st.sidebar.selectbox("Устройство инференса", options=["cpu", "cuda"], index=0)
    enable_gradcam = st.sidebar.checkbox("Генерировать Grad-CAM heatmap", value=True)

    onnx_ok = (bundle_dir / "model.onnx").exists()
    cfg_ok = (bundle_dir / "inference_config.json").exists()
    weights_ok = (bundle_dir / "model_weights.safetensors").exists()

    if onnx_ok and cfg_ok:
        st.sidebar.success("Bundle готов к работе")
        with (bundle_dir / "inference_config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        cal = cfg["calibration"]
        st.sidebar.caption(
            f"**Backbone:** `{cfg['model']['backbone_name']}`\n\n"
            f"**T_comp / T_def:** `{cal['T_comp']}` / `{cal['T_def']}`\n\n"
            f"**Пороги τ:** `{cal['tau']}`\n\n"
            f"**OOD порог:** `{cal['tau_ood']}` | **Grad-CAM веса:** `{'OK' if weights_ok else 'Нет'}`"
        )
    else:
        st.sidebar.warning("Bundle не найден. Соберите его во вкладке «Обучение и тесты» или кнопкой ниже.")
        if st.sidebar.button("Собрать базовый bundle сейчас"):
            with st.spinner("Экспорт deployment_bundle/..."):
                code, out = _run_subprocess([sys.executable, "scripts/export_bundle.py"])
                if code == 0:
                    st.sidebar.success("Bundle успешно собран!")
                    st.rerun()
                else:
                    st.sidebar.error(f"Ошибка экспорта:\n{out}")

    return bundle_dir, device, enable_gradcam


def tab_inference(bundle_dir: Path, device: str, enable_gradcam: bool) -> None:
    st.header("🔍 Диагностика конструкции и визуализация расчёта")

    col_up, col_demo = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader("Загрузите фотографию конструкции (PNG, JPG)", type=["png", "jpg", "jpeg"])
    with col_demo:
        st.write("")
        st.write("")
        use_demo = st.button("Использовать Render_Test", use_container_width=True)

    if use_demo:
        st.session_state["demo_image_path"] = str(ROOT_DIR / "Render_Test" / "Column_Image.png")
    if uploaded is not None:
        st.session_state.pop("demo_image_path", None)

    image: Image.Image | None = None
    image_name = "uploaded.png"
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        image_name = uploaded.name
    elif "demo_image_path" in st.session_state:
        demo_p = Path(st.session_state["demo_image_path"])
        if demo_p.exists():
            image = Image.open(demo_p).convert("RGB")
            image_name = demo_p.name

    if image is None:
        st.info("Загрузите фото или нажмите «Использовать Render_Test», чтобы увидеть пошаговый просчёт модели и карту Grad-CAM.")
        return

    onnx_file = bundle_dir / "model.onnx"
    if not onnx_file.exists():
        st.error("Сначала соберите `deployment_bundle/` (кнопка в боковой панели или во вкладке «Обучение и тесты»).")
        return

    predictor = load_predictor(
        str(bundle_dir),
        device,
        enable_gradcam,
        bundle_mtime=onnx_file.stat().st_mtime,
    )
    t0 = time.perf_counter()
    result, overlay = predictor.predict(image, return_gradcam=enable_gradcam)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # --- Блок 1: Вердикт ---
    unc = result["uncertainty"]
    comp = result["component"]
    defs = result["defects"]

    if unc["is_ood"]:
        st.error(f"⚠️ **OOD / Неизвестный объект:** {unc['warning']}")
    elif defs["is_intact_normal"]:
        st.success("✅ **Повреждений не обнаружено (`intact_normal`)**")
    else:
        st.warning("🚨 **Обнаружены потенциальные дефекты конструкции**")

    if unc["low_confidence"] and not unc["is_ood"]:
        st.info(f"ℹ️ {unc['warning']} (пограничные классы: {', '.join(unc['gray_zone_defects'])})")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Конструкция", COMPONENT_LABELS_RU.get(comp["label"], comp["label"]), f"{comp['confidence']*100:.1f}%")
    active_cnt = sum(1 for v in defs["flags"].values() if v)
    m2.metric("Активных дефектов", f"{active_cnt} / 4")
    m3.metric("Время расчёта", f"{elapsed_ms:.1f} мс")
    m4.metric("Размер входного фото", f"{image.size[0]}×{image.size[1]}")

    st.markdown("**Итоговые категории:** " + ", ".join(f"`{c}`" for c in result["mapped_categories"]))

    # --- Блок 2: Визуальное сравнение Исходник vs Grad-CAM ---
    st.subheader("1. Визуализация внимания модели (Grad-CAM)")
    c_orig, c_cam = st.columns(2)
    with c_orig:
        win_tile = result["gradcam"]["winning_tile_index"] if result.get("gradcam") else None
        grid_vis = _draw_tile_grid_preview(image, defs["per_tile_probabilities"], win_tile)
        st.image(grid_vis, caption="Исходное фото + сетка тайлов 2×2 (красный — сработавший тайл)", use_container_width=True)
    with c_cam:
        if overlay is not None:
            ginfo = result["gradcam"]
            cap = (
                f"Grad-CAM для «{DEFECT_LABELS_RU.get(ginfo['target_defect'], ginfo['target_defect'])}» "
                f"(тайл #{ginfo['winning_tile_index']} · {ginfo['winning_tile_kind']})"
            )
            st.image(overlay, caption=cap, use_container_width=True)
        else:
            st.info("Карта Grad-CAM не сформирована (OOD-кадр или отключён Grad-CAM).")

    # Кнопка сохранения спорного кадра в пул доразметки
    if st.button("💾 Сохранить кадр в пул доразметки (outputs/review_pool)"):
        pool_dir = ROOT_DIR / "outputs" / "review_pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(image_name).stem
        image.save(pool_dir / f"{ts}_{stem}.png")
        with (pool_dir / f"{ts}_{stem}.json").open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        st.success(f"Сохранено в {pool_dir}")

    # --- Блок 3: Как модель просчитывает под капотом ---
    st.subheader("2. Как модель просчитала кадр (пошагово)")
    with st.expander("Шаг 1. Нарезка на 5 тайлов (1 глобальный + 2×2 локальных 384×384)", expanded=True):
        tiler = AdaptiveTiler()
        _, boxes = tiler.build_batch(image)
        cols = st.columns(5)
        for idx, box in enumerate(boxes):
            crop = image.crop((box.x1, box.y1, box.x2, box.y2))
            cols[idx].image(
                crop,
                caption=f"Tile {idx} ({box.kind})\n[{box.x1}:{box.x2}, {box.y1}:{box.y2}]",
                use_container_width=True,
            )

    with st.expander("Шаг 2. Вероятности по тайлам и агрегация max", expanded=True):
        rows = []
        for item in defs["per_tile_probabilities"]:
            row = {"Тайл": f"Tile {item['tile_index']} ({item['tile_kind']})"}
            for k, v in item["probabilities"].items():
                row[DEFECT_LABELS_RU.get(k, k)] = v
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        col_d, col_c = st.columns(2)
        with col_d:
            st.markdown("**Итоговая агрегация дефектов (max по 5 тайлам):**")
            df_agg = pd.DataFrame(
                [
                    {
                        "Дефект": DEFECT_LABELS_RU.get(k, k),
                        "Вероятность": defs["probabilities"][k],
                        "Сработал (≥ τ)": "✅" if defs["flags"][k] else "—",
                        "Лучший тайл": f"Tile {defs['winning_tiles'][k]}",
                    }
                    for k in defs["probabilities"]
                ]
            )
            st.dataframe(df_agg, use_container_width=True, hide_index=True)
        with col_c:
            st.markdown("**Тип конструкции (Global Tile 0, Softmax):**")
            df_comp = pd.DataFrame(
                [
                    {
                        "Конструкция": COMPONENT_LABELS_RU.get(k, k),
                        "Вероятность": v,
                    }
                    for k, v in comp["probabilities"].items()
                ]
            )
            st.bar_chart(df_comp.set_index("Конструкция"))

    with st.expander("Шаг 3. Сырой JSON-ответ модели"):
        st.json(result)


def tab_data_prep() -> None:
    st.header("📦 Подготовка данных под обучение (Этап 1)")
    input_dir = st.text_input("Папка с рендерами (формат Render_Test или scene_XXX_cam_YYY_*)", value=str(ROOT_DIR / "Render_Test"))
    output_dir = st.text_input("Папка вывода датасета", value=str(ROOT_DIR / "outputs" / "stage1_data"))

    if st.button("🚀 Индексировать и нарезать патчи 384×384", type="primary"):
        with st.spinner("Выполняется Stage 1 (индексация + нарезка патчей + расчёт масок)..."):
            code, out = _run_subprocess(
                [sys.executable, "scripts/prepare_data_stage1.py", "--input-dir", input_dir, "--output-dir", output_dir]
            )
        if code == 0:
            st.success("Подготовка данных завершена!")
            st.code(out, language="json")
        else:
            st.error("Ошибка подготовки данных:")
            st.code(out)

    manifest_path = Path(output_dir) / "manifest.parquet"
    if manifest_path.exists():
        st.subheader("Текущий manifest.parquet")
        df = pd.read_parquet(manifest_path)
        st.write(f"Всего записей: **{len(df)}** | Сплиты: `{df['split'].value_counts().to_dict()}`")
        st.dataframe(df.head(20), use_container_width=True)

        preview_cols = st.columns(5)
        for i, (_, row) in enumerate(df.head(5).iterrows()):
            p = Path(row["image_path"])
            if p.exists():
                preview_cols[i].image(str(p), caption=f"{row['patch_kind']} ({row['split']})", use_container_width=True)


def tab_train_and_test() -> None:
    st.header("🧠 Обучение, экспорт и автотесты (Этапы 2 и 3)")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Обучение (Этап 2)")
        manifest_input = st.text_input("Путь к manifest.parquet", value=str(ROOT_DIR / "outputs" / "stage1_data" / "manifest.parquet"))
        smoke_mode = st.checkbox("Быстрый smoke-test (1+2 эпохи)", value=True)
        no_pretrained = st.checkbox("Без скачивания ImageNet-22K (--no-pretrained)", value=True)
        if st.button("▶️ Запустить обучение", use_container_width=True):
            cmd = [sys.executable, "scripts/train_stage2.py"]
            if smoke_mode:
                cmd.append("--smoke-test")
            else:
                cmd.extend(["--manifest", manifest_input])
            if no_pretrained:
                cmd.append("--no-pretrained")
            with st.spinner("Идёт обучение модели..."):
                code, out = _run_subprocess(cmd)
            if code == 0:
                st.success("Обучение завершено!")
                st.code(out)
            else:
                st.error("Ошибка обучения:")
                st.code(out)

    with c2:
        st.subheader("Экспорт Bundle (Этап 3)")
        ckpt_path = st.text_input("Чекпоинт весов", value=str(ROOT_DIR / "outputs" / "stage2_train" / "best_model_weights.safetensors"))
        if st.button("📦 Экспортировать в deployment_bundle/", use_container_width=True):
            cmd = [sys.executable, "scripts/export_bundle.py"]
            if Path(ckpt_path).exists():
                cmd.extend(["--checkpoint", ckpt_path])
            with st.spinner("Экспорт ONNX + safetensors..."):
                code, out = _run_subprocess(cmd)
            if code == 0:
                st.success("Экспорт выполнен!")
                st.code(out, language="json")
                st.cache_resource.clear()
            else:
                st.error("Ошибка экспорта:")
                st.code(out)

    with c3:
        st.subheader("Автотесты (pytest)")
        st.write("Проверка всех модулей Этапов 1, 2 и 3 одной кнопкой.")
        if st.button("🧪 Запустить pytest", use_container_width=True):
            with st.spinner("Запуск тестов..."):
                code, out = _run_subprocess([sys.executable, "-m", "pytest"])
            if code == 0:
                st.success("Все тесты пройдены!")
            else:
                st.error("Есть падения тестов:")
            st.code(out)

    summary_path = ROOT_DIR / "outputs" / "stage2_train" / "training_summary.json"
    if summary_path.exists():
        st.subheader("Отчёт последнего обучения (`training_summary.json`)")
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        st.json({k: v for k, v in summary.items() if k != "history"})


def main() -> None:
    st.title("🏗️ CG-2027 · Диагностика и обучение ML-модели дефектов")
    bundle_dir, device, enable_gradcam = render_sidebar()

    t1, t2, t3 = st.tabs([
        "🔍 Инференс и Grad-CAM",
        "📦 Подготовка данных (Этап 1)",
        "🧠 Обучение и тесты (Этапы 2–3)",
    ])
    with t1:
        tab_inference(bundle_dir, device, enable_gradcam)
    with t2:
        tab_data_prep()
    with t3:
        tab_train_and_test()


if __name__ == "__main__":
    main()
