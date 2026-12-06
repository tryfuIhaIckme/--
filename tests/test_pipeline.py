"""
Автоматические тесты для проверки Этапов 1, 2 и 3 ML-пайплайна CG-2027.
Запуск: pytest
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.indexer import assign_group_splits, scan_render_directory
from src.data.patch_extractor import compute_defect_vector_from_mask
from src.evaluation.calibrate import evaluate_ood_abstention, run_calibration
from src.evaluation.metrics import compute_classification_metrics, compute_selection_score
from src.inference.tiler import AdaptiveTiler
from src.models.losses import MultiHeadLoss, compute_pos_weights
from src.models.multihead_net import MultiHeadDefectNet, map_prediction_to_category
from src.training.callbacks import CanaryEarlyStopping
from src.training.trainer import configure_phase1_head_warmup, configure_phase2_llrd

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_stage1_indexer_and_splits() -> None:
    render_dir = ROOT_DIR / "Render_Test"
    if not render_dir.exists():
        pytest.skip("Render_Test отсутствует")
    records = scan_render_directory(render_dir)
    assert len(records) >= 1
    assert records[0].rgb_path.exists()

    splits = assign_group_splits(["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10"])
    assert set(splits.values()).issubset({"train", "val_synth", "test_synth"})
    assert len(splits) == 10


def test_stage1_mask_visibility_threshold() -> None:
    pass_cfg = {
        "concrete_spalling": 10,
        "exposed_rebar_rust": 11,
        "poorly_vibrated_concrete": 12,
        "brick_spalling_leschadki": 13,
        "mortar_joint_pustoshovka": 14,
    }
    mask = np.ones((100, 100), dtype=np.uint8)
    # 0.2% < 0.3% порога -> не должно сработать
    mask[:2, :10] = 12
    vec_low = compute_defect_vector_from_mask(mask, pass_cfg, visibility_threshold=0.003)
    assert vec_low == [0.0, 0.0, 0.0, 0.0]

    # 1.0% >= 0.3% -> должно сработать poorly_vibrated_concrete
    mask[:10, :10] = 12
    vec_high = compute_defect_vector_from_mask(mask, pass_cfg, visibility_threshold=0.003)
    assert vec_high == [0.0, 1.0, 0.0, 0.0]


def test_stage2_loss_llrd_and_metrics() -> None:
    model = MultiHeadDefectNet(pretrained=False)
    configure_phase1_head_warmup(model, lr_heads=1e-3)
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.defect_head.parameters())

    llrd_cfg = {"heads": 3e-4, "stage4": 1e-4, "stage3": 5e-5, "stage2": 2.5e-5}
    _, counts = configure_phase2_llrd(model, llrd_cfg)
    assert counts["frozen"] > 0
    assert counts["heads"] > 0

    pos_w = compute_pos_weights(np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=float))
    crit = MultiHeadLoss(pos_weight=pos_w)
    x = torch.randn(2, 3, 384, 384)
    d_l, c_l = model(x)
    loss, _, _ = crit(d_l, c_l, torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]), torch.tensor([2, 3]))
    assert loss.item() > 0.0

    # Проверка метрик на единственном классе (не должно падать)
    m = compute_classification_metrics(
        defect_probs=np.array([[0.8, 0.1, 0.1, 0.1], [0.2, 0.1, 0.9, 0.1]]),
        defect_targets=np.array([[1, 0, 0, 0], [0, 0, 1, 0]]),
        comp_probs=np.array([[0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.7, 0.1]]),
        comp_targets=np.array([2, 2]),
        defect_names=["d0", "d1", "d2", "d3"],
    )
    assert m["macro_f1_defects"] > 0.0
    assert compute_selection_score(0.80, 0.90) == pytest.approx(0.75)

    es = CanaryEarlyStopping(patience=2, shortcut_degradation_epochs=2)
    es.step(0.70, 0.50)
    f2 = es.step(0.65, 0.40)
    assert f2["shortcut_warning"] is False
    f3 = es.step(0.60, 0.30)
    assert f3["shortcut_warning"] is True
    assert f3["should_stop"] is True


def test_stage3_tiler_calibration_and_mapping() -> None:
    img = Image.new("RGB", (2560, 1440), color=(120, 120, 120))
    tiler = AdaptiveTiler()
    batch, boxes = tiler.build_batch(img)
    assert batch.shape == (5, 3, 384, 384)
    assert len(boxes) == 5
    assert boxes[0].kind == "global"

    rng = np.random.default_rng(7)
    comp_t = rng.integers(0, 4, size=80)
    comp_l = rng.normal(0.0, 1.0, size=(80, 4))
    comp_l[np.arange(80), comp_t] += 2.0
    def_t = (rng.random((80, 4)) > 0.7).astype(float)
    def_l = rng.normal(-1.0, 1.0, size=(80, 4)) + def_t * 3.0

    cal = run_calibration(comp_l, comp_t, def_l, def_t)
    assert 0.1 <= cal.T_comp <= 10.0
    assert len(cal.tau) == 4

    ood = evaluate_ood_abstention(np.full((10, 4), [0.8, 0.1, 0.05, 0.05]), np.full((10, 4), 0.25))
    assert ood["ood_rejection_rate"] == 1.0

    assert map_prediction_to_category(
        {"rebar_exposure_corrosion": False, "poorly_vibrated_concrete": False, "brick_spalling_leschadki": False, "mortar_joint_pustoshovka": False},
        "rc_column",
    ) == ["intact_normal"]
