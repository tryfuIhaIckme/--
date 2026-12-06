"""
Измерение Domain Gap между синтетикой и реальными фото (Этап 2):
  1. Линейный доменный классификатор (Domain Classifier Accuracy, ориентир 65-75%)
  2. Расстояние Фреше в пространстве признаков бэкбона (FD_ConvNeXt)
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from scipy.linalg import sqrtm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_backbone_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_samples: int = 500,
) -> np.ndarray:
    """Извлекает векторы признаков (N, D=768) из предпоследнего слоя (backbone)."""
    model.eval()
    embeddings = []
    total = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        feats = model.backbone(images)
        embeddings.append(feats.cpu().numpy())
        total += images.shape[0]
        if total >= max_samples:
            break
    if not embeddings:
        return np.empty((0, 0), dtype=np.float32)
    return np.concatenate(embeddings, axis=0)[:max_samples]


def compute_frechet_distance(emb_real: np.ndarray, emb_synth: np.ndarray) -> float:
    """
    FD = ||mu_r - mu_s||_2^2 + Tr(Sigma_r + Sigma_s - 2 * (Sigma_r @ Sigma_s)^{1/2})
    """
    mu_r = np.mean(emb_real, axis=0)
    mu_s = np.mean(emb_synth, axis=0)
    sigma_r = np.cov(emb_real, rowvar=False) + np.eye(emb_real.shape[1]) * 1e-6
    sigma_s = np.cov(emb_synth, rowvar=False) + np.eye(emb_synth.shape[1]) * 1e-6

    diff = mu_r - mu_s
    covmean = sqrtm(sigma_r @ sigma_s)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fd = float(np.dot(diff, diff) + np.trace(sigma_r + sigma_s - 2.0 * covmean))
    return max(0.0, fd)


def evaluate_domain_gap(emb_real: np.ndarray, emb_synth: np.ndarray) -> Dict[str, float]:
    """
    Оценивает разделимость доменов линейной логистической регрессией и FD.
    """
    x = np.concatenate([emb_synth, emb_real], axis=0)
    y = np.concatenate(
        [np.zeros(len(emb_synth), dtype=np.int64), np.ones(len(emb_real), dtype=np.int64)]
    )
    clf = LogisticRegression(max_iter=1000)
    cv_folds = min(5, len(emb_real), len(emb_synth))
    if cv_folds >= 2:
        acc = float(np.mean(cross_val_score(clf, x, y, cv=cv_folds, scoring="accuracy")))
    else:
        clf.fit(x, y)
        acc = float(clf.score(x, y))

    fd = compute_frechet_distance(emb_real, emb_synth) if len(emb_real) > 1 and len(emb_synth) > 1 else 0.0
    return {
        "domain_classifier_accuracy": round(acc, 4),
        "frechet_distance": round(fd, 4),
    }
