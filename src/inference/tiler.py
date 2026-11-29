"""
Адаптивный мульти-масштабный тайлинг изображений для инференса (Этап 3).
Из одного high-res кадра формируется мини-батч из 5 тензоров (384x384):
  - tile[0]: глобальный кадр с сохранением пропорций (LongestMaxSize + PadIfNeeded)
  - tile[1..4]: сетка 2x2 перекрывающихся локальных кропов (overlap = 20%)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from PIL import Image


@dataclass
class TileBox:
    """Координаты тайла в исходном изображении (x1, y1, x2, y2) и тип."""

    index: int
    kind: str  # "global" | "local"
    x1: int
    y1: int
    x2: int
    y2: int


class AdaptiveTiler:
    def __init__(
        self,
        input_size: int = 384,
        overlap: float = 0.20,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.input_size = input_size
        self.overlap = overlap
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    def _resize_and_pad_global(self, img: Image.Image) -> Image.Image:
        """LongestMaxSize(input_size) + PadIfNeeded(input_size, input_size) с сохранением пропорций."""
        w, h = img.size
        scale = self.input_size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

        pad_color = tuple(int(round(m * 255)) for m in self.mean.flatten())
        canvas = Image.new("RGB", (self.input_size, self.input_size), pad_color)
        offset_x = (self.input_size - new_w) // 2
        offset_y = (self.input_size - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas

    def _compute_2x2_boxes(self, width: int, height: int) -> List[TileBox]:
        """Вычисляет координаты 4 перекрывающихся квадрантов (сетка 2x2)."""
        # При overlap=0.20 каждый тайл покрывает 0.5 + 0.2/2 = 0.6 стороны кадра
        span = 0.5 + self.overlap / 2.0
        tile_w = max(1, int(round(width * span)))
        tile_h = max(1, int(round(height * span)))

        x_starts = [0, max(0, width - tile_w)]
        y_starts = [0, max(0, height - tile_h)]

        boxes: List[TileBox] = []
        idx = 1
        for y1 in y_starts:
            for x1 in x_starts:
                x2 = min(width, x1 + tile_w)
                y2 = min(height, y1 + tile_h)
                boxes.append(TileBox(index=idx, kind="local", x1=x1, y1=y1, x2=x2, y2=y2))
                idx += 1
        return boxes

    def _to_normalized_chw(self, img: Image.Image) -> np.ndarray:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        norm = (arr - self.mean) / self.std
        return np.transpose(norm, (2, 0, 1))  # (3, H, W)

    def build_batch(self, image: Image.Image) -> Tuple[np.ndarray, List[TileBox]]:
        """
        Преобразует входное изображение произвольного разрешения в батч (5, 3, 384, 384).

        Returns:
            batch: np.ndarray формы (5, 3, input_size, input_size), dtype=float32
            boxes: список из 5 TileBox (индекс 0 — глобальный кадр, 1..4 — локальные тайлы)
        """
        rgb_img = image.convert("RGB")
        w, h = rgb_img.size

        global_tile = self._resize_and_pad_global(rgb_img)
        tiles: List[np.ndarray] = [self._to_normalized_chw(global_tile)]
        boxes: List[TileBox] = [TileBox(index=0, kind="global", x1=0, y1=0, x2=w, y2=h)]

        for box in self._compute_2x2_boxes(w, h):
            crop = rgb_img.crop((box.x1, box.y1, box.x2, box.y2))
            crop_resized = crop.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
            tiles.append(self._to_normalized_chw(crop_resized))
            boxes.append(box)

        batch = np.stack(tiles, axis=0).astype(np.float32)
        return batch, boxes
