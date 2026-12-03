"""Generate the tiny synthetic dataset in ``demo_data/`` (already committed).

Each image is random noise with a coloured ellipse ("cat", class 1) and a
coloured rectangle ("dog", class 2); the PNG mask holds 0/1/2 per pixel, the
same layout as the real COCO-Animals split in practicum_work/dataset. Nothing
here comes from a real photo. Re-run to regenerate (deterministic seed):

    python practicum_work/make_demo_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent / 'demo_data' / 'base'
SIZE = 64
SPLITS = {'train': 6, 'val': 4}


def make_sample(rng: np.random.Generator) -> tuple[Image.Image, Image.Image]:
    img = Image.fromarray(
        rng.integers(60, 120, (SIZE, SIZE, 3), dtype=np.uint8))
    mask = Image.new('L', (SIZE, SIZE), 0)
    d_img, d_mask = ImageDraw.Draw(img), ImageDraw.Draw(mask)

    x, y = rng.integers(4, SIZE // 2, 2)
    w, h = rng.integers(12, SIZE // 2, 2)
    d_img.ellipse([x, y, x + w, y + h], fill=(230, 160, 40))
    d_mask.ellipse([x, y, x + w, y + h], fill=1)

    x, y = rng.integers(SIZE // 3, SIZE - 16, 2)
    w, h = rng.integers(10, 20, 2)
    d_img.rectangle([x, y, x + w, y + h], fill=(40, 90, 220))
    d_mask.rectangle([x, y, x + w, y + h], fill=2)
    return img, mask


def main() -> None:
    rng = np.random.default_rng(0)
    for split, count in SPLITS.items():
        img_dir = ROOT / 'img' / split
        lbl_dir = ROOT / 'labels' / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            img, mask = make_sample(rng)
            name = f'synthetic_{split}_{i:02d}'
            img.save(img_dir / f'{name}.jpg', quality=95)
            mask.save(lbl_dir / f'{name}.png')
    print(f'Wrote {sum(SPLITS.values())} synthetic samples to {ROOT}')


if __name__ == '__main__':
    main()
