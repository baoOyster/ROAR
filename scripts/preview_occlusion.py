"""Render an occlusion contact sheet: clean / masked (E1) / Telea (E2) / ROAR.

Uses the frozen deterministic masks (same generator as every experiment) and
the deployed ROAR telea checkpoint, so the sheet shows exactly what the
pipeline sees at test time. Output: artifacts/occlusion_sheet.png
"""

from __future__ import annotations

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

from eartrust.data.manifest import load_split_manifest, resolve_image
from eartrust.data.occlusion import compose, occlusion_mask, telea_prefill
from eartrust.data.transforms import preprocess_image
from eartrust.edge.export_roar import build_modules_from_state, load_roar_components
from eartrust.paths import PROJECT_ROOT, data_root

CELLS = (
    ("rect", 0.10),
    ("rect", 0.30),
    ("rect", 0.50),
    ("blob", 0.30),
    ("band", 0.30),
    ("multi", 0.30),
    ("multi", 0.50),
)
ROWS = ("clean", "masked (E1)", "Telea (E2)", "ROAR restored")
THUMB = 112
SCALE = 2
PAD = 24


def main() -> None:
    root = data_root()
    split = load_split_manifest(PROJECT_ROOT / "manifests/split_vggface_ear.csv")
    test_entries = list(split.entries("test"))

    ckpt = hf_hub_download("baoOyster/eartrust-edgeface-s-ear", "roar_v1_telea.pt")
    components = load_roar_components(ckpt)
    mask_predictor, restorer, _backbone = build_modules_from_state(components)

    cols = 1 + len(CELLS)
    width = PAD + cols * (THUMB * SCALE + PAD)
    height = PAD + len(ROWS) * (THUMB * SCALE + PAD)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    for row, label in enumerate(ROWS):
        y = PAD + row * (THUMB * SCALE + PAD) + THUMB * SCALE // 2
        draw.text((4, y), label, fill="black")

    with torch.inference_mode():
        for col, (occlusion_type, severity) in enumerate(CELLS, start=1):
            entry = test_entries[col % 17 + 3]  # deterministic sample of test split
            path = resolve_image(root, entry.image)
            clean = preprocess_image(path, size=THUMB)  # uint8 HWC

            mask = occlusion_mask(entry.image, occlusion_type, severity, THUMB, THUMB)
            masked = compose(clean, mask, fill_value=0.0)
            telea = telea_prefill(masked, mask)

            tensor = (
                torch.from_numpy(telea.astype(np.float32) / 255.0)
                .permute(2, 0, 1)[None]
                .float()
            )
            logits, _sev = mask_predictor(tensor)
            predicted = torch.sigmoid(logits)
            restored = restorer(tensor, predicted)[0].permute(1, 2, 0).numpy()
            restored = (restored * 255.0).clip(0, 255).astype(np.uint8)

            images = (clean, masked, telea, restored)
            for row, img in enumerate(images):
                thumb = Image.fromarray(img).resize(
                    (THUMB * SCALE, THUMB * SCALE), Image.LANCZOS
                )
                x = PAD + col * (THUMB * SCALE + PAD)
                y = PAD + row * (THUMB * SCALE + PAD)
                sheet.paste(thumb, (x, y))

            label = f"{occlusion_type}_{severity * 100:.0f}"
            draw.text(
                (PAD + col * (THUMB * SCALE + PAD), 4),
                f"{label}  {entry.identity}",
                fill="black",
            )

    out = PROJECT_ROOT / "artifacts/occlusion_sheet.png"
    sheet.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
