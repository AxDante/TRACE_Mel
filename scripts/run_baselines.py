#!/usr/bin/env python3
"""Score published training-free baselines on your own cohort.

    python scripts/run_baselines.py --labels labels.csv --images DIR --out work/baselines

The paper's comparison table mixes two kinds of number: values transcribed from
another paper, and values we measured ourselves by running a published model's
released weights. This script reproduces the second kind. It emits one
predictions file per model in exactly the format `score_predictions.py` reads, so
a baseline and our own arbiter are scored by the same harness on the same labels
rather than compared across two different evaluation scripts.

Why these models: each ships public weights and does melanoma-versus-nevus
zero-shot from text prompts alone, so nothing is trained on your cohort and the
comparison stays training-free. Each prompt below is the template its own authors
published; changing it changes the result, which is the point of pinning it.

    model            weights                                       prompt source
    dermlip          redlessone/DermLIP_ViT-B-16                   dermoscopic
    dermlip_panderm  redlessone/DermLIP_PanDerm-base-w-PubMed-256  dermoscopic
    make             xieji-x/MAKE                                  dermoscopic
    monet            chanwkim/monet                                MONET's own
    clip             openai/clip-vit-large-patch14                 dermoscopic
    biomedclip       microsoft/BiomedCLIP-PubMedBERT_256-...        dermoscopic

Two caveats worth reading before quoting a number:

  * Zero-shot scores are prompt-sensitive. On one 200-image cohort, changing only
    the prompt moved AUROC by 0.31 for one model. A number from this script is a
    faithful evaluation of that prompt, not the model's best achievable score.
  * `dermlip_panderm` needs the authors' own open_clip fork, because its vision
    tower is a CAE/BEiT variant upstream open_clip cannot build:
        git clone --depth 1 https://github.com/SiyuanYan1/Derm1M.git
        export TRACEM_DERM1M_SRC=/path/to/Derm1M/src
    Verified against Derm1M commit 92d8fa9. Every other model works with the
    open_clip in `environment.yml`.

Your cohort stays yours: this reads the label CSV and image directory you point
it at and writes only scores. No images, ids or labels are bundled with this
repository.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracem import paths  # noqa: E402

#: model key -> (checkpoint reference, prompt template, needs the Derm1M fork)
MODELS: dict[str, tuple[str, str, bool]] = {
    "dermlip": ("hf-hub:redlessone/DermLIP_ViT-B-16",
                "This is a dermoscopic image of {}", False),
    "dermlip_panderm": ("hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256",
                        "This is a dermoscopic image of {}", True),
    "make": ("hf-hub:xieji-x/MAKE",
             "This is a dermoscopic image of {}", False),
    "monet": ("hf-transformers:chanwkim/monet",
              "This is skin image of {}", False),
    "clip": ("hf-transformers:openai/clip-vit-large-patch14",
             "This is a dermoscopic image of {}", False),
    "biomedclip": ("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                   "This is a dermoscopic image of {}", False),
}
#: Negative class first; the positive class is what the score reports.
CLASSES = ("nevus", "melanoma")


def device() -> str:
    """Prefer the second CUDA device when two are present.

    On a workstation whose first GPU drives the display, putting inference on
    device 1 avoids competing with the desktop for memory.
    """
    if not torch.cuda.is_available():
        return "cpu"
    return "cuda:1" if torch.cuda.device_count() > 1 else "cuda"


class _HFClipAdapter(torch.nn.Module):
    """Expose a transformers CLIP through the encode_image/encode_text surface.

    MONET and OpenAI CLIP publish transformers checkpoints rather than open_clip
    ones. Adapting them keeps one scoring path for every model instead of two.
    """

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def encode_image(self, pixel_values):
        return self.model.get_image_features(pixel_values=pixel_values)

    def encode_text(self, batch):
        return self.model.get_text_features(**batch)


def load(key: str):
    """Return (model, preprocess, tokenizer) for one baseline."""
    reference, _, needs_fork = MODELS[key]

    if reference.startswith("hf-transformers:"):
        from transformers import AutoModel, AutoProcessor

        repo = reference.split(":", 1)[1]
        processor = AutoProcessor.from_pretrained(repo)
        model = _HFClipAdapter(AutoModel.from_pretrained(repo))

        def preprocess(image):
            return processor(images=image, return_tensors="pt")["pixel_values"][0]

        def tokenizer(texts):
            return processor(text=texts, return_tensors="pt", padding=True)

        return model, preprocess, tokenizer

    if needs_fork:
        fork = os.environ.get("TRACEM_DERM1M_SRC")
        if not fork or not Path(fork).is_dir():
            raise SystemExit(
                f"{key} needs the authors' open_clip fork. Clone "
                "https://github.com/SiyuanYan1/Derm1M and set "
                "TRACEM_DERM1M_SRC to its src/ directory (see this file's "
                "docstring)."
            )
        sys.path.insert(0, fork)
        for module in [m for m in sys.modules if m.startswith("open_clip")]:
            del sys.modules[module]

    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(reference)
    return model, preprocess, open_clip.get_tokenizer(reference)


def read_cohort(labels_csv: Path, images: Path) -> list[tuple[str, Path]]:
    """(image_id, path) for every labelled image that resolves on disk."""
    items: list[tuple[str, Path]] = []
    missing = 0
    with labels_csv.open() as fh:
        for row in csv.DictReader(fh):
            image_id = str(row["image_id"])
            candidates = [images / image_id]
            candidates += [images / f"{image_id}{ext}"
                           for ext in (".jpg", ".jpeg", ".png", ".bmp", ".JPG")]
            hit = next((c for c in candidates if c.is_file()), None)
            if hit is None:
                hit = next(iter(sorted(images.rglob(f"{image_id}.*"))), None)
            if hit is None:
                missing += 1
                continue
            items.append((image_id, hit))
    if missing:
        print(f"  {missing} labelled ids had no image under {images}", file=sys.stderr)
    return items


@torch.no_grad()
def score(model, preprocess, tokenizer, items, template, dev, batch=32) -> list[float]:
    """P(melanoma) per image, from a softmax over the two class prompts.

    AUROC is invariant to the softmax temperature, so the score is used for
    ranking; the operating point comes from the scorer, not from here.
    """
    tokens = tokenizer([template.format(name) for name in CLASSES])
    tokens = ({k: v.to(dev) for k, v in tokens.items()}
              if isinstance(tokens, dict) else tokens.to(dev))
    text = model.encode_text(tokens)
    text = text / text.norm(dim=-1, keepdim=True)

    out: list[float] = []
    for start in range(0, len(items), batch):
        chunk = items[start:start + batch]
        pixels = torch.stack([preprocess(Image.open(p).convert("RGB"))
                              for _, p in chunk]).to(dev)
        feats = model.encode_image(pixels)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        probs = (100.0 * feats @ text.T).softmax(dim=-1)
        out.extend(probs[:, 1].float().cpu().tolist())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True,
                    help="CSV with image_id,melanoma (0/1), as score_predictions.py reads")
    ap.add_argument("--images", type=Path, required=True,
                    help="directory holding the images named by image_id")
    ap.add_argument("--out", type=Path, default=paths.WORK / "baselines",
                    help="directory for one <model>.jsonl per baseline")
    ap.add_argument('--models', nargs='*', default=sorted(MODELS), choices=sorted(MODELS), help='Baseline models to evaluate (default: all listed models)')
    args = ap.parse_args()

    items = read_cohort(args.labels, args.images)
    if not items:
        raise SystemExit("no labelled image resolved; check --images and image_id")
    args.out.mkdir(parents=True, exist_ok=True)
    dev = device()
    print(f"{len(items)} images | device {dev}")

    for key in args.models:
        reference, template, _ = MODELS[key]
        print(f"\n{key}  ({reference})")
        model, preprocess, tokenizer = load(key)
        model = model.to(dev).eval()
        scores = score(model, preprocess, tokenizer, items, template, dev)
        target = args.out / f"{key}.jsonl"
        with target.open("w") as fh:
            for (image_id, _), value in zip(items, scores):
                fh.write(json.dumps({"image_id": image_id,
                                     "melanoma_score": value}) + "\n")
        print(f"  wrote {target}  (mean score {np.mean(scores):.3f})")
        print(f"  score it: python scripts/score_predictions.py "
              f"--predictions {target} --labels {args.labels}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
