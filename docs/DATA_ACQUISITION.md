# Data and models

## Local inference runtime

Install [Ollama 0.40.22](https://github.com/ollama/ollama/releases/tag/v0.40.22)
for the reference release environment. The Python client in `environment.yml`
is a separate dependency; updating it does not update an existing server.
Start a loopback server with the reference context limit:

```bash
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

If a service is already running, configure that service instead of starting
a second listener on its port. In another terminal, run
`ollama pull qwen3.6:35b`. The current public artifact can require a newer
server than a previously cached `latest` tag; do not silently rename a different
artifact to satisfy the command. Record the actual model digest for your run.

The release smoke check used the public `qwen3.6:35b` model manifest
`sha256:a7eb95c53bcf96b4bdd008d0fab4a5dac88047d9c1a7a9ab88ed453423fbd87c`.
This identifies the tested release model, not the historical study artifact.

## Asset layout

```bash
mkdir -p assets/models/classification_adae_weights assets/embeddings datasets work
```

```text
assets/
├── models/
│   ├── dino_vitbase16_pretrain.pth
│   └── classification_adae_weights/
│       └── <configuration>_best_fold<0-4>.pth
└── embeddings/
    └── <corpus>_dermlip_multimodal.npz
```

## CNN weights

Download the trained weights from
[ADAE's official Kaggle dataset](https://www.kaggle.com/boliu0/melanoma-winning-models).
Put the image-only checkpoints directly in
`assets/models/classification_adae_weights/`, preserving their filenames.
TRACE-Mel requires five folds for each of the following 14 configurations:

| Configuration | Input side | Classes |
|---|---:|---:|
| `4c_b5ns_1.5e_640_ext_15ep` | 640 | 4 |
| `9c_b4ns_2e_896_ext_15ep` | 896 | 9 |
| `9c_b4ns_448_ext_15ep-newfold` | 448 | 9 |
| `9c_b4ns_768_640_ext_15ep` | 640 | 9 |
| `9c_b4ns_768_768_ext_15ep` | 768 | 9 |
| `9c_b5ns_1.5e_640_ext_15ep` | 640 | 9 |
| `9c_b5ns_448_ext_15ep-newfold` | 448 | 9 |
| `9c_b6ns_448_ext_15ep-newfold` | 448 | 9 |
| `9c_b6ns_576_ext_15ep_oldfold` | 576 | 9 |
| `9c_b6ns_640_ext_15ep` | 640 | 9 |
| `9c_b7ns_1e_576_ext_15ep_oldfold` | 576 | 9 |
| `9c_b7ns_1e_640_ext_15ep` | 640 | 9 |
| `9c_nest101_2e_640_ext_15ep` | 640 | 9 |
| `9c_se_x101_640_ext_15ep` | 640 | 9 |

Each filename ends in `_best_fold0.pth` through `_best_fold4.pth`. The last two
architectures are ResNeSt101 and SE-ResNeXt101. Inference follows the
[upstream ADAE source](https://github.com/haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution/tree/8250ca417635aba9b1b0f5c2afa25f1f4f0db467).
Only load checkpoints from a trusted source.

## Segmentation weights

```bash
curl -fL https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth \
  -o assets/models/dino_vitbase16_pretrain.pth
```

This is the [DINO ViT-B/16 checkpoint](https://github.com/facebookresearch/dino).
The pipeline loads it locally. For a different location, set
`TRACEM_DINO_BASE_WEIGHTS` to the checkpoint file.

## Retrieval corpus

```bash
python scripts/embed_corpus.py --dataset HAM10K --images datasets/ham10000/images \
  --metadata datasets/ham10000/metadata.csv --out assets/embeddings
```

The metadata CSV requires `image_id,standardized_diagnosis`; use `melanoma` for
melanoma records. Optional columns are `diagnosis_raw,text,age,sex,site`.
Image IDs are unique filename stems. Build one shard per source dataset.
Use cohort labels `SevenPoint`, `PH2` and `DERM12345` for their respective
corpora so evaluation exclusions work.

For a new evaluation, remove exact reference duplicates and held-out overlaps
before embedding. For example, prepare HAM10000 references for a PH2 evaluation:

```bash
python scripts/prepare_retrieval_corpus.py \
  --source HAM10K=datasets/ham10000/images \
  --metadata HAM10K=datasets/ham10000/metadata.csv \
  --exclude-images datasets/ph2/images --out work/ph2_reference
python scripts/embed_corpus.py --dataset HAM10K \
  --images work/ph2_reference/datasets/HAM10K/images \
  --metadata work/ph2_reference/datasets/HAM10K/metadata.csv \
  --pattern '**/*' --out assets/embeddings
```

Repeat `--source` and `--metadata` for additional archives, and `--exclude-images`
for additional held-out folders. The preparation script excludes all exact
decoded-RGB matches to held-out images, even under different IDs or datasets,
then retains the first reference per pixel group in the supplied source order.
It writes filtered metadata and local symlink views, not image copies. Skip
empty source views when embedding and retain the original images. Keep its
manifests, hashes, clinical metadata and views local under `work/`.

This detects exact decoded-pixel duplicates, not near duplicates, and does not
reconstruct the historical study's manual corpus preparation. Build separate
reference assets for each evaluation's held-out images; cohort-label exclusion
alone cannot remove differently named copies in other datasets. Record source
versions and preprocessing decisions locally before running an evaluation.

Embedding uses [DermLIP ViT-B/16](https://huggingface.co/redlessone/DermLIP_ViT-B-16)
for images and [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
for text. Their weights download on first use; cache them before offline use.
Images are encoded locally.

```bash
python scripts/embed_corpus.py --dataset HAM10K \
  --source-jsonl work/ham_embeddings.jsonl --out assets/embeddings
```

Alternatively, convert existing local vectors. Each JSONL record contains
`id`, a 1,024-dimensional `embedding`, and
`metadata.standardized_diagnosis`. Optional `metadata.diagnosis` supplies the
raw diagnosis. Each 512-dimensional image/text half must be normalized.

NPZ shards contain `ids`, `dataset`, `standardized_diagnosis` and
`embeddings` arrays. Optional `diagnosis_raw` and JSON-string `metadata` arrays
preserve neighbor context. No checksum manifest is required.

## Dataset sources

| Dataset | Download |
|---|---|
| Derm7pt / IAD | [SFU](https://derm.cs.sfu.ca/Download.html) |
| PH2 | [University of Porto](https://www.fc.up.pt/addi/ph2%20database.html) |
| DERM12345 | [Harvard Dataverse](https://doi.org/10.7910/DVN/DAXZ7P) |
| HAM10000 | [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) |
| ISIC 2020 | [ISIC Challenge](https://challenge.isic-archive.com/data/#2020) |
| BCN20000 | [Figshare](https://doi.org/10.6084/m9.figshare.24140028) |
| PAD-UFES-20 | [Mendeley Data](https://doi.org/10.17632/zr7vgbcyr2.1) |

Obtain images and annotations under each distributor's terms. Access to a
dataset does not grant permission to redistribute its images, metadata or
derived embeddings. The study's curated selections and clinical annotations
are not included. Keep downloaded inputs and generated results local.
