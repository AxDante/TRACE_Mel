# TRACE-Mel

TRACE-Mel combines visual findings, ABCD measurements, similar diagnosed cases
and a CNN score. A text-only language model reads this evidence and returns a
melanoma probability and assessment.

<picture>
  <source media="(max-width: 900px)" srcset="docs/images/pipeline-mobile.png">
  <img src="docs/images/pipeline.png" width="1280" alt="A synthetic dermoscopy-style image feeds VLM, ABCD, retrieval and CNN channels. Their text evidence is combined into a bundle for a text-only arbiter, which returns a melanoma score and assessment.">
</picture>

- **Input:** dermoscopic images; optional age, sex, site and diameter metadata.
- **Output:** channel evidence, an assembled bundle and arbiter predictions.

## Setup

```bash
conda env create -f environment.yml
conda activate tracem
```

Use Linux with Conda. A CUDA GPU is recommended; the local language model used
in the study fits on a 24 GB GPU. Python image channels also support CPU.

Use [Ollama 0.40.22](https://github.com/ollama/ollama/releases/tag/v0.40.22) for
the reference runtime, with a 16,384-token context configured as described in
[local inference setup](docs/DATA_ACQUISITION.md#local-inference-runtime).
Older servers may reject the current public model with HTTP 412. Then download:

```bash
ollama pull qwen3.6:35b
```

Place the [CNN weights, DINO checkpoint and retrieval embeddings](docs/DATA_ACQUISITION.md)
under `assets/`. The guide includes download links and commands to build your
own retrieval corpus. Example image sources include
[PH2](https://www.fc.up.pt/addi/ph2%20database.html) and
[DERM12345](https://doi.org/10.7910/DVN/DAXZ7P).

## Usage

```bash
python scripts/run_pipeline.py --images datasets/images --out work/example --cohort ph2
```

Run all four channels and the local arbiter. Use a fresh output directory for
each run. Images must have unique filename stems; `--cohort` selects the
reference profile and excludes that dataset from retrieval.

```bash
python scripts/run_pipeline.py --images datasets/images --out work/with_metadata \
  --cohort iad --metadata datasets/metadata.csv
```

The optional CSV has `image_id,age,sex,site,diameter_mm` columns. Use the filename
without its extension as `image_id`; leave unavailable values blank.

```bash
python scripts/score_predictions.py --predictions work/example/predictions.jsonl \
  --labels datasets/labels.csv --operating-point youden --json work/example/metrics.json
```

Evaluate predictions using a CSV with `image_id,melanoma` columns (`0` or `1`).
Run `python scripts/run_pipeline.py --help` for model, host, device and subset
options. Individual channel scripts are also available under `scripts/`.

## Output structure

```text
work/example/
├── cnn.jsonl
├── abcd/                 # measurements and segmentation artifacts
├── retrieval.jsonl
├── vlm.jsonl
├── bundle.jsonl
└── predictions.jsonl
```

## Documentation

| Guide | Contents |
|---|---|
| [Data and models](docs/DATA_ACQUISITION.md) | Downloads, checkpoint layout and retrieval corpus setup |
| [Pipeline](docs/ARCHITECTURE.md) | Evidence formats, channel settings and arbiter profiles |
| [Evaluation](docs/MANUSCRIPT_REPRODUCTION.md) | Scoring, common-set comparison and ablation analysis |
| [Third-party notices](THIRD_PARTY_NOTICES.md) | Upstream attribution and license terms |

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation

Please cite the [TRACE-Mel paper](https://arxiv.org/abs/2612.11371) when using this
software in research. Citation metadata is also provided in [CITATION.cff](CITATION.cff).

```bibtex
@misc{ku2026tracemel,
  title={TRACE-Mel: a training-free multi-evidence AI framework for explainable and auditable melanoma assessment},
  author={Ping-Cheng Ku and Wei-Lun Huang and Giuseppe Argenziano and Davood Tashayyod and Mehran Armand},
  year={2026},
  eprint={2612.11371},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.11371}
}
```
