# Pipeline

## Evidence flow

`run_pipeline.py` runs CNN, segmentation/ABCD, retrieval and VLM extraction,
assembles their records by `image_id`, then calls a text-only Ollama arbiter.
Image IDs are filename stems and must be unique across the input directory.
Each individual script has `--help` and can run separately.

| Channel | Bundle field | Evidence |
|---|---|---|
| VLM | `vlm_record` | Nested visual/seven-point findings, ABCD impression and risk estimate |
| Segmentation/ABCD | `cutseg_abcd.abcd` | A/B/C/D, TDS and diameter source |
| Retrieval | `retrieval` | Diagnosis counts, melanoma-neighbor fraction and ranked cases |
| CNN | `classification.final_predictions.melanoma` | Continuous ensemble melanoma probability |

The bundler records channel status and errors separately from usable evidence.
The arbiter requires every channel named by its variant; missing or failed
channels cannot silently turn a full run into a smaller subset.

## Channel settings

- **VLM:** the preserved unfilled template is
  `config/prompts/iad_vlm_v2_snapshot.txt`. Default Ollama model:
  `qwen3.6:35b`; temperature 0.1, top-p 0.9, generation limit 8,192 tokens,
  thinking disabled. Override the model, local host or template through CLI
  options. No unrelated Ollama model is evicted.
- **CNN:** 14 ADAE image-only configurations, five folds each. Resize and
  ImageNet normalization follow the upstream implementation. Eight dihedral
  views contribute softmax probabilities; the result is the arithmetic mean
  of all melanoma marginals. All 70 checkpoints are required. The complete
  names, sizes and class indices are in
  `tracem/pipeline/components/classification/classifier.py`.
- **ABCD:** CutSeg uses local DINO ViT-B/16 weights. The fixed pilot-calibrated
  asymmetry mapping is the default. Optional CSV diameter uses
  `clip(1 + 4*d/20, 1, 5)`; otherwise the mask/Feret proxy uses
  `1 + 4*clip(d_mask/6, 0, 1)`. Outputs distinguish provided and estimated
  diameters. Component errors invalidate the channel instead of becoming zero
  scores. Scale and artifact options are listed in `run_abcd.py --help`.
- **Retrieval:** DermLIP image and BiomedCLIP text vectors are separately
  normalized and concatenated. Query weighting is 0.7 image / 0.3 text.
  The direct score is the unweighted melanoma fraction among up to 25 returned
  cases. Missing metadata uses the engine's fixed unknown representation.
  The arbiter sees aggregate counts plus five closest neighbors with available
  diagnosis, dataset and metadata fields.

## Arbiter profiles

| `--cohort` | Excluded retrieval corpus | CNN reference anchors |
|---|---|---|
| `iad` | SevenPoint | PH2 and DERM12345 |
| `ph2` | PH2 | DERM12345 |
| `derm12345` | DERM12345 | PH2 |

Profiles preserve the study's reference wording. Select the profile appropriate
to your evaluation; corpus names in your shards must match these labels.

Use `run_arbiter.py --help` to list the 15 nonempty variants. Names concatenate
channels in the order `vlm`, `cutseg_abcd`, `retrieval`, `cnn`; the default is
`vlm_cutseg_abcd_retrieval_cnn`.

The arbiter uses temperature 0, 8,192 output tokens and no thinking. It returns
five diagnoses, a melanoma-family probability, management, evidence summary,
reasoning and discordance notes. Quantitative scoring uses the explicit
probability, falling back to the melanoma differential sum only when absent.
One format repair is allowed; still-invalid responses have error status and
no usable score. Inference endpoints are restricted to loopback.

The release implements the spectral graph equations in
`tracem/pipeline/components/segmentation/spectral.py`. The evaluated default is
the combinatorial Laplacian; normalized mode is an optional implementation
choice, not a claim of another evaluated manuscript configuration. The
50-image asymmetry calibration and its IAD overlap are described in
[evaluation limits](MANUSCRIPT_REPRODUCTION.md#calibration-and-reconstruction-limits).
