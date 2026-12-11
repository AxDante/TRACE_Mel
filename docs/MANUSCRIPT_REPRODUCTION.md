# Evaluation

Public release snapshots include `environment.lock.yml` with the resolved
Linux x86-64 package builds. To use those resolved versions, run
`conda env create -f environment.lock.yml` instead of the general setup command.
The release smoke check verifies one complete inference path, not the paper's
cohort-level metrics or an immutable reconstruction of its historical runtime.

## Score predictions

```bash
python scripts/score_predictions.py --predictions work/example/predictions.jsonl \
  --labels datasets/labels.csv --operating-point youden --json work/example/metrics.json
```

Labels are CSV rows with `image_id,melanoma` (`0` or `1`). The default score field
is `melanoma_score`. Use a dotted field path for channel records, for example
`--score-field classification.final_predictions.melanoma` for CNN output or
`--score-field retrieval.melanoma_share` for retrieval.

Only finite probabilities in [0,1] from usable records enter analysis. Duplicate
IDs and unlabeled valid predictions are errors. Reports include sample counts
and exclusion counts. A fitted operating point describes the supplied cohort;
it is not an independently validated deployment threshold.

Primary AUROC intervals use 4,000 class-stratified image-bootstrap replicates
with seed 20260731. Use `--bootstrap ordinary` for ordinary image resampling.
Available operating points are `youden`, `fixed0.5`, and `sensitivity` with
`--sensitivity 0.90` or `0.95`. Sensitivity-floor ties favor higher sensitivity
at the same specificity.

## Paired comparison

```bash
python scripts/score_predictions.py --predictions work/example/predictions.jsonl \
  --compare-to work/example/cnn.jsonl \
  --compare-score-field classification.final_predictions.melanoma \
  --labels datasets/labels.csv
```

This uses the shared usable image set and joint ordinary bootstrap resampling
for the AUROC difference.

```bash
python scripts/analyze_predictions.py compare --labels datasets/labels.csv \
  --method local=work/local.jsonl --method cnn=work/cnn.jsonl \
  --method second=work/second.jsonl --method third=work/third.jsonl \
  --field cnn=classification.final_predictions.melanoma
```

The four-system comparison uses one common image set and jointly resamples all
scores. It defaults to stratified bootstrap; `--json` saves its report.

## Channel ablation

```bash
python scripts/run_arbiter.py --bundle work/example/bundle.jsonl \
  --out work/example/vlm_cnn.jsonl --cohort ph2 --variant vlm_cnn
python scripts/analyze_predictions.py ablation --help
```

Run the arbiter on each desired evidence subset without rerunning the image
channels. Full ablation analysis takes all 15 nonempty subsets through repeated
`--subset NAME=FILE` arguments. Names combine `V`, `A`, `R`, `C` for VLM, ABCD,
retrieval and CNN, respectively; `VARC` denotes the full bundle.

The analysis reports available-case subset AUROCs. For each channel, its mean
marginal contribution averages the seven additions to nonempty subsets of the
other channels. All seven pairs share a channel-specific matched image set and
joint bootstrap samples; ordinary resampling is the default for this analysis.

## Study settings

Reference model identifiers and inference settings are in
[`config/evaluated_inference.json`](../config/evaluated_inference.json).
New runs require your own authorized inputs and assets. Historical per-image
outputs and curated clinical annotations are not distributed; this repository
supports running the method, not reconstructing absent study records from
aggregate tables.

## Calibration and reconstruction limits

The default asymmetry mapping is fixed from a 50-image IAD pilot with clinician
asymmetry labels. Those pilot images remain in the IAD benchmark, so
clinician-reference agreement on that cohort is not wholly independent of
calibration. The mapping is reused without refitting on PH2 and DERM12345.
This is separate from the study's absence of target-cohort neural-model
training/fine-tuning and prompt tuning.

The public preparation utility removes exact decoded-pixel reference duplicates
and held-out overlaps for new runs (see [data preparation](DATA_ACQUISITION.md)).
It is not evidence that an arbitrary downloaded archive matches the historical
study corpus. Curated image identities, manual exclusions and clinician records
are not redistributed; exact manuscript-number reconstruction is not claimed.

The study's mutable Ollama tags do not establish immutable historical model
identity. The release's `environment.lock.yml` describes the separately tested
release environment, not a retroactively reconstructed evaluation runtime.
Missing historical model digests stay unknown.

The supplied arbiter entry point implements local Ollama inference. Online
arbitration and clinician-reference feature-agreement analyses are not supplied
by these entry points. The optional DermLIP PanDerm baseline additionally needs
the public Derm1M code described in `scripts/run_baselines.py --help`.
