import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
ABCD_ROOT = SCRIPT_DIR.parent
VLM_ROOT = ABCD_ROOT.parent / "vlm"
PIPELINE_ROOT = ABCD_ROOT.parent.parent

for p in (str(VLM_ROOT), str(PIPELINE_ROOT), str(ABCD_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from abcd_schema import diameter_proxy_from_mm, tds_from_components
from score_rounding import round_score
from tracem.channels.retrieval import load_metadata

CUTSEG_ABCD_MODEL_NAME = "cutseg-ABCD pipeline"


def _mean(results: list[dict], key: str):
    vals = [
        r["abcd"].get(key)
        for r in results
        if r.get("parse_ok") and r.get("abcd") and r["abcd"].get(key) is not None
    ]
    return round(sum(vals) / len(vals), 3) if vals else None


def _color_present(abcd_result: dict, color_name: str):
    color_block = abcd_result.get("color", {}).get("colors_detected", {})
    entry = color_block.get(color_name)
    if not isinstance(entry, dict):
        return None
    return 1 if entry.get("present") else 0


def convert_abcd_result(
    *,
    image_id: str,
    abcd_result: dict | None,
    raw_response: str,
    timing: dict,
    error: str | None = None,
    model_name: str = CUTSEG_ABCD_MODEL_NAME,
    measured_diameter_mm: float | int | None = None,
) -> dict:
    if error or not abcd_result:
        return {
            "image_id": image_id,
            "model": model_name,
            "abcd": None,
            "parse_ok": False,
            "parse_error": error or "Missing ABCD result",
            "raw_response": raw_response,
            "timing": timing,
        }

    try:
        component_errors = {
            key: block["error"] for key, block in abcd_result.items()
            if isinstance(block, dict) and block.get("error")
        }
        if component_errors:
            raise ValueError(f"ABCD component errors: {component_errors}")
        asym = abcd_result.get("asymmetry", {})
        border = abcd_result.get("border", {})
        color = abcd_result.get("color", {})
        diameter = abcd_result.get("diameter", {})
        measurements = diameter.get("measurements", {})
        tds = abcd_result.get("total_dermoscopy_score", {})
        pipeline_diameter_mm = measurements.get("primary_diameter_mm")
        if measured_diameter_mm is not None:
            measured_diameter_mm = float(measured_diameter_mm)
            if not math.isfinite(measured_diameter_mm) or measured_diameter_mm <= 0:
                raise ValueError("provided diameter_mm must be finite and positive")
        if measured_diameter_mm is not None:
            d_diameter_proxy = diameter_proxy_from_mm(measured_diameter_mm)
            tds_diameter = tds_from_components(
                asym.get("score"),
                border.get("score"),
                color.get("score"),
                d_diameter_proxy,
            )
            diameter_source = "provided"
        else:
            d_diameter_proxy = diameter.get("score")
            tds_diameter = tds.get("tds")
            diameter_source = "pipeline_estimate" if d_diameter_proxy is not None else None

        abcd = {
            "A": round_score(asym.get("score")),
            "B": round_score(border.get("score")),
            "C": round_score(color.get("score")),
            "white": _color_present(abcd_result, "white"),
            "red": _color_present(abcd_result, "red"),
            "light_brown": _color_present(abcd_result, "light_brown"),
            "dark_brown": _color_present(abcd_result, "dark_brown"),
            "blue_gray": _color_present(abcd_result, "blue_gray"),
            "black": _color_present(abcd_result, "black"),
            "pigment_network": None,
            "branched_streaks": None,
            "dots": None,
            "aggregated_globules": None,
            "structureless_areas": None,
            "D_diff_structs": None,
            "estimated_diameter_mm": round_score(pipeline_diameter_mm),
            "provided_diameter_mm": round_score(measured_diameter_mm),
            "diameter_source": diameter_source,
            "TDS_diff_structs": None,
            "D_diameter_proxy": round_score(d_diameter_proxy),
            "TDS_diameter": round_score(tds_diameter),
        }

        required = ("A", "B", "C", "D_diameter_proxy", "TDS_diameter")
        missing = [k for k in required if abcd.get(k) is None]
        if missing:
            raise ValueError(f"Missing required pipeline ABCD fields: {missing}")
        for key, low, high in (("A", 0, 2), ("B", 0, 8), ("C", 1, 6),
                               ("D_diameter_proxy", 1, 5), ("TDS_diameter", 1, 8.9)):
            if not math.isfinite(abcd[key]) or not low <= abcd[key] <= high:
                raise ValueError(f"Invalid pipeline ABCD field {key}: {abcd[key]}")

        return {
            "image_id": image_id,
            "model": model_name,
            "abcd": abcd,
            "components": abcd_result,
            "parse_ok": True,
            "parse_error": None,
            "raw_response": raw_response,
            "timing": timing,
        }
    except Exception as exc:
        return {
            "image_id": image_id,
            "model": model_name,
            "abcd": None,
            "components": abcd_result,
            "parse_ok": False,
            "parse_error": str(exc),
            "raw_response": raw_response,
            "timing": timing,
        }


def _write_artifacts(output_dir: Path, image_id: str, image_pil: Image.Image, mask_np, ev_masks, make_overlay):
    artifact_dir = output_dir / "artifacts" / image_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    image_pil.save(artifact_dir / f"{image_id}.jpg")
    Image.fromarray(mask_np).save(artifact_dir / f"{image_id}_mask.png")
    make_overlay(image_pil, mask_np).save(artifact_dir / f"{image_id}_overlay.png")
    for key, mask in ev_masks.items():
        if mask is not None:
            Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(
                artifact_dir / f"{image_id}_{key}.png"
            )


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(root: Path, pattern: str | None) -> list[dict]:
    """Build the sample list from a directory of images.

    Replaces the benchmark-dataset factory the internal version used: this runs
    on any folder, which is what a third party actually has. Mask and ROI
    companions shipped by some archives are skipped so they are never scored as
    lesions.
    """
    paths = sorted(root.glob(pattern)) if pattern else sorted(
        p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    samples = []
    seen = set()
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        name = f"{path.parent.name}/{path.stem}".lower()
        if any(tag in name for tag in ("_lesion", "_roi", "_mask", "segmentation")):
            continue
        if path.stem in seen:
            raise ValueError(f"duplicate image_id: {path.stem}")
        seen.add(path.stem)
        samples.append({"image_id": path.stem, "image_path": str(path),
                        "ground_truth": {}})
    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Segment a lesion with CutSeg and score the ABCD criteria.")
    parser.add_argument("--images", type=Path, required=True,
                        help="Directory of lesion images (searched recursively)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--metadata", type=Path,
                        help="CSV with image_id and optional positive diameter_mm")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda[:N]")
    parser.add_argument("--asym-method", choices=["calibrated", "integer_hybrid"],
                        default="calibrated",
                        help="Fixed pilot-calibrated ordinal A (default) or legacy hybrid")
    parser.add_argument("--pattern", default=None,
                        help="Glob relative to --images selecting lesion images, "
                             "e.g. '*/*_Dermoscopic_Image/*.bmp'")
    parser.add_argument("--n", type=int, default=None,
                        help="Score only the first N images")
    parser.add_argument("--fov-diameter-mm", type=float, default=20.0,
                        help="Dermoscopy field-of-view diameter used to derive pixel_per_mm")
    parser.add_argument("--pixel-per-mm", type=float, default=None,
                        help="Static pixel_per_mm override; takes precedence over --fov-diameter-mm")
    parser.add_argument("--use-fallback", action="store_true",
                        help="Enable second-eigenvector fallback for severe vignetting")
    parser.add_argument("--selection-mode", choices=["heuristic", "roundness", "lesion_qc"],
                        default="lesion_qc", help="CutSeg eigenvector selection mode")
    parser.add_argument("--no-artifacts", action="store_true",
                        help="Skip image, mask, overlay and eigenvector artifact files")
    args = parser.parse_args()

    samples = collect_images(args.images, args.pattern)
    if args.n is not None:
        samples = samples[:args.n]
    if not samples:
        raise SystemExit(f"no images found under {args.images}")
    metadata = load_metadata(args.metadata)
    for sample in samples:
        raw_diameter = (metadata.get(sample["image_id"], {}).get("diameter_mm") or "").strip()
        if raw_diameter:
            diameter_mm = float(raw_diameter)
            if not math.isfinite(diameter_mm) or diameter_mm <= 0:
                raise ValueError(f"{sample['image_id']}: diameter_mm must be finite and positive")
            sample["ground_truth"]["diameter_mm"] = diameter_mm
    if args.fov_diameter_mm <= 0 or not math.isfinite(args.fov_diameter_mm):
        raise ValueError("--fov-diameter-mm must be finite and positive")
    if args.pixel_per_mm is not None and (
            args.pixel_per_mm <= 0 or not math.isfinite(args.pixel_per_mm)):
        raise ValueError("--pixel-per-mm must be finite and positive")

    output_dir = args.out
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"scoring {len(samples)} images -> {output_dir}", flush=True)

    # Import runtime ML code lazily so unit tests can import conversion helpers
    # without loading torch/CutSeg dependencies.
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    from components.segmentation.cutseg_utils import clean_dict_for_json
    from services.ml_service import get_abcd_analyzer, inference_sem, make_overlay, run_cutseg_single

    analyzer = get_abcd_analyzer()
    results = []

    snapshot = {
        "images_root": str(args.images),
        "n_images": len(samples),
        "pipeline_config": {
            "model": CUTSEG_ABCD_MODEL_NAME,
            "fov_diameter_mm": args.fov_diameter_mm,
            "pixel_per_mm": args.pixel_per_mm,
            "use_fallback": args.use_fallback,
            "selection_mode": args.selection_mode,
            "asym_method": args.asym_method,
            "device": args.device,
            "metadata": str(args.metadata) if args.metadata else None,
        },
    }
    (output_dir / "config_snapshot.json").write_text(json.dumps(snapshot, indent=2))

    for i, sample in enumerate(samples):
        image_id = sample["image_id"]
        timing = {}
        raw_response = ""
        result = None
        try:
            image_pil = Image.open(sample["image_path"]).convert("RGB")
            measured_diameter_mm = sample.get("ground_truth", {}).get("diameter_mm")
            with inference_sem:
                t0 = time.time()
                mask_np, ev_masks, decision_vars, _, processed_pil = run_cutseg_single(
                    image_pil,
                    use_fallback=args.use_fallback,
                    selection_mode=args.selection_mode,
                    device_type=args.device,
                )
                timing["segmentation_seconds"] = round(time.time() - t0, 2)

                ppmm = args.pixel_per_mm
                if ppmm is None:
                    ppmm = processed_pil.height / float(args.fov_diameter_mm)

                t1 = time.time()
                abcd_result = analyzer.analyze_in_memory(
                    np.array(processed_pil),
                    mask_np,
                    image_id,
                    pixel_per_mm=ppmm,
                    asym_method=args.asym_method,
                )
                timing["abcd_seconds"] = round(time.time() - t1, 2)

            timing["inference_seconds"] = round(
                timing["segmentation_seconds"] + timing["abcd_seconds"], 2
            )
            abcd_result = clean_dict_for_json(abcd_result)
            abcd_result["benchmark"] = {
                "pixel_per_mm_used": ppmm,
                "fov_diameter_mm": args.fov_diameter_mm if args.pixel_per_mm is None else None,
                "provided_diameter_mm": measured_diameter_mm,
                "decision_vars": clean_dict_for_json(decision_vars),
            }
            raw_response = json.dumps(abcd_result, indent=2)

            if not args.no_artifacts:
                _write_artifacts(output_dir, image_id, processed_pil, mask_np, ev_masks, make_overlay)

            result = convert_abcd_result(
                image_id=image_id,
                abcd_result=abcd_result,
                raw_response=raw_response,
                timing=timing,
                measured_diameter_mm=measured_diameter_mm,
            )
        except Exception as exc:
            timing.setdefault("inference_seconds", 0.0)
            result = convert_abcd_result(
                image_id=image_id,
                abcd_result=None,
                raw_response=raw_response,
                timing=timing,
                error=str(exc),
            )

        result["dataset"] = sample.get("dataset")
        result["image_path"] = sample.get("image_path")
        result["image_archive_path"] = sample.get("image_archive_path")
        result["image_norm_path"] = sample.get("image_norm_path")
        result["case_id"] = sample.get("case_id") or sample.get("ground_truth", {}).get("case_id")
        result["record_no"] = sample.get("record_no") or sample.get("ground_truth", {}).get("record_no")
        result["ground_truth"] = sample.get("ground_truth")

        out_path = output_dir / "samples" / f"{image_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        results.append(result)

        status = "OK" if result["parse_ok"] else f"FAIL({result['parse_error']})"
        print(f"[{i+1}/{len(samples)}] {image_id}: {status} ({result['timing'].get('inference_seconds', 0):.1f}s)")

    ok = [r for r in results if r.get("parse_ok")]
    summary = {
        "model": CUTSEG_ABCD_MODEL_NAME,
        "images_root": str(args.images),
        "selected_case_count": len({r.get("case_id") or r["image_id"] for r in results}),
        "sample_count": len(results),
        "parse_ok_count": len(ok),
        "aggregate": {},
    }
    for key in ("A", "B", "C", "D_diff_structs", "TDS_diff_structs", "D_diameter_proxy", "TDS_diameter"):
        summary["aggregate"][f"mean_{key}"] = _mean(results, key)
    if results:
        times = [r["timing"].get("inference_seconds") for r in results if r.get("timing")]
        times = [t for t in times if t is not None]
        summary["aggregate"]["mean_inference_seconds"] = round(sum(times) / len(times), 2) if times else None

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (output_dir / "pipeline_results.json").write_text(json.dumps(results, indent=2))

    print(f"\nDone. Output: {output_dir}")
    print(f"Parse OK: {len(ok)}/{len(results)}")
    print(f"cutseg-ABCD pipeline report input: {output_dir / 'pipeline_results.json'}")
    return 0 if len(ok) == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
