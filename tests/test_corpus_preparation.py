"""Local corpus preparation boundaries using synthetic images and metadata only."""
import csv
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import embed_corpus
import prepare_retrieval_corpus as corpus


class CorpusPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def image(self, relative, color=(12, 34, 56), size=(3, 2)):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)
        return path

    def metadata(self, name, rows, columns=None):
        path = self.root / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def source(self, name, images):
        rows = [{"image_id": path.stem, "standardized_diagnosis": "nevus"}
                for path in images]
        return (name, self.root / name), (name, self.metadata(name, rows))

    def manifest(self, out):
        return json.loads((out / "manifest.json").read_text())

    def csv_rows(self, out, name):
        with (out / "datasets" / name / "metadata.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_different_names_and_encodings_deduplicate_and_views_feed_embedding(self):
        first = self.image("PH2/a.png")
        duplicate = self.image("PH2/z.bmp")
        distinct = self.image("PH2/other.tiff", color=(90, 80, 70))
        source, metadata = self.source("PH2", [first, duplicate, distinct])
        out = self.root / "prepared"
        counts = corpus.prepare([source], [metadata], [], out)
        self.assertEqual(counts["retained_images"], 2)
        self.assertEqual(counts["excluded_duplicates"], 1)
        images = self.manifest(out)["sources"][0]["images"]
        self.assertEqual(images[0]["pixel_sha256"], images[2]["pixel_sha256"])
        self.assertNotEqual(images[0]["file_sha256"], images[2]["file_sha256"])
        self.assertEqual(images[2]["retained_reference"], {"dataset": "PH2", "image_id": "a"})
        # Use the real embedding input functions, overriding dataset-specific globs.
        view = out / "datasets" / "PH2" / "images"
        found = embed_corpus.find_images(view, "**/*")
        rows = embed_corpus.load_metadata(view.parent / "metadata.csv")
        self.assertEqual([path.stem for path in found], ["a", "other"])
        self.assertEqual(set(rows), {path.stem for path in found})
        self.assertTrue(all(rows[path.stem]["standardized_diagnosis"].strip() for path in found))
        self.assertTrue(all(path.is_symlink() for path in found))
        self.assertEqual(found[0].resolve(), first)
        self.assertEqual(first.read_bytes(), found[0].read_bytes())

    def test_heldout_pixels_remove_every_cross_dataset_match_before_deduplication(self):
        a = self.image("Alpha/reference.png")
        b = self.image("Beta/different_name.bmp")
        safe = self.image("Beta/retained.png", color=(1, 2, 3))
        heldout = self.image("heldout/unrelated_id.tiff")
        source_a, metadata_a = self.source("Alpha", [a])
        source_b, metadata_b = self.source("Beta", [b, safe])
        out = self.root / "prepared"
        counts = corpus.prepare([source_a, source_b], [metadata_b, metadata_a],
                                [heldout.parent], out)
        self.assertEqual(counts["excluded_overlap"], 2)
        self.assertEqual(counts["excluded_duplicates"], 0)
        self.assertEqual(counts["retained_images"], 1)
        self.assertEqual(self.csv_rows(out, "Alpha"), [])
        self.assertEqual([row["image_id"] for row in self.csv_rows(out, "Beta")], ["retained"])
        self.assertEqual(list((out / "datasets" / "Alpha" / "images").iterdir()), [])
        decisions = [image["decision"] for source in self.manifest(out)["sources"]
                     for image in source["images"]]
        self.assertEqual(decisions, ["excluded_overlap", "excluded_overlap", "retained_images"])

    def test_all_clinical_metadata_columns_and_values_are_preserved(self):
        image = self.image("Alpha/sample.png")
        columns = ["age", "image_id", "standardized_diagnosis", "diagnosis_raw", "sex", "site", "text", "extra"]
        row = {"age": "055", "image_id": image.stem, "standardized_diagnosis": "nevus",
               "diagnosis_raw": "Synthetic, histology", "sex": "unknown", "site": "synthetic site",
               "text": "Synthetic line one\nline two", "extra": "\u03b1 preserved "}
        metadata = self.metadata("Alpha", [row], columns)
        out = self.root / "prepared"
        corpus.prepare([("Alpha", image.parent)], [("Alpha", metadata)], [], out)
        self.assertEqual(self.csv_rows(out, "Alpha"), [row])
        with (out / "datasets" / "Alpha" / "metadata.csv").open(newline="") as stream:
            self.assertEqual(next(csv.reader(stream)), columns)
        for line in (out / "SHA256SUMS").read_text().splitlines():
            digest, relative = line.split("  ", 1)
            self.assertEqual(digest, hashlib.sha256((out / relative).read_bytes()).hexdigest())
        source = self.manifest(out)["sources"][0]
        self.assertEqual(source["metadata_sha256"], hashlib.sha256(metadata.read_bytes()).hexdigest())

    def test_dimensions_are_part_of_the_decoded_pixel_identity(self):
        wide = self.image("Alpha/wide.bmp", size=(3, 2))
        tall = self.image("Alpha/tall.png", size=(2, 3))
        source, metadata = self.source("Alpha", [wide, tall])
        out = self.root / "prepared"
        counts = corpus.prepare([source], [metadata], [], out)
        self.assertEqual(counts["retained_images"], 2)
        images = self.manifest(out)["sources"][0]["images"]
        self.assertNotEqual(images[0]["pixel_sha256"], images[1]["pixel_sha256"])

    def test_explicit_source_and_sorted_relative_path_order_are_deterministic(self):
        z = self.image("Zeta/z.bmp")
        a = self.image("Zeta/a.png")
        earlier_name = self.image("Alpha/first.tiff")
        zeta, zeta_meta = self.source("Zeta", [z, a])
        alpha, alpha_meta = self.source("Alpha", [earlier_name])
        sources, metadata = [zeta, alpha], [alpha_meta, zeta_meta]
        out1, out2 = self.root / "one", self.root / "two"
        corpus.prepare(sources, metadata, [], out1)
        corpus.prepare(sources, metadata, [], out2)
        self.assertEqual([row["image_id"] for row in self.csv_rows(out1, "Zeta")], ["a"])
        self.assertEqual(self.csv_rows(out1, "Alpha"), [])
        for path in out1.rglob("*"):
            if path.is_file() and not path.is_symlink():
                self.assertEqual(path.read_bytes(), (out2 / path.relative_to(out1)).read_bytes())
        reversed_out = self.root / "reversed"
        corpus.prepare(list(reversed(sources)), metadata, [], reversed_out)
        self.assertEqual([row["image_id"] for row in self.csv_rows(reversed_out, "Alpha")], ["first"])
        self.assertEqual(self.csv_rows(reversed_out, "Zeta"), [])

    def test_duplicate_stems_are_rejected_even_when_pixels_differ(self):
        first = self.image("Alpha/a.png")
        second = self.image("Alpha/nested/a.bmp", color=(1, 2, 3))
        source, metadata = self.source("Alpha", [first])
        out = self.root / "prepared"
        with self.assertRaisesRegex(ValueError, "duplicate image filename stem"):
            corpus.prepare([source], [metadata], [], out)
        self.assertTrue(second.exists())
        self.assertFalse(out.exists())

    def test_invalid_metadata_is_rejected_before_any_output_write(self):
        first = self.image("Alpha/a.png")
        second = self.image("Beta/b.png", color=(1, 2, 3))
        source_a, metadata_a = self.source("Alpha", [first])
        source_b, _ = self.source("Beta", [second])
        cases = [
            [{"image_id": "not_b", "standardized_diagnosis": "nevus"}],
            [{"image_id": "b", "standardized_diagnosis": " "}],
            [{"image_id": "b", "standardized_diagnosis": "nevus"},
             {"image_id": "b", "standardized_diagnosis": "melanoma"}],
            [{"image_id": "", "standardized_diagnosis": "nevus"}],
        ]
        for index, rows in enumerate(cases):
            with self.subTest(case=index):
                metadata_b = self.metadata("invalid", rows)
                out = self.root / f"invalid_{index}"
                with self.assertRaises(ValueError):
                    corpus.prepare([source_a, source_b], [metadata_a, ("Beta", metadata_b)], [], out)
                self.assertFalse(out.exists())
        bad_header = self.metadata("bad_header", [{"image_id": "b"}])
        with self.assertRaisesRegex(ValueError, "columns"):
            corpus.prepare([source_b], [("Beta", bad_header)], [], self.root / "bad_header_out")
        self.assertFalse((self.root / "bad_header_out").exists())

    def test_invalid_images_and_source_metadata_bindings_do_not_create_output(self):
        first = self.image("Alpha/a.png")
        source, metadata = self.source("Alpha", [first])
        cases = [([source, source], [metadata]), ([source], []),
                 ([source], [metadata, metadata]), ([source], [("Other", metadata[1])])]
        for index, (sources, rows) in enumerate(cases):
            with self.subTest(case=index):
                out = self.root / f"invalid_binding_{index}"
                with self.assertRaises(ValueError):
                    corpus.prepare(sources, rows, [], out)
                self.assertFalse(out.exists())
        (first.parent / "broken.png").write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "decoded"):
            corpus.prepare([source], [metadata], [], self.root / "broken_out")
        self.assertFalse((self.root / "broken_out").exists())

    def test_existing_output_file_directory_and_dangling_symlink_are_untouched(self):
        image = self.image("Alpha/a.png")
        source, metadata = self.source("Alpha", [image])
        directory = self.root / "existing_directory"
        directory.mkdir()
        sentinel = directory / "sentinel"
        sentinel.write_text("unchanged")
        file = self.root / "existing_file"
        file.write_text("unchanged")
        link = self.root / "existing_link"
        link.symlink_to(self.root / "absent")
        for out in (directory, file, link):
            with self.subTest(kind=out.name), self.assertRaisesRegex(ValueError, "already exists"):
                corpus.prepare([source], [metadata], [], out)
        self.assertEqual(sentinel.read_text(), "unchanged")
        self.assertEqual(list(directory.iterdir()), [sentinel])
        self.assertEqual(file.read_text(), "unchanged")
        self.assertTrue(link.is_symlink())
        self.assertFalse(link.exists())

    def test_cli_summary_contains_only_counts_and_help_states_scope(self):
        image = self.image("PrivateLabel/private_synthetic_id.png")
        source, metadata = self.source("PrivateLabel", [image])
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            status = corpus.main(["--source", f"{source[0]}={source[1]}",
                                  "--metadata", f"{metadata[0]}={metadata[1]}",
                                  "--out", str(self.root / "prepared")])
        self.assertEqual(status, 0)
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["retained_images"], 1)
        self.assertTrue(all(type(value) is int for value in summary.values()))
        self.assertNotIn("PrivateLabel", stdout.getvalue())
        self.assertNotIn("private_synthetic_id", stdout.getvalue())
        self.assertNotIn(str(self.root), stdout.getvalue())
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_retrieval_corpus.py"),
                                 "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("not perceptual/near-duplicate", result.stdout)
        self.assertIn("proof of historical study", result.stdout)
        self.assertIn("--pattern '**/*'", result.stdout)


if __name__ == "__main__":
    unittest.main()
