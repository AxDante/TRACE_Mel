"""DINO checkpoint discovery without real weights, model loading, or inference."""
import importlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tracem import paths
from tracem.pipeline.components.segmentation import feat


CHECKPOINTS = (
    ("dino_deitsmall16_pretrain.pth", "TRACEM_DINO_SMALL_WEIGHTS"),
    ("dino_vitbase16_pretrain.pth", "TRACEM_DINO_BASE_WEIGHTS"),
)


class AssetPathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Restore the environment before reloading the shared path constants.
        self.addCleanup(importlib.reload, paths)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in (
            "TRACEM_ASSETS", "TRACEM_DINO_WEIGHTS", "TRACEM_DINO_WEIGHTS_DIR",
            "TRACEM_DINO_SMALL_WEIGHTS", "TRACEM_DINO_BASE_WEIGHTS",
        ):
            os.environ.pop(name, None)
        importlib.reload(paths)

    def selected(self, filename, env_var):
        candidates = feat._candidate_weight_paths(filename, env_var)
        return next((Path(candidate) for candidate in candidates if Path(candidate).exists()), None)

    def test_default_models_root_is_independent_of_cwd(self):
        for cwd in (self.root, self.root / "elsewhere"):
            cwd.mkdir(exist_ok=True)
            with self.subTest(cwd=cwd), patch("os.getcwd", return_value=str(cwd)):
                for filename, env_var in CHECKPOINTS:
                    candidates = feat._candidate_weight_paths(filename, env_var)
                    self.assertEqual(candidates[0], str(REPO / "assets" / "models" / filename))

    def test_assets_override_beats_cwd_models(self):
        os.environ.update(HOME=str(self.root), TRACEM_ASSETS="~/asset_bundle")
        importlib.reload(paths)
        models = self.root / "asset_bundle" / "models"
        models.mkdir(parents=True)
        cwd = self.root / "elsewhere"
        (cwd / "models").mkdir(parents=True)
        for filename, env_var in CHECKPOINTS:
            expected = models / filename
            expected.touch()
            (cwd / "models" / filename).touch()
            with self.subTest(filename=filename), patch("os.getcwd", return_value=str(cwd)):
                self.assertEqual(self.selected(filename, env_var), expected)

    def test_architecture_file_override_beats_generic_and_directory(self):
        generic = self.root / "generic.pth"
        generic.touch()
        directory = self.root / "checkpoints"
        directory.mkdir()
        os.environ["TRACEM_DINO_WEIGHTS"] = str(generic)
        os.environ["TRACEM_DINO_WEIGHTS_DIR"] = str(directory)
        for filename, env_var in CHECKPOINTS:
            expected = self.root / filename
            expected.touch()
            (directory / filename).touch()
            os.environ[env_var] = str(expected)
            with self.subTest(filename=filename):
                self.assertEqual(self.selected(filename, env_var), expected)

    def test_generic_file_override_applies_to_both_architectures(self):
        expected = self.root / "custom.pth"
        expected.touch()
        os.environ["TRACEM_DINO_WEIGHTS"] = str(expected)
        for filename, env_var in CHECKPOINTS:
            with self.subTest(filename=filename):
                self.assertEqual(self.selected(filename, env_var), expected)

    def test_directory_overrides_append_filename_and_expand_home(self):
        directory = self.root / "checkpoints"
        directory.mkdir()
        os.environ["HOME"] = str(self.root)
        for filename, env_var in CHECKPOINTS:
            expected = directory / filename
            expected.touch()
            for override in (env_var, "TRACEM_DINO_WEIGHTS", "TRACEM_DINO_WEIGHTS_DIR"):
                with self.subTest(filename=filename, override=override):
                    with patch.dict(os.environ, {override: "~/checkpoints"}):
                        self.assertEqual(self.selected(filename, env_var), expected)

    def test_missing_override_falls_back_to_configured_assets(self):
        os.environ["TRACEM_ASSETS"] = str(self.root / "asset_bundle")
        importlib.reload(paths)
        paths.MODELS.mkdir(parents=True)
        for filename, env_var in CHECKPOINTS:
            expected = paths.MODELS / filename
            expected.touch()
            os.environ[env_var] = str(self.root / "missing.pth")
            with self.subTest(filename=filename):
                self.assertEqual(self.selected(filename, env_var), expected)

    def test_legacy_fallback_order_uses_one_cwd_candidate(self):
        pipeline_root = Path(feat.__file__).resolve().parents[2]
        with patch("os.getcwd", return_value=str(self.root)):
            for filename, env_var in CHECKPOINTS:
                with self.subTest(filename=filename):
                    self.assertEqual(feat._candidate_weight_paths(filename, env_var)[1:], [
                        str(Path("/app/models") / filename),
                        str(pipeline_root / "models" / filename),
                        str(self.root / "models" / filename),
                    ])


if __name__ == "__main__":
    unittest.main()
