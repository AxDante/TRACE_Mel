"""CPU-only CNN behavior regressions using synthetic checkpoints; no model downloads."""
import contextlib
import dataclasses
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[1]
WORK = Path(tempfile.gettempdir())
sys.path.insert(0, str(REPO))
from tracem.pipeline.components.classification import classifier as cnn
from tracem.pipeline.components.classification.melanoma_util import preprocess
spec = importlib.util.spec_from_file_location('cnn_cli_under_test', REPO / 'scripts/run_cnn.py')
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)

class Tiny(torch.nn.Module):
    calls = 0
    constructions = 0

    def __init__(self, enet_type, out_dim):
        super().__init__()
        Tiny.constructions += 1
        self.bias = torch.nn.Parameter(torch.zeros(out_dim))
        self.register_buffer('slope', torch.arange(out_dim, dtype=torch.float32) / 3)

    def forward(self, x):
        Tiny.calls += 1
        signal = x[:, :, 0, 0].sum(1, keepdim=True)
        return self.bias.unsqueeze(0) + signal * self.slope.unsqueeze(0)

def fixture_configs():
    return tuple((dataclasses.replace(c, image_size=3 + i % 2, model_class=Tiny) for (i, c) in enumerate(cnn.MODELS_CONFIG)))

def write_checkpoints(root, configs):
    for config in configs:
        for fold in cnn.FOLDS:
            model = Tiny(config.net_type, config.out_dim)
            with torch.no_grad():
                model.bias.copy_(torch.linspace(-0.5, 0.5, config.out_dim) + fold * model.slope / 10)
            state = model.state_dict()
            if fold % 2:
                state = {'module.' + key: value for (key, value) in state.items()}
            torch.save(state, root / f'{config.name}_best_fold{fold}.pth')

def expected_score(image, configs):
    values = []
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32) * 255
    inv_std = np.reciprocal(np.array((0.229, 0.224, 0.225), dtype=np.float32) * 255)
    for config in configs:
        rgb = cv2.resize(image[:, :, ::-1], (config.image_size, config.image_size), interpolation=cv2.INTER_LINEAR)
        normalized = (rgb.astype(np.float32) - mean) * inv_std
        slope = np.arange(config.out_dim, dtype=np.float32) / 3
        for fold in cnn.FOLDS:
            bias = torch.linspace(-0.5, 0.5, config.out_dim).numpy() + fold * slope / 10
            for view in range(8):
                transformed = normalized.transpose(1, 0, 2) if view >= 4 else normalized
                if view % 4 in (1, 3):
                    transformed = transformed[::-1, :, :]
                if view % 4 in (2, 3):
                    transformed = transformed[:, ::-1, :]
                logits = bias + transformed[0, 0].sum() * slope
                weights = [math.exp(float(v) - float(logits.max())) for v in logits]
                values.append(weights[1 if config.out_dim == 4 else 6] / sum(weights))
    return sum(values) / len(values)

class CnnBoundaries(unittest.TestCase):

    def test_rgb_normalization(self):
        image = np.array([[[0, 127, 255]]], dtype=np.uint8)
        tensor = preprocess(image, 2)
        expected = np.array((255, 127, 0), dtype=np.float32) - np.array((0.485, 0.456, 0.406), dtype=np.float32) * 255
        expected *= np.reciprocal(np.array((0.229, 0.224, 0.225), dtype=np.float32) * 255)
        np.testing.assert_array_equal(tensor[0, :, 0, 0].numpy(), expected)
        self.assertEqual(tuple(tensor.shape), (1, 3, 2, 2))
        self.assertEqual(tensor.dtype, torch.float32)
        with self.assertRaises(ValueError):
            preprocess(image.astype(np.float32), 2)

    def test_eight_dihedral_views(self):
        image = torch.arange(6).reshape(1, 1, 2, 3)
        expected = [[0, 1, 2, 3, 4, 5], [3, 4, 5, 0, 1, 2], [2, 1, 0, 5, 4, 3], [5, 4, 3, 2, 1, 0], [0, 3, 1, 4, 2, 5], [2, 5, 1, 4, 0, 3], [3, 0, 4, 1, 5, 2], [5, 2, 4, 1, 3, 0]]
        for (view, values) in enumerate(expected):
            self.assertEqual(cnn.get_trans(image, view).flatten().tolist(), values)
        with self.assertRaises(ValueError):
            cnn.get_trans(image, 8)

    def test_full_cli_softmax_mean_and_strict_members(self):
        configs = fixture_configs()
        with tempfile.TemporaryDirectory(prefix='cnn_synthetic_', dir=WORK) as temp:
            root = Path(temp)
            weights = root / 'weights'
            weights.mkdir()
            with patch.object(cnn, 'MODELS_CONFIG', configs):
                Tiny.constructions = 0
                with self.assertRaisesRegex(FileNotFoundError, 'all 70 checkpoints; missing 70'):
                    cnn.ModelHandler(weights, 'cpu')
                self.assertEqual(Tiny.constructions, 0)
                write_checkpoints(weights, configs)
                image = np.array([[[10, 70, 150], [200, 20, 80], [100, 160, 210]], [[250, 100, 0], [90, 30, 130], [40, 220, 60]]], dtype=np.uint8)
                images = root / 'images'
                images.mkdir()
                self.assertTrue(cv2.imwrite(str(images / 'synthetic.png'), image))
                out = root / 'nested' / 'cnn.jsonl'
                Tiny.calls = 0
                argv = ['run_cnn.py', '--images', str(images), '--out', str(out), '--weights', str(weights), '--device', 'cpu', '--n', '1']
                with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(), 0)
                record = json.loads(out.read_text())
                result = record['classification']
                self.assertEqual(record['status'], 'completed')
                self.assertEqual(record['image_id'], 'synthetic')
                self.assertIs(type(result['final_predictions']['melanoma']), float)
                self.assertAlmostEqual(result['final_predictions']['melanoma'], expected_score(image, configs), places=7)
                self.assertEqual(result['ensemble_count'], 70)
                self.assertEqual(result['tta_views'], 8)
                self.assertEqual(Tiny.calls, 560)
                first = weights / f'{configs[0].name}_best_fold0.pth'
                torch.save({'bias': torch.zeros(9), 'slope': torch.zeros(9)}, first)
                with self.assertRaisesRegex(RuntimeError, 'Cannot load required ADAE checkpoint'):
                    cnn.ModelHandler(weights, 'cpu')
                first.unlink()
                with self.assertRaisesRegex(FileNotFoundError, 'missing 1'):
                    cnn.ModelHandler(weights, 'cpu')

    def test_duplicate_ids_before_n(self):
        with tempfile.TemporaryDirectory(prefix='cnn_duplicate_', dir=WORK) as temp:
            root = Path(temp)
            (root / 'same.jpg').touch()
            (root / 'same.png').touch()
            with self.assertRaisesRegex(ValueError, 'duplicate image_id'):
                cli.discover_images(root, 1)

    def test_cpu_and_second_visible_gpu(self):
        with patch.object(torch.cuda, 'is_available', side_effect=AssertionError('CPU must not probe CUDA')):
            self.assertEqual(str(cnn._device('cpu')), 'cpu')
        with patch.object(torch.cuda, 'is_available', return_value=True), patch.object(torch.cuda, 'device_count', return_value=2):
            self.assertEqual(str(cnn._device('auto')), 'cuda:1')
            self.assertEqual(str(cnn._device('cuda:0')), 'cuda:0')
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                cnn._device('cuda')
if __name__ == '__main__':
    unittest.main()
