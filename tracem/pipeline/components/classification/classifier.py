"""Strict metadata-free ADAE ensemble: 14 configurations × 5 folds × 8 views.

Architecture/input settings: official upstream README.md and models.py at
8250ca417635aba9b1b0f5c2afa25f1f4f0db467, plus the 14-member subset recorded in
config/evaluated_inference.json. Upstream dataset.py sorts diagnosis names:
melanoma is index 1 of four classes and index 6 of nine classes. train.py's
get_trans defines the views; predict.py averages per-view softmax probabilities.
This implements that source protocol, not an assertion that the unavailable
historical checkpoint hashes/preprocessing environment have been recovered.
"""
from dataclasses import dataclass
import logging
import math
from pathlib import Path

import torch

from .melanoma_util import (
    Effnet_Melanoma, Resnest_Melanoma, Seresnext_Melanoma, preprocess,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    image_size: int
    net_type: str
    out_dim: int
    melanoma_index: int
    model_class: type


MODELS_CONFIG = (
    ModelConfig("4c_b5ns_1.5e_640_ext_15ep", 640, "tf_efficientnet_b5_ns", 4, 1, Effnet_Melanoma),
    ModelConfig("9c_b4ns_2e_896_ext_15ep", 896, "tf_efficientnet_b4_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b4ns_448_ext_15ep-newfold", 448, "tf_efficientnet_b4_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b4ns_768_640_ext_15ep", 640, "tf_efficientnet_b4_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b4ns_768_768_ext_15ep", 768, "tf_efficientnet_b4_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b5ns_1.5e_640_ext_15ep", 640, "tf_efficientnet_b5_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b5ns_448_ext_15ep-newfold", 448, "tf_efficientnet_b5_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b6ns_448_ext_15ep-newfold", 448, "tf_efficientnet_b6_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b6ns_576_ext_15ep_oldfold", 576, "tf_efficientnet_b6_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b6ns_640_ext_15ep", 640, "tf_efficientnet_b6_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b7ns_1e_576_ext_15ep_oldfold", 576, "tf_efficientnet_b7_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_b7ns_1e_640_ext_15ep", 640, "tf_efficientnet_b7_ns", 9, 6, Effnet_Melanoma),
    ModelConfig("9c_nest101_2e_640_ext_15ep", 640, "resnest101", 9, 6, Resnest_Melanoma),
    ModelConfig("9c_se_x101_640_ext_15ep", 640, "seresnext101", 9, 6, Seresnext_Melanoma),
)
FOLDS = range(5)
TTA_VIEWS = 8
CHECKPOINT_COUNT = len(MODELS_CONFIG) * len(FOLDS)


def checkpoint_inventory(weights_dir):
    """Require every named member before constructing/loading any network."""
    root = Path(weights_dir)
    inventory = [(config, fold, root / f"{config.name}_best_fold{fold}.pth")
                 for config in MODELS_CONFIG for fold in FOLDS]
    missing = [str(path) for _, _, path in inventory if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"ADAE requires all {CHECKPOINT_COUNT} checkpoints; missing {len(missing)}:\n"
            + "\n".join(missing)
            + "\nSee docs/DATA_ACQUISITION.md for third-party weights.")
    return inventory


def get_trans(image, view):
    """The eight tensor transforms from official train.py::get_trans."""
    if not 0 <= view < TTA_VIEWS:
        raise ValueError("ADAE TTA view must be in 0..7")
    if view >= 4:
        image = image.transpose(2, 3)
    if view % 4 == 1:
        return image.flip(2)
    if view % 4 == 2:
        return image.flip(3)
    if view % 4 == 3:
        return image.flip(2).flip(3)
    return image


def _device(device_name):
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name in ("auto", "cuda"):
        if not torch.cuda.is_available():
            if device_name == "cuda":
                raise RuntimeError("CUDA was requested but is unavailable")
            return torch.device("cpu")
        return torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    device = torch.device(device_name)
    if device.type != "cuda":
        raise ValueError("device must be auto, cpu, cuda or cuda:<index>")
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise RuntimeError(f"Requested device {device} is unavailable")
    return device


class ModelHandler:
    def __init__(self, weights_dir, device_name="auto"):
        inventory = checkpoint_inventory(weights_dir)
        self.device = _device(device_name)
        self.models = []
        for config, fold, path in inventory:
            try:
                model = config.model_class(config.net_type, config.out_dim)
                # Upstream releases plain state_dicts, optionally DataParallel-prefixed.
                state = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(state, dict) or not state:
                    raise ValueError("expected a nonempty checkpoint state_dict")
                normalized = {}
                for key, value in state.items():
                    if not isinstance(key, str) or not isinstance(value, torch.Tensor):
                        raise ValueError("checkpoint must contain only named parameter tensors")
                    name = key.removeprefix("module.")
                    if name in normalized:
                        raise ValueError(f"duplicate checkpoint parameter: {name}")
                    normalized[name] = value
                model.load_state_dict(normalized, strict=True)
                del state, normalized, value
                model.to(self.device).eval()
            except Exception as exc:
                raise RuntimeError(f"Cannot load required ADAE checkpoint {path}: {exc}") from exc
            self.models.append((config, fold, model))
            logger.info("Loaded %s fold %s on %s", config.name, fold, self.device)
        self.loaded_models = len(self.models)

    def predict(self, image_bgr):
        if len(self.models) != CHECKPOINT_COUNT:
            raise RuntimeError(f"ADAE requires {CHECKPOINT_COUNT} loaded checkpoints")
        tensors = {}
        total = torch.zeros((), dtype=torch.float64, device=self.device)
        with torch.inference_mode():
            for config, fold, model in self.models:
                if config.image_size not in tensors:
                    tensors[config.image_size] = preprocess(
                        image_bgr, config.image_size).to(self.device)
                image = tensors[config.image_size]
                for view in range(TTA_VIEWS):
                    logits = model(get_trans(image, view))
                    if logits.shape != (1, config.out_dim):
                        raise RuntimeError(
                            f"Invalid logits shape for {config.name} fold {fold}: {tuple(logits.shape)}")
                    total += logits.softmax(1)[0, config.melanoma_index]
        melanoma = float((total / (CHECKPOINT_COUNT * TTA_VIEWS)).item())
        if not math.isfinite(melanoma) or not 0 <= melanoma <= 1:
            raise RuntimeError("ADAE produced an invalid melanoma probability")
        return {
            "final_predictions": {"melanoma": melanoma},
            "ensemble_count": self.loaded_models,
            "configuration_count": len(MODELS_CONFIG),
            "tta_views": TTA_VIEWS,
            "aggregation": "mean_melanoma_softmax_probability",
        }
