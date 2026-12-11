import logging
import os


logger = logging.getLogger(__name__)


def _preferred_cuda_device(torch) -> str:
    """Return the preferred CUDA device for this workstation layout."""
    try:
        device_count = torch.cuda.device_count()
    except Exception as e:
        logger.warning("CUDA device count check failed (%s); using default CUDA device.", e)
        return "cuda"

    if device_count <= 1:
        return "cuda"

    preferred_index = os.environ.get("TRACEM_CUDA_INDEX", "1")
    try:
        preferred_index_int = int(preferred_index)
    except ValueError:
        logger.warning(
            "Invalid TRACEM_CUDA_INDEX=%r; using CUDA device 1.",
            preferred_index,
        )
        preferred_index_int = 1

    if 0 <= preferred_index_int < device_count:
        return f"cuda:{preferred_index_int}"

    logger.warning(
        "TRACEM_CUDA_INDEX=%s is outside visible CUDA device range 0-%s; using default CUDA device.",
        preferred_index,
        device_count - 1,
    )
    return "cuda"


def _cuda_device_usable(torch, device: str) -> bool:
    try:
        torch.empty(1, device=device)
        return True
    except Exception as e:
        logger.warning("CUDA device %s is not usable (%s); falling back to CPU.", device, e)
        return False


def choose_torch_device(preferred: str = "auto") -> str:
    """Pick a torch device while tolerating broken CUDA runtimes."""
    import torch

    if preferred == "cpu":
        return "cpu"

    try:
        cuda_available = torch.cuda.is_available()
    except Exception as e:
        logger.warning("CUDA availability check failed (%s); falling back to CPU.", e)
        return "cpu"

    if preferred == "cuda":
        if cuda_available:
            device = _preferred_cuda_device(torch)
            return device if _cuda_device_usable(torch, device) else "cpu"
        logger.warning("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"

    if cuda_available:
        device = _preferred_cuda_device(torch)
        return device if _cuda_device_usable(torch, device) else "cpu"
    return "cpu"
