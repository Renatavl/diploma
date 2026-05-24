from dataclasses import dataclass
from pathlib import Path

import torch


ATTRS = ("has_cap", "is_transparent")
DEFAULT_IMAGE_SIZE = 640
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)

# Keep only models you want to use. Comment out names to disable them.
ENABLED_CLASSIFIER_MODELS = [
    "resnet18",
    # "mobilenet_v3_small",
    # "mobilenet_v3_large",
    # "shufflenet_v2_x1_0",
    # "efficientnet_b0",
    # "efficientnet_b1",
]


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    yolo_weights: Path
    cls_runs_dir: Path
    enabled_classifier_models: tuple[str, ...]
    overlay_model_name: str | None = None
    server_name: str = "127.0.0.1"
    server_port: int = 7860
    image_size: int = DEFAULT_IMAGE_SIZE
    camera_height_mm: float = 400.0
    fov_size_mm: float = 430.0
    volume_small_threshold: float = 0.75
    volume_medium_threshold: float = 1.25
    volume_pad: int = 25
    volume_long_expand: float = 1.03
    volume_short_expand: float = 1.01


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = AppConfig(
    project_root=PROJECT_ROOT,
    yolo_weights=PROJECT_ROOT / "best_yolo.pt",
    cls_runs_dir=PROJECT_ROOT / "cls_runs_2attrs",
    enabled_classifier_models=tuple(ENABLED_CLASSIFIER_MODELS),
    overlay_model_name="resnet18",
)
