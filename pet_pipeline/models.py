import json
from pathlib import Path
from typing import Callable

import timm
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO

from .config import ATTRS, AppConfig, NORMALIZE_MEAN, NORMALIZE_STD


NUM_ATTRS = len(ATTRS)


def _replace_last_classifier_layer(classifier_layers, output_features: int) -> None:
    last_layer = classifier_layers[-1]
    if not isinstance(last_layer, nn.Linear):
        raise TypeError("Expected the last classifier layer to be nn.Linear")
    classifier_layers[-1] = nn.Linear(last_layer.in_features, output_features)


def build_classifier(backbone_name: str) -> nn.Module:
    name = backbone_name.lower()

    if name in {"efficientnet_b0", "efficientnet_b1"}:
        candidates = [name, f"tf_{name}"]
        for candidate in candidates:
            try:
                return timm.create_model(candidate, pretrained=False, num_classes=NUM_ATTRS, in_chans=3)
            except Exception:
                continue
        raise ValueError(f"Cannot create timm model for {name}. Tried: {candidates}")

    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        _replace_last_classifier_layer(model.classifier, NUM_ATTRS)
        return model

    if name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        _replace_last_classifier_layer(model.classifier, NUM_ATTRS)
        return model

    if name == "resnet18":
        model = models.resnet18(weights=None)
        in_features = int(model.fc.in_features)
        model.fc = nn.Linear(in_features, NUM_ATTRS)
        return model

    if name == "shufflenet_v2_x1_0":
        model = models.shufflenet_v2_x1_0(weights=None)
        in_features = int(model.fc.in_features)
        model.fc = nn.Linear(in_features, NUM_ATTRS)
        return model

    raise ValueError(f"Unknown backbone folder name: {backbone_name}")


def load_torch_weights(model: nn.Module, ckpt_path: Path, map_location: str) -> nn.Module:
    ckpt = torch.load(str(ckpt_path), map_location=map_location)

    if isinstance(ckpt, nn.Module):
        return ckpt

    state = None

    def is_state_dict(data) -> bool:
        return isinstance(data, dict) and any(torch.is_tensor(value) for value in data.values())

    if isinstance(ckpt, dict):
        for key in ["model", "state_dict", "model_state_dict", "weights", "net"]:
            if key not in ckpt:
                continue
            inner = ckpt[key]
            if isinstance(inner, nn.Module):
                return inner
            if is_state_dict(inner):
                state = inner
                break
            if isinstance(inner, dict):
                for nested_key in ["state_dict", "model_state_dict"]:
                    nested = inner.get(nested_key)
                    if is_state_dict(nested):
                        state = nested
                        break
            if state is not None:
                break

        if state is None and is_state_dict(ckpt):
            state = ckpt

    if state is None:
        keys = list(ckpt.keys()) if isinstance(ckpt, dict) else "N/A"
        raise RuntimeError(
            f"Unsupported checkpoint format in {ckpt_path}. Top-level type={type(ckpt)} keys={keys}"
        )

    cleaned_state = {key.replace("module.", ""): value for key, value in state.items()}

    try:
        model.load_state_dict(cleaned_state, strict=True)
    except RuntimeError:
        model.load_state_dict(cleaned_state, strict=False)

    return model


def load_thresholds(folder: Path) -> dict[str, float]:
    thr_path = folder / "thresholds.json"
    thresholds = {attr: 0.5 for attr in ATTRS}
    if not thr_path.exists():
        return thresholds

    data = json.loads(thr_path.read_text(encoding="utf-8"))
    data = data.get("thresholds", data)
    for attr in ATTRS:
        if attr in data:
            thresholds[attr] = float(data[attr])
    return thresholds


def build_image_transform() -> Callable:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])


def load_yolo_model(config: AppConfig) -> YOLO:
    if not config.yolo_weights.exists():
        raise FileNotFoundError(f"YOLO weights not found: {config.yolo_weights}")
    return YOLO(str(config.yolo_weights))


def load_classifiers(config: AppConfig, device: str):
    if not config.cls_runs_dir.exists():
        raise FileNotFoundError(f"cls_runs folder not found: {config.cls_runs_dir}")

    classifiers: dict[str, nn.Module] = {}
    thresholds: dict[str, dict[str, float]] = {}
    enabled_models = set(config.enabled_classifier_models)

    for subdir in sorted(path for path in config.cls_runs_dir.iterdir() if path.is_dir()):
        if enabled_models and subdir.name not in enabled_models:
            continue
        best_pt = subdir / "best.pt"
        if not best_pt.exists():
            continue

        model = build_classifier(subdir.name)
        model = load_torch_weights(model, best_pt, map_location=device)
        model.to(device).eval()
        classifiers[subdir.name] = model
        thresholds[subdir.name] = load_thresholds(subdir)

    if not classifiers:
        if enabled_models:
            raise RuntimeError(
                f"No classifier best.pt found for enabled models {sorted(enabled_models)} inside {config.cls_runs_dir}"
            )
        raise RuntimeError(f"No classifier best.pt found inside {config.cls_runs_dir}")

    return classifiers, thresholds
