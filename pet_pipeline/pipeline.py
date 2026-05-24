from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
import torch.nn as nn

from .config import ATTRS, AppConfig, DEFAULT_CONFIG, detect_device
from .image_utils import letterbox_to_square, pad_box_xyxy
from .models import build_image_transform, load_classifiers, load_yolo_model
from .volume import estimate_bottle_metrics


@dataclass
class PipelineResources:
    device: str
    yolo: Any
    classifiers: dict[str, nn.Module]
    thresholds: dict[str, dict[str, float]]
    image_transform: Any


class PetPipeline:
    def __init__(self, config: AppConfig = DEFAULT_CONFIG):
        self.config = config
        self.resources = self._load_resources()

    def _load_resources(self) -> PipelineResources:
        device = detect_device()
        yolo = load_yolo_model(self.config)
        classifiers, thresholds = load_classifiers(self.config, device)
        image_transform = build_image_transform()
        return PipelineResources(
            device=device,
            yolo=yolo,
            classifiers=classifiers,
            thresholds=thresholds,
            image_transform=image_transform,
        )

    @property
    def model_names(self) -> list[str]:
        return sorted(self.resources.classifiers.keys())

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value)

    @staticmethod
    def _draw_multiline_label(draw: ImageDraw.ImageDraw, x: int, y: int, label: str) -> None:
        lines = label.split("\n")
        box_height = 18 * len(lines)
        box_width = 430
        y = max(0, y - box_height - 8)
        draw.rectangle([x, y, x + box_width, y + box_height], fill=(0, 0, 0))
        draw.multiline_text((x + 4, y + 2), label, fill=(255, 255, 255), spacing=2)

    @staticmethod
    def _build_volume_table(volume_records: list[dict[str, Any]]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for record in volume_records:
            metrics = record.get("metrics")
            if metrics is None:
                rows.append({
                    "width_mm": None,
                    "length_mm": None,
                    "volume": None,
                    "volume_size_label": None,
                })
                continue

            rows.append({
                "width_mm": metrics["width_mm"],
                "length_mm": metrics["length_mm"],
                "volume": metrics["volume"],
                "volume_size_label": metrics["volume_size_label"],
            })

        return pd.DataFrame(
            rows,
            columns=["width_mm", "length_mm", "volume", "volume_size_label"],
        )

    @staticmethod
    def _empty_volume_table() -> pd.DataFrame:
        return pd.DataFrame(columns=["width_mm", "length_mm", "volume", "volume_size_label"])

    @staticmethod
    def _empty_bottle_table() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "bottle_id",
                "model",
                "det_conf",
                "size",
                "transparent",
                "cap",
                "suitable",
                "issues",
            ],
        )

    @staticmethod
    def _empty_predictions_table() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "det_conf",
                "model",
                "cap_prob",
                "cap_pred",
                "transparent_prob",
                "transparent_pred",
                "bbox_xyxy",
            ],
        )

    @staticmethod
    def _empty_match_table() -> pd.DataFrame:
        return pd.DataFrame(
            columns=["Bottle", "Size", "Transparency", "Cap", "Status", "Issues"],
        )

    @staticmethod
    def _size_choice_to_value(choice: str) -> str | None:
        mapping = {
            "Any": None,
            "Small": "small",
            "Medium": "medium",
            "Big": "big",
        }
        return mapping.get(choice, None)

    @staticmethod
    def _transparency_choice_to_value(choice: str) -> int | None:
        mapping = {
            "Any": None,
            "Transparent": 1,
            "Non-Transparent": 0,
        }
        return mapping.get(choice, None)

    @staticmethod
    def _cap_choice_to_value(choice: str) -> int | None:
        mapping = {
            "Any": None,
            "No cap": 0,
            "With cap": 1,
        }
        return mapping.get(choice, None)

    @staticmethod
    def _format_size(size_value: str | None) -> str:
        mapping = {
            "small": "Small",
            "medium": "Medium",
            "big": "Big",
            None: "Unknown",
        }
        return mapping.get(size_value, str(size_value))

    @staticmethod
    def _format_transparency(value: int | None) -> str:
        mapping = {
            1: "Transparent",
            0: "Non-Transparent",
            None: "Unknown",
        }
        return mapping.get(value, "Unknown")

    @staticmethod
    def _format_cap(value: int | None) -> str:
        mapping = {
            1: "With cap",
            0: "No cap",
            None: "Unknown",
        }
        return mapping.get(value, "Unknown")

    @staticmethod
    def _cell_status(actual: Any, expected: Any) -> str:
        if expected is None:
            return "ignored"
        if actual is None:
            return "unknown"
        return "match" if actual == expected else "mismatch"

    def _evaluate_bottle(
        self,
        size_value: str | None,
        transparent_value: int | None,
        cap_value: int | None,
        size_filter: str,
        transparency_filter: str,
        cap_filter: str,
    ) -> dict[str, Any]:
        expected_size = self._size_choice_to_value(size_filter)
        expected_transparency = self._transparency_choice_to_value(transparency_filter)
        expected_cap = self._cap_choice_to_value(cap_filter)

        size_status = self._cell_status(size_value, expected_size)
        transparency_status = self._cell_status(transparent_value, expected_transparency)
        cap_status = self._cell_status(cap_value, expected_cap)

        issues: list[str] = []
        if size_status == "unknown":
            issues.append("size could not be determined")
        elif size_status == "mismatch":
            issues.append("size")

        if transparency_status == "unknown":
            issues.append("transparency could not be determined")
        elif transparency_status == "mismatch":
            issues.append("transparency")

        if cap_status == "unknown":
            issues.append("cap could not be determined")
        elif cap_status == "mismatch":
            issues.append("cap")

        is_suitable = len(issues) == 0
        return {
            "size_status": size_status,
            "transparency_status": transparency_status,
            "cap_status": cap_status,
            "issues": issues,
            "is_suitable": is_suitable,
        }

    @classmethod
    def _build_suitability_table(cls, bottle_rows: list[dict[str, Any]]) -> Any:
        table = pd.DataFrame(
            [
                {
                    "Bottle": row["bottle_id"],
                    "Size": row["size"],
                    "Transparency": row["transparent"],
                    "Cap": row["cap"],
                    "Status": "Suitable" if row["is_suitable"] else "Not suitable",
                    "Issues": row["issues_text"],
                }
                for row in bottle_rows
            ],
            columns=cls._empty_match_table().columns,
        )

        status_maps = {
            "Size": [row["size_status"] for row in bottle_rows],
            "Transparency": [row["transparency_status"] for row in bottle_rows],
            "Cap": [row["cap_status"] for row in bottle_rows],
        }

        palette = {
            "match": "background-color: #1c2b24; color: #9ae6b4; font-weight: 600;",
            "mismatch": "background-color: #312026; color: #f6a6b2; font-weight: 600;",
            "ignored": "background-color: #20242c; color: #98a2b3;",
            "unknown": "background-color: #352c1d; color: #f3cd78; font-weight: 600;",
        }

        def style_column(column: pd.Series) -> list[str]:
            column_name = str(column.name)
            statuses = status_maps.get(column_name, [""] * len(column))
            return [palette.get(status, "") for status in statuses]

        return (
            table.style
            .hide(axis="index")
            .apply(style_column, subset=["Size", "Transparency", "Cap"], axis=0)
        )

    @torch.inference_mode()
    def run(
        self,
        pil_img: Image.Image | None,
        yolo_conf: float,
        yolo_iou: float,
        pad_ratio: float,
        fov_size_mm: float,
        small_volume_threshold: float,
        medium_volume_threshold: float,
        size_filter: str,
        transparency_filter: str,
        cap_filter: str,
    ):
        if pil_img is None:
            return (
                None,
                self._empty_predictions_table(),
                self._empty_volume_table(),
                self._build_suitability_table([]),
            )

        img = letterbox_to_square(pil_img, 640)
        width, height = img.size
        image_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

        result = self.resources.yolo.predict(
            source=img,
            imgsz=self.config.image_size,
            conf=float(yolo_conf),
            iou=float(yolo_iou),
            verbose=False,
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            return (
                img,
                self._empty_predictions_table(),
                self._empty_volume_table(),
                self._build_suitability_table([]),
            )

        xyxy = self._to_numpy(result.boxes.xyxy)
        confs = self._to_numpy(result.boxes.conf).reshape(-1)

        indices = list(range(len(xyxy)))

        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        prediction_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []
        volume_records: list[dict[str, Any]] = []
        volume_success_count = 0
        overlay_model = self.config.overlay_model_name
        if overlay_model not in self.resources.classifiers:
            overlay_model = self.model_names[0]

        for bottle_id, index in enumerate(indices):
            x1, y1, x2, y2 = xyxy[index].tolist()
            det_conf = float(confs[index])
            bbox_xywh = [x1, y1, x2 - x1, y2 - y1]

            volume_metrics: dict[str, Any] | None = None
            volume_error: str | None = None
            try:
                volume_metrics = estimate_bottle_metrics(
                    image_bgr=image_bgr,
                    bbox_xywh=bbox_xywh,
                    camera_height_mm=self.config.camera_height_mm,
                    fov_size_mm=float(fov_size_mm),
                    small_volume_threshold=small_volume_threshold,
                    medium_volume_threshold=medium_volume_threshold,
                    pad=self.config.volume_pad,
                    long_expand=self.config.volume_long_expand,
                    short_expand=self.config.volume_short_expand,
                )
                volume_success_count += 1
                volume_records.append({
                    "bottle_id": bottle_id,
                    "bbox_xyxy": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
                    "metrics": volume_metrics,
                })
            except Exception as exc:
                volume_error = str(exc)
                volume_records.append({
                    "bottle_id": bottle_id,
                    "bbox_xyxy": [round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2)],
                    "error": volume_error,
                })

            px1, py1, px2, py2 = pad_box_xyxy(x1, y1, x2, y2, pad_ratio, width, height)
            crop = img.crop((px1, py1, px2, py2))
            crop_square = letterbox_to_square(crop, self.config.image_size)
            tensor = self.resources.image_transform(crop_square).unsqueeze(0).to(self.resources.device)

            per_model_probs: dict[str, np.ndarray] = {}
            for model_name, model in self.resources.classifiers.items():
                logits = model(tensor)
                probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
                per_model_probs[model_name] = probs
                thr = self.resources.thresholds[model_name]
                prediction_rows.append({
                    "det_conf": det_conf,
                    "model": model_name,
                    "cap_prob": float(probs[0]),
                    "cap_pred": int(probs[0] >= thr[ATTRS[0]]),
                    "transparent_prob": float(probs[1]),
                    "transparent_pred": int(probs[1] >= thr[ATTRS[1]]),
                    "bbox_xyxy": f"{int(x1)},{int(y1)},{int(x2)},{int(y2)}",
                })

            draw.rectangle([x1, y1, x2, y2], width=2, outline=(255, 0, 0))

            if volume_metrics is not None:
                rotated_points = volume_metrics.get("rotated_bbox_points_px")
                if rotated_points:
                    polygon_points = [tuple(point) for point in rotated_points]
                    draw.polygon(polygon_points, outline=(0, 255, 0), width=4)

                contour_points = volume_metrics.get("contour_points_px")
                if contour_points and len(contour_points) >= 2:
                    edge_points = [tuple(point) for point in contour_points]
                    draw.line(edge_points + [edge_points[0]], fill=(255, 255, 0), width=3)

            volume_label = "volume n/a"
            if volume_metrics is not None:
                volume_label = (
                    f"vol {volume_metrics['volume']:.2f} | "
                    f"{volume_metrics['volume_size_label']}"
                )

            if overlay_model in per_model_probs:
                probs = per_model_probs[overlay_model]
                overlay_thresholds = self.resources.thresholds[overlay_model]
                cap_pred = int(probs[0] >= overlay_thresholds[ATTRS[0]])
                transparent_pred = int(probs[1] >= overlay_thresholds[ATTRS[1]])
                size_value = volume_metrics["volume_size_label"] if volume_metrics is not None else None
                evaluation = self._evaluate_bottle(
                    size_value=size_value,
                    transparent_value=transparent_pred,
                    cap_value=cap_pred,
                    size_filter=size_filter,
                    transparency_filter=transparency_filter,
                    cap_filter=cap_filter,
                )
                issues_text = ", ".join(evaluation["issues"]) if evaluation["issues"] else "—"

                summary_rows.append({
                    "bottle_id": bottle_id + 1,
                    "model": overlay_model,
                    "det_conf": round(det_conf, 3),
                    "size": self._format_size(size_value),
                    "transparent": self._format_transparency(transparent_pred),
                    "cap": self._format_cap(cap_pred),
                    "suitable": "Yes" if evaluation["is_suitable"] else "No",
                    "issues": issues_text,
                    "size_status": evaluation["size_status"],
                    "transparency_status": evaluation["transparency_status"],
                    "cap_status": evaluation["cap_status"],
                    "is_suitable": evaluation["is_suitable"],
                    "issues_text": issues_text,
                })

                suitability_label = "Suitable" if evaluation["is_suitable"] else f"No: {issues_text}"
                label = (
                    f"bottle {det_conf:.2f} | "
                    f"cap {probs[0]:.2f} | tr {probs[1]:.2f}"
                )
            else:
                issues_text = "model prediction unavailable"
                summary_rows.append({
                    "bottle_id": bottle_id + 1,
                    "model": "n/a",
                    "det_conf": round(det_conf, 3),
                    "size": self._format_size(volume_metrics["volume_size_label"] if volume_metrics is not None else None),
                    "transparent": self._format_transparency(None),
                    "cap": self._format_cap(None),
                    "suitable": "No",
                    "issues": issues_text,
                    "size_status": "ignored",
                    "transparency_status": "unknown",
                    "cap_status": "unknown",
                    "is_suitable": False,
                    "issues_text": issues_text,
                })
                suitability_label = "No: prediction unavailable"
                label = f"bottle {det_conf:.2f}"

            label = f"{label}\n{volume_label}\n{suitability_label}"

            text_x = int(x1)
            text_y = int(y1)
            self._draw_multiline_label(draw, text_x, text_y, label)

        table = pd.DataFrame(prediction_rows, columns=self._empty_predictions_table().columns)
        volume_table = self._build_volume_table(volume_records)
        suitability_table = self._build_suitability_table(summary_rows)
        return annotated, table, volume_table, suitability_table
