from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from .engine import DEFAULT_ONNX_MODEL_PATH
from .manual_quad import load_board_quad
from .metadata import VisionModelMetadata
from .normalizer import BoardNormalizer
from .observation import UNKNOWN_STONE
from .recognizer import PatchGridExtractor
from .profile import DEFAULT_BOARD_PROFILE_NAME, get_board_profile


CLASS_NAMES = ("empty", "black", "white", "unknown")


@dataclass(frozen=True)
class WeakPatchDataset:
    patches: np.ndarray
    labels: np.ndarray
    source_images: list[str]
    raw_class_counts: dict[int, int]


def _build_tiny_patch_classifier(num_classes: int = 4):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 48, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(48, num_classes),
    )


def build_weak_patch_dataset(
    image_paths: Iterable[str | Path],
    quad_path: str | Path,
    output_size: int = 512,
    patch_size: int = 48,
    labeler: Callable[[np.ndarray], np.ndarray] | None = None,
    include_unknown: bool = False,
) -> WeakPatchDataset:
    quad = load_board_quad(quad_path)
    normalizer = BoardNormalizer(output_size=output_size)
    extractor = PatchGridExtractor(patch_size=patch_size)
    labeler = labeler or _legacy_labeler

    all_patches: list[np.ndarray] = []
    all_labels: list[int] = []
    source_images: list[str] = []
    raw_class_counts: dict[int, int] = {index: 0 for index in range(len(CLASS_NAMES))}

    for image_path in image_paths:
        path = Path(image_path)
        frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame_bgr is None:
            continue

        labels = np.asarray(labeler(frame_bgr), dtype=np.uint8)
        if labels.shape != (15, 15):
            raise ValueError(f"labeler must return shape (15, 15), got {labels.shape}")
        if int(labels.min()) < 0 or int(labels.max()) >= len(CLASS_NAMES):
            raise ValueError(f"labels must stay in [0, {len(CLASS_NAMES) - 1}]")

        source_images.append(str(path))
        for class_index in range(len(CLASS_NAMES)):
            raw_class_counts[class_index] += int(np.count_nonzero(labels == class_index))

        normalized = normalizer.normalize(frame_bgr, quad)
        patches = extractor.extract(normalized)
        for index, patch in enumerate(patches):
            row = index // 15
            col = index % 15
            label = int(labels[row, col])
            if label == UNKNOWN_STONE and not include_unknown:
                continue
            all_patches.append(patch)
            all_labels.append(label)

    if not all_patches:
        raise ValueError("no training patches were collected")

    return WeakPatchDataset(
        patches=np.stack(all_patches, axis=0),
        labels=np.asarray(all_labels, dtype=np.uint8),
        source_images=source_images,
        raw_class_counts=raw_class_counts,
    )


def train_and_export_patch_model(
    patches: np.ndarray,
    labels: np.ndarray,
    model_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    metadata_path: str | Path | None = None,
    report_path: str | Path | None = None,
    patch_size: int = 48,
    epochs: int = 5,
    batch_size: int = 32,
    seed: int = 42,
) -> dict:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    torch.manual_seed(seed)
    np.random.seed(seed)

    patches = np.asarray(patches, dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.uint8)
    if patches.ndim != 4 or patches.shape[1:3] != (patch_size, patch_size):
        raise ValueError(f"patches must have shape (N, {patch_size}, {patch_size}, 3)")
    if labels.shape[0] != patches.shape[0]:
        raise ValueError("labels count must match patches count")

    x = torch.from_numpy(np.transpose(patches.astype(np.float32) / 255.0, (0, 3, 1, 2))).contiguous()
    y = torch.from_numpy(labels.astype(np.int64))

    model = _build_tiny_patch_classifier(num_classes=len(CLASS_NAMES))
    class_counts = np.bincount(labels.astype(np.int64), minlength=len(CLASS_NAMES)).astype(np.float32)
    class_weights = len(labels) / np.maximum(class_counts, 1.0)
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    effective_batch_size = max(1, int(batch_size))
    effective_epochs = max(1, int(epochs))
    for _epoch in range(effective_epochs):
        order = torch.randperm(len(x))
        shuffled_x = x[order]
        shuffled_y = y[order]
        for start in range(0, len(shuffled_x), effective_batch_size):
            batch_x = shuffled_x[start : start + effective_batch_size]
            batch_y = shuffled_y[start : start + effective_batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        train_logits = model(x)
        train_predictions = train_logits.argmax(dim=1)
        train_accuracy = float((train_predictions == y).float().mean().item())

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    export_metadata_path = Path(metadata_path) if metadata_path is not None else model_path.with_name("metadata.json")
    report_path = Path(report_path) if report_path is not None else model_path.with_name("training_report.json")

    dummy_input = torch.zeros((1, 3, patch_size, patch_size), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(model_path),
        input_names=["patches"],
        output_names=["logits"],
        dynamic_axes={"patches": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    metadata = VisionModelMetadata(
        name="board_state_patch_v1",
        patch_size=patch_size,
        input_layout="NCHW",
        color_order="RGB",
        normalization="scale_0_1",
        classes=CLASS_NAMES,
        confidence_threshold=0.82,
    )
    export_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    export_metadata_path.write_text(
        json.dumps(
            {
                "name": metadata.name,
                "patch_size": metadata.patch_size,
                "input_layout": metadata.input_layout,
                "color_order": metadata.color_order,
                "normalization": metadata.normalization,
                "classes": list(metadata.classes),
                "confidence_threshold": metadata.confidence_threshold,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "patch_count": int(len(labels)),
        "class_counts": {name: int(class_counts[index]) for index, name in enumerate(CLASS_NAMES)},
        "train_accuracy": train_accuracy,
        "model_path": str(model_path),
        "metadata_path": str(export_metadata_path),
        "patch_size": patch_size,
        "epochs": effective_epochs,
        "batch_size": effective_batch_size,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _legacy_labeler(frame_bgr: np.ndarray) -> np.ndarray:
    from wuziqi_detector.detector import detect_board

    result = detect_board(frame_bgr)
    labels = np.full((15, 15), UNKNOWN_STONE, dtype=np.uint8)
    if result.found and result.stones is not None:
        labels = result.stones.copy()
    return labels


def collect_default_training_images(root_dir: str | Path = "data/vision/smoke") -> list[Path]:
    root = Path(root_dir)
    if not root.exists():
        return []
    images = [
        *root.rglob("*.png"),
        *root.rglob("*.jpg"),
        *root.rglob("*.jpeg"),
        *root.rglob("*.bmp"),
    ]
    return sorted({path.resolve() for path in images})


def run_minimal_training(
    image_paths: Iterable[str | Path] | None = None,
    quad_path: str | Path | None = None,
    profile_name: str = DEFAULT_BOARD_PROFILE_NAME,
    output_dir: str | Path = "models/vision",
    patch_size: int = 48,
    epochs: int = 3,
    batch_size: int = 32,
) -> dict:
    images = list(image_paths or collect_default_training_images())
    if not images:
        raise ValueError("no training images found")

    profile = get_board_profile(profile_name)
    dataset = build_weak_patch_dataset(
        image_paths=images,
        quad_path=quad_path or profile.board_quad_path,
        patch_size=patch_size,
        include_unknown=True,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return train_and_export_patch_model(
        patches=dataset.patches,
        labels=dataset.labels,
        model_path=output_dir / "board_state_patch_v1.onnx",
        metadata_path=output_dir / "metadata.json",
        report_path=output_dir / "training_report.json",
        patch_size=patch_size,
        epochs=epochs,
        batch_size=batch_size,
        seed=42,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a minimal ONNX board-state patch model from real screenshots.")
    parser.add_argument("--image", action="append", dest="images", help="Screenshot/image path. Repeat to add more.")
    parser.add_argument(
        "--image-dir",
        default="data/vision/smoke",
        help="Directory to scan recursively when no --image is provided.",
    )
    parser.add_argument("--profile", default=DEFAULT_BOARD_PROFILE_NAME, help="Board profile name.")
    parser.add_argument("--quad", default=None, help="Override board_quad.json path.")
    parser.add_argument("--output-dir", default="models/vision", help="Directory for the ONNX model and metadata.")
    parser.add_argument("--patch-size", type=int, default=48, help="Patch size used for training and export.")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    args = parser.parse_args(argv)

    image_paths = args.images if args.images else collect_default_training_images(args.image_dir)
    summary = run_minimal_training(
        image_paths=image_paths,
        quad_path=args.quad,
        profile_name=args.profile,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
