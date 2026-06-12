from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np

from .metadata import VisionModelMetadata
from .observation import BoardStatePrediction


CLASS_TO_STONE = {
    "empty": 0,
    "black": 1,
    "white": 2,
    "unknown": 3,
}


class PatchGridExtractor:
    def __init__(self, patch_size: int = 48, grid_size: int = 15):
        self.patch_size = int(patch_size)
        self.grid_size = int(grid_size)

    def extract(self, normalized_bgr: np.ndarray) -> np.ndarray:
        height, width = normalized_bgr.shape[:2]
        xs = np.linspace(0, width - 1, self.grid_size)
        ys = np.linspace(0, height - 1, self.grid_size)
        half = self.patch_size // 2
        padded = cv2.copyMakeBorder(
            normalized_bgr,
            half,
            half,
            half,
            half,
            cv2.BORDER_REPLICATE,
        )

        patches = []
        for y in ys:
            for x in xs:
                center_x = int(round(x)) + half
                center_y = int(round(y)) + half
                patch = padded[
                    center_y - half : center_y - half + self.patch_size,
                    center_x - half : center_x - half + self.patch_size,
                ]
                patches.append(patch)
        return np.stack(patches, axis=0)


class OnnxPatchStateRecognizer:
    def __init__(
        self,
        model_path: str | Path,
        patch_size: int | None = None,
        confidence_threshold: float | None = None,
        metadata: VisionModelMetadata | None = None,
        session=None,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(str(self.model_path))

        self.metadata = metadata or VisionModelMetadata()
        if patch_size is not None:
            self.metadata = replace(self.metadata, patch_size=int(patch_size))
        if confidence_threshold is not None:
            self.metadata = replace(
                self.metadata,
                confidence_threshold=float(confidence_threshold),
            )

        self.extractor = PatchGridExtractor(patch_size=self.metadata.patch_size)
        self.confidence_threshold = float(self.metadata.confidence_threshold)
        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError("onnxruntime is required to use OnnxPatchStateRecognizer") from exc
            session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = self.session.get_inputs()[0].name

    def recognize(self, normalized_bgr: np.ndarray) -> BoardStatePrediction:
        patches = self._prepare_patches(normalized_bgr)
        logits = self.session.run(None, {self.input_name: patches})[0]
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp / np.sum(exp, axis=1, keepdims=True)
        class_indexes = np.argmax(probs, axis=1).astype(np.uint8)
        confidence = np.max(probs, axis=1).astype(np.float32).reshape(15, 15)
        stones = self._classes_to_stones(class_indexes).reshape(15, 15)
        stones[confidence < self.confidence_threshold] = 3
        return BoardStatePrediction(
            stones=stones,
            confidence=confidence,
            class_probs=probs.reshape(15, 15, -1),
            unknown_mask=(stones == 3),
            source="onnx_patch",
        )

    def _prepare_patches(self, normalized_bgr: np.ndarray) -> np.ndarray:
        patches = self.extractor.extract(normalized_bgr).astype(np.float32)
        if self.metadata.color_order == "RGB":
            patches = patches[..., ::-1]

        if self.metadata.normalization in {"scale_0_1", "0-1"}:
            patches = patches / 255.0
        elif self.metadata.normalization == "imagenet":
            patches = patches / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            patches = (patches - mean) / std
        else:
            raise ValueError(f"unsupported normalization: {self.metadata.normalization}")

        if self.metadata.input_layout == "NCHW":
            patches = np.transpose(patches, (0, 3, 1, 2))
        elif self.metadata.input_layout != "NHWC":
            raise ValueError(f"unsupported input_layout: {self.metadata.input_layout}")
        return patches.astype(np.float32, copy=False)

    def _classes_to_stones(self, class_indexes: np.ndarray) -> np.ndarray:
        mapping = np.array(
            [CLASS_TO_STONE.get(name, 3) for name in self.metadata.classes],
            dtype=np.uint8,
        )
        return mapping[class_indexes]
