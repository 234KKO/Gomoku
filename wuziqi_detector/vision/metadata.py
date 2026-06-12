import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VisionModelMetadata:
    name: str = "board_state_patch_v1"
    patch_size: int = 48
    input_layout: str = "NHWC"
    color_order: str = "BGR"
    normalization: str = "scale_0_1"
    classes: tuple[str, ...] = ("empty", "black", "white", "unknown")
    confidence_threshold: float = 0.82


def load_model_metadata(path: str | Path | None) -> VisionModelMetadata:
    if path is None:
        return VisionModelMetadata()
    metadata_path = Path(path)
    if not metadata_path.exists():
        return VisionModelMetadata()

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    input_size = payload.get("input_size")
    patch_size = payload.get("patch_size")
    if patch_size is None and isinstance(input_size, list) and input_size:
        patch_size = int(input_size[0])

    return VisionModelMetadata(
        name=str(payload.get("name", VisionModelMetadata.name)),
        patch_size=int(patch_size or VisionModelMetadata.patch_size),
        input_layout=str(payload.get("input_layout", VisionModelMetadata.input_layout)).upper(),
        color_order=str(payload.get("color_order", VisionModelMetadata.color_order)).upper(),
        normalization=str(payload.get("normalization", VisionModelMetadata.normalization)),
        classes=tuple(payload.get("classes", VisionModelMetadata.classes)),
        confidence_threshold=float(
            payload.get("confidence_threshold", VisionModelMetadata.confidence_threshold)
        ),
    )
