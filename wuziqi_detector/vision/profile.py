from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BOARD_PROFILES_DIR = PROJECT_ROOT / "data" / "vision" / "profiles"
DEFAULT_BOARD_PROFILE_NAME = "wechat_small_program_1"


@dataclass(frozen=True)
class BoardProfile:
    name: str
    display_name: str
    board_quad_path: Path
    grid_size: int = 15
    patch_radius_ratio: float = 0.34
    black_dark_ratio_threshold: float = 0.42
    black_mean_threshold: float = 125.0
    white_bright_ratio_threshold: float = 0.55
    white_mean_threshold: float = 215.0
    obstruction_saturation: int = 130


def _profiles_dir() -> Path:
    value = os.environ.get("WUZIQI_BOARD_PROFILES_DIR")
    return Path(value) if value else DEFAULT_BOARD_PROFILES_DIR


def list_board_profiles() -> list[str]:
    root = _profiles_dir()
    if not root.exists():
        return []
    return sorted(
        item.name
        for item in root.iterdir()
        if item.is_dir() and (item / "profile.json").exists()
    )


def get_board_profile(name: str) -> BoardProfile:
    profile_dir = _profiles_dir() / name
    payload = json.loads((profile_dir / "profile.json").read_text(encoding="utf-8"))
    return BoardProfile(
        name=str(payload["name"]),
        display_name=str(payload["display_name"]),
        board_quad_path=profile_dir / str(payload.get("board_quad_file", "board_quad.json")),
        grid_size=int(payload.get("grid_size", 15)),
        patch_radius_ratio=float(payload.get("patch_radius_ratio", 0.34)),
        black_dark_ratio_threshold=float(payload.get("black_dark_ratio_threshold", 0.42)),
        black_mean_threshold=float(payload.get("black_mean_threshold", 125.0)),
        white_bright_ratio_threshold=float(payload.get("white_bright_ratio_threshold", 0.55)),
        white_mean_threshold=float(payload.get("white_mean_threshold", 215.0)),
        obstruction_saturation=int(payload.get("obstruction_saturation", 130)),
    )
