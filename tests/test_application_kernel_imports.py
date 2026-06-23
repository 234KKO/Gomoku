import ast
from pathlib import Path
from typing import get_type_hints

from wuziqi_detector.application.kernel import KernelUpdate


def test_application_kernel_avoids_runtime_type_only_effect_import():
    tree = ast.parse(Path("wuziqi_detector/application/kernel.py").read_text(encoding="utf-8"))

    top_level_imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "wuziqi_detector.application.effects"
        and any(alias.name == "ApplicationEffect" for alias in node.names)
    ]

    assert top_level_imports == []


def test_kernel_update_type_hints_are_runtime_resolvable():
    hints = get_type_hints(KernelUpdate)

    assert "effects" in hints
