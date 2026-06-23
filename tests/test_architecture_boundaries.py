import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "wuziqi_detector"


def _imports_for(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports: set[str] = set()

    def visit(node):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            for child in node.orelse:
                visit(child)
            return

        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                imports.add(parts[0])
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            module = node.module
            if node.level and path.is_relative_to(PACKAGE):
                package_parts = path.relative_to(PACKAGE).with_suffix("").parts[:-1]
                base_parts = package_parts[: max(0, len(package_parts) - node.level + 1)]
                module = ".".join(("wuziqi_detector", *base_parts, node.module))
            elif node.level:
                module = node.module

            parts = module.split(".")
            imports.add(parts[0])
            imports.add(module)
            for alias in node.names:
                if alias.name != "*":
                    imports.add(f"{module}.{alias.name}")
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return imports


def _python_files(package_part: str) -> list[Path]:
    base = PACKAGE / package_part
    if not base.exists():
        return []
    return sorted(base.rglob("*.py"))


def test_domain_has_no_ui_or_infrastructure_imports():
    forbidden = {"tkinter", "cv2", "PIL", "ctypes", "subprocess"}
    offenders = []
    for path in _python_files("domain"):
        used = _imports_for(path) & forbidden
        if used:
            offenders.append((path.relative_to(ROOT).as_posix(), sorted(used)))

    assert offenders == []


def test_services_do_not_import_tk_or_win32_details():
    forbidden = {"tkinter", "ctypes"}
    offenders = []
    for path in _python_files("services"):
        used = _imports_for(path) & forbidden
        if used:
            offenders.append((path.relative_to(ROOT).as_posix(), sorted(used)))

    assert offenders == []


def test_application_does_not_import_tk_components():
    forbidden = {"tkinter", "ctypes", "cv2", "PIL", "subprocess", "wuziqi_detector.engine"}
    offenders = []
    for path in _python_files("application"):
        used = _imports_for(path) & forbidden
        if used:
            offenders.append((path.relative_to(ROOT).as_posix(), sorted(used)))

    assert offenders == []


def test_ports_do_not_import_ui_or_infrastructure_details():
    forbidden = {"tkinter", "ctypes", "cv2", "PIL", "subprocess"}
    offenders = []
    for path in _python_files("ports"):
        used = _imports_for(path) & forbidden
        if used:
            offenders.append((path.relative_to(ROOT).as_posix(), sorted(used)))

    assert offenders == []
