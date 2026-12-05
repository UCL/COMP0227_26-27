"""The students' code for Assessment 3: the functions the tools call but do not contain.

The tools (inventory.py, scene_graph.py) call lift_detections(), associate_detections_with_objects(), fit_box_to_object() and
compute_relationships_between_objects(), compute_blocking_relationships(), cannot_be_carried_out() and carrying_order() from one file, by default the course repository's Assessments/Assessment_03/queryable_map.py.
Another file: --code FILE on the tools, or the environment variable COMP0227_A3_CODE.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "Assessments" / "Assessment_03" / "queryable_map.py"
_path: Path | None = None
_module = None


def use(path: str | Path | None) -> None:
    """Load the functions from path (None: the default) from now on."""
    global _path, _module
    _path, _module = (Path(path) if path else None), None


def path() -> Path:
    return _path or Path(os.environ.get("COMP0227_A3_CODE") or DEFAULT)


def code():
    """The module with the students' functions (loaded once)."""
    global _module
    if _module is None:
        p = path()
        if not p.exists():
            raise SystemExit(f"Assessment 3: no {p}; give your file with --code FILE")
        spec = importlib.util.spec_from_file_location("queryable_map", p)
        _module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_module)
    return _module


def required(value, name: str):
    """value, or stop: the function has not been written yet."""
    if value is None:
        raise SystemExit(f"Assessment 3: {name}() in {path()} returned None: write it first")
    return value

