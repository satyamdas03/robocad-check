"""The built-in fixer for ``robocad-check --fix``: a corrected copy of a model and its unified diff.

It runs RoboCAD's ``model_fixes.plan`` (vendored, the same code the website mirrors in
``src/checks/fixes.ts``) on the rows the CLI computed. The corrected copy only carries the edits
``plan`` can compute from the file itself (for example a solid-box inertia from the stated mass and
the link's size box); anything that needs a value from the design gets a sentence and no edit.

The text is patched in place and written as bytes, so a BOM, CRLF or LF line endings and comments
survive exactly. Registered under the ``robocad_check.fixers`` entry-point group as ``builtin``;
the CLI also uses it when the package is run from source without being installed.
"""
from __future__ import annotations

from pathlib import Path

from robocad_check import engine

FIXABLE_SUFFIXES = (".urdf", ".xml", ".mjcf")


def fix(path: Path, rows: list[dict], out_dir: Path, *, mesh_boxes: dict | None = None, frame_mesh_boxes: dict | None = None) -> dict:
    """Plan the fixes for one checked model file and write what can be computed.

    ``mesh_boxes``: per link ``(low, high, diagonal)`` in the link frame, the boxes the extra rows
    sized the link with (``meshes.measure(...).extra_boxes``). Returns ``{"written": path of the
    corrected copy or None, "diff": path of ``<name>.diff`` or None, "sentences": one plain sentence
    per finding}``. Nothing is written when no edit applies; the original file is never touched.
    """
    path = Path(path)
    if path.suffix.lower() not in FIXABLE_SUFFIXES:
        return {"written": None, "diff": None, "sentences": []}
    plan = engine.fixes().plan(path, rows, mesh_boxes=mesh_boxes or None, frame_mesh_boxes=frame_mesh_boxes or None)
    sentences = [item["text"] for item in plan["sentences"]]
    if not plan["edits"]:
        return {"written": None, "diff": None, "sentences": sentences}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = out_dir / path.name
    diff = out_dir / f"{path.name}.diff"
    written.write_bytes(plan["patched"].encode("utf-8"))
    diff.write_bytes(plan["diff"].encode("utf-8"))
    return {"written": str(written), "diff": str(diff), "sentences": sentences}
