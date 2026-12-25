"""``mesh_inside_out``: a solid part of a mesh whose faces point inwards. Command line only.

A CAD export can put several solids in one mesh file and wind some of them inside out. The picture looks almost right, and the file's total volume is still positive, but a volume summed over the
faces counts those parts as minus their size, so a mass computed from the mesh comes out low.

Each mesh is split into parts: faces joined across an edge that exactly two faces share, corners merged only
when they are the same number. Only closed parts are judged. A part is inside out when its signed volume is negative and
the point just inside its largest face has winding number -1 over the whole mesh (a cavity in a solid has 0, so
it is not reported). ``volume_low`` is the share of the true volume a signed sum loses; below ``FLOOR`` nothing is said.

A hit is a question (status info, ``question`` true): the mesh is wound wrongly for certain, but whether a mass
in the file came from it cannot be read from the file.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

ROW_ID = "mesh_inside_out"
FLOOR = 0.05
MAX_FACES = 500_000  # per mesh
WALL_BUDGET = 20.0  # s for one model file
SUFFIXES = {".stl", ".obj"}
RULE = {"rule": f"no closed part of a mesh is wound inside out; reported when a volume summed over the faces loses more than {FLOOR * 100:g}% to it "
                "(a question: shown, not counted)"}


def _row(status: str, explanation: str, measured: dict) -> dict:
    return {"id": ROW_ID, "status": status, "measured": measured, "threshold": dict(RULE), "explanation": explanation}


def skipped_row(note: str) -> dict:
    return _row("skipped", note, {})


def triangles(path: Path):
    """(n, 3, 3) corners, or None when the file is not a mesh read here."""
    import numpy as np
    import trimesh

    if path.suffix.lower() not in SUFFIXES:
        return None
    try:
        mesh = trimesh.load(str(path), force="mesh", process=False)
        found = np.asarray(mesh.vertices, dtype=float)[np.asarray(mesh.faces, dtype=np.int64)]
    except Exception:
        return None
    return found if found.ndim == 3 and len(found) and np.isfinite(found).all() else None


def _number(*columns):
    """Rows of whole numbers from 0 as one number each, equal rows equal (sorting one column is far faster than rows)."""
    import numpy as np

    out = np.zeros(len(columns[0]), dtype=np.int64)
    for column in columns:
        out = np.unique(out * (int(column.max()) + 1) + column, return_inverse=True)[1].reshape(-1)
    return out


def parts(corners):
    """(part number of each face, whether each part is closed), parts numbered from 0."""
    import numpy as np

    flat = corners.reshape(-1, 3)
    index = _number(*(np.unique(flat[:, i], return_inverse=True)[1].reshape(-1) for i in range(3))).reshape(-1, 3)
    count, faces = int(index.max()) + 1, len(index)
    tail = index.T.reshape(-1)
    head = index[:, [1, 2, 0]].T.reshape(-1)
    owner = np.tile(np.arange(faces), 3)
    low, high = np.minimum(tail, head), np.maximum(tail, head)
    # An edge joins two faces when exactly two walk it, one each way.
    group = np.unique(low * count + high, return_inverse=True)[1].reshape(-1)
    way = np.where(tail < head, 1, -1)
    uses = np.bincount(group)
    pair = (uses[group] == 2) & (np.bincount(group, weights=way)[group] == 0) & (tail != head)
    at = np.flatnonzero(pair)
    at = at[np.argsort(group[at], kind="stable")]
    a, b = owner[at[0::2]], owner[at[1::2]]
    label = np.arange(faces)
    while True:
        x, y = label[a], label[b]
        apart = x != y
        if not apart.any():
            break
        a, b, x, y = a[apart], b[apart], x[apart], y[apart]
        np.minimum.at(label, np.maximum(x, y), np.minimum(x, y))
        while True:
            next_label = label[label]
            if np.array_equal(next_label, label):
                break
            label = next_label
    label = np.unique(label, return_inverse=True)[1].reshape(-1)
    # Closed: inside the part, every edge is walked as often one way as the other.
    real = tail != head
    part = label[owner[real]]
    inside = _number(group[real], part)
    balance = np.bincount(inside, weights=way[real])
    closed = np.ones(int(label.max()) + 1, dtype=bool)
    closed[part[balance[inside] != 0]] = False
    return label, closed


def _winding(corners, point) -> float:
    """How many times the whole mesh wraps round ``point`` (solid angle over 4 pi)."""
    import numpy as np

    a, b, c = (corners[:, i] - point for i in range(3))
    la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    top = np.einsum("ij,ij->i", a, np.cross(b, c))
    bottom = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb
    return float(np.arctan2(top, bottom).sum() / (2 * math.pi))


def judge(corners) -> dict | None:
    """``{parts, inside_out, volume_low}`` for one mesh, None when too little of it is closed to say."""
    import numpy as np

    label, closed = parts(corners)
    if not closed.any():
        return None
    size = float(np.ptp(corners.reshape(-1, 3), axis=0).max())
    centre = corners.reshape(-1, 3).mean(axis=0)
    local = corners - centre
    each = np.einsum("ij,ij->i", local[:, 0], np.cross(local[:, 1], local[:, 2])) / 6
    volume = np.bincount(label, weights=each, minlength=len(closed))
    normal = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
    area = np.linalg.norm(normal, axis=1)
    whole = float(np.abs(volume[closed]).sum())
    wrong, lost = 0, 0.0
    for part in np.flatnonzero(closed & (volume < 0)):
        if -volume[part] < 1e-3 * whole:
            continue
        mine = np.flatnonzero(label == part)
        face = mine[np.argmax(area[mine])]
        if not area[face] > 0:
            continue
        inside = local[face].mean(axis=0) + normal[face] / area[face] * 1e-5 * size  # its normals point in
        if round(_winding(local, inside)) < 0:
            wrong += 1
            lost += -float(volume[part])
    open_parts = float(np.abs(volume[~closed]).sum())
    if wrong and open_parts > whole:
        return None  # most of the mesh is not closed, so what share is lost cannot be said
    true = float(volume[closed].sum()) + 2 * lost + open_parts
    return {"parts": int(closed.sum()), "inside_out": wrong, "volume_low": 2 * lost / true if true > 0 else 0.0}


_KNOWN: dict[tuple, dict | None] = {}  # the models of one repository share meshes: each file is read once


def _judged_file(path: Path) -> dict | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _KNOWN:
        corners = triangles(path)
        _KNOWN[key] = judge(corners) if corners is not None and len(corners) <= MAX_FACES else None
    return _KNOWN[key]


def row(files: dict[str, Path]) -> dict:
    """The row for the meshes of one model: ``{shown name: file}``."""
    deadline = time.monotonic() + WALL_BUDGET
    judged, left_out, hits, seen = 0, [], [], set()
    for name in sorted(files):
        path = Path(files[name])
        if path in seen:
            continue
        seen.add(path)
        found = _judged_file(path) if time.monotonic() < deadline else None
        if found is None:
            left_out.append(name)
            continue
        judged += 1
        if found["inside_out"] and found["volume_low"] > FLOOR:
            hits.append({"mesh": name, **found})
    measured = {"judged": judged, "not_judged": left_out, "inside_out": hits}
    if not judged:
        return _row("info", "Not judged: no mesh here was found and read as STL or OBJ with a closed part.", measured)
    beside = f" Not judged: {len(left_out)} mesh(es) with no closed part (or mostly open), too large, or not STL or OBJ." if left_out else ""
    if not hits:
        return _row("pass", f"No closed part of {judged} mesh(es) is wound inside out.{beside}", measured)
    hits.sort(key=lambda hit: -hit["volume_low"])
    said = "; ".join(f"{Path(h['mesh']).name}: {h['inside_out']} of {h['parts']} part(s), so a mass computed from its volume comes out "
                     + (f"{h['volume_low'] * 100:.0f}% low" if h["volume_low"] < 1 else "negative") for h in hits[:6]) + (f"; and {len(hits) - 6} more" if len(hits) > 6 else "")
    out = _row("info", f"Parts wound inside out in {len(hits)} mesh(es). {said}.{beside} Did a mass or inertia in this file come from these meshes?", measured)
    out["question"] = True
    return out
