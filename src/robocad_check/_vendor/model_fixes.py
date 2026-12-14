"""Fixes for the model checks: one plain sentence per finding, a corrected file and its diff.

What the corrected file may change, and nothing else:

* ``inertia_too_large`` / ``inertia_pd`` / ``inertia_triangle``: the link's inertia becomes a solid
  box estimate from its **stated** mass and its size box (the box the extra rules size it with).
  The centre of mass is kept; the tensor is diagonal in the link frame (URDF ``rpy`` 0; MJCF
  ``diaginertia``, ``fullinertia`` and the inertial orientation dropped). Labelled "estimate,
  review before use" in an XML comment.
* ``mass_nonpositive`` / ``inertial_missing``: the file states no usable mass, so nothing is
  invented, unless the caller gives a density; then mass = density x box volume, same box tensor.
* ``rest_outside_limits``: guidance only. URDF has no start pose; on MJCF changing ``ref`` would
  shift what every qpos means, so the sentence points at a keyframe instead.
* ``inertia_placeholder`` (``zero_mass_tensor``): no edit. A link with no ``<inertial>`` is not
  massless to a loader (measured 9 Dec on ALLEX: PyBullet gives it 1 kg, MuJoCo infers a mass from its
  collision or visual geometry), so the sentence asks for the CAD mass (needs your number).
* ``inertia_placeholder`` (``round_placeholder``): a link whose tensor is one round value on every
  axis gets the same solid-box estimate as the rows above, from its stated mass and its size box
  (mesh bounds when given, else its primitive shapes). No size box, a flat one, a mesh the
  ``mesh_scale`` row reads as millimetres, or an estimate that would itself read as round: no edit,
  and the sentence says it needs your number.
* ``limits_zero_range``, URDF only: a joint whose limits leave no range gets the range of its
  left/right mirror joint, when there is exactly one (names that differ only by a left/right token;
  front/back is not a pair), of the same kind, whose own range is real (not zero, not the ``limits``
  row's +-pi placeholder or inverted). Both joints are placed in their common ancestor's frame; the
  mirror plane is the one coordinate whose sign flips (spec call 3). The joint axes in that frame then
  decide the sign: a turn about ``a`` mirrors to a turn the other way about ``M a``, so a revolute
  range is negated (lower = -upper, upper = -lower) when the axes are ``a`` and ``M a``, copied when
  they are ``a`` and ``-M a``; a slide keeps its sense, so prismatic is the other way round. No
  mirror plane, or axes that match neither way: no edit, and the sentence says it needs your number.
* Every other finding: no edit. Where the right value is a design fact (a real range, a real mass,
  which of two files is right) the sentence says it needs your number.

The text is patched in place (never re-serialised), so comments, attribute order, a BOM and CRLF
line endings survive, and the unified diff is built from the edit list, not by a diff search. The
website mirrors this file in ``RoboCAD-web/src/checks/fixes.ts``; its goldens come from ``plan``.
"""
from __future__ import annotations

import bisect
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ESTIMATE_RULES = ("inertia_too_large", "inertia_pd", "inertia_triangle")
MASS_RULES = ("mass_nonpositive", "inertial_missing")
CONTEXT = 3


# ------------------------------------------------------------------------------------------------
# Numbers: six significant digits, half away from zero on the exact binary value (JS toPrecision)

def _render(sign: str, digits: str, exponent: int) -> str:
    """Digits (first one non-zero) times 10**exponent: plain notation for exponents -5..5, else
    ``<d.ddd>e<exp>``; trailing zeros dropped."""
    if -5 <= exponent < 6:
        if exponent >= 0:
            digits = digits.ljust(exponent + 1, "0")
            whole, frac = digits[: exponent + 1], digits[exponent + 1:]
        else:
            whole, frac = "0", "0" * (-exponent - 1) + digits
        frac = frac.rstrip("0")
        return sign + whole + ("." + frac if frac else "")
    frac = digits[1:].rstrip("0")
    return f"{sign}{digits[0]}{'.' + frac if frac else ''}e{exponent}"


def fmt(value: float) -> str:
    """Six significant digits, rounded half away from zero on the exact binary value (what JS
    ``toPrecision(6)`` does), for numbers the fix computes."""
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    exact = Decimal(abs(value))
    exponent = exact.adjusted()
    mantissa = exact.scaleb(-exponent).quantize(Decimal("1.00000"), rounding=ROUND_HALF_UP)
    if mantissa >= 10:
        mantissa = (mantissa / 10).quantize(Decimal("1.00000"), rounding=ROUND_HALF_UP)
        exponent += 1
    return _render(sign, str(mantissa).replace(".", ""), exponent)


def fmt_exact(value: float) -> str:
    """The shortest digits that read back as the same float (Python ``repr``, JS ``String``), for
    numbers the file stated: a kept mass or centre of mass must not move."""
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    exact = Decimal(repr(abs(value)))
    _, digit_tuple, exp = exact.as_tuple()
    digits = "".join(str(d) for d in digit_tuple).lstrip("0").rstrip("0") or "0"
    exponent = exact.adjusted()
    del exp
    return _render(sign, digits, exponent)


def names(items: list[str]) -> str:
    items = list(items)
    if len(items) > 3:
        return f"{', '.join(items[:3])} and {len(items) - 3} more"
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


# ------------------------------------------------------------------------------------------------
# Locating elements in the raw text

def mask(text: str) -> str:
    """The text with comments, CDATA and processing instructions blanked (newlines kept), so a
    search never finds a tag that only appears inside one."""
    out = list(text)
    for opener, closer in (("<!--", "-->"), ("<![CDATA[", "]]>"), ("<?", "?>")):
        start = 0
        while True:
            s = "".join(out).find(opener, start)
            if s < 0:
                break
            e = text.find(closer, s + len(opener))
            e = len(text) if e < 0 else e + len(closer)
            for i in range(s, e):
                if out[i] not in "\r\n":
                    out[i] = " "
            start = e
    return "".join(out)


_NAME = re.compile(r"""\bname\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_TAG = re.compile(r"<(/?)([A-Za-z_][\w:.-]*)[^>]*>")


def _open_tag(masked: str, tag: str, name: str):
    for match in re.finditer(rf"<{tag}(?=[\s/>])[^>]*>", masked):
        found = _NAME.search(match.group(0))
        if found and (found.group(1) if found.group(1) is not None else found.group(2)) == name:
            return match.start(), match.end(), match.group(0).endswith("/>")
    return None


def _indent(text: str, position: int) -> str:
    start = text.rfind("\n", 0, position) + 1
    prefix = text[start:position]
    return prefix if prefix.strip(" \t") == "" else ""


def _child_inertial(masked: str, tag: str, open_end: int):
    """[start, end) of the direct ``<inertial>`` child of the element whose open tag ends at
    ``open_end``; None when it has none. Nested elements of the same tag are skipped."""
    depth = 0
    for match in _TAG.finditer(masked, open_end):
        closing, element = match.group(1) == "/", match.group(2)
        if closing:
            if element == tag:
                if depth == 0:
                    return None
                depth -= 1
            continue
        selfclose = match.group(0).endswith("/>")
        if element == tag and not selfclose:
            depth += 1
        elif element == "inertial" and depth == 0:
            if selfclose:
                return match.start(), match.end()
            close = masked.find("</inertial>", match.end())
            return None if close < 0 else (match.start(), close + len("</inertial>"))
    return None


# ------------------------------------------------------------------------------------------------
# The estimate and the edits

def box_estimate(box, mass: float, stated: bool = True) -> dict:
    """Solid box of the link's size and ``mass``. ``stated``: the mass came from the file and is
    written back exactly."""
    a, b, c = (box[1][i] - box[0][i] for i in range(3))
    return {
        "dims": (a, b, c),
        "mass": mass,
        "stated": stated,
        "diag": (mass * (b * b + c * c) / 12.0, mass * (a * a + c * c) / 12.0, mass * (a * a + b * b) / 12.0),
        "centre": tuple((box[0][i] + box[1][i]) / 2.0 for i in range(3)),
    }


def _comment(est: dict) -> str:
    a, b, c = est["dims"]
    return f"<!-- RoboCAD estimate: solid box {fmt(a)} x {fmt(b)} x {fmt(c)} m, {_mass(est)} kg; review before use -->"


def _mass(est: dict) -> str:
    return fmt_exact(est["mass"]) if est["stated"] else fmt(est["mass"])


def _vec(values, exact: bool = False) -> str:
    return " ".join((fmt_exact if exact else fmt)(v) for v in values)


def _urdf_block(est: dict, com, ind: str, nl: str) -> str:
    ixx, iyy, izz = est["diag"]
    return nl.join([
        "<inertial>",
        f"{ind}  {_comment(est)}",
        f'{ind}  <origin xyz="{_vec(com[0], com[1])}" rpy="0 0 0"/>',
        f'{ind}  <mass value="{_mass(est)}"/>',
        f'{ind}  <inertia ixx="{fmt(ixx)}" ixy="0" ixz="0" iyy="{fmt(iyy)}" iyz="0" izz="{fmt(izz)}"/>',
        f"{ind}</inertial>",
    ])


def _mjcf_block(est: dict, com, ind: str, nl: str) -> str:
    return f'{_comment(est)}{nl}{ind}<inertial mass="{_mass(est)}" pos="{_vec(com[0], com[1])}" diaginertia="{_vec(est["diag"])}"/>'


def _edit_for(text: str, masked: str, fmt_name: str, link: str, est: dict, com, nl: str):
    tag = "body" if fmt_name == "mjcf" else "link"
    found = _open_tag(masked, tag, link)
    if found is None:
        return None
    start, end, selfclose = found
    block = _mjcf_block if fmt_name == "mjcf" else _urdf_block
    inertial = None if selfclose else _child_inertial(masked, tag, end)
    if inertial is not None:
        s, e = inertial
        return (s, e, block(est, com, _indent(text, s), nl))
    outer = _indent(text, start)
    ind = outer + "  "
    if selfclose:
        opened = text[start:end][:-2].rstrip() + ">"
        return (start, end, f"{opened}{nl}{ind}{block(est, com, ind, nl)}{nl}{outer}</{tag}>")
    return (end, end, f"{nl}{ind}{block(est, com, ind, nl)}")


def _solid(box) -> bool:
    """All three sides of the size box are longer than 0 (a flat box gives a zero moment)."""
    return all(box[1][i] - box[0][i] > 0 for i in range(3))


def _round_box(box, mass: float) -> bool:
    """The box estimate would itself read as a round placeholder (a cube whose moment is a power of
    ten): the corrected file would be flagged again, so no edit."""
    from robocad_check._vendor.model_checks_gaps import _round_placeholder

    return _round_placeholder(box_estimate(box, mass)["diag"], (0.0, 0.0, 0.0)) is not None


AXIS_TOL = 1e-3  # unit-axis components agree within this
RANGE_MIN = 1e-9  # the partner's range must be wider than limits_zero_range's tolerance


def _unit(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return [x / n for x in v] if n > 0 and math.isfinite(n) else None


def _finite(value) -> bool:
    return value is not None and math.isfinite(value)


def mirrored_range(joint: str, joints: list[dict], blocked: set[str]):
    """(lower, upper, partner, flipped) for a zero-range ``joint`` from its left/right mirror joint,
    else None. ``joints``: every joint in file order as ``{"name", "kind", "parent", "child",
    "axis", "lower", "upper", "xyz", "rpy"}``; ``blocked``: joints whose range must not be copied."""
    from robocad_check._vendor.model_checks_gaps import _apply, _chain, _mirror_axis, _pose_in, mirror_pairs

    by_name = {item["name"]: item for item in joints}
    partner = None
    for left, right in mirror_pairs([item["name"] for item in joints]):
        if joint in (left, right):
            partner = right if joint == left else left
    if partner is None or partner in blocked or joint not in by_name:
        return None
    mine, theirs = by_name[joint], by_name[partner]
    if mine["kind"] != theirs["kind"] or mine["kind"] not in ("revolute", "prismatic"):
        return None
    lower, upper = theirs["lower"], theirs["upper"]
    if not (_finite(lower) and _finite(upper)) or upper - lower <= RANGE_MIN:
        return None
    attach: dict[str, list[dict]] = {}
    for item in joints:
        attach.setdefault(item["child"], []).append(item)
    chain_mine, chain_theirs = _chain(mine["child"], attach), _chain(theirs["child"], attach)
    if chain_mine is None or chain_theirs is None:
        return None
    common = next((link for link in chain_mine[1:] if link in chain_theirs[1:]), None)
    if common is None:
        return None
    rot_mine, pos_mine = _pose_in(common, chain_mine, attach)
    rot_theirs, pos_theirs = _pose_in(common, chain_theirs, attach)
    axis = _mirror_axis(pos_mine, pos_theirs)
    a_mine, a_theirs = _unit(_apply(rot_mine, mine["axis"])), _unit(_apply(rot_theirs, theirs["axis"]))
    if axis is None or a_mine is None or a_theirs is None:
        return None
    reflected = [-v if i == axis else v for i, v in enumerate(a_theirs)]
    if all(abs(a_mine[i] - reflected[i]) <= AXIS_TOL for i in range(3)):
        flipped = mine["kind"] == "revolute"
    elif all(abs(a_mine[i] + reflected[i]) <= AXIS_TOL for i in range(3)):
        flipped = mine["kind"] == "prismatic"
    else:
        return None
    return ((-upper, -lower, partner, True) if flipped else (lower, upper, partner, False))


_ATTR = r"""\b{name}\s*=\s*(?:"([^"]*)"|'([^']*)')"""


def _limit_edit(text: str, masked: str, joint: str, lower: float, upper: float, partner: str, flipped: bool, nl: str):
    """Replace the lower and upper values of ``<joint name=joint>``'s direct ``<limit>`` (quote style
    kept), with an XML comment before it naming where the range came from."""
    found = _open_tag(masked, "joint", joint)
    if found is None or found[2]:
        return None
    close = masked.find("</joint>", found[1])
    limit = re.search(r"<limit(?=[\s/>])[^>]*>", masked[found[1]:close if close >= 0 else len(masked)])
    if limit is None:
        return None
    s, e = found[1] + limit.start(), found[1] + limit.end()
    tag = text[s:e]
    for attr, value in (("lower", lower), ("upper", upper)):
        hit = re.search(_ATTR.format(name=attr), tag)
        if hit is None:
            return None
        group = 1 if hit.group(1) is not None else 2
        tag = tag[: hit.start(group)] + fmt_exact(value) + tag[hit.end(group):]
    how = f"range mirrored from {partner} (signs flipped)" if flipped else f"range copied from {partner}"
    note = f"<!-- RoboCAD estimate: {how}; review before use -->"
    line_start = text.rfind("\n", 0, s) + 1
    before = text[line_start:s]
    sep = nl + before if before.strip(" \t") == "" else ""
    return (s, e, note + sep + tag)


def _rows_by_id(rows):
    return {row["id"]: row for row in rows}


def _names_of(items, field: str) -> list[str]:
    """Names from a row's list: plain strings, or dicts carrying ``field``."""
    out = []
    for item in items or []:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and isinstance(item.get(field), str):
            out.append(item[field])
    return out


def _listed(row: dict | None, key: str, field: str | None = None) -> list[str]:
    if not row or row["status"] not in ("fail", "warn"):
        return []
    values = row["measured"].get(key) or []
    return [item[field] if field else item for item in values]


FRAME_FIRE = 2.0  # the stated tensor must exceed the CoM bound by this factor on some axis (the inertia_frame row uses 1.5)
FRAME_FIT = 0.5  # the corrected tensor must sit inside this share of the bound on every axis (the row uses 1.0)


def frame_shift(link: dict, box) -> list[float] | None:
    """Corrected tensor (ixx, iyy, izz, 0, 0, 0) for a link whose stated tensor is about the link
    origin, or None. A link is fixed only when every condition holds:

    * its inertial is written in the file with mass > 0, a stated CoM inside its box, and no rotation;
    * its box comes from a mesh the link names (a primitive box is not used here);
    * the stated tensor passes the CoM bound (m times the box spread about the CoM, per axis) by FRAME_FIRE
      on some axis: no body inside the box can have that tensor about its CoM;
    * the diagonal with the parallel-axis term removed, diag(J - m (|d|^2 I - d d^T)), sits inside
      FRAME_FIT of the bound on every axis, is positive, and obeys the triangle inequality.

    Only the diagonal is written; the products are set to 0 (10 Dec 2026). The file's products were
    stated about the link origin too, and the fixer cannot check them against the solid (it has the
    mesh box, not the mesh's inertia). On Piper X link2 (agilexrobotics/agx_arm_urdf#3) the moved
    products disagree with the mesh: ixz +7.7e-4 from the file against -1.1e-4 from the mesh, so
    carrying them through the shift wrote a wrong tensor. Every shifted Piper mesh is open (not
    watertight), so a closed-mesh check would not have decided them either.

    Every number is read from the file or computed from it. Nothing is guessed."""
    if not link.get("explicit") or not link.get("meshed"):
        return None
    mass, com, stated = link.get("mass"), link.get("com"), link.get("inertia")
    if mass is None or not mass > 0 or com is None or stated is None or box is None:
        return None
    if any(v != 0.0 for v in (link.get("rpy") or (0.0, 0.0, 0.0))):
        return None
    if not _solid(box) or any(com[i] < box[0][i] or com[i] > box[1][i] for i in range(3)):
        return None
    spread = [(box[1][i] - com[i]) * (com[i] - box[0][i]) for i in range(3)]
    bound = [mass * (spread[1] + spread[2]), mass * (spread[0] + spread[2]), mass * (spread[0] + spread[1])]
    if not any(stated[i] > FRAME_FIRE * bound[i] for i in range(3)):
        return None
    dx, dy, dz = com
    corrected = [
        stated[0] - mass * (dy * dy + dz * dz),
        stated[1] - mass * (dx * dx + dz * dz),
        stated[2] - mass * (dx * dx + dy * dy),
        0.0,
        0.0,
        0.0,
    ]
    if not all(corrected[i] <= FRAME_FIT * bound[i] for i in range(3)):
        return None
    if not all(corrected[i] > 0.0 for i in range(3)):
        return None
    a, b, c = sorted(corrected[:3])
    if not a + b > c:
        return None
    return corrected


_INERTIA_TAG = re.compile(r"<inertia\b[^>]*/?>")


def _tensor_edit(text: str, masked: str, link: str, tensor: list[float], nl: str):
    """Replace the six inertia values of one URDF link's <inertia> element. The origin and the mass
    of the inertial are kept as the file states them."""
    found = _open_tag(masked, "link", link)
    if found is None:
        return None
    start, end, selfclose = found
    if selfclose:
        return None
    inertial = _child_inertial(masked, "link", end)
    if inertial is None:
        return None
    s, e = inertial
    tag = _INERTIA_TAG.search(masked, s, e)
    if tag is None:
        return None
    ixx, iyy, izz, ixy, ixz, iyz = tensor
    replacement = f'<inertia ixx="{fmt(ixx)}" ixy="{fmt(ixy)}" ixz="{fmt(ixz)}" iyy="{fmt(iyy)}" iyz="{fmt(iyz)}" izz="{fmt(izz)}"/>'
    return (tag.start(), tag.end(), replacement)


def plan_text(text: str, fmt_name: str, rows: list[dict], links: list[dict], boxes: dict, *, density: float | None = None,
              keyframes: list[dict] | None = None, file_name: str = "model", joints: list[dict] | None = None,
              frame_boxes: dict | None = None) -> dict:
    """The pure core of ``plan`` (the website mirrors this one). ``links`` is the file's links in
    order: ``{"name", "mass" (stated, or None when no inertial is stated), "com" (stated, or None),
    "explicit" (an inertial is written in the file), "welded" (optional, URDF: the child of a fixed
    joint), "geometry" (optional, URDF: the link has a <visual> or <collision>)}``. ``boxes`` is ``size_boxes``' box per link.
    ``keyframes`` (MJCF) is ``[{"name", "values": {joint: qpos}}]``. ``joints`` (URDF) is every joint
    for ``mirrored_range``."""
    by_id = _rows_by_id(rows)
    estimate = []
    for rid, key, field in (("inertia_too_large", "too_large", "link"), ("inertia_pd", "not_positive_definite", None), ("inertia_triangle", "violations", None)):
        estimate += _listed(by_id.get(rid), key, field)
    needs_mass = _listed(by_id.get("mass_nonpositive"), "nonpositive") + _listed(by_id.get("inertial_missing"), "missing")
    placeholder = by_id.get("inertia_placeholder")
    flagged = bool(placeholder) and placeholder["status"] in ("fail", "warn")
    removable = _names_of(placeholder["measured"].get("zero_mass_tensor"), "link") if flagged else []
    round_links = _names_of(placeholder["measured"].get("round_placeholder"), "link") if flagged else []
    # a mesh that looks like millimetres gives a size box 1000x too big: no estimate from it
    unscaled = _listed(by_id.get("mesh_scale"), "suspects", "link")
    masked = mask(text)
    nl = "\r\n" if "\r\n" in text else "\n"
    edits: list[tuple[int, int, str]] = []
    patched_links: list[str] = []
    # links with a <visual> or <collision>: the zero-mass sentence adds that MuJoCo infers a mass from it
    shaped = {link["name"] for link in links if link.get("geometry")}
    for link in links:
        name = link["name"]
        if not name:
            continue
        if fmt_name == "urdf" and name in removable and link.get("welded") and link["explicit"] and link["mass"] is not None and link["mass"] == 0:
            continue  # no edit: without an <inertial> PyBullet gives the link 1 kg
        box = boxes.get(name)
        if box is None:
            continue
        volume = 1.0
        for i in range(3):
            volume *= box[1][i] - box[0][i]
        stated_mass = link["explicit"] and link["mass"] is not None and link["mass"] > 0
        if name in estimate and stated_mass:
            mass, stated = link["mass"], True
        elif name in round_links and stated_mass and name not in unscaled and _solid(box) and not _round_box(box, link["mass"]):
            mass, stated = link["mass"], True
        elif name in needs_mass and density is not None and density > 0 and volume > 0:
            mass, stated = density * volume, False
        else:
            continue
        est = box_estimate(box, mass, stated)
        kept = link["explicit"] and link["com"] is not None
        com = (link["com"], True) if kept else (est["centre"], False)
        edit = _edit_for(text, masked, fmt_name, name, est, com, nl)
        if edit is None:
            continue
        edits.append(edit)
        patched_links.append(name)
    shifted: list[str] = []
    for link in links:
        name = link.get("name")
        if not name or name in patched_links:
            continue
        tensor = frame_shift(link, (frame_boxes or {}).get(name))
        if tensor is None:
            continue
        edit = _tensor_edit(text, masked, name, tensor, nl)
        if edit is None:
            continue
        edits.append(edit)
        shifted.append(name)
    mirrored: dict[str, tuple[str, bool]] = {}
    if fmt_name == "urdf" and joints:
        zero = _listed(by_id.get("limits_zero_range"), "joints")
        limits = by_id.get("limits")
        blocked = set(zero) | set(_listed(limits, "placeholder")) | set(_listed(limits, "inverted"))
        for name in zero:
            found = mirrored_range(name, joints, blocked)
            if found is None:
                continue
            edit = _limit_edit(text, masked, name, found[0], found[1], found[2], found[3], nl)
            if edit is not None:
                edits.append(edit)
                mirrored[name] = (found[2], found[3], not _effort_and_velocity_set(name, joints))
    edits.sort(key=lambda item: item[0])
    patched = text
    for start, end, replacement in reversed(edits):
        patched = patched[:start] + replacement + patched[end:]
    sentences = fix_sentences(rows, fmt_name, set(patched_links), density=density, keyframes=keyframes or [], mirrored=mirrored, shaped=shaped)
    if shifted:
        sentences.append({"id": "inertia_frame", "status": "fix", "text": (
            f"Moved the inertia of {names(shifted)} to the centre of mass and wrote the diagonal only: the stated tensor was about the link origin, "
            "and the products of inertia, stated there too, cannot be checked against the solid, so they are set to 0 (needs your number from the CAD).")})
    return {
        "edits": [{"start": s, "end": e, "text": t} for s, e, t in edits],
        "patched": patched,
        "patched_links": patched_links,
        "shifted_links": shifted,
        "patched_joints": list(mirrored),
        "diff": unified_diff(text, edits, file_name),
        "sentences": sentences,
    }


def plan(path: str | Path, rows: list[dict], *, mesh_diagonals=None, mesh_boxes=None, density: float | None = None,
         frame_mesh_boxes=None) -> dict:
    """Sentences, edits, corrected text and diff for a model file and its check rows.

    ``frame_mesh_boxes``: the tier-1 mesh boxes (``meshes.measure(...).com_boxes``) the CoM rows use.
    The frame-shift gate reads its boxes from these, so it sees the same boxes the inertia_frame row
    would; ``mesh_boxes`` (the extra boxes) only sizes the estimate edits."""
    from robocad_check._vendor import model_checks, model_checks_extra, mjcf_reader

    path = Path(path)
    text = path.read_bytes().decode("utf-8")
    is_mjcf = path.suffix.lower() in (".xml", ".mjcf")
    boxes, _ = model_checks_extra.size_boxes(path, mesh_diagonals=mesh_diagonals, mesh_boxes=mesh_boxes)
    frame_boxes = {}
    if frame_mesh_boxes and not is_mjcf:
        frame_boxes, _ = model_checks_extra.size_boxes(path, mesh_diagonals=None, mesh_boxes=frame_mesh_boxes)
    keyframes: list[dict] = []
    if is_mjcf:
        doc = mjcf_reader.read_mjcf(path)
        links = [
            {"name": doc.body_name(b.index) if b.name else "", "mass": b.inertial["mass"] if b.inertial else None,
             "com": b.inertial["pos"] if b.inertial else None, "explicit": b.inertial is not None}
            for b in doc.bodies[1:]
        ]
        layout = mjcf_reader.qpos_layout(doc)
        for key in doc.keyframes:
            qpos = key["qpos"] or []
            values = {name: qpos[address] for name, address, width in layout if width == 1 and address < len(qpos)}
            keyframes.append({"name": key["name"], "values": values})
    else:
        from robocad_check._vendor.model_checks_gaps import urdf_frames

        model = model_checks.load_urdf(path)
        welded = {joint.child for joint in model.joints if joint.kind == "fixed"}
        shaped = _links_with_geometry(path)
        frames = {item["name"]: item for item in (urdf_frames(path) or {"joints": []})["joints"]}
        joints = [
            {"name": j.name, "kind": j.kind, "parent": j.parent, "child": j.child, "axis": tuple(j.axis) if len(j.axis) == 3 else (0.0, 0.0, 0.0),
             "lower": j.lower, "upper": j.upper, "effort": j.effort, "velocity": j.velocity,
             "xyz": frames.get(j.name, {}).get("xyz", (0.0, 0.0, 0.0)),
             "rpy": frames.get(j.name, {}).get("rpy", (0.0, 0.0, 0.0))}
            for j in model.joints
        ]
        link_frames = urdf_frames(path) or {}
        mesh_names = set(link_frames.get("names_mesh", ()))
        mesh_sized = set(frame_mesh_boxes or {})
        links = [
            {"name": name, "mass": link.mass_kg if link.has_inertial and link.stated_mass else None,
             "com": tuple(link.com_m) if link.has_inertial else None, "explicit": link.has_inertial, "welded": name in welded,
             "geometry": name in shaped,
             "inertia": tuple([*link.inertia_diag, *link.inertia_offdiag]) if link.has_inertial else None,
             "rpy": tuple(link_frames.get("inertial_rpy", {}).get(name, (0.0, 0.0, 0.0))),
             "meshed": name in mesh_names and name in mesh_sized}
            for name, link in model.links.items()
        ]
    return plan_text(text, "mjcf" if is_mjcf else "urdf", rows, links, boxes, density=density, keyframes=keyframes, file_name=path.name,
                     joints=None if is_mjcf else joints, frame_boxes=frame_boxes)


def _links_with_geometry(path: Path) -> set[str]:
    """URDF links with a <visual> or <collision> element (empty for an unreadable file)."""
    from defusedxml import ElementTree as ET

    try:
        root = ET.parse(str(path)).getroot()
    except Exception:
        return set()
    return {element.get("name") or "" for element in root.findall("link")
            if element.find("visual") is not None or element.find("collision") is not None}


# ------------------------------------------------------------------------------------------------
# The unified diff, built from the edits

def _split_lines(text: str) -> list[str]:
    return text.splitlines(keepends=True) if text else []


def unified_diff(text: str, edits, file_name: str) -> str:
    if not edits:
        return ""
    lines = _split_lines(text)
    starts = [0]
    for line in lines[:-1]:
        starts.append(starts[-1] + len(line))
    if not lines:
        starts = [0]

    def line_of(position: int) -> int:
        return max(0, bisect.bisect_right(starts, position) - 1)

    def line_end(index: int) -> int:
        return starts[index + 1] if index + 1 < len(starts) else len(text)

    groups: list[list] = []
    for start, end, replacement in sorted(edits, key=lambda item: item[0]):
        first = line_of(start)
        last = line_of(end - 1) if end > start else first
        if groups and first <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], last)
            groups[-1][2].append((start, end, replacement))
        else:
            groups.append([first, last, [(start, end, replacement)]])
    changes = []
    for first, last, items in groups:
        cursor = starts[first] if lines else 0
        chunk = ""
        for start, end, replacement in items:
            chunk += text[cursor:start] + replacement
            cursor = end
        chunk += text[cursor:line_end(last)] if lines else ""
        old = lines[first:last + 1]
        new = _split_lines(chunk)
        lo = first
        while old and new and old[0] == new[0]:
            old, new = old[1:], new[1:]
            lo += 1
        while old and new and old[-1] == new[-1]:
            old, new = old[:-1], new[:-1]
        changes.append((lo, lo + len(old), new))

    hunks: list[list] = []
    for change in changes:
        if hunks and change[0] - hunks[-1][-1][1] <= 2 * CONTEXT:
            hunks[-1].append(change)
        else:
            hunks.append([change])

    def show(prefix: str, line: str) -> list[str]:
        body = line[:-2] if line.endswith("\r\n") else line[:-1] if line.endswith("\n") else line
        out = [prefix + body]
        if not line.endswith("\n"):
            out.append("\\ No newline at end of file")
        return out

    def span(start: int, length: int) -> str:
        beginning = start + 1
        if length == 1:
            return f"{beginning}"
        if length == 0:
            beginning -= 1
        return f"{beginning},{length}"

    out = [f"--- a/{file_name}", f"+++ b/{file_name}"]
    delta = 0
    for hunk in hunks:
        old_lo = max(0, hunk[0][0] - CONTEXT)
        old_hi = min(len(lines), hunk[-1][1] + CONTEXT)
        inner = sum(len(new) - (hi - lo) for lo, hi, new in hunk)
        body: list[str] = []
        cursor = old_lo
        for lo, hi, new in hunk:
            for line in lines[cursor:lo]:
                body += show(" ", line)
            for line in lines[lo:hi]:
                body += show("-", line)
            for line in new:
                body += show("+", line)
            cursor = hi
        for line in lines[cursor:old_hi]:
            body += show(" ", line)
        out.append(f"@@ -{span(old_lo, old_hi - old_lo)} +{span(old_lo + delta, old_hi - old_lo + inner)} @@")
        out += body
        delta += inner
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------
# One plain sentence per finding

def _estimate_clause(listed: list[str], patched: set[str]) -> str:
    done = [name for name in listed if name in patched]
    left = [name for name in listed if name not in patched]
    out = ""
    if done:
        out += f" The corrected file uses a solid-box estimate for {names(done)} (review before use)."
    if left:
        out += f" No estimate for {names(left)}: its mass or size is not known from the file."
    return out


def _mass_sentence(listed: list[str], patched: set[str], density: float | None, tail: str) -> str:
    done = [name for name in listed if name in patched]
    left = [name for name in listed if name not in patched]
    parts = []
    if done:
        parts.append(f"The corrected file gives {names(done)} a solid-box mass and inertia from {fmt(density or 0.0)} kg/m^3 (estimate, review before use).")
    if left:
        parts.append(f"Give {names(left)} its CAD mass and inertia; no mass is stated, so the corrected file does not invent one{tail}.")
    return " ".join(parts)


def _rest_sentence(item: dict, fmt_name: str, keyframes: list[dict]) -> str:
    joint, start, lower, upper = item["joint"], item["start"], item["lower"], item["upper"]
    middle = fmt((lower + upper) / 2.0)
    if fmt_name != "mjcf":
        return (f"URDF has no start pose, so simulators start {joint} at 0, outside its limits [{fmt(lower)}, {fmt(upper)}]: "
                f"set its start inside them in your launch file or simulator, for example {middle}.")
    head = f"{joint} starts at {fmt(start)} at MuJoCo's default reset (its ref), outside [{fmt(lower)}, {fmt(upper)}]:"
    for key in keyframes:
        value = key["values"].get(joint)
        if value is not None and lower <= value <= upper:
            return f"{head} reset to the file's '{key['name']}' keyframe, which puts it inside, rather than changing ref, which shifts every qpos."
    return f"{head} add a keyframe with it inside, for example {middle}, and reset to it; do not change ref, which shifts every qpos."


# 10 Dec 2026: on a URDF, a sentence that asks for a new inertia tensor says which loaders read it.
# PyBullet's loadURDF recomputes the tensor from the collision shapes unless the caller passes
# URDF_USE_INERTIA_FROM_FILE, so a corrected tensor changes nothing there without that flag.
PYBULLET_TENSOR_NOTE = " PyBullet ignores a URDF's inertia tensor unless it is loaded with URDF_USE_INERTIA_FROM_FILE; without it, PyBullet computes one from the collision shapes."
TENSOR_SENTENCE_ROWS = ("inertia_pd", "inertia_triangle", "inertia_units", "inertia_zeroish", "inertia_too_large", "inertia_repeated", "inertia_frame")


def fix_sentence(row: dict, fmt_name: str, patched: set[str], *, density: float | None = None, keyframes: list[dict] | None = None,
                 mirrored: dict | None = None, shaped: set[str] | None = None) -> str | None:
    """One plain sentence on what to change for a failing or warning row; None otherwise.
    ``patched``: links the corrected file changes; ``shaped``: links with a <visual> or <collision>
    (the zero-mass sentence adds that MuJoCo infers a mass from it). ``mirrored``: joint ->
    (partner, flipped) for zero-range joints whose range the corrected file takes from a mirror joint.
    On a URDF the tensor sentences end with ``PYBULLET_TENSOR_NOTE``."""
    text = _fix_sentence(row, fmt_name, patched, density=density, keyframes=keyframes, mirrored=mirrored, shaped=shaped)
    if text and fmt_name == "urdf" and row["id"] in TENSOR_SENTENCE_ROWS:
        text += PYBULLET_TENSOR_NOTE
    return text


def _fix_sentence(row: dict, fmt_name: str, patched: set[str], *, density: float | None = None, keyframes: list[dict] | None = None,
                  mirrored: dict | None = None, shaped: set[str] | None = None) -> str | None:
    if row["status"] not in ("fail", "warn"):
        return None
    m = row["measured"]
    rid = row["id"]
    if rid == "parse":
        return "Fix the XML so the file parses, then check it again."
    if rid == "mesh_missing":
        return f"Add the missing mesh file(s) {names(m.get('missing', []))} with the paths the model names."
    if rid == "mass_nonpositive":
        return _mass_sentence(m.get("nonpositive", []), patched, density, "")
    if rid == "mass_tiny":
        return f"Check the mass of {names(m.get('under_1g', []))}: under 1 g on a moving link is often grams written as kilograms."
    if rid == "inertia_pd":
        listed = m.get("not_positive_definite", [])
        return f"Recompute the inertia of {names(listed)} from the CAD solid: it is not positive definite, which no real body has." + _estimate_clause(listed, patched)
    if rid == "inertia_triangle":
        listed = m.get("violations", [])
        return f"Recompute the inertia of {names(listed)} from the CAD solid: one principal moment is larger than the other two together, which no real body has." + _estimate_clause(listed, patched)
    if rid == "inertia_units":
        return f"Check the inertia units of {names([item['link'] for item in m.get('outside', [])])}: the values are far from mass x size squared (g mm^2 written as kg m^2 is a common cause)."
    if rid == "inertia_zeroish":
        return f"Fill in the full inertia of {names(m.get('under_1e-9', []))}: a diagonal term near zero can make the simulator unstable."
    if rid == "com_outside":
        return f"Move the centre of mass of {names([item['link'] for item in m.get('outside', [])])} inside its link: re-export the inertial origin in the link frame."
    if rid == "mesh_scale":
        return f'Add scale="0.001 0.001 0.001" to the meshes of {names([item["link"] for item in m.get("suspects", [])])}, or export them in metres: they look like millimetres.'
    if rid == "axis_invalid":
        parts = []
        if m.get("zero_axis"):
            parts.append(f"Give {names(m['zero_axis'])} a unit axis such as 0 0 1: a zero axis has no direction.")
        if m.get("not_unit"):
            parts.append(f"Normalise the axis of {names([item['joint'] for item in m['not_unit']])} to length 1.")
        return " ".join(parts)
    if rid == "limits":
        parts = []
        if m.get("missing"):
            parts.append(f"Write the datasheet limits for {names(m['missing'])}.")
        if m.get("inverted"):
            parts.append(f"Swap lower and upper on {names(m['inverted'])}.")
        if m.get("placeholder"):
            parts.append(f"Replace the placeholder +-pi limits on {names(m['placeholder'])} with the real ones.")
        return " ".join(parts)
    if rid == "effort_velocity":
        joints = m.get("joints", [])
        if fmt_name == "mjcf":
            # the MJCF row (model_checks_v2.mjcf_joint_rows) names unbounded and gear-0 joints
            parts = []
            if m.get("unbounded"):
                parts.append(f"Bound the force on {names(m['unbounded'])}: add a forcerange to its actuator, or actuatorfrcrange to the joint, from the datasheet.")
            if m.get("zero_gear"):
                parts.append(f"Give the actuator of {names(m['zero_gear'])} a non-zero gear: with gear 0 it never moves the joint.")
            if not parts:
                parts.append(f"Add actuatorfrcrange from the datasheet to {names(joints)}.")
            return " ".join(parts) + " MJCF has no joint velocity limit, so keep one in your controller."
        return f"Write the datasheet effort and velocity limits for {names(joints)}."
    if rid == "tree":
        parts = []
        if m.get("duplicates"):
            parts.append(f"Rename the duplicated links {names(m['duplicates'])}.")
        roots = m.get("roots", [])
        if len(roots) == 0:
            parts.append("Give the model one root link: every link is some joint's child, so the tree has a loop or no base.")
        elif len(roots) > 1:
            parts.append(f"Join {names(roots)} into one tree with one root: each extra root floats free.")
        if m.get("unresolved_joint_ends"):
            parts.append(f"Fix the joints {names(m['unresolved_joint_ends'])}: they name links that do not exist.")
        if m.get("cycles"):
            parts.append(f"Break the loop through {names(m['cycles'])}.")
        return " ".join(parts)
    if rid == "urdf_vs_mjcf":
        return f"Regenerate both files from the same source: {len(m.get('differences', []))} link value(s) differ by more than 2%."
    if rid == "urdf_vs_mjcf_joints":
        differences = m.get("differences", [])
        # a joint matched under another MJCF name (model_checks_joints.name_key) is named both ways
        label = lambda item: f"{item['joint']} ({item['mjcf_joint']} in the MJCF)" if item.get("mjcf_joint") else item["joint"]  # noqa: E731
        joints = list(dict.fromkeys(label(item) for item in differences))
        text = f"Make {names(joints)} match in both files: {len(differences)} joint value(s) differ by more than 2%, and which file is right needs your number."
        one_side = [f"{label(item)} {item['field']} ({'URDF' if item['side'] == 'urdf' else 'MJCF'})" for item in m.get("one_side", [])]
        if one_side:
            # the fixer edits one file and never picks a side: it names the values, it does not copy them
            text += f" Stated in one file only: {names(one_side)}; copy a value across only if the other file should hold it too."
        return text
    if rid == "inertia_too_large":
        listed = [item["link"] for item in m.get("too_large", [])]
        return f"Recompute the inertia of {names(listed)} from the CAD solid: it is larger than any body of that size and mass can have." + _estimate_clause(listed, patched)
    if rid == "inertia_repeated":
        groups = [f"{names(group['links'])} share one tensor though their sizes differ {fmt(group['size_spread'])}x" for group in m.get("groups", [])]
        return "Give each link its own inertia from its own CAD solid: " + "; ".join(groups) + "."
    if rid == "inertial_missing":
        return _mass_sentence(m.get("missing", []), patched, density, " (PhysX would use 1 kg)")
    if rid == "rest_outside_limits":
        return " ".join(_rest_sentence(item, fmt_name, keyframes or []) for item in m.get("outside", []))
    if rid == "mass_ratio":
        return " ".join(
            f"Check the masses across {item['joint']} ({item['parent']} and {item['child']} are {fmt(item['ratio'])}x apart): a light link on a heavy one can make the solver unstable."
            for item in m.get("pairs", [])
        )
    if rid == "limits_zero_range":
        return _zero_range_sentence(m.get("joints", []), mirrored or {})
    if rid == "inertia_placeholder":
        return _placeholder_sentence(m, patched, shaped or set())
    if rid == "inertia_mirror":
        return " ".join(
            f"Check {item['left']} and {item['right']} against the CAD: they are placed as mirror images but their {_mirror_fields(item['fields'])} do not mirror (needs your number)."
            for item in m.get("flagged", [])
        )
    if rid == "inertia_frame":
        return (f"Write the inertia of {names([item['link'] for item in m.get('links', [])])} about the centre of mass: the stated tensor only fits about the link origin. "
                "The row lists the tensor with the parallel-axis term removed; check it against the CAD.")
    if rid == "name_chars":
        count = len(m.get("bad_names", []))
        return (f"Rename the {count} link or joint name(s) this row lists: drop the quote mark, angle bracket, ampersand, backtick, "
                "control character or edge space (often a leftover XML escape such as &quot;), and rename every reference to them.")
    if rid == "collision_duplicate":
        return (f"Delete the repeated collision shape in {names([item['link'] for item in m.get('duplicates', [])])}: keep one copy, "
                "since every copy makes its own contacts.")
    return None


def _effort_and_velocity_set(name: str, joints: list[dict]) -> bool:
    """True when the joint states a positive effort and velocity (the copied range then makes it usable)."""
    item = next(j for j in joints if j["name"] == name)
    effort, velocity = item.get("effort"), item.get("velocity")
    return effort is not None and velocity is not None and effort > 0.0 and velocity > 0.0


def _zero_range_sentence(joints: list[str], mirrored: dict) -> str:
    done = [name for name in joints if name in mirrored]
    unset = [name for name in done if mirrored[name][2]]
    left = [name for name in joints if name not in mirrored]
    parts = []
    if done:
        sources = [f"{name} from {mirrored[name][0]}{', signs flipped' if mirrored[name][1] else ''}" for name in done]
        parts.append(f"The corrected file gives {names(done)} the range of its left/right mirror joint ({'; '.join(sources)}): "
                     "an estimate from the mirror joint, review before use.")
    if unset:
        parts.append(f"The effort and velocity on {names(unset)} are still 0, so they need your number before {'it' if len(unset) == 1 else 'they'} can move.")
    if left:
        parts.append(f"Give {names(left)} its real range from the design: lower and upper are equal, so as written it has no range "
                     "(needs your number). If a revolute joint has no limit, make it continuous; if it should not move, make it fixed.")
    return " ".join(parts)


_MIRROR_FIELDS = {"mass": "mass", "diagonal": "inertia diagonal", "products": "product-of-inertia signs"}


def _mirror_fields(fields: list[str]) -> str:
    return " and ".join(_MIRROR_FIELDS.get(field, field) for field in fields)


def _placeholder_sentence(m: dict, patched: set[str], shaped: set[str]) -> str:
    """The zero-mass clause (no edit: a link with no <inertial> is not massless to a loader) and the
    round-placeholder clause. A link with geometry (``shaped``) also gets the MuJoCo clause."""
    zero = _names_of(m.get("zero_mass_tensor"), "link")
    kept = [name for name in zero if name in shaped]
    left = [name for name in zero if name not in shaped]
    placeholder = _names_of(m.get("round_placeholder"), "link")
    estimated = [name for name in placeholder if name in patched]
    unsized = [name for name in placeholder if name not in patched]
    parts = []
    if left:
        parts.append(f"Give {names(left)} its CAD mass: it states an inertia but no mass. Do not just remove the <inertial>: "
                     "PyBullet then gives the link 1 kg (needs your number).")
    if kept:
        parts.append(f"Give {names(kept)} its CAD mass: it states an inertia but no mass. Do not just remove the <inertial>: "
                     "PyBullet then gives the link 1 kg, and MuJoCo infers a mass from its collision or visual geometry (needs your number).")
    if placeholder and not estimated:
        parts.append(f"Recompute the inertia of {names(placeholder)} from the CAD solid: one round value on every axis is a placeholder (needs your number).")
    elif placeholder:
        text = (f"Recompute the inertia of {names(placeholder)} from the CAD solid: one round value on every axis is a placeholder. "
                f"The corrected file uses a solid-box estimate for {names(estimated)} from its stated mass and size (review before use).")
        if unsized:
            text += f" No estimate for {names(unsized)}: its size is not known from the file (needs your number)."
        parts.append(text)
    return " ".join(parts)


def fix_sentences(rows: list[dict], fmt_name: str, patched: set[str], *, density: float | None = None, keyframes: list[dict] | None = None,
                  mirrored: dict | None = None, shaped: set[str] | None = None) -> list[dict]:
    out = []
    for row in rows:
        text = fix_sentence(row, fmt_name, patched, density=density, keyframes=keyframes, mirrored=mirrored, shaped=shaped)
        if text:
            out.append({"id": row["id"], "status": row["status"], "text": text})
    return out
