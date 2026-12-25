"""Model checks, v2: the frozen Tier-1 rows, three MJCF corrections, the five extra rows, and fixes.

``model_checks.py`` is frozen by hash for audit-1 (35 of 92, ``PREREG_AUDIT.1.md``); audit replays
keep importing it directly. This layer is what the CLI and the website use:

1. run frozen Tier-1 (15 rows, 16 with a compare file), and with a compare file the joint
   comparison ``urdf_vs_mjcf_joints`` (``model_checks_joints``) right after ``urdf_vs_mjcf``;
2. on MJCF, correct three kinds of row the frozen reader gets wrong because it links bodies only
   through joints and gives every body an inertial:

   * ``tree`` - a body nested in another with no joint is *welded* to its parent (MuJoCo's rule;
     the Menagerie Panda ``hand`` in ``link7``), and a top-level joint (a free-floating base) hangs
     from the world body. Frozen Tier-1 reads the first as a second root and the second as an
     unresolved joint end, so it fails every such file.
   * ``mass_nonpositive`` - the same misreading hides the root and the welded frames, so a massless
     welded mount fails where its URDF twin (a fixed frame) is exempt. It is re-run with the
     welded bodies joined by fixed joints.
   * ``inertia_pd`` / ``inertia_zeroish`` / ``inertia_triangle`` - the frozen reader marks every
     MJCF body as stating an inertial, so a body with zero mass and a zero tensor (a welded frame;
     MuJoCo refuses one that can move) fails ``inertia_pd``. It is read as stating none, as a URDF
     frame with no ``<inertial>`` is.

   A corrected row keeps the frozen verdict in ``measured.tier1_status`` and says why it changed;
3. append the five extra rows (``model_checks_extra``);
4. append the shipped checker-gap rows (``model_checks_gaps.ORDER``: zero ranges, placeholder
   inertia; the mirror and frame rows are off after the precision run);
5. append ``collision_duplicate`` (``model_checks_collision``): a link or body that carries the same
   collision shape twice (mujoco_menagerie#379);
6. append ``sim_notes`` (``model_checks_sim``): constructs a named simulator version mishandles,
   ``info`` when one is present.

URDF rows pass through unchanged. The website mirrors this in ``RoboCAD-web/src/checks/v2.ts``.

A ``.xacro`` path is expanded first (``xacro_expand``, the site's expansion ported to Python) and
the URDF it gives is checked; the ``parse`` row notes ``"expanded_from": "xacro"``. A xacro that
cannot be expanded raises ``XacroRefused`` with the site's reason.

CLI::

    python -m robocad_check._vendor.model_checks_v2 MODEL [--package DIR] [--json] [--fix OUT] [--density KG_M3]
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import tempfile
from pathlib import Path

from robocad_check._vendor import model_checks as tier1
from robocad_check._vendor import model_checks_angle as angle
from robocad_check._vendor import model_checks_collision as collision
from robocad_check._vendor import model_checks_extra as extra
from robocad_check._vendor.mjcf_reader import principal_moments
from robocad_check._vendor import model_checks_gaps as gaps
from robocad_check._vendor import model_checks_joints as joints
from robocad_check._vendor import model_checks_load as load
from robocad_check._vendor import model_checks_sim as sim

ORDER = [
    "parse", "mesh_missing", "mass_nonpositive", "mass_tiny", "inertia_pd", "inertia_triangle",
    "inertia_units", "inertia_zeroish", "com_outside", "mesh_scale", "axis_invalid", "limits",
    "effort_velocity", "tree", "total_mass", *extra.ORDER, *gaps.ORDER, load.LOAD_ID, collision.COLLISION_ID, sim.SIM_ID,
]
# ORDER is a URDF report. An MJCF report has range_units (MJCF only) where com_far (URDF only) sits,
# 17 Dec 2026.
MJCF_ORDER = [angle.RANGE_ID if rid == load.LOAD_ID else rid for rid in ORDER]

BARE_NOTE = "MJCF reading: a body with zero mass and a zero tensor states no inertial."
TRIANGLE_NOTE = "A tensor with products of inertia is judged on its principal moments, as MuJoCo reads it."
WELD_NOTE = "MJCF reading: a body nested with no joint is welded to its parent, and a top-level joint hangs from the world body."

# A welded frame this light, with every inertia term this small, is a marker (a tool point, a sensor
# frame), not a part: the inertia rows do not judge it. Measured on SO-101 gripper_frame_link (1e-9 kg,
# zero tensor, fixed joint) and Go2W imu / radar (0 kg, zero tensor, fixed joints), 10 Dec 2026.
FRAME_MASS_MAX = 1e-6  # kg (1 mg)
FRAME_TENSOR_MAX = 1e-9  # kg.m^2, every term (inertia_zeroish's line)
FRAME_NOTE_URDF = (
    "Exempt: welded frame(s) under 1 mg with every inertia term under 1e-9 kg.m^2: {names}. "
    "Keep their <inertial>: PyBullet gives a link with none 1 kg."
)
FRAME_NOTE_MJCF = "Exempt: welded frame(s) under 1 mg with every inertia term under 1e-9 kg.m^2: {names}."


def is_mjcf(path: str | Path) -> bool:
    return Path(path).suffix.lower() in (".xml", ".mjcf")


def mjcf_structure(path: str | Path) -> dict | None:
    """Body parents, top-level bodies and welded bodies, from MuJoCo's compiled tree. Names follow
    ``load_mjcf`` (``body_<i>`` when unnamed). None when MuJoCo cannot load the file."""
    try:
        import mujoco

        mj = mujoco.MjModel.from_xml_path(str(path))
    except Exception:
        return None
    names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}" for i in range(mj.nbody)]
    parents = {names[i]: names[int(mj.body_parentid[i])] for i in range(1, mj.nbody)}
    top = [names[i] for i in range(1, mj.nbody) if int(mj.body_parentid[i]) == 0]
    welded = [names[i] for i in range(1, mj.nbody) if int(mj.body_parentid[i]) != 0 and int(mj.body_jntnum[i]) == 0]
    static = [names[i] for i in range(1, mj.nbody) if int(mj.body_parentid[i]) == 0 and int(mj.body_jntnum[i]) == 0]
    return {"parents": parents, "top": top, "welded": welded, "static": static, "world": names[0]}


def _tree_summary(roots: list[str], static: list[str]) -> str:
    """How the top level reads (12 Dec 2026): in MJCF the world body is the one root, so several
    top-level bodies (a robot and loose objects, or Apollo's empty ``world_link``) are a scene, not a
    malformed tree."""
    if len(roots) <= 1:
        return ""
    fixed = f" ({len(static)} with no joint, fixed to the world: {', '.join(static)})" if static else ""
    return f" The root is the world body: {len(roots)} top-level bodies hang from it{fixed}, as in a scene."


def correct_tree(row: dict, model: tier1.RobotModel, structure: dict) -> dict:
    """The ``tree`` row with MuJoCo's nesting as the tree: the world body is the root, so every
    top-level body hangs from it (listed in ``roots``; one with no joint is fixed to the world and
    also listed in ``static``), welded bodies are attached to their parent, and a joint whose parent
    is the world body is resolved. Duplicates, cycles and unresolved joint ends fail; how many bodies
    sit at the top level does not (12 Dec 2026: Apollo's empty ``world_link`` and a robot with a loose
    object both failed before). Duplicates and cycles are kept from the frozen row."""
    world = structure["world"]
    unresolved = [
        joint.name
        for joint in model.joints
        if joint.name in row["measured"]["unresolved_joint_ends"]
        and not (joint.parent == world and joint.child in model.links)
        and not (joint.child == "" and joint.parent in (*model.links, world))
    ]
    roots = list(structure["top"])
    static = list(structure.get("static", []))
    duplicates = row["measured"]["duplicates"]
    cycles = row["measured"]["cycles"]
    bad = bool(duplicates) or not roots or bool(unresolved) or bool(cycles)
    measured = {
        "roots": roots,
        "duplicates": duplicates,
        "unresolved_joint_ends": unresolved,
        "cycles": cycles,
        "welded": list(structure["welded"]),
        "static": static,
        "tier1_status": row["status"],
        "tier1_roots": row["measured"]["roots"],
    }
    summary = _tree_summary(roots, static)
    if bad:
        explanation = f"the kinematic tree is malformed. {WELD_NOTE}"
    else:
        explanation = f"One root, no orphans, no cycles, no duplicate names.{summary} {WELD_NOTE}"
    return {"id": "tree", "status": "fail" if bad else "pass", "measured": measured, "threshold": row["threshold"], "explanation": explanation}


# The frozen ``mass_nonpositive`` says every massless link it fails "can move", but a link welded to its
# parent by a fixed joint that names a mesh also fails (a real part with no mass, kept a fail on purpose).
# The live-site gate (10 Dec 2026) found the wording on H1's logo_link. The verdict does not change; the
# explanation names the welded links. ``RoboCAD-web/src/checks/v2.ts`` (``wordMassNonpositive``) mirrors it.
WELDED_MESH = "welded but with a mesh, so a real part with no mass"


def word_mass_nonpositive(row: dict, model: tier1.RobotModel) -> dict:
    """``mass_nonpositive`` with the welded links that fail named apart from the ones that can move.
    ``model`` carries every weld as a fixed joint. Idempotent; other rows come back as they were."""
    bad = row.get("measured", {}).get("nonpositive") or []
    if row.get("id") != "mass_nonpositive" or row.get("status") != "fail" or not bad:
        return row
    welded = []
    for name in bad:
        attaching = [joint for joint in model.joints if joint.child == name]
        if len(attaching) == 1 and attaching[0].kind == "fixed":
            welded.append(name)
    if not welded:
        return row
    moving = len(bad) - len(welded)
    parts = ([f"{moving} that can move"] if moving else []) + [f"{len(welded)} {WELDED_MESH} ({', '.join(welded)})"]
    measured = {**row["measured"], "welded_with_mesh": welded}
    return {**row, "measured": measured, "explanation": f"{len(bad)} link(s) with mass <= 0: " + "; ".join(parts) + "."}


def joined_model(model: tier1.RobotModel, structure: dict) -> tier1.RobotModel:
    """The MJCF model with each welded body joined to its parent by a fixed joint (what MuJoCo does)."""
    joined = copy.deepcopy(model)
    for name in structure["welded"]:
        joined.joints.append(tier1.ModelJoint(name=f"weld:{name}", kind="fixed", parent=structure["parents"][name], child=name))
    return joined


def correct_mass_nonpositive(row: dict, model: tier1.RobotModel, structure: dict) -> dict:
    """Re-run the frozen ``mass_nonpositive`` with each welded body joined to its parent by a fixed
    joint (what MuJoCo does with it). Unchanged rows come back as they were."""
    joined = joined_model(model, structure)
    result = tier1.check_mass_nonpositive(joined)
    status, measured, explanation = result.status, dict(result.measured), result.explanation
    static = [name for name in measured.get("nonpositive", []) if name in set(structure.get("static", []))]
    if static:  # fixed to the world: its mass never enters the dynamics (Apollo world_link, 12 Dec 2026)
        measured["nonpositive"] = [name for name in measured["nonpositive"] if name not in static]
        measured["exempt_static"] = static
        status = "fail" if measured["nonpositive"] else "pass"
        if status == "fail":
            explanation = f"{len(measured['nonpositive'])} link(s) with mass <= 0 that can move."
        else:
            explanation = "Every moving link states a positive mass."
        explanation += f" Exempt, fixed to the world (a top-level body with no joint): {', '.join(static)}."
    carried = carrying_bodies(model, structure, measured.get("nonpositive", []))
    if carried:  # MuJoCo joins welded bodies to the moving one and judges the sum (LuwuDynamics mini2s base, 13 Dec 2026)
        measured["nonpositive"] = [name for name in measured["nonpositive"] if name not in carried]
        measured["exempt_carried"] = carried
        status = "fail" if measured["nonpositive"] else "pass"
        explanation = (f"{len(measured['nonpositive'])} link(s) with mass <= 0 that can move." if status == "fail"
                       else "Every moving link states a positive mass.")
        if measured.get("exempt_static"):
            explanation += f" Exempt, fixed to the world (a top-level body with no joint): {', '.join(measured['exempt_static'])}."
        explanation += f" {CARRIED_NOTE}: {', '.join(carried)}."
    if status == row["status"] and measured == row["measured"]:
        return row
    measured["tier1_status"] = row["status"]
    return {"id": row["id"], "status": status, "measured": measured, "threshold": result.threshold, "explanation": f"{explanation} {WELD_NOTE}"}


CARRIED_NOTE = "Exempt, massless but carrying welded bodies with mass, which MuJoCo adds to it"


def carrying_bodies(model: tier1.RobotModel, structure: dict, names: list[str]) -> list[str]:
    """The massless bodies among ``names`` whose welded descendants (bodies nested with no joint, which
    MuJoCo joins to them) carry a positive mass: MuJoCo loads those, judging the joined body."""
    welded = set(structure.get("welded", []))
    children: dict[str, list[str]] = {}
    for child, parent in structure.get("parents", {}).items():
        if child in welded:
            children.setdefault(parent, []).append(child)

    def joined_mass(name: str) -> float:
        link = model.links.get(name)
        own = link.mass_kg if link is not None and link.has_inertial else 0.0
        return own + sum(joined_mass(child) for child in children.get(name, []))

    return [name for name in names if name not in welded and joined_mass(name) > 0.0]


CARRIED_URDF_NOTE = ("Exempt, massless but carrying links with mass on fixed joints, which MuJoCo, Gazebo and Isaac Lab merge into it "
                     "(a loader told to keep fixed joints apart does not)")


def carry_fixed_mass(row: dict, model: tier1.RobotModel) -> dict:
    """URDF ``mass_nonpositive`` without the massless links a joint moves whose fixed children carry the
    mass (0.1.26: a wrist link at 0 kg with a 55 g flange fixed to it). The moving body has mass once the fixed
    joints are merged. A massless link with nothing heavy fixed to it still fails, and so does a welded
    link that names a mesh. The site mirror is ``carryFixedMass`` in ``RoboCAD-web/src/checks/v2.ts``."""
    bad = row.get("measured", {}).get("nonpositive") or []
    if row.get("id") != "mass_nonpositive" or row.get("status") != "fail" or not bad:
        return row
    fixed: dict[str, list[str]] = {}
    moved = set()
    for joint in model.joints:
        if joint.kind == "fixed":
            fixed.setdefault(joint.parent, []).append(joint.child)
        else:
            moved.add(joint.child)

    def carries(name: str) -> bool:
        seen, stack = {name}, list(fixed.get(name, []))
        while stack:
            child = stack.pop()
            if child in seen:
                continue
            seen.add(child)
            link = model.links.get(child)
            if link is not None and link.mass_kg > 0.0:
                return True
            stack.extend(fixed.get(child, []))
        return False

    carried = [name for name in bad if name in moved and model.links[name].mass_kg == 0.0 and carries(name)]
    if not carried:
        return row
    left = [name for name in bad if name not in carried]
    measured = {**row["measured"], "nonpositive": left, "exempt_carried": carried, "tier1_status": row["status"]}
    explanation = f"{len(left)} link(s) with mass <= 0 that can move." if left else "Every moving body has a positive mass."
    return {**row, "status": "fail" if left else "pass", "measured": measured,
            "explanation": f"{explanation} {CARRIED_URDF_NOTE}: {', '.join(carried)}."}


def welded_frames(model: tier1.RobotModel, welded: list[str] | set[str]) -> list[str]:
    """Welded links that are markers: 0 <= mass <= FRAME_MASS_MAX and every tensor term within
    FRAME_TENSOR_MAX. ``welded`` is the URDF children of fixed joints, or MuJoCo's welded bodies."""
    out = []
    for name in welded:
        link = model.links.get(name)
        if link is None or not link.has_inertial:
            continue
        terms = (*link.inertia_diag, *link.inertia_offdiag)
        if 0.0 <= link.mass_kg <= FRAME_MASS_MAX and all(abs(v) <= FRAME_TENSOR_MAX for v in terms):
            out.append(name)
    return sorted(out)


def exempt_frames_too_large(row: dict, frames: list[str], fmt: str) -> dict:
    """``inertia_too_large`` without the welded marker frames (0.1.24, 18 Dec 2026). A dummy frame stated
    as 1e-12 kg with a 1e-12 kg.m^2 tensor on a sized link breaks the m x d^2 bound by a factor of 100
    and has no physical effect; the inertia rows already exempt it. Only a frame the row flagged is
    taken out (``examined`` drops by one for each); an unchanged row comes back as it was."""
    if row.get("id") != "inertia_too_large" or not frames:
        return row
    flagged = (row.get("measured") or {}).get("too_large") or []
    out_names = sorted({item["link"] for item in flagged if item.get("link") in frames})
    if not out_names:
        return row
    measured = dict(row["measured"])
    measured["too_large"] = [item for item in flagged if item.get("link") not in out_names]
    measured["examined"] = max(0, int(measured.get("examined", 0)) - len(out_names))
    measured["exempt_welded_frames"] = out_names
    n = len(measured["too_large"])
    if n:
        status, text = "fail", f"{n} link(s) carry more inertia than any body of that size and mass can have, often a copied placeholder; recompute it from the CAD solid."
    elif measured["examined"]:
        status, text = "pass", "Every examined link's inertia fits its size and mass."
    else:
        status, text = "skipped", "No link had both a positive mass and a known size, so the inertia bound was not checked."
    note = (FRAME_NOTE_MJCF if fmt == "mjcf" else FRAME_NOTE_URDF).format(names=", ".join(out_names))
    return {**row, "status": status, "measured": measured, "explanation": f"{text} {note}"}


# --- deliberate inertia scale in a xacro (0.1.25, 19 Dec 2026) --------------------------------------
# A xacro may multiply every inertia by a property set for one simulator (a quadruped's Gazebo copy uses
# sim_inertia_scale = 100 under use_gazebo_hardware, 1 on the robot). Expanded with its defaults, the x100
# tensors break the m x d^2 bound on every link; that is tuning, not a mistake. The rule: a property that
# multiplies the inertia of at least half the <inertia> tags (two or more), defined as a plain number and
# never used in a <mass>, is set to 1 and the file expanded again; when every link the row flagged then
# fits, the row passes and names the property. A scale of 1 in the default expansion changes nothing, so a
# real oversized tensor still fails.

_INERTIA_TAG = re.compile(r"<inertia\b[^>]*>", re.A)
_DIAG_ATTR = re.compile(r"\bi(?:xx|yy|zz)\s*=\s*\"\$\{([^}\"]*)\}\"", re.A)
_TIMES_NAME = re.compile(r"(?:\*\s*([A-Za-z_]\w*))|(?:([A-Za-z_]\w*)\s*\*)", re.A)
_MASS_TAG = re.compile(r"<mass\b[^>]*>", re.A)
_PROPERTY_DEF = r"(<xacro:property\s+name\s*=\s*\"{name}\"\s+value\s*=\s*\")([^\"]*)(\")"
_NUMBER = re.compile(r"^\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\s*$", re.A)


def _by_value(text: str) -> tuple[float, str]:
    return float(text), text


def inertia_scale_properties(texts: dict[str, str]) -> dict[str, list[str]]:
    """{property: the values it is defined with} for the xacro properties that scale inertias on purpose:
    each multiplies a diagonal inertia term in two or more <inertia> tags, is defined only as plain numbers
    with at least two different values (a switch, e.g. 100 for one simulator and 1 otherwise), and never
    appears in a <mass>; together they reach at least half of the <inertia> tags. Empty otherwise."""
    tags: list[set[str]] = []
    for text in texts.values():
        for tag in _INERTIA_TAG.findall(text):
            names: set[str] = set()
            for expression in _DIAG_ATTR.findall(tag):
                for a, b in _TIMES_NAME.findall(expression):
                    names.add(a or b)
            tags.append(names)
    if len(tags) < 2:
        return {}
    masses = [tag for text in texts.values() for tag in _MASS_TAG.findall(text)]
    found: dict[str, list[str]] = {}
    for name in sorted({n for names in tags for n in names}):
        if sum(name in names for names in tags) < 2:
            continue
        pattern = re.compile(_PROPERTY_DEF.format(name=re.escape(name)), re.A)
        values = [m.group(2).strip() for text in texts.values() for m in pattern.finditer(text)]
        if not values or not all(_NUMBER.match(v) for v in values) or len({float(v) for v in values}) < 2:
            continue
        if any(re.search(rf"\b{re.escape(name)}\b", tag, re.A) for tag in masses):
            continue
        found[name] = values
    reached = sum(bool(names & set(found)) for names in tags)
    return found if found and 2 * reached >= len(tags) else {}


def force_properties(text: str, names: list[str], value: str = "1") -> str:
    """``text`` with every plain definition of each xacro property in ``names`` set to ``value``."""
    for name in names:
        text = re.compile(_PROPERTY_DEF.format(name=re.escape(name)), re.A).sub(lambda m: m.group(1) + value + m.group(3), text)
    return text


def deliberate_scale_row(row: dict, rerun: dict | None, scales: dict[str, list[str]]) -> dict:
    """``inertia_too_large`` passed, naming the scale properties, when every link it flagged fits in
    ``rerun`` (the row for the expansion with each property set to 1); otherwise ``row`` unchanged."""
    if row.get("id") != "inertia_too_large" or row.get("status") != "fail" or not rerun or not scales:
        return row
    flagged = sorted({item["link"] for item in (row.get("measured") or {}).get("too_large") or [] if item.get("link")})
    still = {item.get("link") for item in (rerun.get("measured") or {}).get("too_large") or []}
    if not flagged or still & set(flagged):
        return row
    measured = dict(row["measured"])
    measured["deliberate_scale"] = {"properties": {name: sorted(set(v), key=_by_value) for name, v in sorted(scales.items())},
                                    "links": flagged}
    measured["too_large"] = []
    shown = "; ".join(f"{name} = {' or '.join(sorted(set(v), key=_by_value))}" for name, v in sorted(scales.items()))
    text = (f"Every examined link's inertia fits its size and mass with the inertia scale set to 1: the file "
            f"multiplies its inertias on purpose ({shown}), a scale chosen for one simulator, so the "
            f"{len(flagged)} link(s) it pushes past the bound are not judged as a mistake.")
    return {**row, "status": "pass", "measured": measured, "explanation": text}


def inertia_frames(path: str | Path) -> list[str]:
    """The welded marker frames of the model at ``path`` (``welded_frames``); empty when it does not read."""
    if not is_mjcf(path):
        model = tier1.load_urdf(path)
        return [] if model.parse_error else welded_frames(model, urdf_welded(model))
    model = tier1.load_mjcf(path)
    if model.parse_error:
        return []
    structure = mjcf_structure(path)
    return [] if structure is None else welded_frames(model, structure["welded"])


def urdf_welded(model: tier1.RobotModel) -> list[str]:
    """URDF links attached by a fixed joint."""
    return sorted({joint.child for joint in model.joints if joint.kind == "fixed" and joint.child})


def _same(result, row: dict) -> bool:
    return result.status == row["status"] and result.measured == row["measured"]


def correct_inertia_row(row: dict, model: tier1.RobotModel, frames: list[str] | None = None) -> dict:
    """Re-run a frozen inertia row.

    * MJCF: bodies that state nothing (mass 0 and a zero tensor, which MuJoCo only accepts on a body
      that cannot move) are read as stating no inertial, as a URDF frame with no ``<inertial>`` is read.
    * Both formats: the welded marker frames in ``frames`` (``welded_frames``) are not judged.

    Unchanged rows come back as they were; a changed row keeps the frozen verdict in ``tier1_status``."""
    check = {"inertia_pd": tier1.check_inertia_pd, "inertia_zeroish": tier1.check_inertia_zeroish, "inertia_triangle": check_inertia_triangle}[row["id"]]
    bare = copy.deepcopy(model)
    if model.format == "mjcf":
        for link in bare.links.values():
            if link.mass_kg == 0.0 and all(v == 0.0 for v in link.inertia_diag) and all(v == 0.0 for v in link.inertia_offdiag):
                link.has_inertial = False
    first = check(bare)
    out = row
    if not _same(first, row):
        notes = []
        if model.format == "mjcf" and not _same(tier1.check_inertia_triangle(bare) if row["id"] == "inertia_triangle" else first, row):
            notes.append(BARE_NOTE)
        if row["id"] == "inertia_triangle" and first.measured != tier1.check_inertia_triangle(bare).measured:
            notes.append(TRIANGLE_NOTE)
        measured = dict(first.measured)
        measured["tier1_status"] = row["status"]
        out = {"id": row["id"], "status": first.status, "measured": measured, "threshold": first.threshold,
               "explanation": " ".join([first.explanation, *notes])}
    if not frames:
        return out
    for name in frames:
        bare.links[name].has_inertial = False
    second = check(bare)
    if second.status == first.status and second.measured == first.measured:
        return out
    measured = dict(second.measured)
    measured["exempt_welded_frames"] = list(frames)
    measured["tier1_status"] = row["status"]
    note = (FRAME_NOTE_MJCF if model.format == "mjcf" else FRAME_NOTE_URDF).format(names=", ".join(frames))
    explanation = second.explanation + (f" {BARE_NOTE}" if out is not row else "") + f" {note}"
    return {"id": row["id"], "status": second.status, "measured": measured, "threshold": second.threshold, "explanation": explanation}


INERTIA_ROWS = ("inertia_pd", "inertia_zeroish", "inertia_triangle")

ROOT_NOTE = ("Exempt: the root link {name} states mass 0 and a zero tensor, so it states nothing; a loader "
             "takes it as the fixed base, and mass_nonpositive exempts it the same way.")


def bare_root(model: tier1.RobotModel) -> str | None:
    """The URDF root link when its <inertial> states mass 0 and every tensor term 0 (TriFinger Pro
    ``base_link``, "add inertial to suppress warning", 14 Dec 2026), else None."""
    root = tier1._tree_root(model)
    link = model.links.get(root) if root else None
    if link is None or not link.has_inertial or link.mass_kg != 0.0:
        return None
    if any(v != 0.0 for v in (*link.inertia_diag, *link.inertia_offdiag)):
        return None
    return root


CARRIED_TENSOR_NOTE = ("Exempt: {names} states mass 0 and a zero tensor, and the links fixed to it carry the mass, so a loader "
                       "that merges fixed joints takes their tensor; mass_nonpositive exempts it the same way.")


def carried_bare(model: tier1.RobotModel, carried: list[str]) -> list[str]:
    """The links ``mass_nonpositive`` exempts as carried (``carry_fixed_mass``) whose tensor is all zero too
    (0.1.27, 21 Dec 2026: a rotor hub with its body on a fixed joint, which MuJoCo loads)."""
    return [name for name in carried if (link := model.links.get(name)) is not None and link.has_inertial
            and all(v == 0.0 for v in (*link.inertia_diag, *link.inertia_offdiag))]


POINT_MASS_SHARE = 0.01  # of the body its fixed joints make
POINT_MASS_NOTE = ("Exempt: point mass(es), a small mass with a zero tensor on a fixed joint, at most 1% of the part they are fixed to: {names}.")


def point_masses(model: tier1.RobotModel) -> list[str]:
    """Links on fixed joints with a small mass and an all-zero tensor (0.1.27, 21 Dec 2026: the documented 1 g
    virtual links of a public wheeled biped, failed as "not positive definite"). A point mass is a real reading
    of that, and merged into a part at least 99 times heavier that has a tensor it changes nothing. A heavier
    link (a 0.1 kg sensor with a zero tensor) is still judged."""
    group = joined_groups(model)
    total = joined_masses(model)
    solid = {group[name] for name, link in model.links.items() if link.has_inertial and all(v > 0.0 for v in link.inertia_diag)}
    return sorted(name for name, link in model.links.items()
                  if link.has_inertial and group[name] in solid and 0.0 < link.mass_kg <= POINT_MASS_SHARE * total[name]
                  and all(v == 0.0 for v in (*link.inertia_diag, *link.inertia_offdiag)))


def exempt_bare_root(row: dict, model: tier1.RobotModel, root: str) -> dict:
    """``exempt_bare`` for the bare root link."""
    return exempt_bare(row, model, [root], "exempt_root", ROOT_NOTE.format(name=root))


EXEMPT_KEYS = ("exempt_welded_frames", "exempt_carried", "exempt_point_mass")


def exempt_bare(row: dict, model: tier1.RobotModel, names: list[str], key: str, note: str) -> dict:
    """Re-run ``inertia_pd`` / ``inertia_zeroish`` with the links ``names`` read as stating no inertial (and
    those the row already exempts). Unchanged rows come back as they were."""
    if row["status"] == "pass":
        return row
    check = {"inertia_pd": tier1.check_inertia_pd, "inertia_zeroish": tier1.check_inertia_zeroish}[row["id"]]
    bare = copy.deepcopy(model)
    kept = {k: row["measured"][k] for k in EXEMPT_KEYS if row["measured"].get(k)}
    for name in [*names, *(name for group in kept.values() for name in group)]:
        if name in bare.links:
            bare.links[name].has_inertial = False
    result = check(bare)
    if result.status == row["status"]:
        flagged = {k: v for k, v in result.measured.items() if isinstance(v, list)}
        before = {k: v for k, v in row["measured"].items() if isinstance(v, list) and k not in EXEMPT_KEYS}
        if flagged == before:
            return row
    measured = dict(result.measured)
    measured.update(kept)
    measured[key] = list(names)
    measured["tier1_status"] = row["measured"].get("tier1_status", row["status"])
    frames = row["measured"].get("exempt_welded_frames") or []
    frame_note = f" {FRAME_NOTE_URDF.format(names=', '.join(frames))}" if frames else ""
    carried = kept.get("exempt_carried")
    carried_note = f" {CARRIED_TENSOR_NOTE.format(names=', '.join(carried))}" if carried else ""
    points = kept.get("exempt_point_mass")
    point_note = f" {POINT_MASS_NOTE.format(names=', '.join(points))}" if points else ""
    explanation = f"{result.explanation}{frame_note}{carried_note}{point_note} {note}"
    return {"id": row["id"], "status": result.status, "measured": measured, "threshold": result.threshold, "explanation": explanation}


def check_inertia_triangle(model: tier1.RobotModel):
    """The frozen ``inertia_triangle``, judged on the principal moments when the tensor has products of
    inertia (0.1.13, 13 Dec 2026). The frozen rule sorts the diagonal only, so Galaxea R1 Lite A1Z
    ``left_arm_link6`` (ixy equal to ixx) passed while MuJoCo refuses the file: "inertia must satisfy
    A + B >= C". A tensor with a zero on the diagonal keeps the frozen reading (``inertia_zeroish``
    and ``inertia_pd`` judge it; its eigenvalues are rounding noise)."""
    bad = []
    for name, link in model.links.items():
        if not link.has_inertial:
            continue
        if any(link.inertia_offdiag) and min(link.inertia_diag) > 0.0:
            big, mid, small = principal_moments((*link.inertia_diag, *link.inertia_offdiag))
            violated = small + mid < big * (1.0 - 1e-9)
        else:
            small, mid, big = sorted(link.inertia_diag)
            violated = small + mid < big
        if violated:
            bad.append(name)
    frozen = tier1.check_inertia_triangle(model)
    if bad == frozen.measured["violations"]:
        return frozen
    return tier1._result("inertia_triangle", "fail" if bad else "pass", {"violations": bad}, frozen.threshold,
                         f"triangle inequality violated: {', '.join(bad)}" if bad else "Every stated tensor obeys the triangle inequality.")


# Mimic joints in ``effort_velocity`` (0.1.16, 14 Dec 2026). The frozen row holds every revolute,
# prismatic and continuous joint to effort and velocity, a ``<mimic>`` follower too. A mimic joint follows
# another joint and has no drive of its own, so an unstated effort or velocity on it is not a defect (HEBI
# hebi_description gripper kits: the two ``center_hub_*_inner_linkage`` joints). The follower is listed
# under ``mimic_skipped``; a mimic joint that states both is not listed. On 315 public files the warn
# cleared on 3 kits (all HEBI) and changed nowhere else. ``RoboCAD-web/src/checks/v2.ts``
# (``exemptMimicEffort``) mirrors it.
MIMIC_EFFORT_NOTE = "mimic joint(s) follow another joint and have no drive of their own, so they are not held to effort and velocity"


def joined_groups(model: tier1.RobotModel) -> dict[str, str]:
    """Each link -> one link that stands for every link fixed joints put in the same body."""
    group = {name: name for name in model.links}

    def top(name: str) -> str:
        while group[name] != name:
            name = group[name]
        return name

    for joint in model.joints:
        if joint.kind == "fixed" and joint.parent in group and joint.child in group:
            group[top(joint.child)] = top(joint.parent)
    return {name: top(name) for name in model.links}


def joined_masses(model: tier1.RobotModel) -> dict[str, float]:
    """Each link's mass with every link joined to it by fixed joints: the body a loader makes of them."""
    group = joined_groups(model)
    total: dict[str, float] = {}
    for name, link in model.links.items():
        total[group[name]] = total.get(group[name], 0.0) + max(link.mass_kg, 0.0)
    return {name: total[group[name]] for name in model.links}


JOINED_RATIO_NOTE = ("Not counted, a light link with the mass on links fixed to it, so the moving body is within 100x: joint(s)")


def joined_mass_ratio(row: dict, model: tier1.RobotModel) -> dict:
    """``mass_ratio`` without the joints whose two bodies are within 100x once fixed joints are merged
    (0.1.27, 21 Dec 2026: a 1e-9 kg placeholder welded to a 0.8 kg arm). ``model``: a URDF as read, or an MJCF
    through ``joined_model``. A pair is only ever taken off, never added."""
    pairs = (row.get("measured") or {}).get("pairs") or []
    if row.get("id") != "mass_ratio" or row.get("status") != "warn" or not pairs:
        return row
    mass = joined_masses(model)
    left, joined = [], []
    for pair in pairs:
        a, b = mass.get(pair["parent"], 0.0), mass.get(pair["child"], 0.0)
        ratio = max(a, b) / min(a, b) if min(a, b) > 0.0 else float("inf")
        if ratio > extra.MASS_RATIO_MAX:
            left.append(pair)
        else:
            joined.append({"joint": pair["joint"], "ratio": pair["ratio"], "joined_ratio": ratio})
    if not joined:
        return row
    measured = {**row["measured"], "pairs": left, "joined_ok": joined, "tier1_status": row["status"]}
    text = (f"{len(left)} moving joint(s) join links more than 100x apart in mass, which can make a simulator unstable; check both masses."
            if left else "No moving joint joins bodies more than 100x apart in mass.")
    return {**row, "status": "warn" if left else "pass", "measured": measured,
            "explanation": f"{text} {JOINED_RATIO_NOTE} {', '.join(item['joint'] for item in joined)}."}


def ratio_model(path: str | Path) -> tier1.RobotModel | None:
    """The model ``joined_mass_ratio`` reads: fixed joints as the file (URDF) or MuJoCo (MJCF) has them."""
    if not is_mjcf(path):
        model = tier1.load_urdf(path)
        return None if model.parse_error else model
    model = tier1.load_mjcf(path)
    structure = None if model.parse_error else mjcf_structure(path)
    return None if structure is None else joined_model(model, structure)


def exempt_mimic_effort(row: dict, mimic: set[str] | frozenset[str]) -> dict:
    """``effort_velocity`` with the ``<mimic>`` joints (``mimic``, by name) taken out of the flagged list.
    A row that changes keeps the frozen verdict in ``tier1_status``. Other rows come back as they were."""
    flagged = (row.get("measured") or {}).get("joints") or []
    if row.get("id") != "effort_velocity" or row.get("status") != "warn" or not flagged:
        return row
    skipped = [name for name in flagged if name in mimic]
    if not skipped:
        return row
    left = [name for name in flagged if name not in mimic]
    measured = {**row["measured"], "joints": left, "mimic_skipped": skipped, "tier1_status": row["status"]}
    note = f"{len(skipped)} {MIMIC_EFFORT_NOTE}: {', '.join(skipped)}."
    if left:
        return {**row, "measured": measured, "explanation": f"{row['explanation']}; {note}"}
    return {**row, "status": "pass", "measured": measured, "explanation": f"Every actuated joint that is not a mimic follower states effort and velocity; {note}"}


def urdf_mimic(path: str | Path) -> frozenset[str]:
    """The names of the URDF joints with a ``<mimic>`` child (empty for a file that does not read)."""
    frames = gaps.urdf_frames(path)
    return frozenset(item["name"] for item in (frames or {}).get("joints", []) if item.get("mimic"))


def correct_rows(rows: list[dict], path: str | Path) -> list[dict]:
    """Apply the v2 corrections to frozen Tier-1 rows: on MJCF the tree, mass and inertia readings
    (see the module note); on both formats the welded marker frames in the inertia rows."""
    if not is_mjcf(path):
        model = tier1.load_urdf(path)
        if model.parse_error:
            return rows
        frames = welded_frames(model, urdf_welded(model))
        rows = [word_mass_nonpositive(carry_fixed_mass(row, model), model) for row in rows]
        if any(row["id"] == "effort_velocity" and row["status"] == "warn" for row in rows):
            mimic = urdf_mimic(path)
            rows = [exempt_mimic_effort(row, mimic) for row in rows]
        if not frames:
            rows = [correct_inertia_row(row, model) if row["id"] == "inertia_triangle" else row for row in rows]
        else:
            rows = [correct_inertia_row(row, model, frames) if row["id"] in INERTIA_ROWS else row for row in rows]
        root = bare_root(model)
        # 0.1.15: only a root the mass_nonpositive row itself exempts (no inertial, or one fixed child),
        # so the note's "exempts it the same way" holds in the same report. 0.1.14 took any bare root.
        mass = next((row for row in rows if row["id"] == "mass_nonpositive"), None)
        carried = carried_bare(model, ((mass or {}).get("measured") or {}).get("exempt_carried", []))
        if carried:
            note = CARRIED_TENSOR_NOTE.format(names=", ".join(carried))
            rows = [exempt_bare(row, model, carried, "exempt_carried", note) if row["id"] in ("inertia_pd", "inertia_zeroish") else row for row in rows]
        points = point_masses(model)
        if points:
            note = POINT_MASS_NOTE.format(names=", ".join(points))
            rows = [exempt_bare(row, model, points, "exempt_point_mass", note) if row["id"] in ("inertia_pd", "inertia_zeroish") else row for row in rows]
        if root is None or mass is None or root not in (mass.get("measured") or {}).get("exempt_root", []):
            return rows
        return [exempt_bare_root(row, model, root) if row["id"] in ("inertia_pd", "inertia_zeroish") else row for row in rows]
    model = tier1.load_mjcf(path)
    if model.parse_error:
        return rows
    structure = mjcf_structure(path)
    if structure is None:
        return rows
    frames = welded_frames(model, structure["welded"])
    out = []
    for row in rows:
        if row["id"] == "tree":
            row = correct_tree(row, model, structure)
        elif row["id"] == "mass_nonpositive":
            row = word_mass_nonpositive(correct_mass_nonpositive(row, model, structure), joined_model(model, structure))
        elif row["id"] in INERTIA_ROWS:
            row = correct_inertia_row(row, model, frames)
        out.append(row)
    return out


# MJCF joint rows (10 Dec 2026, second pass). The frozen ``limits`` and ``effort_velocity`` rows judge an
# MJCF as if it were a URDF: a hinge with no range is "missing" its limits, and every joint "misses"
# effort and velocity, which MJCF does not have. Both rows are read again from the file as MuJoCo reads
# it: a hinge or slide with no range, or ``limited="false"``, is unlimited by design (listed, not a
# defect); MJCF has no joint velocity limit (not judged); the defect is a driven joint whose force
# nothing bounds (no motor ``ctrlrange``, actuator ``forcerange`` or joint ``actuatorfrcrange``) or an
# actuator with gear 0. On 23 scout MJCFs (526 hinge/slide joints) the force rule fired on one file,
# the Sharpa wave hand (22 position servos without forcerange). ``RoboCAD-web/src/checks/v2.ts``
# (``mjcfJointRows``) is the mirror.
MJCF_LIMITS_RULE = 'limited joints ordered, not placeholder +-pi; a joint with no range or limited="false" is unlimited by design'
MJCF_FORCE_RULE = (
    "every driven hinge/slide joint has a bounded force (motor ctrlrange, actuator forcerange or joint "
    "actuatorfrcrange) and a non-zero gear; MJCF has no joint velocity limit"
)
VELOCITY_NOTE = "MJCF has no joint velocity limit, so velocity is not judged here; keep one in your controller."


def _listed(names: list[str]) -> str:
    return ", ".join(names)


def _reader_joints(doc) -> tuple[list[tuple], dict[str, list[tuple[bool, bool]]]]:
    """(hinge and slide joints as (name, type, limited, range), name -> (bounded, gear 0) per driving
    actuator) read from the file. A force is bounded by the joint's actuatorfrcrange, the actuator's
    forcerange, or a control range on an actuator whose force is gain x control (a motor, or a general
    actuator with a fixed gain, no bias and no dynamics: flybody's wings, 12 Dec 2026)."""
    every = [joint for body in doc.bodies for joint in body.joints]
    driving: dict[str, list] = {}
    for actuator in doc.actuators:
        if actuator.joint:
            driving.setdefault(actuator.joint, []).append(actuator)
    moving, acts = [], {}
    for index, joint in enumerate(every):
        if joint.type not in ("hinge", "slide"):
            continue
        name = joint.name or f"joint_{index}"
        moving.append((name, joint.type, joint.limited, tuple(joint.range)))
        acts[name] = [
            (joint.actfrc_limited or a.forcelimited or (a.ctrllimited and (a.tag == "motor" or a.direct_gain is not None)), a.gear == 0.0)
            for a in (driving.get(joint.name, []) if joint.name else [])
        ]
    return moving, acts


def _compiled_joints(path: str | Path) -> tuple[list[tuple], dict[str, list[tuple[bool, bool]]]]:
    """``_reader_joints`` from the model MuJoCo compiles (includes, frames and defaults resolved)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    kinds = {int(mujoco.mjtJoint.mjJNT_HINGE): "hinge", int(mujoco.mjtJoint.mjJNT_SLIDE): "slide"}
    moving, acts, names = [], {}, {}
    for j in range(model.njnt):
        kind = kinds.get(int(model.jnt_type[j]))
        if kind is None:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
        moving.append((name, kind, bool(model.jnt_limited[j]), (float(model.jnt_range[j, 0]), float(model.jnt_range[j, 1]))))
        acts[name], names[j] = [], name
    joint_trn = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
    for a in range(model.nu):
        j = int(model.actuator_trnid[a, 0])
        if int(model.actuator_trntype[a]) not in joint_trn or j not in names:
            continue
        direct = (
            int(model.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_FIXED)
            and int(model.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_NONE)
            and int(model.actuator_dyntype[a]) == int(mujoco.mjtDyn.mjDYN_NONE)
        )
        bounded = bool(model.jnt_actfrclimited[j]) or bool(model.actuator_forcelimited[a]) or (direct and bool(model.actuator_ctrllimited[a]))
        acts[names[j]].append((bounded, float(model.actuator_gear[a, 0]) == 0.0))
    return moving, acts


def not_judged_joint_rows(unsupported: list[str], why: str) -> dict[str, dict]:
    """Skipped ``limits`` / ``effort_velocity`` rows for an MJCF whose joints could not be read."""
    note = f"Not judged: the file uses {', '.join(unsupported)}, which the plain reader does not follow, and {why}."
    measured = {"examined": 0, "unsupported": list(unsupported)}
    return {
        "limits": {"id": "limits", "status": "skipped", "measured": dict(measured), "threshold": {"rule": MJCF_LIMITS_RULE}, "explanation": note},
        "effort_velocity": {"id": "effort_velocity", "status": "skipped", "measured": dict(measured), "threshold": {"rule": MJCF_FORCE_RULE}, "explanation": f"{note} {VELOCITY_NOTE}"},
    }


def correct_units(rows: list[dict], raw: dict[str, float] | None, scaled: dict[str, float] | None) -> list[dict]:
    """Re-judge the frozen ``inertia_units`` warn on the mesh as the file scales it. The frozen row sizes
    a link by its raw mesh (``tier1_diagonals``), so a part drawn in millimetres with scale="0.001"
    read as a units error (SO-101's camera mount, 12 Dec 2026). A flagged link whose ratio falls inside
    the band once sized by its scaled mesh (``extra_diagonals``) moves to ``rescaled``; nothing is added."""
    if not raw or not scaled:
        return rows
    out = []
    for row in rows:
        if row["id"] != "inertia_units" or row["status"] != "warn":
            out.append(row)
            continue
        keep, rescaled = [], []
        for entry in row["measured"].get("outside", []):
            size, real = raw.get(entry["link"]), scaled.get(entry["link"])
            if size and real and real > 0.0 and abs(size - real) > 1e-12 * size:
                factor = size / real
                ratio = entry["ratio"] * (factor * factor)
                if 1e-3 <= ratio <= 1e3:
                    rescaled.append({"link": entry["link"], "ratio_raw": entry["ratio"], "ratio": ratio})
                    continue
            keep.append(entry)
        if not rescaled:
            out.append(row)
            continue
        measured = {**row["measured"], "outside": keep, "rescaled": rescaled}
        measured.setdefault("tier1_status", row["status"])
        lead = row["explanation"] if keep else "Inertia magnitudes are consistent with mass and size."
        names = ", ".join(r["link"] for r in rescaled)
        out.append({
            "id": row["id"], "status": "warn" if keep else "pass", "measured": measured, "threshold": row["threshold"],
            "explanation": f"{lead} Cleared once sized on the mesh as the file scales it: {names}.",
        })
    return out


# A keyframe value counts as outside when it passes a limit by more than 1% of the joint's range (at least
# 1e-6). Calibrated 12 Dec 2026 on 124 MJCFs with keyframes (342-file lead corpus + MuJoCo Menagerie): the
# reader agrees with compiled MuJoCo on every file; at 1% the Menagerie hits (wxai joint_1 2.3 mrad, lite6
# fingers 1e-5 m, g1 thumbs 2.8 mrad, all under 0.2% of their range) pass and Apollo's stand key does not.
KEYFRAME_MARGIN = 0.01


def keyframes_outside(path: str | Path) -> list[dict] | None:
    """Per keyframe, the limited hinge and slide joints its ``qpos`` puts outside their own range, read from
    the file (``mjcf_reader``). None when the file does not read or uses an element the reader does not
    follow. A key whose qpos is not as long as the model's is skipped: MuJoCo refuses it, so the parse row
    already fails (a file of keys alone, written to be included, has no joints of its own)."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    if doc.error:
        return None
    if doc.unsupported:
        return _compiled_keyframes_outside(path)
    if not doc.keyframes:
        return None
    layout = mjcf_reader.qpos_layout(doc)
    joints = {joint.name: joint for body in doc.bodies[1:] for joint in body.joints if joint.name}
    width = sum(w for _, _, w in layout)
    out = []
    for number, key in enumerate(doc.keyframes):
        qpos = key.get("qpos") or []
        name = key.get("name") or f"key {number}"
        if not qpos:
            continue  # no qpos: the key keeps each joint's qpos0
        if len(qpos) != width:
            continue
        bad = []
        for joint_name, address, size in layout:
            joint = joints.get(joint_name)
            if size != 1 or joint is None or joint.type not in ("hinge", "slide") or not joint.limited:
                continue
            value, (lower, upper) = qpos[address], joint.range
            if _outside(value, lower, upper):
                bad.append({"joint": joint_name, "value": value, "lower": lower, "upper": upper})
        if bad:
            out.append({"keyframe": name, "joints": bad})
    return out


def _outside(value: float, lower: float, upper: float) -> bool:
    margin = max(1e-6, KEYFRAME_MARGIN * abs(upper - lower))
    return value < lower - margin or value > upper + margin


def _compiled_keyframes_outside(path: str | Path) -> list[dict] | None:
    """``keyframes_outside`` for a file the reader does not follow (``<include>``, ``<frame>``): MuJoCo's
    spec keeps each key as written (an unstated qpos is empty), the compiled model gives the joints and
    ranges. None when MuJoCo is missing or does not compile the file (12 Dec 2026: Apollo is a scene
    with an include, and its robot file uses frames)."""
    try:
        import mujoco

        spec = mujoco.MjSpec.from_file(str(path))
        model = spec.compile()
    except Exception:
        return None
    out = []
    for number, key in enumerate(spec.keys):
        qpos = list(key.qpos)
        if len(qpos) != model.nq:
            continue
        bad = []
        for j in range(model.njnt):
            if int(model.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) or not model.jnt_limited[j]:
                continue
            value = float(qpos[model.jnt_qposadr[j]])
            lower, upper = (float(v) for v in model.jnt_range[j])
            if _outside(value, lower, upper):
                bad.append({"joint": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}",
                            "value": value, "lower": lower, "upper": upper})
        if bad:
            out.append({"keyframe": key.name or f"key {number}", "joints": bad})
    return out


def keyframe_rows(rows: list[dict], path: str | Path) -> list[dict]:
    """``rest_outside_limits`` on an MJCF also judges each keyframe (12 Dec 2026: Apollo's "stand" key,
    written before the hands were added, starts 13 joints outside their ranges). A key MuJoCo starts from
    with ``mj_resetDataKeyframe`` puts the robot there before the first step; the limit constraint then
    shoves the joints back. Adds nothing when no key is outside."""
    found = keyframes_outside(path)
    if not found:
        return rows
    out = []
    for row in rows:
        if row["id"] != "rest_outside_limits":
            out.append(row)
            continue
        parts = []
        for key in found:
            names = ", ".join(j["joint"] for j in key["joints"][:6]) + (f" and {len(key['joints']) - 6} more" if len(key["joints"]) > 6 else "")
            parts.append(f"Keyframe {key['keyframe']} puts {len(key['joints'])} joint(s) outside their own range ({names}).")
        lead = row["explanation"] if row["status"] == "warn" else ""
        measured = {**row["measured"], "keyframes_outside": found, "status_without_keyframes": row["status"]}
        out.append({
            "id": row["id"], "status": "warn", "measured": measured, "threshold": row["threshold"],
            "explanation": " ".join(p for p in [lead, *parts, "Check the key's qpos against the joint order (a joint added since the key was written shifts every value after it)."] if p),
        })
    return out


UNITS_WRONG = "possible unit error (e.g. g.mm^2 as kg.m^2)"


def explain_units(rows: list[dict], raw: dict[str, float] | None, scaled: dict[str, float] | None) -> list[dict]:
    """Say what a flagged ``inertia_units`` link is (12 Dec 2026, gap 5: "ratio 0.0" read as a unit error).
    A link with mass and an all-zero inertia has ratio 0: there is no unit to judge, so it moves to
    ``no_inertia`` (``inertia_zeroish`` names it). Each link still outside is named with its ratio in readable
    form, sized on its mesh as the file scales it when that is known (``ratio_scaled``)."""
    out = []
    for row in rows:
        if row["id"] != "inertia_units" or row["status"] != "warn":
            out.append(row)
            continue
        measured = dict(row["measured"])
        entries = measured.get("outside", [])
        empty = [e["link"] for e in entries if e["ratio"] == 0.0]
        keep = []
        for entry in entries:
            if entry["ratio"] == 0.0:
                continue
            size, real = (raw or {}).get(entry["link"]), (scaled or {}).get(entry["link"])
            if size and real and real > 0.0 and abs(size - real) > 1e-12 * size:
                entry = {**entry, "ratio_scaled": entry["ratio"] * (size / real) ** 2}
            keep.append(entry)
        measured["outside"] = keep
        if empty:
            measured["no_inertia"] = empty
            measured.setdefault("tier1_status", row["status"])
        parts = []
        if keep:
            named = ", ".join(f"{e['link']} (ratio {e.get('ratio_scaled', e['ratio']):.2g})" for e in keep)
            parts.append(f"{len(keep)} link(s) carry inertia far from mass x size squared, the ratio expected 0.001 to 1000: "
                         f"{named}. g mm^2 written as kg m^2 is a common cause.")
        else:
            parts.append("Inertia magnitudes are consistent with mass and size.")
        rest = row["explanation"][len(UNITS_WRONG):].strip() if row["explanation"].startswith(UNITS_WRONG) else ""
        if rest:
            parts.append(rest)
        if empty:
            parts.append(f"Not judged: {', '.join(empty)} state mass but no inertia (every diagonal term 0), so there is no unit to "
                         "check; inertia_zeroish names them.")
        out.append({**row, "status": "warn" if keep else "pass", "measured": measured, "explanation": " ".join(parts)})
    return out


def _loop_bodies(parent: list[int], first: int, second: int) -> set[int]:
    """Bodies whose joints a loop closed between ``first`` and ``second`` constrains: both tree paths up
    to (not including) their common ancestor, whose own joint moves the whole loop."""
    up = []
    node = first
    while node >= 0:
        up.append(node)
        node = parent[node]
    seen = set(up)
    other = []
    node = second
    while node >= 0 and node not in seen:
        other.append(node)
        node = parent[node]
    common = node
    return set(up[: up.index(common)] if common in up else up) | set(other)


def _closed_loop_joints_read(doc) -> set[str]:
    """Hinge and slide joints inside a loop an <equality> connect / weld / joint closes, from the file."""
    parent = [body.parent for body in doc.bodies]
    index = {doc.body_name(i): i for i in range(len(doc.bodies))}
    every = [(joint, body.index) for body in doc.bodies for joint in body.joints]
    names = {id(joint): (joint.name or f"joint_{n}") for n, (joint, _) in enumerate(every)}
    inside: set[str] = set()
    for kind, first, second in doc.equality:
        if kind == "joint":
            inside.update(name for name in (first, second) if name)
            continue
        if kind == "site" or first not in index:
            continue
        bodies = _loop_bodies(parent, index[first], index.get(second or "world", 0))
        inside.update(names[id(joint)] for joint, body in every if body in bodies)
    return inside


def _closed_loop_joints_compiled(path: str | Path) -> set[str]:
    """``_closed_loop_joints_read`` from the model MuJoCo compiles (includes resolved)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    parent = [int(model.body_parentid[b]) if b else -1 for b in range(model.nbody)]

    def body_of(kind: int, obj: int) -> int:
        if kind == int(mujoco.mjtObj.mjOBJ_SITE):
            return int(model.site_bodyid[obj])
        return obj

    inside: set[str] = set()
    for e in range(model.neq):
        kind = int(model.eq_type[e])
        a, b = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        if kind == int(mujoco.mjtEq.mjEQ_JOINT):
            for j in (a, b):
                if j >= 0:
                    inside.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}")
            continue
        if kind not in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
            continue
        objtype = int(model.eq_objtype[e]) if hasattr(model, "eq_objtype") else int(mujoco.mjtObj.mjOBJ_BODY)
        bodies = _loop_bodies(parent, body_of(objtype, a), body_of(objtype, max(b, 0)))
        for j in range(model.njnt):
            if int(model.jnt_bodyid[j]) in bodies:
                inside.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}")
    return inside


def mjcf_joint_rows(path: str | Path) -> dict[str, dict] | None:
    """``limits`` and ``effort_velocity`` for an MJCF, or None when the file does not read or has no hinge
    or slide joint (the frozen rows stand). Read from the file (``mjcf_reader``); a file that uses an
    element the reader does not follow (``<include>``, ``<frame>``) is read from compiled MuJoCo, and
    is "not judged" when MuJoCo is missing or does not compile it (12 Dec 2026: the frozen URDF rows it
    fell back to warned "effort or velocity is 0 or missing" on SO-101's scene.xml). Joints are named
    as ``load_mjcf`` names them (``joint_<index>`` unnamed)."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    if doc.error:
        return None
    if doc.unsupported:
        try:
            moving, acts = _compiled_joints(path)
        except ImportError:
            return not_judged_joint_rows(doc.unsupported, "MuJoCo is not installed")
        except Exception:
            return not_judged_joint_rows(doc.unsupported, "MuJoCo did not compile it here")
    else:
        moving, acts = _reader_joints(doc)
    if not moving:
        return None
    if doc.unsupported:
        try:
            loop = _closed_loop_joints_compiled(path)
        except Exception:
            loop = set()
    else:
        loop = _closed_loop_joints_read(doc)
    unlimited, inverted, placeholder, closed_loop = [], [], [], []
    for name, kind, limited, (low, high) in moving:
        if not limited:
            unlimited.append(name)
            continue
        if low > high:
            inverted.append(name)
        if kind == "hinge" and abs(low + 3.1416) < 0.01 and abs(high - 3.1416) < 0.01:
            # 15 Dec 2026 (Kangaroo): a passive joint inside a loop an <equality> closes takes its angle
            # from the loop, so a +-pi range there is not a missing stop.
            (closed_loop if name in loop and not acts.get(name) else placeholder).append(name)
    bad = inverted or placeholder
    note = f' Unlimited by design (no range, or limited="false"): {_listed(unlimited)}.' if unlimited else ""
    if closed_loop:
        note += (f" Passive joints in a closed loop (an <equality> sets their angle), so +-pi there is not a"
                 f" missing stop: {_listed(closed_loop)}.")
    limits = {
        "id": "limits", "status": "warn" if bad else "pass",
        "measured": {"examined": len(moving), "missing": [], "inverted": inverted, "placeholder": placeholder, "unlimited": unlimited,
                     "closed_loop": closed_loop},
        "threshold": {"rule": MJCF_LIMITS_RULE},
        "explanation": ("limits inverted or placeholder" if bad else "Every limited joint carries a usable range.") + note,
    }
    driven, not_actuated, unbounded, zero_gear = [], [], [], []
    for name, *_ in moving:
        actuators = acts.get(name, [])
        if not actuators:
            not_actuated.append(name)
            continue
        driven.append(name)
        if not any(bounded for bounded, _ in actuators):
            unbounded.append(name)
        if any(gear0 for _, gear0 in actuators):
            zero_gear.append(name)
    problems = [name for name in driven if name in unbounded or name in zero_gear]
    measured = {"examined": len(driven), "joints": problems, "unbounded": unbounded, "zero_gear": zero_gear, "not_actuated": not_actuated}
    if not driven:
        effort = {
            "id": "effort_velocity", "status": "skipped", "measured": measured, "threshold": {"rule": MJCF_FORCE_RULE},
            "explanation": f"No joint is driven by an actuator, so force bounds were not checked. {VELOCITY_NOTE}",
        }
    else:
        effort = {
            "id": "effort_velocity", "status": "warn" if problems else "pass", "measured": measured, "threshold": {"rule": MJCF_FORCE_RULE},
            "explanation": ("a driven joint has no force bound, or a gear of 0" if problems else "Every driven joint has a bounded force.")
            + (f" Not driven by an actuator: {len(not_actuated)} joint(s)." if not_actuated else "") + f" {VELOCITY_NOTE}",
        }
    return {"limits": limits, "effort_velocity": effort}


def correct_joint_rows(rows: list[dict], path: str | Path) -> list[dict]:
    """Replace the frozen MJCF ``limits`` / ``effort_velocity`` rows by ``mjcf_joint_rows``; a changed
    row keeps the frozen verdict in ``tier1_status``. A skipped frozen row (no joint read) stays."""
    if not is_mjcf(path):
        return rows
    found = mjcf_joint_rows(path)
    if found is None:
        return rows
    out = []
    for row in rows:
        new = found.get(row["id"])
        already = row.get("threshold", {}).get("rule") in (MJCF_LIMITS_RULE, MJCF_FORCE_RULE)  # the stated path corrected it
        if new is None or already or row["status"] == "skipped" and not row.get("measured", {}).get("examined"):
            out.append(row)
            continue
        if new["status"] != row["status"] or json.dumps(new["measured"]) != json.dumps(row["measured"]):
            new = {**new, "measured": {**new["measured"], "tier1_status": row["status"]}}
        out.append(new)
    return out


# A single MJCF without all its mesh files (10 Dec 2026): Tier-1, extra and gap rows run on the stated
# model (``gaps.stated_robot_model``). Tree, axis, limit and effort rows read every body; the mass and
# inertia rows leave out the bodies MuJoCo would infer a mass for (``gaps.mjcf_stated_model``) and name
# them. The v2 corrections apply as on a compiled MJCF, with the structure read from the file.
STATED_ALL = ("axis_invalid", "limits", "effort_velocity", "tree")


def stated_rows(path: str | Path) -> tuple[dict[str, dict], list[dict], list[dict]] | None:
    """(Tier-1 rows by id, extra rows, gap rows) for an MJCF with missing mesh files, or None when the
    file does not read or uses an element the reader does not follow."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    if doc.error or doc.unsupported:
        return None
    full, starts = gaps.stated_robot_model(doc)
    _, not_checked = gaps.mjcf_stated_model(path)
    trimmed = tier1.RobotModel(format="mjcf", links={k: v for k, v in full.links.items() if k not in not_checked}, joints=list(full.joints))
    structure = gaps.stated_structure(doc)
    frames = welded_frames(trimmed, structure["welded"])
    left = len(trimmed.links)  # 0: every body is not checked, so the mass and inertia rows do not run

    def as_dict(result) -> dict:
        return {"id": result.id, "status": result.status, "measured": result.measured, "threshold": result.threshold, "explanation": result.explanation}

    every = {r.id: as_dict(r) for r in tier1.run_tier1(full)}
    some = {r.id: as_dict(r) for r in tier1.run_tier1(trimmed)}
    rows: dict[str, dict] = {}
    for rid in gaps.NOMESH_COMPILED:
        if rid in gaps.NOMESH_SIZED:
            rows[rid] = {"id": rid, "status": "skipped", "measured": {}, "threshold": every[rid]["threshold"], "explanation": gaps.NOT_RUN_SIZES}
        elif rid == "tree":
            rows[rid] = correct_tree(every[rid], full, structure)
        elif rid in STATED_ALL:
            rows[rid] = correct_joint_rows([every[rid]], path)[0]
        elif rid == "mass_nonpositive":
            mass = word_mass_nonpositive(correct_mass_nonpositive(some[rid], trimmed, structure), joined_model(trimmed, structure))
            rows[rid] = gaps.not_checked_note(mass, not_checked, examined=left)
        elif rid in INERTIA_ROWS:
            rows[rid] = gaps.not_checked_note(correct_inertia_row(some[rid], trimmed, frames), not_checked, examined=left)
        else:
            rows[rid] = gaps.not_checked_note(some[rid], not_checked, examined=left)
    # extra and gap rows: links sized from every geom that can be sized (a body with a missing mesh is not)
    joined, diagonals = extra.size_boxes(path)
    boxes = {name: (box[0], box[1], diagonals[name]) for name, box in joined.items()}
    extra_rows = [gaps.not_checked_note(exempt_frames_too_large(as_dict(r), frames, "mjcf"), not_checked, examined=left) if r.id != "rest_outside_limits" else as_dict(r)
                  for r in extra.run_extra(trimmed, diagonals=diagonals, boxes=boxes, starts=starts)]
    gap_rows = [gaps.not_checked_note(as_dict(r), not_checked, examined=left) if r.id == "inertia_placeholder" else as_dict(r)
                for r in gaps.run_gaps(trimmed)]
    return rows, extra_rows, gap_rows


def checks(
    path: str | Path,
    *,
    available_meshes: set[str] | None = None,
    mesh_diagonals: dict[str, float] | None = None,
    mesh_boxes: dict | None = None,
    compare_path: str | Path | None = None,
    extra_mesh_diagonals: dict[str, float] | None = None,
    extra_mesh_boxes: dict | None = None,
    xacro_root: str | Path | None = None,
    root: str | Path | None = None,
) -> list[dict]:
    """All rows: frozen Tier-1 (corrected on MJCF), then the five extra rows, then the shipped gap
    rows. Same five-key contract. The two bounds pairs stay separate as the site keeps them: Tier-1
    bounds feed the audit-1 rows, extra bounds size links for the extra and gap rules.

    ``root``: an MJCF's mesh paths may climb with ``..`` up to this folder (``mjcf_reader.mesh_root``),
    as MuJoCo follows ``meshdir="../meshes"``. Default: the model's own folder.

    A ``.xacro`` path is expanded with ``xacro_root`` as the folder ``$(find)`` searches (default:
    the repository holding it, see ``xacro_expand.default_root``)."""
    if root is not None:
        from robocad_check._vendor import mjcf_reader

        with mjcf_reader.mesh_root(root):
            return checks(
                path, available_meshes=available_meshes, mesh_diagonals=mesh_diagonals, mesh_boxes=mesh_boxes, compare_path=compare_path,
                extra_mesh_diagonals=extra_mesh_diagonals, extra_mesh_boxes=extra_mesh_boxes, xacro_root=xacro_root,
            )
    if is_xacro(path):
        from robocad_check._vendor import xacro_expand

        text = xacro_expand.expand(path, root=xacro_root)
        return checks_expanded(
            path, text, available_meshes=available_meshes, mesh_diagonals=mesh_diagonals, mesh_boxes=mesh_boxes,
            compare_path=compare_path, extra_mesh_diagonals=extra_mesh_diagonals, extra_mesh_boxes=extra_mesh_boxes,
        )
    rows = tier1.checks(path, available_meshes=available_meshes, mesh_diagonals=mesh_diagonals, mesh_boxes=mesh_boxes, compare_path=compare_path)
    if compare_path is not None:  # right after urdf_vs_mjcf, the last Tier-1 row
        rows = [*rows, joints.check_paths(path, compare_path)]
    # An MJCF whose mesh files are missing cannot compile: its rows run on the stated model (gaps).
    stated = stated_rows(path) if is_mjcf(path) and gaps.mjcf_missing_meshes(path) else None
    rows = gaps.nomesh_rows(rows, path, compare_path, stated[0] if stated else None)
    # A URDF / MJCF pair that compiles: urdf_vs_mjcf judges each tensor in its link frame (gaps).
    if compare_path is not None and is_mjcf(path) != is_mjcf(compare_path) and not gaps.mjcf_missing_meshes(path) and not gaps.mjcf_missing_meshes(compare_path):
        rows = [gaps.compiled_compare_row(row, path, compare_path) if row["id"] == "urdf_vs_mjcf" else row for row in rows]
    elif compare_path is not None and is_mjcf(path) == is_mjcf(compare_path):
        rows = [gaps.same_format_row(row, path, compare_path) if row["id"] == "urdf_vs_mjcf" else row for row in rows]
    extra_rows = extra.checks_extra(path, mesh_diagonals=extra_mesh_diagonals, mesh_boxes=extra_mesh_boxes)
    if any(row["id"] == "inertia_too_large" and row["status"] == "fail" for row in extra_rows):
        frames = inertia_frames(path)
        extra_rows = [exempt_frames_too_large(row, frames, "mjcf" if is_mjcf(path) else "urdf") for row in extra_rows]
    if any(row["id"] == "mass_ratio" and row["status"] == "warn" for row in extra_rows):
        joined = ratio_model(path)
        extra_rows = extra_rows if joined is None else [joined_mass_ratio(row, joined) for row in extra_rows]
    gap_rows = gaps.checks_gaps(path, mesh_diagonals=extra_mesh_diagonals, mesh_boxes=extra_mesh_boxes)
    if stated:
        extra_rows, gap_rows = stated[1], stated[2]
    elif gaps.mjcf_missing_meshes(path):
        extra_rows = [gaps.with_nomesh_note(row) for row in extra_rows]
        gap_rows = [gaps.with_nomesh_note(row) for row in gap_rows]
    rows = correct_units(correct_joint_rows(correct_rows(rows, path), path), mesh_diagonals, extra_mesh_diagonals)
    rows = explain_units(rows, mesh_diagonals, extra_mesh_diagonals)
    if is_mjcf(path):
        extra_rows = keyframe_rows(extra_rows, path)
    # com_far reads the URDF text, with no mesh files (17 Dec 2026); an MJCF report carries range_units
    # (joint ranges written in radians in a degree-mode file) in its place.
    load_rows = [angle.check_range_units(path)] if is_mjcf(path) else [load.check_com_far(path)]
    return rows + extra_rows + gap_rows + load_rows + [collision.check_collision_duplicate(path), sim.check_sim_notes(path)]


def is_xacro(path: str | Path) -> bool:
    return str(path).lower().endswith(".xacro")


def checks_expanded(path: str | Path, urdf_text: str, **options) -> list[dict]:
    """The rows of the URDF a xacro at ``path`` expanded to (``urdf_text``). The URDF is checked from a
    temporary file; its path never shows in a row (the xacro's path stands in for it) and the
    ``parse`` row notes ``"expanded_from": "xacro"``."""
    with tempfile.TemporaryDirectory(prefix="robocad_xacro_") as folder:
        expanded = Path(folder) / (Path(path).name[: -len(".xacro")] or "model")
        if expanded.suffix.lower() != ".urdf":
            expanded = expanded.with_name(expanded.name + ".urdf")
        expanded.write_text(urdf_text, encoding="utf-8", newline="")
        rows = checks(expanded, **options)
        swaps = [(form, str(path)) for form in (str(expanded), expanded.as_posix())]
        swaps += [(form, "") for form in (folder, Path(folder).as_posix())]

        def clean(value):
            if isinstance(value, str):
                for old, new in swaps:
                    value = value.replace(old, new)
                return value
            if isinstance(value, dict):
                return {clean(k): clean(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return type(value)(clean(v) for v in value)
            return value

        rows = [clean(row) for row in rows]
    for row in rows:
        if row.get("id") == "parse":
            row["measured"] = {**row.get("measured", {}), "expanded_from": "xacro"}
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m robocad_check._vendor.model_checks_v2", description="Physics checks for a URDF or MJCF, with fixes.")
    parser.add_argument("model")
    parser.add_argument("--package", default=None, help="URDF: folder that holds the meshes (package:// root); sizes links for the extra rules")
    parser.add_argument("--meshes", default=None, help="folder listing the uploaded mesh files (mesh_missing)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fix", default=None, metavar="OUT", help="write a corrected copy of the model to OUT and the unified diff to OUT.diff")
    parser.add_argument("--density", type=float, default=None, help="kg/m^3; lets --fix estimate a mass for links that state none (never assumed)")
    args = parser.parse_args(argv)

    from robocad_check._vendor import model_fixes

    available = {entry.name for entry in Path(args.meshes).iterdir() if entry.is_file()} if args.meshes else None
    diagonals = boxes = None
    if args.package and not is_mjcf(args.model):
        diagonals, boxes = extra.mesh_bounds(args.model, args.package)
    rows = checks(args.model, available_meshes=available, extra_mesh_diagonals=diagonals, extra_mesh_boxes=boxes)
    plan = model_fixes.plan(args.model, rows, mesh_diagonals=diagonals, mesh_boxes=boxes, density=args.density)
    written = None
    if args.fix:
        if plan["edits"]:
            Path(args.fix).write_text(plan["patched"], encoding="utf-8", newline="")
            Path(args.fix + ".diff").write_text(plan["diff"], encoding="utf-8", newline="")
            written = args.fix
    if args.json:
        payload = {"model": args.model, "checks": rows, "fixes": plan["sentences"], "patched_links": plan["patched_links"], "fix_written": written, "diff": plan["diff"]}
        print(json.dumps(payload, indent=2))
    else:
        for row in rows:
            print(f"{row['status']:<8} {row['id']:<20} {row['explanation']}")
        if plan["sentences"]:
            print()
            print("What to change:")
            for item in plan["sentences"]:
                print(f"- {item['id']}: {item['text']}")
        if args.fix:
            print()
            if written:
                print(f"Corrected file: {written} (estimates, review before use). Diff: {written}.diff")
            else:
                print("No corrected file: nothing here can be fixed by a safe estimate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
