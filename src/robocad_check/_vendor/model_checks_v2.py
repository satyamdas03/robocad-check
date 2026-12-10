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
import sys
import tempfile
from pathlib import Path

from robocad_check._vendor import model_checks as tier1
from robocad_check._vendor import model_checks_collision as collision
from robocad_check._vendor import model_checks_extra as extra
from robocad_check._vendor import model_checks_gaps as gaps
from robocad_check._vendor import model_checks_joints as joints
from robocad_check._vendor import model_checks_sim as sim

ORDER = [
    "parse", "mesh_missing", "mass_nonpositive", "mass_tiny", "inertia_pd", "inertia_triangle",
    "inertia_units", "inertia_zeroish", "com_outside", "mesh_scale", "axis_invalid", "limits",
    "effort_velocity", "tree", "total_mass", *extra.ORDER, *gaps.ORDER, collision.COLLISION_ID, sim.SIM_ID,
]

BARE_NOTE = "MJCF reading: a body with zero mass and a zero tensor states no inertial."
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
    return {"parents": parents, "top": top, "welded": welded, "world": names[0]}


def correct_tree(row: dict, model: tier1.RobotModel, structure: dict) -> dict:
    """The ``tree`` row with MuJoCo's nesting as the tree: roots are the bodies under the world
    body, welded bodies are attached to their parent, and a joint whose parent is the world body is
    resolved. Duplicates and cycles are kept from the frozen row."""
    world = structure["world"]
    unresolved = [
        joint.name
        for joint in model.joints
        if joint.name in row["measured"]["unresolved_joint_ends"]
        and not (joint.parent == world and joint.child in model.links)
        and not (joint.child == "" and joint.parent in (*model.links, world))
    ]
    roots = list(structure["top"])
    duplicates = row["measured"]["duplicates"]
    cycles = row["measured"]["cycles"]
    bad = bool(duplicates) or len(roots) != 1 or bool(unresolved) or bool(cycles)
    measured = {
        "roots": roots,
        "duplicates": duplicates,
        "unresolved_joint_ends": unresolved,
        "cycles": cycles,
        "welded": list(structure["welded"]),
        "tier1_status": row["status"],
        "tier1_roots": row["measured"]["roots"],
    }
    if bad:
        explanation = f"the kinematic tree is malformed. {WELD_NOTE}"
    else:
        explanation = f"One root, no orphans, no cycles, no duplicate names. {WELD_NOTE}"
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
    if result.status == row["status"] and result.measured == row["measured"]:
        return row
    measured = dict(result.measured)
    measured["tier1_status"] = row["status"]
    return {"id": row["id"], "status": result.status, "measured": measured, "threshold": result.threshold, "explanation": f"{result.explanation} {WELD_NOTE}"}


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
    check = {"inertia_pd": tier1.check_inertia_pd, "inertia_zeroish": tier1.check_inertia_zeroish, "inertia_triangle": tier1.check_inertia_triangle}[row["id"]]
    bare = copy.deepcopy(model)
    if model.format == "mjcf":
        for link in bare.links.values():
            if link.mass_kg == 0.0 and all(v == 0.0 for v in link.inertia_diag) and all(v == 0.0 for v in link.inertia_offdiag):
                link.has_inertial = False
    first = check(bare)
    out = row
    if not _same(first, row):
        measured = dict(first.measured)
        measured["tier1_status"] = row["status"]
        out = {"id": row["id"], "status": first.status, "measured": measured, "threshold": first.threshold, "explanation": f"{first.explanation} {BARE_NOTE}"}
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


def correct_rows(rows: list[dict], path: str | Path) -> list[dict]:
    """Apply the v2 corrections to frozen Tier-1 rows: on MJCF the tree, mass and inertia readings
    (see the module note); on both formats the welded marker frames in the inertia rows."""
    if not is_mjcf(path):
        model = tier1.load_urdf(path)
        if model.parse_error:
            return rows
        frames = welded_frames(model, urdf_welded(model))
        rows = [word_mass_nonpositive(row, model) for row in rows]
        if not frames:
            return rows
        return [correct_inertia_row(row, model, frames) if row["id"] in INERTIA_ROWS else row for row in rows]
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


def mjcf_joint_rows(path: str | Path) -> dict[str, dict] | None:
    """``limits`` and ``effort_velocity`` for an MJCF, read from the file (``mjcf_reader``), or None when
    the file does not read, uses an element the reader does not follow, or has no hinge or slide joint
    (the frozen rows stand). Joints are named as ``load_mjcf`` names them (``joint_<index>`` unnamed)."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    if doc.error or doc.unsupported:
        return None
    every = [joint for body in doc.bodies for joint in body.joints]
    moving = [(joint.name or f"joint_{index}", joint) for index, joint in enumerate(every) if joint.type in ("hinge", "slide")]
    if not moving:
        return None
    unlimited, inverted, placeholder = [], [], []
    for name, joint in moving:
        if not joint.limited:
            unlimited.append(name)
            continue
        low, high = joint.range
        if low > high:
            inverted.append(name)
        if joint.type == "hinge" and abs(low + 3.1416) < 0.01 and abs(high - 3.1416) < 0.01:
            placeholder.append(name)
    bad = inverted or placeholder
    note = f' Unlimited by design (no range, or limited="false"): {_listed(unlimited)}.' if unlimited else ""
    limits = {
        "id": "limits", "status": "warn" if bad else "pass",
        "measured": {"examined": len(moving), "missing": [], "inverted": inverted, "placeholder": placeholder, "unlimited": unlimited},
        "threshold": {"rule": MJCF_LIMITS_RULE},
        "explanation": ("limits inverted or placeholder" if bad else "Every limited joint carries a usable range.") + note,
    }
    driving: dict[str, list] = {}
    for actuator in doc.actuators:
        if actuator.joint:
            driving.setdefault(actuator.joint, []).append(actuator)
    driven, not_actuated, unbounded, zero_gear = [], [], [], []
    for name, joint in moving:
        actuators = driving.get(joint.name, []) if joint.name else []
        if not actuators:
            not_actuated.append(name)
            continue
        driven.append(name)
        bounded = joint.actfrc_limited or any(a.forcelimited or (a.tag == "motor" and a.ctrllimited) for a in actuators)
        if not bounded:
            unbounded.append(name)
        if any(a.gear == 0.0 for a in actuators):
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
    extra_rows = [gaps.not_checked_note(as_dict(r), not_checked, examined=left) if r.id != "rest_outside_limits" else as_dict(r)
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
    extra_rows = extra.checks_extra(path, mesh_diagonals=extra_mesh_diagonals, mesh_boxes=extra_mesh_boxes)
    gap_rows = gaps.checks_gaps(path, mesh_diagonals=extra_mesh_diagonals, mesh_boxes=extra_mesh_boxes)
    if stated:
        extra_rows, gap_rows = stated[1], stated[2]
    elif gaps.mjcf_missing_meshes(path):
        extra_rows = [gaps.with_nomesh_note(row) for row in extra_rows]
        gap_rows = [gaps.with_nomesh_note(row) for row in gap_rows]
    return correct_joint_rows(correct_rows(rows, path), path) + extra_rows + gap_rows + [collision.check_collision_duplicate(path), sim.check_sim_notes(path)]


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
