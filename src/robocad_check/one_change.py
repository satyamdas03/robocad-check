"""``robocad-check one-change A B --out DIR``: for a URDF / MJCF pair, one copy of B per difference.

The pair is compared as ``robocad-check --compare`` compares it (rows ``urdf_vs_mjcf`` and
``urdf_vs_mjcf_joints``). For each difference the command writes a copy of file B in which only that one
value is set to A's, and an index (``index.json`` and ``index.md``) listing each copy, the element and
value it changed, and whether the difference is gone when the pair is compared again with the copy.
The inputs are never written: copies go to DIR, which must be new or empty. The text of B is changed
only at the attributes named; nothing else in the file is rewritten.

What one value means, and what is not written (each listed in the index with the reason):

* mass: the ``<mass value>`` (URDF) or ``<inertial mass>`` (MJCF) of B's link or body.
* com: the inertial ``<origin xyz>`` (URDF) or ``<inertial pos>`` (MJCF), in the link or body frame,
  the frame the compare uses on both sides.
* inertia: the tensor in the link or body frame. URDF: the six ``<inertia>`` terms, and the inertial
  ``<origin rpy>`` set to ``0 0 0`` so the terms are in the link frame. MJCF: ``fullinertia``, with
  ``diaginertia`` and the inertial orientation removed (MuJoCo refuses both together).
* A value that the compare lumped (B's link plus fixed links with mass) is not written: no single
  element of B holds it. A value lumped on A's side is written to B's one element, as the simulator
  would see A.
* The whole-robot mass is not one value; it follows from the per-link masses.
* A body with no ``<inertial>`` (its mass comes from geoms) or a link with no ``<inertial>`` is not written.
* Joints: range, effort, damping and friction. URDF: ``<limit lower upper effort>``, ``<dynamics
  damping friction>``. MJCF: ``range``, ``damping``, ``frictionloss`` written on the ``<joint>`` element
  itself (so it holds for that joint only, even when a default class states it), in the file's angle
  unit. MJCF effort is written only when exactly one limit states it (the joint's
  ``actuatorfrcrange``, its actuator's ``forcerange``, or a motor's ``ctrlrange``), on that element; with
  more than one the effort is the tightest of them and setting one is not one change. Gains (kp, kv)
  are not written.

Exit codes: 0 done (copies written, or none to write); 2 nothing compared, bad usage or an unreadable file.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from xml.parsers import expat

from defusedxml import ElementTree as DET

from robocad_check import core
from robocad_check._vendor import mjcf_reader
from robocad_check._vendor import model_checks_gaps as gaps
from robocad_check._vendor import model_checks_v2 as v2
from robocad_check._vendor.model_checks import load_mjcf, load_urdf

MJCF_SUFFIXES = (".xml", ".mjcf")
ORIENTATIONS = ("quat", "axisangle", "euler", "xyaxes", "zaxis")


class UsageError(Exception):
    """Bad input: the message says what to pass."""


def _kind(path: Path) -> str:
    return "mjcf" if path.suffix.lower() in MJCF_SUFFIXES else "urdf"


def _fmt(value) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(_fmt(v) for v in value)
    value = float(value)
    return "0" if value == 0 else repr(value)


# ------------------------------------------------------------------------------------------------
# Minimal text edits: start-tag byte offsets from expat, attributes changed inside the tag text only

class _Node:
    def __init__(self, tag, attrs, start, parent):
        self.tag, self.attrs, self.start, self.parent, self.children = tag, attrs, start, parent, []
        self.end = None  # offset of the start tag's closing '>'

    def child(self, tag):
        hits = [c for c in self.children if c.tag == tag]
        return hits[0] if len(hits) == 1 else None


def _tag_end(data: bytes, start: int) -> int:
    quote = None
    for i in range(start, len(data)):
        c = data[i:i + 1]
        if quote:
            if c == quote:
                quote = None
        elif c in (b'"', b"'"):
            quote = c
        elif c == b">":
            return i
    raise UsageError("unterminated tag")


def parse_nodes(data: bytes) -> list[_Node]:
    DET.fromstring(data)  # refuses entity tricks before expat reads the bytes
    parser = expat.ParserCreate()
    stack: list[_Node] = []
    nodes: list[_Node] = []

    def start(tag, attrs):
        node = _Node(tag, attrs, parser.CurrentByteIndex, stack[-1] if stack else None)
        if stack:
            stack[-1].children.append(node)
        stack.append(node)
        nodes.append(node)

    def end(_tag):
        stack.pop()

    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.Parse(data, True)
    for node in nodes:
        node.end = _tag_end(data, node.start)
    return nodes


def _attr_edit(data: bytes, node: _Node, sets: dict[str, str], removes=()) -> tuple[int, int, bytes]:
    """(start, end, new tag bytes): the start tag with ``sets`` written and ``removes`` dropped."""
    text = data[node.start:node.end + 1].decode("utf-8")
    for name in removes:
        text = re.sub(rf"\s+{re.escape(name)}\s*=\s*(\"[^\"]*\"|'[^']*')", "", text)
    for name, value in sets.items():
        pattern = rf"(\s{re.escape(name)}\s*=\s*)(\"[^\"]*\"|'[^']*')"
        if re.search(pattern, text):
            text = re.sub(pattern, lambda m: f'{m.group(1)}"{value}"', text, count=1)
        else:
            tail = 2 if text.endswith("/>") else 1
            text = f'{text[:-tail].rstrip()} {name}="{value}"{text[-tail:]}'
    return node.start, node.end + 1, text.encode("utf-8")


def _insert_child(data: bytes, parent: _Node, element: str) -> tuple[int, int, bytes]:
    if data[parent.end - 1:parent.end] == b"/":
        raise _Skip(f"<{parent.tag}> is empty (self-closing); no child to add to")
    line_start = data.rfind(b"\n", 0, parent.start) + 1
    indent = re.match(rb"[ \t]*", data[line_start:parent.start]).group(0).decode() + "  "
    return parent.end + 1, parent.end + 1, f"\n{indent}{element}".encode("utf-8")


def _apply(data: bytes, edits: list[tuple[int, int, bytes]]) -> bytes:
    for start, end, text in sorted(edits, key=lambda e: e[0], reverse=True):
        data = data[:start] + text + data[end:]
    return data


class _Skip(Exception):
    """This difference is not written; the message is the reason."""


# ------------------------------------------------------------------------------------------------
# Finding B's element

def _named(nodes, tag, name, parent_tag=None):
    hits = [n for n in nodes if n.tag == tag and n.attrs.get("name") == name and (parent_tag is None or (n.parent and n.parent.tag == parent_tag))]
    if len(hits) != 1:
        raise _Skip(f"{'no' if not hits else 'more than one'} <{tag} name=\"{name}\"> in the file")
    return hits[0]


def _inertial(nodes, kind, name):
    owner = _named(nodes, "link", name, "robot") if kind == "urdf" else _named(nodes, "body", name)
    inertial = owner.child("inertial")
    if inertial is None:
        raise _Skip(f"{'link' if kind == 'urdf' else 'body'} {name} has no <inertial> (its mass is not stated on one element)")
    return inertial


def _link_edits(data, nodes, kind, name, field, value) -> tuple[list, str]:
    inertial = _inertial(nodes, kind, name)
    if kind == "urdf":
        if field == "mass":
            mass = inertial.child("mass")
            if mass is None:
                raise _Skip(f"link {name} <inertial> has no <mass>")
            return [_attr_edit(data, mass, {"value": _fmt(value)})], "<inertial><mass value>"
        origin = inertial.child("origin")
        if field == "com":
            if origin is None:
                return [_insert_child(data, inertial, f'<origin xyz="{_fmt(value)}"/>')], "<inertial><origin xyz> (added)"
            return [_attr_edit(data, origin, {"xyz": _fmt(value)})], "<inertial><origin xyz>"
        inertia = inertial.child("inertia")
        if inertia is None:
            raise _Skip(f"link {name} <inertial> has no <inertia>")
        terms = dict(zip(("ixx", "iyy", "izz", "ixy", "ixz", "iyz"), (_fmt(v) for v in value)))
        edits = [_attr_edit(data, inertia, terms)]
        where = "<inertial><inertia> six terms"
        rpy = origin.attrs.get("rpy") if origin is not None else None
        if rpy is not None and any(float(v) != 0.0 for v in rpy.split()):
            edits.append(_attr_edit(data, origin, {"rpy": "0 0 0"}))
            where += " (and <origin rpy> set to 0 0 0, so the terms are in the link frame)"
        return edits, where
    if field == "mass":
        return [_attr_edit(data, inertial, {"mass": _fmt(value)})], "<inertial mass>"
    if field == "com":
        return [_attr_edit(data, inertial, {"pos": _fmt(value)})], "<inertial pos>"
    return [_attr_edit(data, inertial, {"fullinertia": _fmt(value)}, removes=("diaginertia", *ORIENTATIONS))], "<inertial fullinertia> (diaginertia and orientation removed)"


def _mjcf_angle(path: Path) -> float:
    root = DET.parse(str(path)).getroot()
    degree = True
    for compiler in root.iter("compiler"):
        if compiler.get("angle") is not None:
            degree = compiler.get("angle") != "radian"
    return math.pi / 180.0 if degree else 1.0


def _joint_edits(data, nodes, kind, b_path, name, field, value) -> tuple[list, str]:
    if field in ("kp", "kv"):
        raise _Skip("gains are not written")
    if kind == "urdf":
        joint = _named(nodes, "joint", name, "robot")
        if field in ("range", "effort"):
            limit = joint.child("limit")
            if limit is None:
                raise _Skip(f"joint {name} has no <limit>")
            if field == "range":
                return [_attr_edit(data, limit, {"lower": _fmt(value[0]), "upper": _fmt(value[1])})], "<limit lower upper>"
            return [_attr_edit(data, limit, {"effort": _fmt(value)})], "<limit effort>"
        dynamics = joint.child("dynamics")
        if dynamics is None:
            return [_insert_child(data, joint, f'<dynamics {field}="{_fmt(value)}"/>')], f"<dynamics {field}> (added)"
        return [_attr_edit(data, dynamics, {field: _fmt(value)})], f"<dynamics {field}>"
    joint = _named(nodes, "joint", name)
    doc = mjcf_reader.read_mjcf(b_path)
    stated = next((j for b in doc.bodies[1:] for j in b.joints if j.name == name), None)
    if field == "range":
        scale = _mjcf_angle(b_path) if stated is not None and stated.type in ("hinge", "ball") else 1.0
        return [_attr_edit(data, joint, {"range": _fmt([value[0] / scale, value[1] / scale])})], "<joint range> on the element"
    if field == "damping":
        return [_attr_edit(data, joint, {"damping": _fmt(value)})], "<joint damping> on the element"
    if field == "friction":
        return [_attr_edit(data, joint, {"frictionloss": _fmt(value)})], "<joint frictionloss> on the element"
    # effort: only when exactly one limit states it
    sources = []
    if stated is not None and stated.actfrc_limited:
        sources.append(("actuatorfrcrange", joint, 1.0))
    acts = [a for a in doc.actuators if a.joint == name]
    act_nodes = [n for n in nodes if n.parent is not None and n.parent.tag == "actuator" and name in (n.attrs.get("joint"), n.attrs.get("jointinparent"))]
    if len(acts) == 1 and len(act_nodes) == 1:
        act = acts[0]
        gear = abs(act.gear) or 1.0
        if act.forcelimited:
            sources.append(("forcerange", act_nodes[0], 1.0 / gear))
        if act.direct_gain is not None and act.ctrllimited:
            sources.append(("ctrlrange", act_nodes[0], 1.0 / (abs(act.direct_gain) * gear)))
    if len(sources) != 1:
        names = ", ".join(s[0] for s in sources) or "none found"
        raise _Skip(f"the MJCF effort is the tightest of the limits stated for the joint ({names}); setting one of them is not one change")
    attr, node, factor = sources[0]
    limit = value * factor
    return [_attr_edit(data, node, {attr: _fmt([-limit, limit])})], f"<{node.tag} {attr}> on the element"


# ------------------------------------------------------------------------------------------------
# A's values

def _rows(a: Path, b: Path) -> dict:
    return {row["id"]: row for row in v2.checks(a, compare_path=b)}


def _a_tensors(a: Path, kind: str, lumped: bool) -> dict:
    """A's tensors per group head (lumped compare) or per link, as the compare read them."""
    if kind == "urdf":
        model = load_urdf(a)
        tensors = gaps.urdf_tensors(a, model)
        links, tree = model.links, gaps.urdf_tree(a, model)
    else:
        if gaps.mjcf_missing_meshes(a):
            model, _ = gaps.mjcf_stated_model(a)
            tensors = gaps.mjcf_stated_tensors(a)
        else:
            model = load_mjcf(a)
            tensors = {**(gaps.mjcf_compiled_tensors(a) or {}), **gaps.mjcf_stated_tensors(a, explicit_only=True)}
        links, tree = model.links, gaps.mjcf_tree(a)
    if lumped and tree is not None:
        return {h: g["tensor"] for h, g in gaps.lump_groups(tree, links, tensors).items()}
    return tensors


def _same(d: dict, other: dict) -> bool:
    keys = ("link", "mjcf_link", "joint", "mjcf_joint", "field")
    return all(d.get(k) == other.get(k) for k in keys)


# ------------------------------------------------------------------------------------------------
# The command

def plan(a: Path, b: Path) -> tuple[list[dict], dict]:
    ka, kb = _kind(a), _kind(b)
    if ka == kb:
        raise UsageError("give one URDF and one MJCF (the pair compare needs one of each)")
    rows = _rows(a, b)
    items = []
    link_row = rows.get("urdf_vs_mjcf", {})
    lumped = "lumped" in link_row.get("measured", {})
    for d in link_row.get("measured", {}).get("differences", []):
        items.append({"row": "urdf_vs_mjcf", "diff": d})
    for d in rows.get("urdf_vs_mjcf_joints", {}).get("measured", {}).get("differences", []):
        items.append({"row": "urdf_vs_mjcf_joints", "diff": d})
    return items, {"rows": rows, "lumped": lumped, "a_kind": ka, "b_kind": kb}


def run(a: Path, b: Path, out: Path) -> dict:
    if out.resolve() in (a.resolve().parent, b.resolve().parent):
        raise UsageError("give a folder other than the one the input files are in")
    if out.exists() and any(out.iterdir()):
        raise UsageError(f"{out} is not empty; give a new or empty folder (copies never overwrite files)")
    items, info = plan(a, b)
    if not core.pair_compared(info["rows"].values()):
        raise UsageError(f"nothing was compared between {a.name} and {b.name}: no link or joint could be paired. No copy was written.")
    ka, kb = info["a_kind"], info["b_kind"]
    data = b.read_bytes()
    nodes = parse_nodes(data)
    tensors = _a_tensors(a, ka, info["lumped"])
    b_tensors = _a_tensors(b, kb, info["lumped"])  # B's side shown as six terms too (the row shows moments)
    written, skipped = [], []
    for item in items:
        d = item["diff"]
        field = d["field"]
        if item["row"] == "urdf_vs_mjcf":
            target = d["link"] if kb == "urdf" else d.get("mjcf_link", d["link"])
            a_head = d["link"] if ka == "urdf" else d.get("mjcf_link", d["link"])
            entry = {"row": item["row"], "target": target, "field": field, "from_a": None, "b_was": d[kb]}
        else:
            target = d["joint"] if kb == "urdf" else d.get("mjcf_joint", d["joint"])
            entry = {"row": item["row"], "target": target, "field": field, "from_a": d[ka], "b_was": d[kb]}
        try:
            if field == "total_mass":
                raise _Skip("the whole-robot mass is not one value in the file; it follows from the per-link masses")
            if item["row"] == "urdf_vs_mjcf":
                if d.get(f"{kb}_lumped"):
                    raise _Skip(f"in B this is {target} plus fixed {', '.join(d[f'{kb}_lumped'])}: no single element holds the value")
                if field in ("mass", "com", "inertia_axes"):
                    value = d[ka]
                else:  # inertia: the row shows principal moments; the tensor comes from A as the compare read it
                    value = tensors.get(a_head)
                    if value is None:
                        raise _Skip(f"A's tensor for {a_head} was not found")
                entry["from_a"] = list(value) if isinstance(value, (list, tuple)) else value
                if field == "inertia" and b_tensors.get(target) is not None:
                    entry["b_was"] = list(b_tensors[target])
                edits, where = _link_edits(data, nodes, kb, target, "inertia" if field == "inertia_axes" else field, value)
            else:
                edits, where = _joint_edits(data, nodes, kb, b, target, field, d[ka])
        except _Skip as why:
            skipped.append({**entry, "why": str(why)})
            continue
        out.mkdir(parents=True, exist_ok=True)
        name = f"{len(written) + 1:02d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', target)}_{field}{b.suffix}"
        (out / name).write_bytes(_apply(data, edits))
        entry.update({"copy": name, "element": where})
        written.append(entry)
    for entry in written:  # compared again: is that one difference gone, and nothing else changed?
        target = next(i["diff"] for i in items if _matches(i, entry, ka, kb))
        entry["after"] = _confirm(info["rows"][entry["row"]], _rows(a, out / entry["copy"]).get(entry["row"]), target, ka, kb)
    out.mkdir(parents=True, exist_ok=True)
    index = {"a": a.name, "b": b.name, "copies": written, "not_written": skipped,
             "note": "Each copy is B with one value set from A; the compare says where the files differ, not which is right. "
                     "Copies sit in this folder, so B's meshes are not beside them: put a copy next to B to load it."}
    (out / "index.json").write_text(json.dumps(index, indent=2, default=list) + "\n", encoding="utf-8")
    (out / "index.md").write_text("\n".join(index_lines(index)) + "\n", encoding="utf-8")
    index["exit_code"] = 0
    return index


SAME_AFTER = ("lumped", "matched", "ambiguous", "one_side", "not_checked", "compared_links", "examined", "compared", "not_read", "renamed")


def _key(d: dict) -> str:
    return json.dumps({k: d.get(k) for k in ("link", "mjcf_link", "joint", "mjcf_joint", "field")}, sort_keys=True)


def _confirm(before: dict, after: dict | None, target: dict, ka: str, kb: str) -> str:
    """``gone`` only when the copy's row compares the same pairs as before and differs from it by exactly
    the targeted difference (the whole-robot mass may move with a mass); else what was seen."""
    if after is None or after["status"] == "skipped":
        return "not confirmed: the compare did not run on the copy"
    hit = [d for d in after["measured"].get("differences", []) if _same(d, target)]
    if hit:
        return f"still differs: A {hit[0][ka]}, copy {hit[0][kb]}"
    for name in SAME_AFTER:
        if json.dumps(before["measured"].get(name), default=list, sort_keys=True) != json.dumps(after["measured"].get(name), default=list, sort_keys=True):
            return f"not confirmed: the compare read the copy another way ({name} changed)"
    rest_before = sorted(_key(d) for d in before["measured"].get("differences", []) if d["field"] != "total_mass" and not _same(d, target))
    rest_after = sorted(_key(d) for d in after["measured"].get("differences", []) if d["field"] != "total_mass")
    if rest_before != rest_after:
        return "not confirmed: the copy's other differences are not the original's"
    return "gone"


def _matches(item: dict, entry: dict, ka: str, kb: str) -> bool:
    d = item["diff"]
    if item["row"] != entry["row"] or d["field"] != entry["field"]:
        return False
    if item["row"] == "urdf_vs_mjcf":
        return (d["link"] if kb == "urdf" else d.get("mjcf_link", d["link"])) == entry["target"]
    return (d["joint"] if kb == "urdf" else d.get("mjcf_joint", d["joint"])) == entry["target"]


def _short(value) -> str:
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(f"{float(v):.6g}" for v in value) + ")"
    return "-" if value is None else f"{float(value):.6g}"


def index_lines(index: dict) -> list[str]:
    out = [f"# One change at a time: copies of {index['b']} with one value from {index['a']}", "", index["note"], ""]
    out.append(f"{len(index['copies'])} copies written, {len(index['not_written'])} differences not written.")
    out.append("")
    for e in index["copies"]:
        out.append(f"- {e['copy']}: {e['target']} {e['field']} {_short(e['b_was'])} -> {_short(e['from_a'])} ({e['element']}); compared again: {e['after']}")
    if index["not_written"]:
        out.append("")
        out.append("Not written:")
        for e in index["not_written"]:
            out.append(f"- {e['target']} {e['field']}: {e['why']}")
    return out
