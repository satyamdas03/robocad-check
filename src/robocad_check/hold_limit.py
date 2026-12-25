"""``load_over_limit``: does a joint's own limit let it hold the weight beyond it, in every pose it can take?

Two shapes of it: an arm whose shoulder limit is below what the bare arm needs when stretched out, and a lift
column whose limit is a small part of the weight on it. Command line only (0.1.28).

For each moving joint the row looks for the pose, inside the joints' own ranges, in which gravity loads that
joint most. The base is fixed upright. The search is over the whole range, not a climb from one pose: the largest
moment a limb can make about its joint is worked out for every direction of the pull (a grid over the sphere, tip to
root), then the pull itself is turned by the joints before it. The pose that wins is refined joint by joint, and
the number reported is the load at that pose, never a sum of lengths. Collisions between links are not looked at,
so the pose may be one the links would block.

A hit is a question (status info, ``question`` true): shown, never counted. A counterweight or a spring may be
missing from the file, and the robot may never be asked to reach that pose. A sliding joint with no rotary joint
before it, such as a lift column, carries the same load in every pose (``every_pose``), and the row says so; it is
still a question, because a spring or a counterweight may carry it.

Not judged, and named: joints with no limit above 0, mimic joints and the joints they follow, a sliding joint on
a massless root (the virtual joints of a floating base), a sliding joint that carries only a wheel (a suspension:
the ground carries the wheel), a joint that turns without end in a model of one or two joints (a pendulum to swing
up is weak on purpose), and in an MJCF joints with a spring, in an equality or a
tendon, or whose actuators set no force limit. A limit less than ``MARGIN`` short is not reported.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from defusedxml import ElementTree as ET

ROW_ID = "load_over_limit"
G = 9.81
MARGIN = 1.05  # masses in these files are not known to better than a few per cent
CELLS = 36  # the grid over the sphere: 5 degrees
PASSES = 200
SETTLED = 1e-6  # a climb stops when a pass over the joints gains less than this share: far inside MARGIN, and on a robot with many joints the rest is the time budget
WALL_BUDGET = 30.0  # s for one file
RULE = {"rule": f"for each moving joint, the largest gravity load over the poses its joints allow (base fixed upright, link collisions ignored) is "
                f"at most {MARGIN:g} x its limit (a question: shown, not counted)"}
NOT_PARSED = "The file did not parse, so the load on each joint was not checked."
MOVING = ("revolute", "continuous", "prismatic")


class OutOfTime(Exception):
    pass


def _row(status: str, explanation: str, measured: dict) -> dict:
    return {"id": ROW_ID, "status": status, "measured": measured, "threshold": dict(RULE), "explanation": explanation}


def skipped_row(note: str) -> dict:
    return _row("skipped", note, {})


# ------------------------------------------------------------------------------------------------
# The worst pose

def climb(load, joints: list[tuple[bool, float, float]], start: list[float], deadline: float = math.inf) -> tuple[float, list[float]]:
    """``|load(q)|`` raised from ``start`` until no single joint can raise it further, and the pose. ``joints``: (rotary, low,
    high) per entry of ``q``; the load must be A + B cos q + C sin q in each rotary entry and A + B q in each sliding one."""
    q = list(start)
    value = load(q)
    sign = -1.0 if value < 0 else 1.0
    value *= sign
    for _ in range(PASSES):
        before = value
        for i, (rotary, low, high) in enumerate(joints):
            if time.monotonic() >= deadline:
                raise OutOfTime
            if high <= low:
                continue

            def at(x: float) -> float:
                return sign * load([*q[:i], x, *q[i + 1:]])

            choices = [low, high]
            if rotary:
                a, b, c = at(0.0), at(2 * math.pi / 3), at(-2 * math.pi / 3)
                peak = math.atan2((b - c) / math.sqrt(3.0), (2 * a - b - c) / 3.0)
                first = peak + 2 * math.pi * math.ceil((low - peak) / (2 * math.pi))
                if first <= high:
                    # of the equal turns, the one nearest zero reads best
                    choices = [min((first + 2 * math.pi * k for k in range(int((high - first) // (2 * math.pi)) + 1)), key=abs)]
            for x in choices:
                got = at(x)
                if got > value + 1e-13 * max(1.0, abs(value)):
                    q[i], value = x, got
        if value <= before + SETTLED * max(1.0, abs(before)):
            break
    return value, q


class Sphere:
    """Functions of a direction, held on a grid. A function here grows in step with the length of its vector."""

    def __init__(self):
        import numpy as np

        self.np = np
        down, round_ = np.meshgrid(np.linspace(0, np.pi, CELLS + 1), np.linspace(-np.pi, np.pi, 2 * CELLS + 1), indexing="ij")
        self.grid = np.stack([np.sin(down) * np.cos(round_), np.sin(down) * np.sin(round_), np.cos(down)], axis=-1).reshape(-1, 3)

    def at(self, f, v):
        """``f`` (values on the grid) at the vectors ``v`` (..., 3)."""
        np = self.np
        size = np.sqrt((v * v).sum(axis=-1))
        safe = np.where(size > 0, size, 1.0)
        x = np.arccos(np.clip(v[..., 2] / safe, -1, 1)) * (CELLS / np.pi)
        y = (np.arctan2(v[..., 1], v[..., 0]) + np.pi) * (CELLS / np.pi)
        i, j = np.minimum(x.astype(np.int64), CELLS - 1), np.minimum(y.astype(np.int64), 2 * CELLS - 1)
        x, y = x - i, y - j
        k = i * (2 * CELLS + 1) + j
        n = 2 * CELLS + 1
        return size * ((1 - x) * ((1 - y) * f[k] + y * f[k + 1]) + x * ((1 - y) * f[k + n] + y * f[k + n + 1]))

    def turned(self, v, axis, angles):
        """The vectors ``v`` (n, 3) as a frame turned about ``axis`` by each angle sees them: (n, angles, 3)."""
        np = self.np
        axis = np.asarray(axis, dtype=float)
        along = (v @ axis)[:, None] * axis
        cos, sin = np.cos(angles)[None, :, None], np.sin(angles)[None, :, None]
        return along[:, None, :] + cos * (v - along)[:, None, :] - sin * np.cross(axis, v)[:, None, :]


def _angles(low: float, high: float):
    import numpy as np

    if high - low >= 2 * math.pi:
        middle = min(max(0.0, low + math.pi), high - math.pi)
        low, high = middle - math.pi, middle + math.pi
    return np.linspace(low, high, max(2, int(math.ceil((high - low) * CELLS / math.pi)) + 1)) if high > low else np.array([low])


# ------------------------------------------------------------------------------------------------
# URDF

class Tree:
    """The links and joints of a URDF, as this row reads them. Raises ValueError on a file it cannot walk."""

    pull = (0.0, 0.0, -G)

    def __init__(self, text: str):
        from robocad_check._vendor import model_checks_load as L

        self._cache: dict = {}

        root = ET.fromstring(text)
        if root.tag != "robot":
            raise ValueError("not a <robot>")
        self.mass: dict[str, float] = {}
        self.com: dict[str, tuple] = {}
        for link in root.findall("link"):
            name = link.get("name")
            if not name or name in self.mass:
                continue
            inertial = link.find("inertial")
            element = inertial.find("mass") if inertial is not None else None
            mass = L._num(element.get("value")) if element is not None else None
            placed = L._origin(inertial) if inertial is not None else None
            known = mass is not None and mass > 0 and placed is not None
            self.mass[name] = mass if known else 0.0
            self.com[name] = placed[0] if known else (0.0, 0.0, 0.0)
        self.joints: dict[str, dict] = {}
        self.into: dict[str, str] = {}  # link -> the joint that carries it
        self.out: dict[str, list[str]] = {}
        mimics: set[str] = set()
        for joint in root.findall("joint"):
            name, parent, child = joint.get("name"), joint.find("parent"), joint.find("child")
            if parent is None or child is None:
                continue
            p, c = parent.get("link"), child.get("link")
            if not name or p not in self.mass or c not in self.mass:
                continue
            placed = L._origin(joint)
            if name in self.joints or c in self.into or placed is None:
                raise ValueError("not one tree")
            axis_el, limit, mimic = joint.find("axis"), joint.find("limit"), joint.find("mimic")
            axis = L._vec(axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0)) or (1.0, 0.0, 0.0)
            length = L._norm(axis)
            axis = tuple(v / length for v in axis) if length > 0 else (1.0, 0.0, 0.0)

            def number(key: str) -> float | None:
                return L._num(limit.get(key)) if limit is not None else None

            kind = joint.get("type") or "fixed"
            low, high = (-math.pi, math.pi) if kind == "continuous" else (number("lower") or 0.0, number("upper") or 0.0)
            if kind not in MOVING or low > high:
                low = high = 0.0
            zero = min(max(0.0, low), high)
            if mimic is not None:
                mimics |= {name, mimic.get("joint") or ""}
                low = high = zero  # held still: a pose that breaks the coupling cannot be reached
            self.joints[name] = {"kind": kind, "parent": p, "child": c, "xyz": placed[0], "turn": L._rpy(placed[1]), "axis": axis,
                                 "low": low, "high": high, "zero": zero, "effort": number("effort"), "endless": kind == "continuous"}
            self.into[c] = name
            self.out.setdefault(p, []).append(name)
        self.coupled = mimics
        for link in self.mass:  # a loop has no root
            self.before(link)

    def before(self, link: str) -> list[str]:
        """The joints from the root to ``link``, in order."""
        path: list[str] = []
        while link in self.into:
            name = self.into[link]
            if name in path:
                raise ValueError("a loop")
            path.append(name)
            link = self.joints[name]["parent"]
        return path[::-1]

    def beyond(self, joint: str) -> list[str]:
        """The joints past ``joint``."""
        found, todo = [], [self.joints[joint]["child"]]
        while todo:
            for name in self.out.get(todo.pop(), []):
                found.append(name)
                todo.append(self.joints[name]["child"])
        return found

    def rotary(self, name: str) -> bool:
        return self.joints[name]["kind"] != "prismatic"

    def _step(self, name: str, q: dict[str, float]) -> tuple[list, tuple]:
        """The turn and the shift from the parent link's frame to the child's."""
        from robocad_check._vendor import model_checks_load as L

        joint = self.joints[name]
        value = q.get(name, joint["zero"])
        if value == 0.0 or joint["kind"] not in MOVING:
            return joint["turn"], joint["xyz"]
        if joint["kind"] == "prismatic":
            return joint["turn"], L._add(joint["xyz"], L._apply(joint["turn"], tuple(value * v for v in joint["axis"])))
        return L._mul(joint["turn"], L._axis_angle(joint["axis"], value)), joint["xyz"]

    def _moment(self, link: str, q: dict[str, float], mass: dict[str, float]) -> tuple[float, tuple]:
        """(mass, mass x centre) of everything from ``link`` on, in that link's frame."""
        from robocad_check._vendor import model_checks_load as L

        total = self.mass[link]
        moment = tuple(total * v for v in self.com[link])
        if link in mass:  # a payload sits at the link's origin
            total += mass[link]
        for name in self.out.get(link, []):
            turn, shift = self._step(name, q)
            m, inner = self._moment(self.joints[name]["child"], q, mass)
            moment = L._add(moment, L._add(L._apply(turn, inner), tuple(m * v for v in shift)))
            total += m
        return total, moment

    def bound(self, joint: str, mass: dict[str, float]) -> float:
        """More than the load can ever be: every length straight out."""
        from robocad_check._vendor import model_checks_load as L

        def walk(link: str) -> tuple[float, float]:
            total, moment = self.mass[link], self.mass[link] * L._norm(self.com[link])
            total += mass.get(link, 0.0)
            for name in self.out.get(link, []):
                j = self.joints[name]
                far = L._norm(j["xyz"]) + (max(abs(j["low"]), abs(j["high"]), abs(j["zero"])) if j["kind"] == "prismatic" else 0.0)
                m, inner = walk(j["child"])
                total, moment = total + m, moment + inner + m * far
            return total, moment

        total, moment = walk(self.joints[joint]["child"])
        return G * (moment if self.rotary(joint) else total)

    def worst(self, joint: str, mass: dict[str, float], deadline: float, limit: float = 0.0) -> tuple[float, dict[str, float]]:
        from robocad_check._vendor import model_checks_load as L

        me = self.joints[joint]
        up, down = self.before(me["parent"]), [joint, *self.beyond(joint)]
        names = [n for n in [*up, *down] if self.joints[n]["high"] > self.joints[n]["low"]]
        ups = [n for n in names if n in up]
        kept: dict[str, tuple] = {}

        def load(values: list[float]) -> float:
            q = dict(zip(names, values))
            key = tuple(q[n] for n in ups)
            if "up" not in kept or kept["up"][0] != key:
                turn = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                for name in up:
                    turn = L._mul(turn, self._step(name, q)[0])
                turn = L._mul(turn, me["turn"])
                kept["up"] = (key, tuple(sum(turn[r][c] * self.pull[r] for r in range(3)) for c in range(3)))  # gravity as the joint's own frame sees it
            pull = kept["up"][1]
            key = tuple(values[len(ups):])
            if "down" not in kept or kept["down"][0] != key:
                total, moment = self._moment(me["child"], q, mass)
                if self.rotary(joint):
                    moment = L._apply(L._axis_angle(me["axis"], q.get(joint, me["zero"])), moment)
                kept["down"] = (key, total, moment)
            _, total, r = kept["down"]
            axis = me["axis"]
            if not self.rotary(joint):
                return total * sum(a * p for a, p in zip(axis, pull))
            return (axis[0] * (r[1] * pull[2] - r[2] * pull[1]) + axis[1] * (r[2] * pull[0] - r[0] * pull[2])
                    + axis[2] * (r[0] * pull[1] - r[1] * pull[0]))

        limits = [(self.rotary(n), self.joints[n]["low"], self.joints[n]["high"]) for n in names]
        found = self._best_pose(joint, mass, limit, deadline)
        if found is None:
            return 0.0, {}
        zero = [self.joints[n]["zero"] for n in names]
        tries = [climb(load, limits, start, deadline) for start in ([found.get(n, z) for n, z in zip(names, zero)], zero)]
        need, pose = max(tries, key=lambda found: found[0])  # two poses near a tie on the grid: the zero pose may be the better start
        return need, {n: v + 0.0 for n, v in zip(names, pose)}

    # The search over the whole range. ``reach[link]``: for every direction c, the largest c . (mass x centre) of all that hangs from
    # the link, in the link's frame. A joint's own load is r . (pull x axis), so it follows from the reach of the link it carries.

    def _through(self, sphere: Sphere, name: str, f, v, pick: bool = False):
        """The largest ``f`` over joint ``name``'s range, ``v`` (n, 3) in the parent link's frame, f read in the child's."""
        np = sphere.np
        joint = self.joints[name]
        inner = v @ np.asarray(joint["turn"], dtype=float)
        if not self.rotary(name) or joint["kind"] not in MOVING:
            values = sphere.at(f, inner)
            return (values, joint["zero"]) if pick else values
        angles = _angles(joint["low"], joint["high"])
        values = sphere.at(f, sphere.turned(inner, joint["axis"], angles))
        return (values.max(axis=1), float(angles[int(values[0].argmax())])) if pick else values.max(axis=1)

    def _slides(self, name: str, v):
        """(shift of the child's origin along ``v``, the best slide of the joint) for vectors ``v`` in the parent link's frame."""
        import numpy as np

        joint = self.joints[name]
        shift = v @ np.asarray(joint["xyz"], dtype=float)
        if joint["kind"] != "prismatic":
            return shift, None
        along = (v @ np.asarray(joint["turn"], dtype=float)) @ np.asarray(joint["axis"], dtype=float)
        return shift, along

    def _reach(self, link: str, mass: dict[str, float], sphere: Sphere, deadline: float):
        """(weight, reach on the grid) of everything from ``link`` on."""
        key = (link, tuple(sorted(mass.items())))
        if key not in self._cache:
            if time.monotonic() >= deadline:
                raise OutOfTime
            np = sphere.np
            total = self.mass[link]
            out = sphere.grid @ (total * np.asarray(self.com[link], dtype=float))
            total += mass.get(link, 0.0)
            for name in self.out.get(link, []):
                joint = self.joints[name]
                m, inner = self._reach(joint["child"], mass, sphere, deadline)
                shift, along = self._slides(name, sphere.grid)
                out = out + m * shift + self._through(sphere, name, inner, sphere.grid)
                if along is not None:
                    out = out + np.maximum(m * along * joint["low"], m * along * joint["high"])
                total += m
            self._cache[key] = (total, out)
        return self._cache[key]

    def _best_pose(self, joint: str, mass: dict[str, float], limit: float, deadline: float) -> dict[str, float] | None:
        """The pose of the largest load on the grid, None when no direction of the pull reaches ``limit``."""
        sphere = self._cache.setdefault("sphere", Sphere())
        np = sphere.np
        me = self.joints[joint]
        axis = np.asarray(me["axis"], dtype=float)
        weight, reach = self._reach(me["child"], mass, sphere, deadline)
        spin = _angles(me["low"], me["high"])

        def loads(v):
            """(n, choices): the load for a pull ``v`` in the joint's own frame; choices are the two signs times the joint's angles."""
            if not self.rotary(joint):
                push = weight * (v @ axis)
                return np.stack([push, -push], axis=1)
            arm = np.cross(v, axis)
            return np.concatenate([sphere.at(reach, sphere.turned(sign * arm, axis, spin)) for sign in (1.0, -1.0)], axis=1)

        up = self.before(me["parent"])
        pull = np.asarray(self.pull, dtype=float)
        size = float(np.linalg.norm(pull)) or 1.0
        most = loads(sphere.grid).max(axis=1)  # by the pull's direction in the joint's own frame, per unit of pull
        if most.max() * size * 1.02 <= limit:
            return None
        # ``stages[i]``: the most by the pull's direction in the frame of the link before joint up[i]
        own = np.asarray(me["turn"], dtype=float)
        stages = [sphere.at(most, sphere.grid @ own)]
        for name in reversed(up):
            if time.monotonic() >= deadline:
                raise OutOfTime
            stages.append(self._through(sphere, name, stages[-1], sphere.grid))
        pose, v = {}, pull[None, :]
        for i, name in enumerate(up):
            _, x = self._through(sphere, name, stages[len(up) - 1 - i], v, pick=True)
            pose[name] = x
            v = v @ np.asarray(self.joints[name]["turn"], dtype=float)
            if self.rotary(name) and self.joints[name]["kind"] in MOVING:
                v = sphere.turned(v, self.joints[name]["axis"], np.array([x]))[:, 0]
        v = v @ own
        choice = int(loads(v)[0].argmax())
        if self.rotary(joint):
            sign = 1.0 if choice < len(spin) else -1.0
            pose[joint] = float(spin[choice % len(spin)])
            c = sphere.turned(sign * np.cross(v, axis), axis, np.array([pose[joint]]))[:, 0]
            todo = [(me["child"], c)]
            while todo:
                link, c = todo.pop()
                for name in self.out.get(link, []):
                    j = self.joints[name]
                    _, along = self._slides(name, c)
                    m, inner = self._reach(j["child"], mass, sphere, deadline)
                    _, x = self._through(sphere, name, inner, c, pick=True)
                    if along is not None:
                        x = j["high"] if m * float(along[0]) * (j["high"] - j["low"]) > 0 else j["low"]
                    pose[name] = x
                    c_in = c @ np.asarray(j["turn"], dtype=float)
                    if self.rotary(name) and j["kind"] in MOVING:
                        c_in = sphere.turned(c_in, j["axis"], np.array([x]))[:, 0]
                    todo.append((j["child"], c_in))
        return pose

    def held_elsewhere(self, joint: str) -> bool:
        """A wheel suspension (the ground carries the wheel) or a pendulum that is weak on purpose: the load here is not the joint's to hold."""
        from robocad_check._vendor import model_checks_load as L

        me = self.joints[joint]
        if self.rotary(joint):
            return bool(me["endless"]) and sum(j["kind"] in MOVING for j in self.joints.values()) <= 2
        wheels = [n for n in self.beyond(joint) if self.joints[n]["kind"] in MOVING]
        for name in wheels:
            if not self.joints[name]["endless"]:
                return False
            axis = self.joints[name]["axis"]
            while name != joint:  # the axle in the suspension's own frame, at the zero pose
                axis = L._apply(self._step(name, {})[0], axis)
                name = self.into[self.joints[name]["parent"]]
            if abs(sum(a * b for a, b in zip(axis, me["axis"]))) > 0.5:
                return False  # a spindle on a lift, not a wheel under a suspension
        return bool(wheels)


def judge(tree: Tree, mass: dict[str, float] | None = None) -> dict:
    """``measured`` for one URDF: every joint judged, those over their limit first. ``mass``: extra kg at a link's origin."""
    deadline = time.monotonic() + WALL_BUDGET
    mass = mass or {}
    judged, left_out, over = 0, [], []
    for name, joint in tree.joints.items():
        if joint["kind"] not in MOVING:
            continue
        limit, before = joint["effort"], tree.before(joint["parent"])
        carried = [joint["parent"], *(tree.joints[n]["parent"] for n in before)]
        virtual = joint["kind"] == "prismatic" and not any(tree.mass[link] for link in carried)
        if limit is None or limit <= 0 or name in tree.coupled or virtual or tree.held_elsewhere(name):
            left_out.append(name)
            continue
        judged += 1
        if tree.bound(name, mass) <= MARGIN * limit:
            continue
        need, pose = tree.worst(name, mass, deadline, MARGIN * limit)
        if need > MARGIN * limit:
            every = joint["kind"] == "prismatic" and not any(
                tree.rotary(n) and (tree.joints[n]["high"] > tree.joints[n]["low"] or n in tree.coupled) for n in before)
            over.append({"joint": name, "need": need, "limit": limit, "unit": "N m" if tree.rotary(name) else "N", "every_pose": every, "pose": pose})
    over.sort(key=lambda item: -item["need"] / item["limit"])
    return {"judged": judged, "not_judged": left_out, "over": over}


def said(over: list[dict]) -> str:
    parts = [f"{i['joint']} needs {_n(i['need'])} {i['unit']} and its limit is {_n(i['limit'])} {i['unit']}" for i in over[:6]]
    return "; ".join(parts) + (f"; and {len(over) - 6} more" if len(over) > 6 else "")


def _n(value: float) -> str:
    value *= 1 + 1e-9  # 49.05 is 49.1, also when it was summed to 49.0499999999
    if value >= 1e6:
        return f"{value:.2e}"
    return f"{value:.0f}" if value >= 999.5 else f"{value:.3g}"


def report(measured: dict) -> dict:
    over, left = measured["over"], measured["not_judged"]
    beside = f" Not judged: {len(left)} joint(s) with no usable limit, coupled to another joint, or not there to hold its load (a floating base, a wheel suspension, a pendulum)." if left else ""
    if not measured["judged"]:
        return _row("info", f"Not judged: no moving joint here has a limit this row can use.{beside}", measured)
    if not over:
        return _row("pass", f"No pose found, inside the joints' ranges, in which the weight beyond a joint is more than its limit ({measured['judged']} joint(s) judged).{beside}", measured)
    fixed = [i for i in over if i["every_pose"]]
    posed = [i for i in over if not i["every_pose"]]
    text = []
    if fixed:
        text.append(f"In every pose, just to hold the weight above it, {said(fixed)}. A simulator that applies the limit lets it sink.")
    if posed:
        text.append(f"In the worst pose its joints allow (stretched out, base upright), just to hold the robot's own weight, {said(posed)}.")
    row = _row("info", " ".join(text) + beside + " Is a counterweight or spring missing from this file, "
               + ("is the limit too low, or is that pose never used?" if posed else "or is the limit too low?"), measured)
    row["question"] = True
    return row


def urdf_row(text: str) -> dict:
    """The row for a URDF (or an expanded xacro) given as text."""
    try:
        tree = Tree(text)
    except Exception:
        return skipped_row(NOT_PARSED if "<robot" not in text or not _parses(text) else "The links and joints are not one tree, so the load on each joint was not checked.")
    try:
        return report(judge(tree))
    except OutOfTime:
        return skipped_row(f"Not judged: the search did not finish in its time budget ({WALL_BUDGET:g} s).")


def _parses(text: str) -> bool:
    try:
        ET.fromstring(text)
    except Exception:
        return False
    return True


# ------------------------------------------------------------------------------------------------
# MJCF

def _strength(m, mujoco, joint: int, actuators: list[int]) -> float | None:
    """The most force the actuators can give in their stronger direction, None when the file sets no limit."""
    none, fixed = int(mujoco.mjtBias.mjBIAS_NONE), int(mujoco.mjtGain.mjGAIN_FIXED)
    ends = [0.0, 0.0]
    open_ended = False
    for a in actuators:
        gear = float(m.actuator_gear[a, 0])
        low, high = (float(v) for v in m.actuator_forcerange[a]) if m.actuator_forcelimited[a] else (-math.inf, math.inf)
        if int(m.actuator_biastype[a]) == none and int(m.actuator_gaintype[a]) == fixed and m.actuator_ctrllimited[a] and not int(m.actuator_dyntype[a]):
            ends_of = sorted(float(m.actuator_gainprm[a, 0]) * float(v) for v in m.actuator_ctrlrange[a])
            low, high = (min(max(v, low), high) for v in ends_of)
        if math.isinf(low) or math.isinf(high):
            open_ended = True
            continue
        low, high = sorted((gear * low, gear * high))
        ends[0] += low
        ends[1] += high
    limit = math.inf if open_ended else max(-ends[0], ends[1])
    if m.jnt_actfrclimited[joint]:
        limit = min(limit, max(-float(m.jnt_actfrcrange[joint, 0]), float(m.jnt_actfrcrange[joint, 1])))
    return limit if 0 < limit < math.inf else None


def _coupled(m, mujoco) -> set[int]:
    """Joints whose load the tree alone does not give: in an equality or a tendon, or on the way to a body that is tied."""
    out: set[int] = set()
    body_joints: dict[int, list[int]] = {}
    for j in range(m.njnt):
        body_joints.setdefault(int(m.jnt_bodyid[j]), []).append(j)

    def path(body: int) -> None:
        while body > 0:
            out.update(body_joints.get(body, []))
            body = int(m.body_parentid[body])

    eq = mujoco.mjtEq
    for e in range(m.neq):
        if not m.eq_active0[e]:
            continue
        kind, ends = int(m.eq_type[e]), (int(m.eq_obj1id[e]), int(m.eq_obj2id[e]))
        if kind == int(eq.mjEQ_JOINT):
            out.update(i for i in ends if i >= 0)
        elif kind in (int(eq.mjEQ_CONNECT), int(eq.mjEQ_WELD)):
            site = int(m.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE)
            for i in ends:
                if i >= 0:
                    path(int(m.site_bodyid[i]) if site else i)
    for w in range(m.nwrap):
        if int(m.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT):
            out.add(int(m.wrap_objid[w]))
        elif int(m.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_SITE):
            path(int(m.site_bodyid[int(m.wrap_objid[w])]))
    return out


class Compiled(Tree):
    """A compiled MJCF as the same tree: a link per body and per joint. ``held``: gravity compensation in the file taken off the weight."""

    def __init__(self, m, mujoco, names: dict[int, str], tied: set[int], held: bool):
        from robocad_check._vendor import model_checks_load as L

        self._cache = {}
        self.pull = tuple(float(v) for v in m.opt.gravity)
        self.mass, self.com, self.joints, self.into, self.out, self.coupled = {}, {}, {}, {}, {}, set()
        hinge, slide = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)

        def add(name, parent, child, kind, xyz, turn, axis=(1.0, 0.0, 0.0), low=0.0, high=0.0, zero=0.0, endless=False):
            self.mass.setdefault(child, 0.0)
            self.com.setdefault(child, (0.0, 0.0, 0.0))
            self.joints[name] = {"kind": kind, "parent": parent, "child": child, "xyz": xyz, "turn": turn, "axis": axis, "low": low,
                                 "high": high, "zero": zero, "effort": None, "endless": endless}
            self.into[child] = name
            self.out.setdefault(parent, []).append(name)

        still = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        self.mass["body 0"], self.com["body 0"] = 0.0, (0.0, 0.0, 0.0)
        for b in range(1, m.nbody):
            w, x, y, z = (float(v) for v in m.body_quat[b])
            turn = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
            at, link = tuple(float(v) for v in m.body_pos[b]), f"body {int(m.body_parentid[b])}"
            mine = [k for k in range(m.njnt) if int(m.jnt_bodyid[k]) == b and int(m.jnt_type[k]) in (hinge, slide)]
            for k in mine:
                anchor = tuple(float(v) for v in m.jnt_pos[k])
                rest, rotary = float(m.qpos0[m.jnt_qposadr[k]]), int(m.jnt_type[k]) == hinge
                low, high = (float(v) - rest for v in m.jnt_range[k]) if m.jnt_limited[k] else (-math.pi, math.pi) if rotary else (0.0, 0.0)
                zero = min(max(0.0, low), high)
                if k in tied:
                    low = high = zero = 0.0
                add(names[k], link, f"joint {k}", "revolute" if rotary else "prismatic", L._add(at, L._apply(turn, anchor)), turn,
                    tuple(float(v) for v in m.jnt_axis[k]), low, high, zero, rotary and not m.jnt_limited[k])
                link, turn, at = f"joint {k}", still, tuple(-v for v in anchor)
            add(f"to body {b}", link, f"body {b}", "fixed", at, turn)
            self.mass[f"body {b}"] = float(m.body_mass[b]) * (1 - (float(m.body_gravcomp[b]) if held else 0.0))
            self.com[f"body {b}"] = tuple(float(v) for v in m.body_ipos[b])


def mjcf_row(m, mujoco) -> dict:
    """The row for a compiled MJCF, gravity compensation in the file taken off the load."""
    from robocad_check.dynamics import _name

    deadline = time.monotonic() + WALL_BUDGET
    hinge, slide = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    tied = _coupled(m, mujoco)
    acts: dict[int, list[int]] = {}
    direct = {int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)}
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) in direct:
            acts.setdefault(int(m.actuator_trnid[a, 0]), []).append(a)
    names = {j: _name(m, mujoco, mujoco.mjtObj.mjOBJ_JOINT, j, f"joint {j}") for j in range(m.njnt)}
    kind = [int(t) for t in m.jnt_type]
    trees: dict[bool, Compiled] = {}
    judged, left_out, over = 0, [], []
    try:
        for j in range(m.njnt):
            if kind[j] not in (hinge, slide) or j not in acts:
                continue
            name, limit = names[j], _strength(m, mujoco, j, acts[j])
            held = not m.jnt_actgravcomp[j]  # compensation the joint's own actuator gives counts towards its limit
            if held not in trees:
                trees[held] = Compiled(m, mujoco, names, tied, held)
            tree = trees[held]
            if limit is None or j in tied or float(m.jnt_stiffness[j]) or tree.held_elsewhere(name):
                left_out.append(name)
                continue
            judged += 1
            need, pose = tree.worst(name, {}, deadline, MARGIN * limit)
            if need > MARGIN * limit:
                before = [k for k in range(m.njnt) if names[k] in tree.before(tree.joints[name]["parent"])]
                rest = {names[k]: float(m.qpos0[m.jnt_qposadr[k]]) for k in range(m.njnt)}
                over.append({"joint": name, "need": need, "limit": limit, "unit": "N m" if kind[j] == hinge else "N",
                             "every_pose": kind[j] == slide and all(kind[k] in (slide, free) for k in before),
                             "pose": {k: v + rest[k] for k, v in pose.items()}})
    except OutOfTime:
        return skipped_row(f"Not judged: the search did not finish in its time budget ({WALL_BUDGET:g} s).")
    over.sort(key=lambda item: -item["need"] / item["limit"])
    return report({"judged": judged, "not_judged": left_out, "over": over})


def read(path: Path) -> Tree:
    return Tree(Path(path).read_bytes().decode("utf-8-sig", errors="replace"))
