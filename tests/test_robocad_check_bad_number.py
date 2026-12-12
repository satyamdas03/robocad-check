"""A URDF number that is not a number: a ``parse`` fail row that names the line, the attribute and the
character, never a crash.

Seen 12 Dec 2026 on a public quadruped URDF: ``<limit lower="-0.436" upper="0。611" .../>``, an
ideographic full stop (U+3002) where a ``.`` belongs. A URDF loader rejects such a file or reads a different number. Before
this fix the CLI reported ``checks crashed: ValueError: could not convert string to float`` with no
line, ran no check, and on a Windows console it then crashed printing the character.

Every file here is a small synthetic one written by the test.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "packages" / "robocad_check" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robocad_check import cli, core  # noqa: E402


def _urdf(upper: str = "0.611", xyz: str = "0 0 0.1", mass: str = "1.0") -> str:
    return (
        '<robot name="t">\n'  # 1
        '  <link name="base">\n'  # 2
        f'    <inertial><mass value="{mass}"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>\n'  # 3
        "  </link>\n"  # 4
        '  <link name="leg">\n'  # 5
        '    <inertial><mass value="0.5"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>\n'  # 6
        "  </link>\n"  # 7
        '  <joint name="hip" type="revolute">\n'  # 8
        f'    <origin xyz="{xyz}" rpy="0 0 0"/>\n'  # 9
        '    <parent link="base"/>\n'  # 10
        '    <child link="leg"/>\n'  # 11
        '    <axis xyz="1 0 0"/>\n'  # 12
        f'    <limit lower="-0.436" upper="{upper}" effort="76.4" velocity="22.4"/>\n'  # 13
        "  </joint>\n"  # 14
        "</robot>\n"
    )


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _row(report, check_id: str) -> dict:
    return next(row for row in report.rows if row["id"] == check_id)


def test_ideographic_full_stop_is_a_parse_fail_on_its_line(tmp_path):
    path = _write(tmp_path / "robot.urdf", _urdf(upper="0。611"))
    report = core.check_file(path, tmp_path, [])
    assert report.status == "checked"
    parse = _row(report, "parse")
    assert parse["status"] == "fail"
    assert parse["locations"] == [{"kind": "joint", "name": "hip", "line": 13}]
    found = parse["measured"]["bad_numbers"]
    assert found == [{"line": 13, "element": "limit", "attribute": "upper", "value": "0。611", "joint": "hip", "link": "",
                      "characters": ["U+3002 IDEOGRAPHIC FULL STOP"], "suggestion": "0.611"}]
    text = parse["explanation"]
    assert "line 13" in text and 'upper="0。611"' in text and "U+3002 IDEOGRAPHIC FULL STOP" in text
    assert "0.611" in text
    assert "crashed" not in text


def test_every_other_row_is_skipped_so_nothing_passes(tmp_path):
    report = core.check_file(_write(tmp_path / "robot.urdf", _urdf(upper="0。611")), tmp_path, [])
    clean = core.check_file(_write(tmp_path / "clean" / "robot.urdf", _urdf()), tmp_path / "clean", [])
    assert [row["id"] for row in report.rows] == [row["id"] for row in clean.rows]
    others = [row for row in report.rows if row["id"] not in ("parse", "xml_strict", "mesh_path_unsafe")]
    assert others and all(row["status"] == "skipped" for row in others)


def test_clean_file_still_parses(tmp_path):
    report = core.check_file(_write(tmp_path / "robot.urdf", _urdf()), tmp_path, [])
    assert _row(report, "parse")["status"] == "pass"


def test_full_width_comma_in_a_vector_and_a_unit_in_a_mass(tmp_path):
    path = _write(tmp_path / "robot.urdf", _urdf(xyz="0 0，0.1", mass="1.0kg"))
    found = _row(core.check_file(path, tmp_path, []), "parse")["measured"]["bad_numbers"]
    assert [(f["line"], f["element"], f["attribute"], f["value"]) for f in found] == [
        (3, "mass", "value", "1.0kg"),
        (9, "origin", "xyz", "0 0，0.1"),
    ]
    assert found[0]["link"] == "base" and found[0]["characters"] == ["'k'", "'g'"] and found[0]["suggestion"] is None
    assert found[1]["joint"] == "hip" and found[1]["characters"] == ["U+FF0C FULLWIDTH COMMA"]


def test_xacro_with_a_bad_number_is_a_parse_fail_not_a_crash(tmp_path):
    text = _urdf(upper="0。611").replace('<robot name="t">', '<robot name="t" xmlns:xacro="http://www.ros.org/wiki/xacro">')
    report = core.check_file(_write(tmp_path / "robot.urdf.xacro", text), tmp_path, [])
    assert report.status == "checked"
    parse = _row(report, "parse")
    assert parse["status"] == "fail" and "0。611" in parse["explanation"]
    assert parse["locations"][0]["line"] == 13


def test_cli_does_not_crash_on_a_console_that_cannot_print_the_character(tmp_path, monkeypatch):
    path = _write(tmp_path / "robot.urdf", _urdf(upper="0。611"))
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    code = cli.main([str(path), "--root", str(tmp_path)])
    out.flush()
    printed = out.buffer.getvalue().decode("cp1252")
    assert code == 1
    assert "fail  parse" in printed and "U+3002" in printed and "line 13" in printed


@pytest.mark.parametrize("value", ["nan", "-inf", "1e-3", "+2.5", " 0.1 "])
def test_values_python_reads_are_not_flagged(tmp_path, value):
    report = core.check_file(_write(tmp_path / "robot.urdf", _urdf(upper=value)), tmp_path, [])
    assert "bad_numbers" not in _row(report, "parse")["measured"]


# Reported 12 Dec 2026 from the browser checker parity work: both values crashed 0.1.5 with
# "checks crashed: ValueError" because the scan split on commas and treated an empty value as fine.
def test_decimal_comma_in_a_single_number_is_a_parse_fail(tmp_path):
    path = _write(tmp_path / "robot.urdf", _urdf(upper="1,5"))
    report = core.check_file(path, tmp_path, [])
    parse = _row(report, "parse")
    assert parse["status"] == "fail"
    found = parse["measured"]["bad_numbers"]
    assert [(f["line"], f["attribute"], f["value"], f["characters"], f["suggestion"]) for f in found] == [
        (13, "upper", "1,5", ["','"], "1.5")
    ]
    assert "crashed" not in parse["explanation"]


def test_empty_single_number_is_a_parse_fail(tmp_path):
    path = _write(tmp_path / "robot.urdf", _urdf(upper=""))
    parse = _row(core.check_file(path, tmp_path, []), "parse")
    assert parse["status"] == "fail"
    found = parse["measured"]["bad_numbers"]
    assert [(f["line"], f["attribute"], f["value"], f["suggestion"]) for f in found] == [(13, "upper", "", None)]
    assert 'upper=""> is empty' in parse["explanation"]


@pytest.mark.parametrize("value", ["1,5", "", "   "])
def test_cli_exits_1_not_2_on_these_values(tmp_path, value):
    path = _write(tmp_path / "robot.urdf", _urdf(upper=value))
    assert cli.main([str(path), "--root", str(tmp_path)]) == 1


@pytest.mark.parametrize("xyz", ["", "0 0", "0,0,0.1"])
def test_vectors_the_checks_cannot_read_are_flagged_or_read(tmp_path, xyz):
    path = _write(tmp_path / "robot.urdf", _urdf(xyz=xyz))
    report = core.check_file(path, tmp_path, [])
    assert report.status == "checked"
    assert not any("crashed" in (row.get("explanation") or "") for row in report.rows)
