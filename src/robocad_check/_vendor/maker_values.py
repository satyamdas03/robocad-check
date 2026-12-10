"""Maker-published actuator and arm values: the sourced table, validation, SI conversion and overrides.

A row is only accepted with an https source URL and an access date. The maker's value is stored exactly as
printed (a string), so its last printed digit can set the check tolerance. Overrides (YAML or CSV, same
columns as the built-in table) replace a row with the same id or add a new one; they follow the same rules.

The robocad-check package ships the table as ``data/maker_values.json`` (written from the YAML by
``packages/robocad_check/tools/vendor_sync.py``), so it reads JSON when the YAML is not beside it, and
PyYAML is imported only to read a YAML table (in the package, the ``[yaml]`` extra; without it the
error names ``pip install pyyaml``).
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

BUILTIN = Path(__file__).resolve().parent / "data" / "maker_values.yaml"
if not BUILTIN.is_file():  # the packaged copy: the same rows as JSON
    BUILTIN = BUILTIN.with_suffix(".json")

QUANTITIES = {"torque", "velocity", "mass"}
BASES = {"stall", "no_load", "joint_max", "dh_table"}
# unit -> (quantity, scale to SI). "s/60deg" is a time: speed = (pi/3) / time, handled in to_si.
UNITS = {
    "N.m": ("torque", 1.0),
    "kg.cm": ("torque", 0.0980665),
    "rad/s": ("velocity", 1.0),
    "rev/min": ("velocity", 2 * math.pi / 60),
    "deg/s": ("velocity", math.pi / 180),
    "s/60deg": ("velocity", None),
    "kg": ("mass", 1.0),
}
REQUIRED = ("id", "group", "quantity", "basis", "value", "unit", "vendor", "model", "source_url", "retrieved")
OPTIONAL = ("key", "voltage", "source_kind", "match", "note")


class TableError(ValueError):
    """A row or override is not usable. The message names the row id and the field to fix."""


@dataclass(frozen=True)
class Row:
    id: str
    group: str
    key: str | None
    quantity: str
    basis: str
    value: str  # exactly as the maker prints it
    unit: str
    voltage: float | None
    vendor: str
    model: str
    source_url: str
    source_kind: str
    retrieved: date
    match: tuple[str, ...]
    note: str
    si: float
    rel_precision: float


@dataclass(frozen=True)
class Table:
    rows: dict[str, Row]

    def for_group(self, group: str) -> list[Row]:
        return [row for row in self.rows.values() if row.group == group]


def rel_precision(value: str) -> float:
    """Half a unit of the last printed digit, relative to the printed value."""
    text = str(value).strip()
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10 ** (-decimals) / float(text)


def to_si(value: str, unit: str) -> float:
    number = float(str(value))
    if unit == "s/60deg":
        return (math.pi / 3) / number
    if unit not in UNITS:
        raise TableError(f"unknown unit {unit!r}")
    return number * UNITS[unit][1]


def _check_row(raw: dict, where: str) -> Row:
    if not isinstance(raw, dict):
        raise TableError(f"{where}: a row must be a mapping")
    row_id = str(raw.get("id", "<no id>"))
    for field in REQUIRED:
        if raw.get(field) in (None, ""):
            raise TableError(f"{row_id}: missing required field {field!r}")
    url = str(raw["source_url"])
    if not url.startswith("https://"):
        raise TableError(f"{row_id}: source_url must be https, got {url!r}")
    try:
        retrieved = date.fromisoformat(str(raw["retrieved"]))
    except ValueError as exc:
        raise TableError(f"{row_id}: retrieved must be YYYY-MM-DD") from exc
    quantity, basis, unit = str(raw["quantity"]), str(raw["basis"]), str(raw["unit"])
    if quantity not in QUANTITIES:
        raise TableError(f"{row_id}: unknown quantity {quantity!r}")
    if basis not in BASES:
        raise TableError(f"{row_id}: unknown basis {basis!r}")
    if unit not in UNITS or UNITS[unit][0] != quantity:
        raise TableError(f"{row_id}: unit {unit!r} does not measure {quantity!r}")
    value = str(raw["value"])
    try:
        si = to_si(value, unit)
        precision = rel_precision(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise TableError(f"{row_id}: value {value!r} is not a positive number") from exc
    if not si > 0:
        raise TableError(f"{row_id}: value must be positive")
    voltage = raw.get("voltage")
    match = raw.get("match") or ()
    if isinstance(match, str):
        match = tuple(part.strip() for part in match.split(";") if part.strip())
    return Row(
        id=row_id,
        group=str(raw["group"]),
        key=(str(raw["key"]) if raw.get("key") not in (None, "") else None),
        quantity=quantity,
        basis=basis,
        value=value,
        unit=unit,
        voltage=(float(voltage) if voltage not in (None, "") else None),
        vendor=str(raw["vendor"]),
        model=str(raw["model"]),
        source_url=url,
        source_kind=str(raw.get("source_kind") or "maker"),
        retrieved=retrieved,
        match=tuple(str(m).lower() for m in match),
        note=str(raw.get("note") or ""),
        si=si,
        rel_precision=precision,
    )


def _read_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            return [dict(line) for line in csv.DictReader(handle)]
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            import yaml  # noqa: PLC0415 - only needed for a YAML table (the robocad-check [yaml] extra)
        except ImportError as exc:
            raise TableError(
                f"{path.name}: reading a YAML table needs PyYAML: pip install pyyaml "
                "(or pip install 'robocad-check[yaml]'), or give the rows as CSV or JSON"
            ) from exc
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise TableError(f"{path.name}: expected a top-level 'rows' list")
    return rows


def load_table(overrides: Path | None = None) -> Table:
    """The built-in sourced table, with optional override rows applied on top."""
    rows: dict[str, Row] = {}
    for index, raw in enumerate(_read_rows(BUILTIN)):
        row = _check_row(raw, f"{BUILTIN.name} row {index}")
        if row.id in rows:
            raise TableError(f"{row.id}: duplicate id in {BUILTIN.name}")
        rows[row.id] = row
    if overrides is not None:
        for index, raw in enumerate(_read_rows(Path(overrides))):
            row = _check_row(raw, f"{Path(overrides).name} row {index}")
            rows[row.id] = row  # same id replaces; a new id is added
    return Table(rows=rows)
