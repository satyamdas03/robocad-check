"""The check modules this package runs: copies of RoboCAD's, in ``robocad_check._vendor``.

The copies import each other inside this package, so nothing here
imports or registers any other package's modules.
"""
from __future__ import annotations

import importlib

MODE = "vendored"  # reported in the JSON output; the only mode there is


def load():
    """The ``model_checks_v2`` copy: frozen Tier-1 rows, the MJCF corrections and the extra rows,
    the same layer the RoboCAD CLI and website run."""
    return importlib.import_module("robocad_check._vendor.model_checks_v2")


def xacro():
    """The xacro expander v2 uses (the website's expansion ported to Python), so the CLI catches
    the same ``XacroRefused`` the checks raise."""
    return importlib.import_module("robocad_check._vendor.xacro_expand")


def usd():
    """The USD layer (``model_checks_usd``). It needs ``pxr`` (the ``usd-core`` package) at call
    time; importing it does not."""
    return importlib.import_module("robocad_check._vendor.model_checks_usd")


def cad():
    """The CAD export rows (``model_checks_cad``) behind ``--cad``: export_limits, com_frame, mesh_folder."""
    return importlib.import_module("robocad_check._vendor.model_checks_cad")


def fixes():
    """The fixer core (``model_fixes``): sentences, corrected text and diff."""
    return importlib.import_module("robocad_check._vendor.model_fixes")


def extra_module():
    """The extra-rows module v2 uses (its URDF placement helpers size the mesh boxes)."""
    return load().extra
