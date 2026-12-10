"""The row type the vendored checks build. Not a copy: written for this package.

In RoboCAD the checks build a pydantic ``CheckResult``; they only ever read and write these five
fields, so a dataclass with the same fields gives the same rows without pydantic.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CheckResult:
    id: str
    status: str  # pass | warn | fail | skipped
    measured: dict = field(default_factory=dict)
    threshold: dict = field(default_factory=dict)
    explanation: str = ""
