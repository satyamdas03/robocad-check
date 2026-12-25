"""The outputs: Markdown summary, JSON, SARIF 2.1.0 and JUnit XML."""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ElementTree

from robocad_check import __version__

MARKER = "<!-- robocad-check -->"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
LEVEL = {"fail": "error", "warn": "warning"}
ICON = {"fail": "FAIL", "warn": "WARN"}


MAX_TEXT = 300
_MD_SPECIAL = set("\\`*_{}[]()<>#+!|~@&")


def _text(value, limit: int = MAX_TEXT) -> str:
    """Text taken from a model file (names, notes, messages) made inert in Markdown: no links,
    images, HTML, @-mentions or table breaks; one line, cut to ``limit`` characters."""
    text = " ".join(str(value).split())
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in text)


def _code(value, limit: int = 120) -> str:
    """A code span the value cannot close: its fence is longer than any backtick run inside.
    ``|`` is swapped for a look-alike so it cannot split a table cell."""
    text = " ".join(str(value).split()).replace("|", "│")
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    run = longest = 0
    for ch in text:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    fence = "`" * (longest + 1)
    return f"{fence} {text} {fence}" if longest else f"{fence}{text}{fence}"


def _where(location: dict) -> str:
    kind, name, line = location.get("kind"), location.get("name"), int(location.get("line") or 1)
    if kind == "file" or not name:
        return f"line {line}"
    return f"{_text(kind, 10)} {_code(name)} (line {line})"


def totals(files) -> dict:
    out = {"files_checked": 0, "files_skipped": 0, "files_error": 0, "fail": 0, "warn": 0, "pass": 0, "skipped": 0, "info": 0}
    for report in files:
        out[{"checked": "files_checked", "skipped": "files_skipped", "error": "files_error"}[report.status]] += 1
        for row in report.rows:
            if row.get("status") in out:
                out[row["status"]] += 1
    return out


def to_json(files, *, exit_code: int, fail_on: str, selection: dict, engine: dict, baseline: dict | None = None,
            training_path: dict | None = None, nothing_checked: bool = False) -> dict:
    out = {
        "tool": "robocad-check",
        "version": __version__,
        "engine": engine,
        "fail_on": fail_on,
        "selection": selection,
        "totals": totals(files),
        "exit_code": exit_code,
        "nothing_checked": nothing_checked,
        "files": [
            {"path": f.path, "format": f.format, "status": f.status, "note": f.note, "checks": f.rows,
             **({"training_path": f.training_path} if getattr(f, "training_path", "") else {})}
            for f in files
        ],
    }
    if baseline is not None:
        out["baseline"] = baseline
    if training_path is not None:
        out["training_path"] = training_path
    return out


def to_markdown(files, *, exit_code: int, fail_on: str, selection: dict, baseline: dict | None = None) -> str:
    t = totals(files)
    lines = [MARKER, "## RoboCAD model check", ""]
    if baseline is None:
        verdict = {0: "No blocking findings.", 1: f"Findings at or above `{fail_on}`.", 2: "Some files could not be checked."}[exit_code]
    else:
        verdict = {0: "No new blocking findings.", 1: f"New findings at or above `{fail_on}`.", 2: "Some files could not be checked."}[exit_code]
    if exit_code == 2 and not any(report.status == "error" for report in files):
        verdict = "Something this run was asked to check was not checked." if t["files_checked"] else "Nothing was checked."
    lines.append(
        f"**{t['files_checked']} file(s) checked: {t['fail']} fail, {t['warn']} warn, {t['pass']} pass, "
        f"{t['skipped']} could not run.** {verdict}"
    )
    if selection.get("note"):
        lines += ["", f"_{_text(selection['note'])}_"]
    if baseline is not None:
        lines += ["", f"Baseline: {baseline['new']} new finding row(s); {baseline['unchanged']} in the baseline (reported, not blocking)."]
        if baseline["fixed"]:
            lines.append(
                f"{len(baseline['fixed'])} baselined finding(s) no longer found: remove them from the baseline "
                "(run again with `--write-baseline`)."
            )
    if not files:
        lines += ["", "No robot model files matched."]
    for report in files:
        lines += ["", f"### {_code(report.path, 200)} ({_text(report.format, 10)})"]
        if report.status != "checked":
            lines.append(f"{'Error' if report.status == 'error' else 'Skipped'}: {_text(report.note)}")
            continue
        if report.note:
            lines.append(f"_{_text(report.note)}_")
        findings = [row for row in report.rows if row.get("status") in ICON]
        if findings:
            lines += ["", "| Status | Check | What it found | Where |", "|---|---|---|---|"]
            for row in sorted(findings, key=lambda r: (r["status"] != "fail", r["id"])):
                where = ", ".join(_where(loc) for loc in row.get("locations", [])[:5])
                more = len(row.get("locations", [])) - 5
                if more > 0:
                    where += f", +{more} more"
                status = ICON[row["status"]] + (" (baseline)" if row.get("baseline") == "unchanged" else "")
                found = _text(row.get('explanation', ''))
                if row.get("cost"):
                    found += "<br>**Cost:** " + _text(row["cost"])
                lines.append(f"| {status} | {_code(row['id'])} | {found} | {where} |")
        else:
            lines.append("No fail or warn rows.")
        for row in report.rows:
            if row.get("question"):
                lines += ["", f"**Question, not counted:** {_code(row['id'])}: {_text(row.get('explanation', ''))}"]
        skipped = [row["id"] for row in report.rows if row.get("status") == "skipped"]
        lines.append("")
        lines.append(f"{report.count('pass')} passed" + (f"; could not run: {', '.join(_code(s) for s in skipped)}" if skipped else "") + ".")
    lines += ["", "<sub>robocad-check " + __version__ + ". A check that could not run says so; it is never counted as a pass.</sub>", ""]
    return "\n".join(lines)


def to_sarif(files, *, uri_prefix: str = "") -> dict:
    """SARIF 2.1.0. ``uri_prefix`` (a clean relative folder) is put in front of every file path, for
    a run whose ``--root`` is a subfolder of the repository code scanning sees."""
    prefix = uri_prefix.strip("/") + "/" if uri_prefix.strip("/") else ""
    rules: list[dict] = []
    rule_index: dict[str, int] = {}
    results: list[dict] = []
    for report in files:
        rows = list(report.rows)
        if report.status == "error":
            rows = [{"id": "tool_error", "status": "fail", "explanation": report.note, "threshold": {"rule": "the file can be checked"}, "locations": [{"kind": "file", "name": "", "line": 1}]}]
        for row in rows:
            level = LEVEL.get(row.get("status"))
            if level is None:
                continue
            rule_id = row["id"]
            if rule_id not in rule_index:
                rule_index[rule_id] = len(rules)
                rule_text = (row.get("threshold") or {}).get("rule") or rule_id
                rules.append({
                    "id": rule_id,
                    "name": rule_id,
                    "shortDescription": {"text": f"RoboCAD check {rule_id}"},
                    "fullDescription": {"text": str(rule_text)},
                    "help": {"text": f"Rule: {rule_text}"},
                    "properties": {"tags": ["robot-model", "physics"]},
                })
            for location in row.get("locations") or [{"kind": "file", "name": "", "line": 1}]:
                name = location.get("name") or ""
                message = row.get("explanation", "")
                if name:
                    message = f"{message} ({location.get('kind')} `{name}`)"
                fingerprint = hashlib.sha256(f"{rule_id}|{report.path}|{location.get('kind')}|{name}".encode()).hexdigest()[:32]
                results.append({
                    "ruleId": rule_id,
                    "ruleIndex": rule_index[rule_id],
                    "level": level,
                    "message": {"text": message},
                    "locations": [{
                        "physicalLocation": {
                            "artifactLocation": {"uri": prefix + report.path, "uriBaseId": "%SRCROOT%"},
                            "region": {"startLine": max(1, int(location.get("line") or 1))},
                        }
                    }],
                    "partialFingerprints": {"robocadCheck/v1": fingerprint},
                    **({"baselineState": location["baseline"]} if location.get("baseline") in ("new", "unchanged") else {}),
                })
    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "robocad-check", "version": __version__, "semanticVersion": __version__, "rules": rules}},
            "columnKind": "utf16CodeUnits",
            "results": results,
        }],
    }


# XML 1.0 allows tab, newline, carriage return and these ranges; anything else (other control
# characters, lone surrogates, U+FFFE/U+FFFF) cannot be written at all, escaped or not.
_XML_INVALID = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def _xml(value, limit: int = 2000) -> str:
    text = _XML_INVALID.sub("", str(value))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _junit_detail(row: dict) -> str:
    places = []
    for location in row.get("locations") or []:
        name = location.get("name")
        places.append(f"{location.get('kind')} {name} (line {location.get('line')})" if name else f"line {location.get('line')}")
    detail = str(row.get("explanation", ""))
    if places:
        detail += "\nAt: " + ", ".join(places[:20]) + (f", +{len(places) - 20} more" if len(places) > 20 else "")
    rule = (row.get("threshold") or {}).get("rule")
    if rule:
        detail += f"\nRule: {rule}"
    return _xml(detail, 8000)


def to_junit(files, *, fail_on: str) -> str:
    """JUnit XML: one testsuite per model file, one testcase per check row. A testcase fails
    exactly when its row fails the run (``--fail-on``, less the baseline), so the JUnit verdict and
    the exit code agree. Built with ElementTree: names from the model are escaped, never pasted."""
    blocking = {"fail": {"fail"}, "warn": {"fail", "warn"}, "never": set()}[fail_on]
    root = ElementTree.Element("testsuites", name="robocad-check")
    grand = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for item in files:
        suite = ElementTree.SubElement(root, "testsuite", name=_xml(item.path, 500))
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}

        def case(name: str):
            counts["tests"] += 1
            return ElementTree.SubElement(suite, "testcase", name=_xml(name, 200), classname=_xml(item.path, 500), time="0")

        if item.status == "error":
            ElementTree.SubElement(case("file"), "error", message=_xml(item.note, 500), type="not_checked").text = _xml(item.note)
            counts["errors"] += 1
        elif item.status == "skipped":
            ElementTree.SubElement(case("file"), "skipped", message=_xml(item.note, 500))
            counts["skipped"] += 1
        for row in item.rows if item.status == "checked" else []:
            status = row.get("status")
            element = case(str(row.get("id")))
            if status in ("fail", "warn") and row.get("baseline") == "unchanged":
                ElementTree.SubElement(element, "skipped", message=_xml(f"{status}, in the baseline: {row.get('explanation', '')}", 500))
                counts["skipped"] += 1
            elif status in blocking:
                failure = ElementTree.SubElement(element, "failure", message=_xml(row.get("explanation", ""), 500), type=_xml(status, 20))
                failure.text = _junit_detail(row)
                counts["failures"] += 1
            elif status in ("fail", "warn"):
                ElementTree.SubElement(element, "system-out").text = _xml(f"{status} (does not fail the run with --fail-on {fail_on}): ") + _junit_detail(row)
            elif status == "skipped":
                ElementTree.SubElement(element, "skipped", message=_xml(f"could not run: {row.get('explanation', '')}", 500))
                counts["skipped"] += 1
            elif status == "info" and row.get("explanation"):
                ElementTree.SubElement(element, "system-out").text = _xml(f"info, not counted: {row['explanation']}")
        for key, value in counts.items():
            suite.set(key, str(value))
            grand[key] += value
    for key, value in grand.items():
        root.set(key, str(value))
    ElementTree.indent(root)  # Python 3.9+
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ElementTree.tostring(root, encoding="unicode") + "\n"


def dumps(data: dict) -> str:
    return json.dumps(data, indent=2, default=str) + "\n"


def training_markdown(row: dict, model: str, configs: list[str], exit_code: int) -> str:
    """One Markdown section for a ``limits`` run (robot file vs training configs), for the PR comment."""
    files = ", ".join(_code(str(c), 200) for c in configs)
    verdict = {0: "Nothing counts as a mismatch." if row.get("status") == "info" and (row.get("measured") or {}).get("tuned") else "Nothing differs.", 1: "The training setup differs from the robot file."}.get(exit_code, "Not every file was compared." if (row.get("measured") or {}).get("compared") else "Not compared.")
    lines = ["", f"### Training setup: {_code(str(model), 200)} vs {files}", "", f"**{verdict}**"]
    if row.get("status") in ICON:
        found = _text(row.get("explanation", ""))
        if row.get("cost"):
            found += "<br>**Cost:** " + _text(row["cost"])
        lines += ["", "| Status | Check | What it found |", "|---|---|---|", f"| {ICON[row['status']]} | {_code(row['id'])} | {found} |"]
    else:
        lines += ["", _text(row.get("explanation", ""))]
    return "\n".join(lines) + "\n"
