"""Per-snapshot code-quality measurement.

Two consumers, deliberately the same code path so they cannot drift apart:

  * OFFLINE ANALYSIS -- every snapshot of every trajectory is measured, which is
    what answers RQ4 (what does a channel or gate silently cost on dimensions
    it does not target?).
  * FEEDBACK for the ALL-* arms -- a capped subset of the same findings is what
    those arms are told. If feedback were computed differently from what we
    report, the paper would be describing an intervention nobody ran.

All tools are static; nothing here executes the program. Every measure is
reported in the unit its tool produces, with no rescaling and no composite
"quality score" -- combining them would encode a weighting the data cannot
justify, and the paper's claim is precisely that the dimensions move
independently.

Semgrep is deliberately absent. Its registry rules are proprietary (see
LICENSING.md): results could be published but the rules cannot ship, which
would leave the artifact unable to reproduce its own security numbers. Bandit
is Apache-2.0 and fully redistributable, so the security dimension stays
self-contained.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..feedback.formatters import Finding

#: Tools are invoked from the ANALYSIS environment (this interpreter), not the
#: pinned grading environment: they inspect source text rather than run it, so
#: the library era is irrelevant and current tool versions are preferable.
_TIMEOUT_S = 60


@dataclass
class QualityReport:
    """Everything measured about one program snapshot."""

    parses: bool
    lloc: int = 0
    #: Cyclomatic complexity across the program's blocks.
    complexity_mean: float = 0.0
    complexity_max: int = 0
    #: Flake8 violations, total and normalised per 100 logical lines. The rate
    #: is the comparable figure: programs grow across turns, and a raw count
    #: would then record growth as a style regression.
    style_violations: int = 0
    style_per_100_lloc: float = 0.0
    #: Whitespace-only codes reported separately. In prior work these dominated
    #: one model's totals and inverted the ranking once excluded, so the split
    #: is recorded rather than chosen for the reader.
    style_whitespace_only: int = 0
    security_findings: int = 0
    security_by_severity: dict = field(default_factory=dict)
    #: Per-tool failures, kept so a silent tool crash never reads as a clean
    #: measurement.
    errors: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_WHITESPACE_CODES = {"W291", "W292", "W293", "W391", "E203", "E211", "E221",
                     "E222", "E223", "E224", "E225", "E226", "E227", "E228",
                     "E231", "E241", "E242", "E251", "E261", "E262", "E265",
                     "E271", "E272", "E273", "E274", "E275", "W605"}


def _run(cmd: list[str], cwd: str) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=_TIMEOUT_S)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except FileNotFoundError as exc:
        return -1, "", f"tool not found: {exc}"


def _tool(name: str) -> str:
    """Prefer the tool beside this interpreter, so the venv's version is used."""
    candidate = Path(sys.executable).parent / name
    return str(candidate) if candidate.exists() else name


def _cache_path(root: Path, digest: str) -> Path:
    # Two-level fan-out: a single directory with tens of thousands of entries
    # is slow to list and unpleasant to inspect by hand.
    return root / digest[:2] / f"{digest}.json"


def measure_cached(program: str, cache_dir: Path | str) -> tuple[QualityReport, list[Finding], list[Finding]]:
    """`measure`, memoised on program content.

    Worth having for two independent reasons. Speed: turn 0 is shared by all
    five arms, and a gate that rejects a candidate leaves the previous program
    in force, so identical snapshots recur constantly -- on the full grid this
    removes a large fraction of the static-analysis work, and it also survives
    interruption, since the cache is on disk. Correctness: identical program
    text is then guaranteed to yield identical numbers, rather than merely
    being expected to.
    """
    root = Path(cache_dir)
    digest = hashlib.sha256(program.encode("utf-8")).hexdigest()[:24]
    path = _cache_path(root, digest)
    if path.exists():
        try:
            blob = json.loads(path.read_text())
            return (
                QualityReport(**blob["report"]),
                [Finding(**f) for f in blob["lint"]],
                [Finding(**f) for f in blob["security"]],
            )
        except (json.JSONDecodeError, TypeError, KeyError):
            # A damaged entry is discarded and recomputed: a stale cache must
            # never silently substitute for a measurement.
            path.unlink(missing_ok=True)

    report, lint, security = measure(program)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "report": report.to_dict(),
        "lint": [asdict(f) for f in lint],
        "security": [asdict(f) for f in security],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True))
    tmp.replace(path)  # atomic: concurrent workers never read a partial entry
    return report, lint, security


def measure(program: str) -> tuple[QualityReport, list[Finding], list[Finding]]:
    """Measure one program. Returns (report, lint_findings, security_findings).

    A program that does not parse still yields a report with parses=False
    rather than an exception: model output is frequently unparsable, and those
    turns are part of the data, not errors to be dropped.
    """
    try:
        ast.parse(program)
        parses = True
    except SyntaxError:
        parses = False

    report = QualityReport(parses=parses)
    lint: list[Finding] = []
    security: list[Finding] = []

    if not parses:
        # Static tools give unreliable or empty output on unparsable source;
        # recording the fact is more honest than reporting zeros as if measured.
        report.errors["parse"] = "program does not parse"
        return report, lint, security

    with tempfile.TemporaryDirectory(prefix="repairloop-q-") as tmp:
        path = Path(tmp) / "prog.py"
        path.write_text(program, encoding="utf-8")

        _radon(path, tmp, report)
        _flake8(path, tmp, report, lint)
        _bandit(path, tmp, report, security)

    if report.lloc:
        report.style_per_100_lloc = round(100 * report.style_violations / report.lloc, 3)
    return report, lint, security


def _radon(path: Path, cwd: str, report: QualityReport) -> None:
    rc, out, err = _run([_tool("radon"), "raw", "-j", str(path)], cwd)
    if rc == 0 and out.strip():
        try:
            data = json.loads(out)
            entry = next(iter(data.values()), {})
            report.lloc = int(entry.get("lloc", 0))
        except (json.JSONDecodeError, StopIteration, ValueError) as exc:
            report.errors["radon_raw"] = str(exc)[:200]
    else:
        report.errors["radon_raw"] = (err or "failed")[:200]

    rc, out, err = _run([_tool("radon"), "cc", "-j", "-s", str(path)], cwd)
    if rc == 0 and out.strip():
        try:
            data = json.loads(out)
            blocks = next(iter(data.values()), [])
            scores = [b["complexity"] for b in blocks if isinstance(b, dict) and "complexity" in b]
            if scores:
                report.complexity_mean = round(sum(scores) / len(scores), 3)
                report.complexity_max = max(scores)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            report.errors["radon_cc"] = str(exc)[:200]
    else:
        report.errors["radon_cc"] = (err or "failed")[:200]


def _flake8(path: Path, cwd: str, report: QualityReport, lint: list[Finding]) -> None:
    # Long lines are excluded: line length is a formatting preference that would
    # dominate the violation count without indicating a defect, and models
    # differ mostly in wrapping style.
    rc, out, err = _run(
        [_tool("flake8"), "--max-line-length", "120",
         "--format", "%(row)d:%(col)d:%(code)s:%(text)s", str(path)],
        cwd,
    )
    if rc not in (0, 1):
        report.errors["flake8"] = (err or "failed")[:200]
        return
    for line in out.splitlines():
        parts = line.split(":", 3)
        if len(parts) != 4:
            continue
        row, _col, code, text = parts
        report.style_violations += 1
        if code in _WHITESPACE_CODES:
            report.style_whitespace_only += 1
        lint.append(Finding("flake8", code, text.strip(), int(row) if row.isdigit() else None))


def _bandit(path: Path, cwd: str, report: QualityReport, security: list[Finding]) -> None:
    rc, out, err = _run([_tool("bandit"), "-f", "json", "-q", str(path)], cwd)
    if not out.strip():
        report.errors["bandit"] = (err or f"no output (rc={rc})")[:200]
        return
    try:
        data = json.loads(out)
    except json.JSONDecodeError as exc:
        report.errors["bandit"] = str(exc)[:200]
        return
    for issue in data.get("results", []):
        sev = str(issue.get("issue_severity", "UNDEFINED")).upper()
        report.security_findings += 1
        report.security_by_severity[sev] = report.security_by_severity.get(sev, 0) + 1
        security.append(
            Finding(
                tool="bandit",
                code=str(issue.get("test_id", "?")),
                message=str(issue.get("issue_text", ""))[:200],
                line=issue.get("line_number"),
                severity=sev,
            )
        )


def analyser(program: str) -> tuple[list[Finding], list[Finding]]:
    """StaticAnalyser adapter for the driver's ALL-* arms."""
    _report, lint, security = measure(program)
    return lint, security
