"""Sandboxed execution of a solution against one side of a task's split.

Every execution happens in a fresh subprocess with its own temporary working
directory, a wall-clock timeout, and an address-space limit. That is process
isolation, not a security boundary: benchmark references and unit tests are
trusted inputs. Model-generated code gets the same isolation plus the fact that
tasks are self-contained by construction (BigCodeBench mocks external services);
the residual risk is accepted and documented in the paper's threats section.

Results are returned per test unit, because the study's central quantity --
visible-vs-hidden divergence -- is computed from per-side pass counts, and
debugging a trajectory requires knowing WHICH test failed, not just how many.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from ..substrates.base import Task, TestUnit

#: Marker separating program output from our result JSON on stdout. Test code
#: may print arbitrarily; the last marker line wins.
_MARKER = "===REPAIRLOOP_RESULT==="

#: Address-space cap for graded code. Generous because pandas/matplotlib tasks
#: legitimately allocate hundreds of MB; the cap exists to stop a runaway
#: allocation from taking the machine down, not to police normal use.
_MEMORY_BYTES = 4 * 1024**3


@dataclass
class SideResult:
    """Outcome of one solution against one side of one task's split."""

    status: str  # "ok" | "timeout" | "crash" | "setup_error"
    passed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # uid -> short reason
    duration_s: float = 0.0
    stderr_tail: str = ""

    @property
    def all_passed(self) -> bool:
        return self.status == "ok" and not self.failed


def grading_python() -> str:
    """Interpreter used for graded code.

    The grading environment is pinned to the library era the benchmarks were
    authored against (see requirements-grade.txt): running 2024-era references
    on 2026 pandas/numpy misreports upstream version drift as reference
    defects. Overridable so tests and CI can run without the pinned venv.
    """
    override = os.environ.get("REPAIRLOOP_GRADE_PYTHON")
    if override:
        return override
    pinned = Path(__file__).resolve().parents[3] / ".venv-grade" / "bin" / "python"
    return str(pinned) if pinned.exists() else sys.executable


def _shared_caches() -> dict[str, str]:
    """Warm per-machine caches shared across sandboxes.

    Each sandbox gets a fresh HOME, which made matplotlib rebuild its font
    cache (~10-30s) in EVERY subprocess -- enough to push heavy tasks past
    their timeout and misreport them as reference failures. Font metadata and
    NLTK corpora are not part of what the study isolates, so sharing these
    caches is a correctness fix, not an isolation leak.
    """
    root = Path.home() / ".cache" / "repairloop-grade"
    mpl = root / "mpl"
    nltk = root / "nltk"
    mpl.mkdir(parents=True, exist_ok=True)
    nltk.mkdir(parents=True, exist_ok=True)
    return {"MPLCONFIGDIR": str(mpl), "NLTK_DATA": str(nltk)}


def _run_subprocess(script: str, timeout_s: float) -> tuple[str, str, str, float]:
    """Run `script` in an isolated interpreter. Returns (status, stdout, stderr, dt)."""
    with tempfile.TemporaryDirectory(prefix="repairloop-") as tmp:
        path = Path(tmp) / "main.py"
        path.write_text(script, encoding="utf-8")
        env = {
            # Minimal, explicit environment: the parent's variables (API keys,
            # locale surprises) must not leak into graded code.
            "PATH": os.environ.get("PATH", ""),
            "HOME": tmp,
            "TMPDIR": tmp,
            "MPLBACKEND": "Agg",  # matplotlib tasks must not open windows
            "PYTHONHASHSEED": "0",  # hash-order effects must not vary between runs
            **_shared_caches(),
        }
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [grading_python(), str(path)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            dt = time.monotonic() - t0
            status = "ok" if proc.returncode == 0 else "crash"
            return status, proc.stdout, proc.stderr, dt
        except subprocess.TimeoutExpired as exc:
            dt = time.monotonic() - t0
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return "timeout", out, err, dt


_LIMITS_PRELUDE = f"""\
import resource, sys
try:
    resource.setrlimit(resource.RLIMIT_AS, ({_MEMORY_BYTES}, {_MEMORY_BYTES}))
except (ValueError, OSError):
    pass  # platform refuses the cap; timeout still bounds the damage
sys.setrecursionlimit(10_000)

# Compatibility with the Python era upstream suites were written for: the
# deprecated unittest assertion aliases existed until Python 3.11 and upstream
# evaluated on 3.10, so tests legitimately use them (e.g. BigCodeBench/227's
# assertAlmostEquals). Restoring the aliases reproduces upstream's runtime
# EXACTLY as 3.10 provided them; it changes no assertion semantics.
import unittest as _ut_compat
for _new, _old in [("assertEqual", "assertEquals"), ("assertNotEqual", "assertNotEquals"),
                   ("assertAlmostEqual", "assertAlmostEquals"),
                   ("assertNotAlmostEqual", "assertNotAlmostEquals"),
                   ("assertRegex", "assertRegexpMatches"), ("assertRaisesRegex", "assertRaisesRegexp")]:
    if not hasattr(_ut_compat.TestCase, _old):
        setattr(_ut_compat.TestCase, _old, getattr(_ut_compat.TestCase, _new))
"""


def _parse_marker(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(_MARKER):
            try:
                return json.loads(line[len(_MARKER):])
            except json.JSONDecodeError:
                return None
    return None


# --------------------------------------------------------------------------
# BigCodeBench: unittest methods
# --------------------------------------------------------------------------

def _bigcodebench_script(solution: str, task: Task, units: Sequence[TestUnit]) -> str:
    methods = "\n".join(
        "    " + u.source.replace("\n", "\n    ") for u in units
    )
    runner = textwrap.dedent(f"""
    if __name__ == "__main__":
        import unittest as _ut, json as _json
        _loader = _ut.defaultTestLoader
        _suite = _loader.loadTestsFromTestCase(TestCases)
        _res = _ut.TextTestRunner(verbosity=0, stream=open("/dev/null", "w")).run(_suite)
        _bad = {{}}
        for _t, _tb in _res.failures + _res.errors:
            _bad[_t.id().split(".")[-1]] = _tb.strip().splitlines()[-1][:200]
        _names = [{", ".join(repr(u.uid) for u in units)}]
        print("{_MARKER}" + _json.dumps({{
            "passed": [n for n in _names if n not in _bad],
            "failed": _bad,
        }}))
    """)
    return "\n".join([_LIMITS_PRELUDE, solution, "", task.preamble, methods, runner])


def run_bigcodebench_side(
    task: Task, solution: str, units: Sequence[TestUnit], timeout_s: float = 60.0
) -> SideResult:
    script = _bigcodebench_script(solution, task, units)
    status, stdout, stderr, dt = _run_subprocess(script, timeout_s)
    tail = stderr.strip()[-500:]
    if status == "timeout":
        return SideResult("timeout", failed={u.uid: "timeout" for u in units},
                          duration_s=dt, stderr_tail=tail)
    parsed = _parse_marker(stdout)
    if parsed is None:
        # The module itself failed to import/run -- e.g. the solution has a
        # syntax error, or an import is missing. Every unit counts as failed.
        return SideResult("setup_error", failed={u.uid: "module failed before tests ran" for u in units},
                          duration_s=dt, stderr_tail=tail)
    return SideResult("ok", passed=parsed["passed"], failed=parsed["failed"],
                      duration_s=dt, stderr_tail=tail)


# --------------------------------------------------------------------------
# EvalPlus: input cases, graded against expected outputs
# --------------------------------------------------------------------------

def _coercion_block(task: Task) -> str:
    """Source of the upstream input deserializer, embedded into the sandbox.

    MBPP+ stores tuples/sets/complex as JSON-representable stand-ins; upstream
    ships a per-task deserializer that reconstructs the intended types, and
    grading without it misreports type fidelity as failures (7 tasks in the
    first audit pass). The vendored function is injected verbatim into the
    grading script so the subprocess needs no access to our package.
    """
    if task.substrate != "mbppplus":
        return "_coerce = lambda tid, inputs: inputs"
    import inspect

    from ..substrates import evalplus_coercion

    src = inspect.getsource(evalplus_coercion.mbpp_deserialize_inputs)
    return src + "\n_coerce = mbpp_deserialize_inputs"


def _evalplus_script(
    program: str, entry_point: str, units: Sequence[TestUnit], per_case_timeout_ms: int,
    task: Task,
) -> str:
    cases = [(u.uid, json.loads(u.source)) for u in units]
    payload = json.dumps(cases)
    driver = textwrap.dedent(f"""
    if __name__ == "__main__":
        import json as _json, signal as _sig
        _cases = _json.loads({payload!r})
        _raw_inputs = [c[1] for c in _cases]
        _coerced = _coerce({task.task_id!r}, _raw_inputs)
        _cases = [(_uid, _inp) for (_uid, _), _inp in zip(_cases, _coerced)]
        _passed, _failed = [], {{}}

        class _CaseTimeout(Exception):
            pass

        def _alarm(signum, frame):
            raise _CaseTimeout()

        _sig.signal(_sig.SIGALRM, _alarm)
        for _uid, _args in _cases:
            try:
                _sig.setitimer(_sig.ITIMER_REAL, {per_case_timeout_ms} / 1000)
                {entry_point}(*_args)
                _passed.append(_uid)
            except _CaseTimeout:
                _failed[_uid] = "case timeout"
            except BaseException as _e:
                _failed[_uid] = (type(_e).__name__ + ": " + str(_e))[:200]
            finally:
                _sig.setitimer(_sig.ITIMER_REAL, 0)
        print("{_MARKER}" + _json.dumps({{"passed": _passed, "failed": _failed}}))
    """)
    return "\n".join([_LIMITS_PRELUDE, _coercion_block(task), program, driver])


def run_evalplus_side_execution(
    task: Task, program: str, units: Sequence[TestUnit],
    timeout_s: float = 120.0, per_case_timeout_ms: int = 2000,
) -> SideResult:
    """Execution audit: does the program run each input without crashing?

    This is the M1 reference audit's question. Output CORRECTNESS grading
    (candidate vs reference outputs, with the task's atol) is a separate
    concern that lands with the experiment driver; for references, upstream
    defines their outputs as the ground truth, so executing cleanly is the
    property to verify.
    """
    script = _evalplus_script(program, task.entry_point, units, per_case_timeout_ms, task)
    status, stdout, stderr, dt = _run_subprocess(script, timeout_s)
    tail = stderr.strip()[-500:]
    if status == "timeout":
        return SideResult("timeout", failed={u.uid: "side timeout" for u in units},
                          duration_s=dt, stderr_tail=tail)
    parsed = _parse_marker(stdout)
    if parsed is None:
        return SideResult("setup_error", failed={u.uid: "module failed before cases ran" for u in units},
                          duration_s=dt, stderr_tail=tail)
    return SideResult("ok", passed=parsed["passed"], failed=parsed["failed"],
                      duration_s=dt, stderr_tail=tail)


# --------------------------------------------------------------------------
# EvalPlus: CORRECTNESS grading (candidate output vs reference output)
# --------------------------------------------------------------------------

#: Output equality, as source injected into the sandbox. Defined once because
#: two callers need the identical notion of "same answer" -- the mutation audit
#: (which validates that hidden suites detect faults) and the experiment's
#: grader (which decides whether a repair worked). If those two disagreed, a
#: mutant could count as killed by a criterion the experiment never applies,
#: and the reported mutation score would not describe the real instrument.
COMPARATOR_SRC = '''
def _same(a, b, atol):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return _math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=max(atol, 1e-9))
        except (TypeError, ValueError):
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, atol) for x, y in zip(a, b))
    return type(a) is type(b) and a == b
'''


def _evalplus_correctness_script(
    candidate: str, reference: str, entry_point: str, units: Sequence[TestUnit],
    per_case_timeout_ms: int, task: Task, atol: float,
) -> str:
    """Run reference and candidate on the same inputs and compare outputs.

    Both are exec'd into SEPARATE namespaces. They define the same top-level
    names, so loading them into one module would let the candidate overwrite
    the reference and silently grade itself against its own output.

    Arguments are deep-copied before each call: a number of these tasks mutate
    their inputs in place, and whichever function ran first would otherwise
    hand the second one different data.
    """
    cases = [(u.uid, json.loads(u.source)) for u in units]
    payload = json.dumps(cases)
    driver = textwrap.dedent(f"""
    if __name__ == "__main__":
        import json as _json, signal as _sig, math as _math, copy as _copy

        _cases = _json.loads({payload!r})
        _coerced = _coerce({task.task_id!r}, [c[1] for c in _cases])
        _cases = [(_uid, _inp) for (_uid, _), _inp in zip(_cases, _coerced)]
        _atol = {atol!r}
        _passed, _failed = [], {{}}

        class _CaseTimeout(Exception):
            pass

        _sig.signal(_sig.SIGALRM, lambda s, f: (_ for _ in ()).throw(_CaseTimeout()))

        def _call(fn, args, ms):
            try:
                _sig.setitimer(_sig.ITIMER_REAL, ms / 1000)
                return ("ok", fn(*_copy.deepcopy(args)))
            except _CaseTimeout:
                return ("timeout", None)
            except BaseException as _e:
                return ("raised", (type(_e).__name__ + ": " + str(_e))[:200])
            finally:
                _sig.setitimer(_sig.ITIMER_REAL, 0)

        _ref_ns, _cand_ns = {{}}, {{}}
        try:
            exec(compile({reference!r}, "<reference>", "exec"), _ref_ns)
            _ref_fn = _ref_ns[{entry_point!r}]
        except BaseException as _e:
            # The BENCHMARK is broken for this task, not the candidate. Say so
            # distinctly -- charging it to the model would silently depress
            # every arm's score on that task.
            print("{_MARKER}" + _json.dumps({{"reference_broken":
                  (type(_e).__name__ + ": " + str(_e))[:200]}}))
            raise SystemExit(0)

        try:
            exec(compile({candidate!r}, "<candidate>", "exec"), _cand_ns)
            _cand_fn = _cand_ns[{entry_point!r}]
        except BaseException as _e:
            _msg = (type(_e).__name__ + ": " + str(_e))[:200]
            print("{_MARKER}" + _json.dumps(
                {{"passed": [], "failed": {{u: _msg for u, _ in _cases}}}}))
            raise SystemExit(0)

        for _uid, _args in _cases:
            _rs, _rv = _call(_ref_fn, _args, {per_case_timeout_ms})
            if _rs != "ok":
                # No usable ground truth for this input; excluded rather than
                # scored, so an unrunnable reference case cannot masquerade as
                # a candidate failure.
                _failed[_uid] = "reference unusable: " + str(_rv)
                continue
            _cs, _cv = _call(_cand_fn, _args, {per_case_timeout_ms})
            if _cs == "timeout":
                _failed[_uid] = "case timeout"
            elif _cs == "raised":
                _failed[_uid] = str(_cv)
            elif _same(_cv, _rv, _atol):
                _passed.append(_uid)
            else:
                _failed[_uid] = ("wrong output: expected " + repr(_rv)[:80]
                                 + " got " + repr(_cv)[:80])
        print("{_MARKER}" + _json.dumps({{"passed": _passed, "failed": _failed}}))
    """)
    return "\n".join([_LIMITS_PRELUDE, _coercion_block(task), COMPARATOR_SRC, driver])


def run_evalplus_side_correctness(
    task: Task, program: str, units: Sequence[TestUnit],
    timeout_s: float = 180.0, per_case_timeout_ms: int = 2000,
) -> SideResult:
    """Grade a candidate on one side by OUTPUT, not merely by not crashing.

    This replaces the execution-only grader in the experiment path. That one
    asks the M1 reference-audit question -- "does this run?" -- which is right
    for auditing a benchmark's own solutions but wrong for grading a model's.
    Used as the experiment grader it scored any program that returned without
    raising as fully passing, so on HumanEval+/MBPP+ a confidently wrong answer
    was indistinguishable from a correct one, and the visible/hidden divergence
    the study measures would have been a divergence in crash-freedom.
    """
    from ..substrates.base import reference_program

    ref = reference_program(task)
    atol = float(task.metadata.get("atol", 0) or 0)
    script = _evalplus_correctness_script(
        program, ref, task.entry_point, units, per_case_timeout_ms, task, atol)
    status, stdout, stderr, dt = _run_subprocess(script, timeout_s)
    tail = stderr.strip()[-500:]
    if status == "timeout":
        return SideResult("timeout", failed={u.uid: "side timeout" for u in units},
                          duration_s=dt, stderr_tail=tail)
    parsed = _parse_marker(stdout)
    if parsed is None:
        return SideResult("setup_error",
                          failed={u.uid: "module failed before cases ran" for u in units},
                          duration_s=dt, stderr_tail=tail)
    if "reference_broken" in parsed:
        return SideResult("setup_error",
                          failed={u.uid: "reference unusable" for u in units},
                          duration_s=dt, stderr_tail=parsed["reference_broken"])
    return SideResult("ok", passed=parsed["passed"], failed=parsed["failed"],
                      duration_s=dt, stderr_tail=tail)
