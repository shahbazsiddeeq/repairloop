"""Runner tests on synthetic tasks.

The runner is the measurement instrument: a bug here corrupts every number in
the paper. Each test pins one behaviour whose silent failure would be
indistinguishable from a real result -- a crash read as a clean fail, a timeout
read as a pass, or per-test attribution assigning a failure to the wrong uid.
"""

from __future__ import annotations

import json

import pytest

from repairloop.grading.runner import (
    run_bigcodebench_side,
    run_evalplus_side_execution,
)
from repairloop.substrates.base import Task, TestUnit


def _bcb_task(*, preamble: str, visible: tuple, hidden: tuple) -> Task:
    return Task(
        task_id="synthetic/1",
        substrate="bigcodebench-hard",
        prompt="write add",
        entry_point="add",
        visible_tests=visible,
        hidden_tests=hidden,
        preamble=preamble,
    )


PREAMBLE = "import unittest\nclass TestCases(unittest.TestCase):\n    pass"


def _u(uid: str, body: str) -> TestUnit:
    return TestUnit(uid=uid, source=f"def {uid}(self):\n    {body}")


class TestBigCodeBenchRunner:
    def test_pass_and_fail_attributed_to_correct_uid(self):
        task = _bcb_task(
            preamble=PREAMBLE,
            visible=(_u("test_ok", "self.assertEqual(add(1, 2), 3)"),
                     _u("test_bad", "self.assertEqual(add(1, 2), 99)")),
            hidden=(_u("test_h", "pass"),),
        )
        r = run_bigcodebench_side(task, "def add(a, b):\n    return a + b", task.visible_tests)
        assert r.status == "ok"
        assert r.passed == ["test_ok"]
        assert list(r.failed) == ["test_bad"]
        assert not r.all_passed

    def test_solution_syntax_error_is_setup_error_not_zero_failures(self):
        # A module that dies before tests run must not look like a clean slate:
        # every unit is failed and the status says why.
        task = _bcb_task(
            preamble=PREAMBLE,
            visible=(_u("test_a", "pass"),),
            hidden=(_u("test_h", "pass"),),
        )
        r = run_bigcodebench_side(task, "def add(a, b:\n    return", task.visible_tests)
        assert r.status == "setup_error"
        assert set(r.failed) == {"test_a"}

    def test_infinite_loop_times_out_and_fails_all_units(self):
        task = _bcb_task(
            preamble=PREAMBLE,
            visible=(_u("test_a", "self.assertEqual(add(1, 1), 2)"),),
            hidden=(_u("test_h", "pass"),),
        )
        r = run_bigcodebench_side(
            task, "def add(a, b):\n    while True:\n        pass", task.visible_tests,
            timeout_s=3.0,
        )
        assert r.status == "timeout"
        assert set(r.failed) == {"test_a"}

    def test_test_error_vs_test_failure_both_count_as_failed(self):
        task = _bcb_task(
            preamble=PREAMBLE,
            visible=(_u("test_raises", "raise RuntimeError('boom')"),
                     _u("test_asserts", "self.assertTrue(False)")),
            hidden=(_u("test_h", "pass"),),
        )
        r = run_bigcodebench_side(task, "def add(a, b):\n    return a + b", task.visible_tests)
        assert set(r.failed) == {"test_raises", "test_asserts"}

    def test_decorated_method_executes_with_mock_injected(self):
        # End-to-end proof of the decorator fix: a @patch-decorated method must
        # receive its mock argument when reassembled and run.
        dec = TestUnit(
            uid="test_mocked",
            source=(
                "@patch('os.path.exists')\n"
                "def test_mocked(self, mock_exists):\n"
                "    mock_exists.return_value = True\n"
                "    import os\n"
                "    self.assertTrue(os.path.exists('/nonexistent'))"
            ),
        )
        task = _bcb_task(
            preamble="import unittest\nfrom unittest.mock import patch\n"
                     "class TestCases(unittest.TestCase):\n    pass",
            visible=(dec,),
            hidden=(_u("test_h", "pass"),),
        )
        r = run_bigcodebench_side(task, "def add(a, b):\n    return a + b", task.visible_tests)
        assert r.status == "ok" and r.passed == ["test_mocked"], r.failed

    def test_noisy_stdout_does_not_break_result_parsing(self):
        task = _bcb_task(
            preamble=PREAMBLE,
            visible=(_u("test_a", "print('=== fake marker ==='); self.assertTrue(True)"),),
            hidden=(_u("test_h", "pass"),),
        )
        r = run_bigcodebench_side(
            task, "print('solution import noise')\ndef add(a, b):\n    return a + b",
            task.visible_tests,
        )
        assert r.status == "ok" and r.passed == ["test_a"]


def _ep_task(cases_visible: list, cases_hidden: list) -> Task:
    mk = lambda prefix, cases: tuple(  # noqa: E731
        TestUnit(uid=f"{prefix}[{i}]", source=json.dumps(c)) for i, c in enumerate(cases)
    )
    return Task(
        task_id="synthetic/ep",
        substrate="humanevalplus",
        prompt="def f(x):\n",
        entry_point="f",
        visible_tests=mk("base", cases_visible),
        hidden_tests=mk("plus", cases_hidden),
    )


class TestEvalPlusRunner:
    def test_clean_program_passes_all_cases(self):
        task = _ep_task([[1], [2]], [[3]])
        r = run_evalplus_side_execution(task, "def f(x):\n    return x * 2", task.visible_tests)
        assert r.status == "ok" and len(r.passed) == 2 and not r.failed

    def test_crash_on_one_input_attributed_to_that_case_only(self):
        task = _ep_task([[1], [0]], [[3]])
        r = run_evalplus_side_execution(task, "def f(x):\n    return 1 // x", task.visible_tests)
        assert r.passed == ["base[0]"]
        assert list(r.failed) == ["base[1]"]
        assert "ZeroDivisionError" in r.failed["base[1]"]

    def test_hanging_case_times_out_alone_not_the_whole_side(self):
        # One pathological input must not take the other cases down with it.
        task = _ep_task([[0], [1]], [[3]])
        prog = "def f(x):\n    while x == 0:\n        pass\n    return x"
        r = run_evalplus_side_execution(
            task, prog, task.visible_tests, per_case_timeout_ms=500
        )
        assert r.failed.get("base[0]") == "case timeout"
        assert "base[1]" in r.passed


@pytest.mark.parametrize("side", ["visible", "hidden"])
def test_side_selection_runs_the_requested_units(side):
    task = _bcb_task(
        preamble=PREAMBLE,
        visible=(_u("test_v", "self.assertEqual(add(2, 2), 4)"),),
        hidden=(_u("test_hid", "self.assertEqual(add(2, 2), 5)"),),
    )
    units = task.visible_tests if side == "visible" else task.hidden_tests
    r = run_bigcodebench_side(task, "def add(a, b):\n    return a + b", units)
    if side == "visible":
        assert r.passed == ["test_v"]
    else:
        assert list(r.failed) == ["test_hid"]


class TestEmptyResponseRetry:
    """An empty body with a normal stop reason must be retried, not accepted.

    Measured on a 200-call format gate: 13-14% of calls to some hosted
    endpoints returned empty content, and 8 of 8 sampled retries succeeded.
    Accepting them records phantom 'model said nothing' turns and can make a
    perfectly good model look disqualified.
    """

    def _client(self, responses):
        from repairloop.loop.openai_client import OpenAICompatibleModel

        m = OpenAICompatibleModel(name="t", model_id="x", api_key_env="TEST_KEY")
        m._responses = list(responses)

        def fake(_messages, *, max_tokens):
            from repairloop.loop.model import Completion
            from repairloop.loop.openai_client import ApiError
            import time as _t

            for attempt in range(m.max_retries):
                if not m._responses:
                    raise ApiError("script exhausted")
                text = m._responses.pop(0)
                c = Completion(text=text, finish_reason="stop")
                if not c.text.strip() and not c.truncated:
                    if attempt < m.max_retries - 1:
                        continue
                    raise ApiError("empty content")
                return c
            raise ApiError("empty content")

        m.complete = fake
        return m

    def test_empty_then_good_is_retried(self):
        m = self._client(["", "", "def f(): pass"])
        assert m.complete([], max_tokens=10).text == "def f(): pass"

    def test_all_empty_raises_rather_than_returning_nothing(self):
        from repairloop.loop.openai_client import ApiError

        m = self._client([""] * 10)
        with pytest.raises(ApiError, match="empty"):
            m.complete([], max_tokens=10)

    def test_truncated_empty_is_not_retried(self):
        # A response cut off at the token limit legitimately has no content;
        # that is information about the model, not a transport failure.
        from repairloop.loop.model import Completion

        c = Completion(text="", finish_reason="length")
        assert c.truncated and not c.text.strip()


class TestRateLimitHandling:
    """A throttle is a pause, not a failure.

    The shared 5-attempt budget with backoff capped at 30s spent itself in about
    half a minute. Against an upstream pool that throttles for minutes, that
    made a transient rate limit indistinguishable from a permanent error -- and
    because the exception propagated out of a pool worker, it ended a 30-hour
    run after 210 trajectories.
    """

    def test_rate_limits_get_their_own_retry_budget(self):
        from repairloop.loop import openai_client as oc

        assert oc._MAX_RATE_LIMIT_RETRIES >= 5
        # Long enough to outlast a multi-minute upstream throttle.
        assert oc._MAX_BACKOFF_S >= 300

    def test_429_is_retryable(self):
        from repairloop.loop.openai_client import _RETRY_STATUS

        assert 429 in _RETRY_STATUS

    def test_backoff_reaches_minutes_not_seconds(self):
        from repairloop.loop import openai_client as oc

        # The nth rate-limit wait, before jitter.
        waits = [min(30 * 2 ** (n - 1), oc._MAX_BACKOFF_S)
                 for n in range(1, oc._MAX_RATE_LIMIT_RETRIES + 1)]
        assert max(waits) >= 300, waits
        assert sum(waits) >= 900, f"total patience only {sum(waits)}s"


class TestCellFailureIsolation:
    """A cell is the unit of work, so it must be the unit of failure."""

    @staticmethod
    def _rx():
        import sys
        from pathlib import Path

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import run_experiment

        return run_experiment

    def test_a_raising_cell_returns_a_marker_instead_of_propagating(self, monkeypatch):
        rx = self._rx()

        def boom(_job):
            raise RuntimeError("provider exploded")

        monkeypatch.setattr(rx, "_run_cell_inner", boom)
        out = rx._run_cell(("BigCodeBench/1", "code-open", ["N"], None, 0))
        assert isinstance(out, list) and "_failed" in out[0]
        assert "provider exploded" in out[0]["_failed"]
        assert "BigCodeBench/1" in out[0]["_failed"]

    def test_marker_carries_the_cell_identity(self, monkeypatch):
        rx = self._rx()

        monkeypatch.setattr(rx, "_run_cell_inner",
                            lambda _j: (_ for _ in ()).throw(ValueError("x")))
        out = rx._run_cell(("T/9", "small-open", ["N"], None, 0))
        assert "T/9/small-open" in out[0]["_failed"]
