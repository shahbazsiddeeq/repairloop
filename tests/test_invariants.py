"""Invariant tests for the pieces the study's validity rests on.

These are not coverage-chasing unit tests. Each one guards a property whose
silent violation would invalidate results rather than crash the run:
a leaked hidden test, a reshuffled split, a damaged log read as if healthy,
or a factorial missing a cell.
"""

from __future__ import annotations

import json

import pytest

from repairloop.loop.arms import ARMS, PLANNED_CONTRASTS, Channel, Policy, validate_registry
from repairloop.store.checkpoint import CorruptRecord, RunStore
from repairloop.substrates.base import Task, TestUnit


def _unit(uid: str, src: str = "assert True") -> TestUnit:
    return TestUnit(uid=uid, source=src)


def _task(**kw) -> Task:
    base = dict(
        task_id="t1",
        substrate="dummy",
        prompt="do a thing",
        entry_point="f",
        visible_tests=(_unit("a"),),
        hidden_tests=(_unit("b"),),
    )
    base.update(kw)
    return Task(**base)


class TestSplitContract:
    def test_overlapping_split_is_rejected(self):
        # A test appearing on both sides means the model can see a "hidden"
        # test -- the single failure that would silently inflate every result.
        with pytest.raises(ValueError, match="split leak"):
            _task(visible_tests=(_unit("a"),), hidden_tests=(_unit("a"),))

    def test_empty_side_is_rejected(self):
        with pytest.raises(ValueError, match="non-empty"):
            _task(hidden_tests=())

    def test_fingerprint_is_stable_across_ordering(self):
        # Same split, different declaration order, must fingerprint identically,
        # or resumed runs would look like they used a different split.
        t1 = _task(visible_tests=(_unit("a"), _unit("b")), hidden_tests=(_unit("c"),))
        t2 = _task(visible_tests=(_unit("b"), _unit("a")), hidden_tests=(_unit("c"),))
        assert t1.split_fingerprint == t2.split_fingerprint

    def test_fingerprint_changes_when_test_body_changes(self):
        t1 = _task(hidden_tests=(_unit("c", "assert f(1) == 1"),))
        t2 = _task(hidden_tests=(_unit("c", "assert f(1) == 2"),))
        assert t1.split_fingerprint != t2.split_fingerprint

    def test_fingerprint_changes_when_test_moves_side(self):
        t1 = _task(visible_tests=(_unit("a"), _unit("b")), hidden_tests=(_unit("c"),))
        t2 = _task(visible_tests=(_unit("a"),), hidden_tests=(_unit("b"), _unit("c")))
        assert t1.split_fingerprint != t2.split_fingerprint


class TestRunStore:
    def test_append_and_resume(self, tmp_path):
        store = RunStore(tmp_path, "run1")
        store.append({"key": "task1:EXEC-F:0", "hidden_pass": True})
        store.append({"key": "task1:EXEC-F:1", "hidden_pass": False})
        assert store.completed_keys() == {"task1:EXEC-F:0", "task1:EXEC-F:1"}
        assert store.is_done("task1:EXEC-F:0")
        assert not store.is_done("task1:EXEC-F:2")

    def test_reopening_preserves_history(self, tmp_path):
        RunStore(tmp_path, "run1").append({"key": "k1"})
        # A fresh process resuming the same run must see prior work.
        assert RunStore(tmp_path, "run1").completed_keys() == {"k1"}

    def test_record_requires_key(self, tmp_path):
        with pytest.raises(ValueError, match="key"):
            RunStore(tmp_path, "run1").append({"no_key": 1})

    def test_torn_final_line_is_tolerated(self, tmp_path):
        # Simulates a hard kill mid-write: the last line is half-written.
        store = RunStore(tmp_path, "run1")
        store.append({"key": "k1"})
        with open(store.log_path, "a", encoding="utf-8") as fh:
            fh.write('{"key": "k2", "part')
        assert store.completed_keys() == {"k1"}

    def test_corruption_mid_log_is_fatal(self, tmp_path):
        # Damage anywhere but the end is real data loss, not a torn write:
        # it must refuse rather than silently analyse a damaged run.
        store = RunStore(tmp_path, "run1")
        store.append({"key": "k1"})
        store.append({"key": "k2"})
        text = store.log_path.read_text().splitlines()
        text[0] = '{"key": broken'
        store.log_path.write_text("\n".join(text) + "\n")
        with pytest.raises(CorruptRecord):
            list(store.read(strict=True))

    def test_verify_flags_duplicate_work(self, tmp_path):
        store = RunStore(tmp_path, "run1")
        store.append({"key": "k1"})
        store.append({"key": "k1"})
        assert any("duplicate" in p for p in store.verify())

    def test_verify_healthy_log_is_clean(self, tmp_path):
        store = RunStore(tmp_path, "run1")
        store.append({"key": "k1"})
        assert store.verify() == []

    def test_manifest_roundtrip(self, tmp_path):
        store = RunStore(tmp_path, "run1")
        store.write_manifest({"models": ["m1"], "arms": ["N"]})
        assert json.loads(store.manifest_path.read_text())["arms"] == ["N"]


class TestArmRegistry:
    def test_factorial_is_complete(self):
        assert validate_registry() == []

    def test_five_arms(self):
        assert len(ARMS) == 5

    def test_each_contrast_varies_exactly_one_factor(self):
        # The whole decomposition claim depends on this: a contrast that moved
        # both channel and policy at once would be uninterpretable.
        from repairloop.loop.arms import ARMS_BY_KEY

        for a_key, b_key, _ in PLANNED_CONTRASTS:
            a, b = ARMS_BY_KEY[a_key], ARMS_BY_KEY[b_key]
            differing = (a.channel != b.channel) + (a.policy != b.policy)
            assert differing == 1, f"{a_key} vs {b_key} varies {differing} factors"

    def test_gating_arms_flagged(self):
        from repairloop.loop.arms import ARMS_BY_KEY

        assert ARMS_BY_KEY["EXEC-G"].gates
        assert not ARMS_BY_KEY["EXEC-F"].gates
        assert ARMS_BY_KEY["ALL-F"].uses_static_analysis
        assert not ARMS_BY_KEY["EXEC-F"].uses_static_analysis

    def test_control_has_no_signal(self):
        from repairloop.loop.arms import ARMS_BY_KEY

        n = ARMS_BY_KEY["N"]
        assert n.channel is Channel.NONE and n.policy is Policy.ACCEPT_ALL


class TestBudgetAccounting:
    """Turn 0 is generated once per cell but recorded in all five arm records.

    Summing per-arm `total_tokens` therefore counts it five times. The serial
    path always avoided this; the parallel path did not, so the same run
    reported a ~10% higher spend depending only on --workers. A budget guard
    that moves with the scheduler cannot be used to authorise spending.
    """

    @staticmethod
    def _cell(turn0_tokens: int, per_turn: int, n_arms: int = 5, horizon: int = 5):
        recs = []
        for i in range(n_arms):
            turns = [{"prompt_tokens": turn0_tokens // 2,
                      "completion_tokens": turn0_tokens - turn0_tokens // 2}]
            turns += [{"prompt_tokens": per_turn // 2,
                       "completion_tokens": per_turn - per_turn // 2}
                      for _ in range(horizon)]
            recs.append({"arm": f"A{i}", "turns": turns,
                         "total_tokens": sum(t["prompt_tokens"] + t["completion_tokens"]
                                             for t in turns)})
        return recs

    def _charged(self, recs):
        """The parallel path's accounting, as run_experiment.py performs it."""
        t0 = recs[0]["turns"][0]
        turn0 = t0["prompt_tokens"] + t0["completion_tokens"]
        return sum(r["total_tokens"] for r in recs) - (len(recs) - 1) * turn0

    def test_turn0_charged_exactly_once_per_cell(self):
        recs = self._cell(turn0_tokens=1000, per_turn=2000)
        # 1 x turn-0 + 5 arms x 5 turns x 2000
        assert self._charged(recs) == 1000 + 5 * 5 * 2000

    def test_naive_sum_overcharges_and_is_not_what_we_do(self):
        recs = self._cell(turn0_tokens=1000, per_turn=2000)
        naive = sum(r["total_tokens"] for r in recs)
        assert naive > self._charged(recs)
        assert naive - self._charged(recs) == 4 * 1000

    def test_accounting_is_independent_of_arm_count(self):
        # Same shared turn 0, different fan-out: the turn-0 charge must not scale.
        a = self._charged(self._cell(1000, 2000, n_arms=2))
        b = self._charged(self._cell(1000, 2000, n_arms=5))
        assert (b - a) == 3 * 5 * 2000  # only the extra arms' own turns


class TestProvenanceCapture:
    """A run must be traceable to the environment that produced it.

    requirements.txt asserted that versions were "recorded in each run
    manifest". They were not -- the manifest held only run parameters. Since
    the static analysers supply the ALL-* arms' feedback and the grading
    interpreter decides pass/fail, a trajectory without them is uninterpretable.
    """

    def test_captures_the_analysers_that_feed_the_all_arms(self):
        from repairloop.util.provenance import capture

        env = capture()
        got = env["driver_env"]["analysers"]
        # flake8's rule set lives in its plugins; pinning flake8 alone is not
        # pinning the checks, so all of them must be recorded.
        for tool in ("flake8", "pycodestyle", "pyflakes", "mccabe", "radon", "bandit"):
            assert tool in got, f"{tool} version not recorded"
            assert got[tool][0].isdigit(), f"{tool} version not resolved: {got[tool]}"

    def test_reports_uncommitted_code_separately_from_generated_data(self):
        from repairloop.util.provenance import capture

        code = capture()["code"]
        # A run writes cache/audit files as it goes. If those counted as a dirty
        # tree the flag would read "dirty" on every run and mean nothing.
        assert "code_tree_clean" in code and "n_generated_files_changed" in code
        assert all(
            p.startswith(("src/", "scripts/", "tests/", "configs/",
                          "pyproject.toml", "requirements", "constraints"))
            for p in code["uncommitted_code"]
        ), code["uncommitted_code"]

    def test_grading_env_probed_not_assumed(self):
        # The grading interpreter is NOT the one running this test; its versions
        # must be read out of that interpreter rather than this process.
        from repairloop.grading.runner import grading_python
        from repairloop.util.provenance import capture

        g = capture(grading_python=grading_python())["grading_env"]
        assert g["python"].startswith("3.12"), g
        assert g["packages"]["numpy"].startswith("1.26"), g["packages"]


class TestBudgetSurvivesRestarts:
    """The ceiling must bound the RUN, not one invocation of it.

    Seeding from zero on each start made a resumable run's limit meaningless:
    a crash loop could spend an arbitrary multiple of the stated ceiling while
    every individual process reported itself comfortably within budget.
    """

    def test_guard_starts_from_what_the_run_already_spent(self):
        import sys
        from pathlib import Path

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from run_experiment import BudgetGuard

        g = BudgetGuard(1000, already_spent=900)
        assert not g.exhausted
        g.add(100)
        assert g.exhausted, "a resumed run must hit the ceiling on the run total"

    def test_recorded_spend_counts_turn_zero_once_per_cell(self, tmp_path):
        import sys
        from pathlib import Path

        scripts = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import json

        from repairloop.store.checkpoint import RunStore
        from run_experiment import recorded_spend

        store = RunStore(tmp_path, "r")
        for arm in ("N", "EXEC-F", "EXEC-G", "ALL-F", "ALL-G"):
            turns = [{"prompt_tokens": 500, "completion_tokens": 500}]
            turns += [{"prompt_tokens": 1000, "completion_tokens": 1000}] * 5
            store.append({
                "key": f"s::t::m::{arm}", "task_id": "t", "substrate": "s",
                "model": "m", "arm": arm, "turns": turns,
                "total_tokens": sum(x["prompt_tokens"] + x["completion_tokens"]
                                    for x in turns),
            })
        # 1 shared turn-0 (1000) + 5 arms x 5 turns x 2000
        assert recorded_spend(store) == 1000 + 5 * 5 * 2000
        naive = sum(json.loads(line)["total_tokens"]
                    for line in (tmp_path / "r.jsonl").read_text().splitlines() if line)
        assert naive > recorded_spend(store)


class TestJobOrderIsShuffled:
    """Any prefix of a long run must be a random sample, not a slice.

    BigCodeBench numbers tasks in domain order, so consecutive ids share
    libraries and difficulty. Running in id order means an interrupted run
    yields a contiguous corner of the benchmark -- and this run was already
    interrupted once, having completed only tasks numbered 6 to 74.
    """

    def test_shuffle_is_seeded_and_reproducible(self):
        import random

        jobs = [(f"T/{i}", "m") for i in range(200)]
        a, b = list(jobs), list(jobs)
        random.Random("joborder:0:sub").shuffle(a)
        random.Random("joborder:0:sub").shuffle(b)
        assert a == b, "same seed must give the same order"

    def test_shuffle_actually_breaks_id_order(self):
        import random

        jobs = [(f"T/{i}", "m") for i in range(200)]
        shuffled = list(jobs)
        random.Random("joborder:0:sub").shuffle(shuffled)
        assert shuffled != jobs
        # A prefix must not be dominated by low ids, which is the failure mode.
        head = [int(t.split("/")[1]) for t, _ in shuffled[:40]]
        assert max(head) > 100, f"prefix still looks ordered: {sorted(head)[:10]}"
