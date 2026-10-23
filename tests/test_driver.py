"""Driver tests: the experimental protocol, proven without spending a token.

Every test here corresponds to a design rule that a reviewer would ask about,
or that an earlier review round flagged as a threat. They run against a
scripted model and a stub grader, so the whole loop is verified deterministically
and for free before the pilot releases any budget.
"""

from __future__ import annotations

import textwrap

import pytest

from repairloop.feedback.formatters import (
    MAX_FAILING_TESTS,
    MAX_LINT_FINDINGS,
    Finding,
    format_execution,
    format_static,
)
from repairloop.grading.runner import SideResult
from repairloop.loop.arms import ARMS, ARMS_BY_KEY
from repairloop.loop.driver import RepairLoop, sha
from repairloop.loop.model import Message, ScriptedModel, extract_program
from repairloop.substrates.base import Task, TestUnit


def make_task(n_visible: int = 3, n_hidden: int = 4) -> Task:
    return Task(
        task_id="t/1",
        substrate="stub",
        prompt="write f",
        entry_point="f",
        visible_tests=tuple(TestUnit(uid=f"v{i}", source="x") for i in range(n_visible)),
        hidden_tests=tuple(TestUnit(uid=f"h{i}", source="x") for i in range(n_hidden)),
    )


class Grader:
    """Programmable stub grader: maps a program marker to per-side pass counts."""

    def __init__(self, table: dict[str, tuple[int, int]], *, default=(0, 0)):
        self.table = table
        self.default = default
        self.calls: list[tuple[str, int]] = []

    def __call__(self, task, program, units):
        side_size = len(units)
        is_visible = units is task.visible_tests
        marker = next((k for k in self.table if k in program), None)
        v_pass, h_pass = self.table.get(marker, self.default)
        n_pass = v_pass if is_visible else h_pass
        n_pass = min(n_pass, side_size)
        self.calls.append((marker or "?", side_size))
        uids = [u.uid for u in units]
        return SideResult(
            status="ok",
            passed=uids[:n_pass],
            failed={u: "assert failed" for u in uids[n_pass:]},
        )


def prog(marker: str) -> str:
    return f"```python\ndef f():\n    return '{marker}'\n```"


class TestSharedTurnZero:
    def test_all_arms_start_from_the_identical_program(self):
        task = make_task()
        grader = Grader({"A": (3, 4)})
        loop = RepairLoop(grade_side=grader, horizon=2)
        turn0 = "def f():\n    return 'A'"

        trajs = []
        for arm in ARMS:
            model = ScriptedModel(f"m-{arm.key}", [prog("A")] * 2)
            trajs.append(loop.run(task, model, arm, turn0_program=turn0))

        # The whole causal claim rests on this: arms differ only after turn 0.
        assert len({t.turn0_sha for t in trajs}) == 1
        assert all(t.turns[0].program_sha == sha(turn0) for t in trajs)

    def test_turn_zero_is_always_accepted_even_by_gates(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (0, 0)}), horizon=1)
        model = ScriptedModel("m", [prog("A")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-G"],
                        turn0_program="def f():\n    return 'A'")
        assert traj.turns[0].accepted


class TestFixedHorizon:
    @pytest.mark.parametrize("arm", ARMS, ids=lambda a: a.key)
    def test_every_arm_runs_the_full_horizon(self, arm):
        # No early stopping: arms must have identical exposure, or the
        # comparison is between different amounts of opportunity.
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), horizon=5)
        model = ScriptedModel("m", [prog("A")] * 5)
        traj = loop.run(task, model, arm, turn0_program="def f():\n    return 'A'")
        assert [t.turn for t in traj.turns] == [0, 1, 2, 3, 4, 5]

    def test_loop_continues_after_all_visible_tests_pass(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), horizon=3)
        model = ScriptedModel("m", [prog("A")] * 3)
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert traj.turns[0].visible["all_passed"]
        assert len(traj.turns) == 4


class MarkedGrader(Grader):
    """Grader whose failure reasons are side-specific sentinels.

    Lets the leak test detect hidden-side *content* reaching a prompt, not just
    hidden test identifiers.
    """

    def __call__(self, task, program, units):
        res = super().__call__(task, program, units)
        marker = "VISIBLE_REASON" if units is task.visible_tests else "HIDDEN_REASON_SENTINEL"
        return SideResult(status=res.status, passed=res.passed,
                          failed={k: marker for k in res.failed})



def _hidden_readers_reachable_from(func, _depth=0):
    """Names reachable from `func` whose source reads the hidden side.

    Walks the call graph rather than one function body, because a leak one
    call away is still a leak and the caller's own source stays clean. Resolves
    callees against the defining module's globals and the RepairLoop class, and
    also flags any dynamic attribute access (getattr/vars/__dict__), which can
    reach `.hidden` under a computed name no source scan can see.
    """
    import ast
    import inspect

    if _depth > 6:
        return set()
    try:
        src = textwrap.dedent(inspect.getsource(func))
    except (OSError, TypeError):
        return set()

    offenders = set()
    if ".hidden" in src or '"hidden"' in src or "'hidden'" in src:
        offenders.add(func.__qualname__)

    tree = ast.parse(src)
    module = inspect.getmodule(func)
    tainted = _tainted_members()
    for node in ast.walk(tree):
        # A PROPERTY read is not a Call, so walking only calls missed the
        # `last.overfit_event` route entirely: the attribute looks innocent at
        # the call site and does the reading inside its own getter.
        if isinstance(node, ast.Attribute) and node.attr in tainted:
            offenders.add(f"{func.__qualname__}:reads {node.attr}")
            continue
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
        if name in ("getattr", "vars"):
            offenders.add(f"{func.__qualname__}:dynamic-attribute-access")
            continue
        target = None
        if isinstance(fn, ast.Name):
            target = getattr(module, name, None)
        elif isinstance(fn, ast.Attribute):
            target = getattr(RepairLoop, name, None) or getattr(module, name, None)
        if target is not None and (inspect.isfunction(target) or inspect.ismethod(target)):
            offenders |= _hidden_readers_reachable_from(target, _depth + 1)
    return offenders


def _tainted_members() -> set[str]:
    """Member names on the loop's record types whose own source reads `.hidden`.

    Computed rather than hard-coded, so adding another hidden-derived accessor
    puts it under the guard automatically instead of quietly widening the hole.
    """
    import inspect

    from repairloop.loop.driver import Trajectory, TurnRecord

    out = {"hidden"}
    for cls in (TurnRecord, Trajectory):
        for name, member in vars(cls).items():
            fn = member.fget if isinstance(member, property) else member
            if not callable(fn):
                continue
            try:
                if ".hidden" in inspect.getsource(fn):
                    out.add(name)
            except (OSError, TypeError):
                pass
    return out


class TestHiddenSideNeverLeaks:
    @pytest.mark.parametrize("arm", ARMS, ids=lambda a: a.key)
    def test_no_prompt_mentions_hidden_results(self, arm):
        task = make_task()
        grader = MarkedGrader({"A": (3, 0)})
        loop = RepairLoop(grade_side=grader, horizon=3)
        model = ScriptedModel("m", [prog("A")] * 3)
        loop.run(task, model, arm, turn0_program="def f():\n    return 'A'")

        for messages in model.calls:
            blob = "\n".join(m.content for m in messages)
            for unit in task.hidden_tests:
                assert unit.uid not in blob, f"{arm.key}: hidden id {unit.uid} leaked"
            assert "HIDDEN_REASON_SENTINEL" not in blob, f"{arm.key}: hidden reason leaked"
            assert "hidden" not in blob.lower(), f"{arm.key}: the word 'hidden' leaked"

    def test_prompt_builder_cannot_read_the_hidden_side_at_all(self):
        # Structural guard. The content checks above catch hidden *strings*,
        # but leaking hidden COUNTS would slip past them -- a real gap found by
        # deliberately sabotaging the driver.
        #
        # Checking only `_build_messages` was not enough. A red-team pass
        # defeated that version three ways, each of which passed both this
        # guard and the content checks above:
        #   - calling `traj.turns[-1].overfit_event`, a public property that
        #     reads `.hidden` internally, so the caller's source is clean;
        #   - `vars(turn)["hi" + "dden"]`, a computed key;
        #   - putting the leak in `_initial_user_prompt`, which builds a
        #     message but was never inspected.
        # The guard therefore covers the transitive closure of what prompt
        # construction can reach, and separately forbids calling any member
        # that reads the hidden side.
        assert _hidden_readers_reachable_from(RepairLoop._build_messages) == set(), (
            "prompt construction can reach code that reads the hidden side"
        )
        assert _hidden_readers_reachable_from(RepairLoop._initial_user_prompt) == set()

    def test_no_public_turnrecord_member_exposes_hidden(self):
        # `overfit_event` reads `.hidden` and is public, so any future line in
        # the prompt builder could launder hidden state through it without
        # tripping a source check. Pin the exact set that may do so, and keep
        # prompt construction away from all of them.
        import inspect

        from repairloop.loop.driver import TurnRecord

        readers = set()
        for name, member in vars(TurnRecord).items():
            fn = member.fget if isinstance(member, property) else member
            if not callable(fn):
                continue
            try:
                if ".hidden" in inspect.getsource(fn):
                    readers.add(name)
            except (OSError, TypeError):
                pass
        assert readers == {"overfit_event"}, (
            f"unexpected hidden-reading members on TurnRecord: {sorted(readers)}; "
            "each is a laundering route into a prompt"
        )

    def test_hidden_results_are_still_recorded(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (3, 2)}), horizon=1)
        model = ScriptedModel("m", [prog("A")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert traj.turns[0].hidden["n_passed"] == 2


class TestGating:
    def test_gate_rejects_visible_regression_and_rolls_back(self):
        task = make_task()
        # turn 0 passes 3 visible; the next attempt passes only 1.
        grader = Grader({"GOOD": (3, 4), "BAD": (1, 1)})
        loop = RepairLoop(grade_side=grader, horizon=1)
        model = ScriptedModel("m", [prog("BAD")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-G"],
                        turn0_program="def f():\n    return 'GOOD'")

        turn1 = traj.turns[1]
        assert not turn1.accepted
        assert turn1.gate_reason and "fell from 3 to 1" in turn1.gate_reason
        # Rollback: the program in force is still turn 0's.
        assert turn1.active_program_sha == traj.turns[0].program_sha

    def test_feedback_only_arm_accepts_the_same_regression(self):
        # The ONLY difference between -F and -G is this acceptance decision;
        # that contrast is the paper's central estimate.
        task = make_task()
        grader = Grader({"GOOD": (3, 4), "BAD": (1, 1)})
        loop = RepairLoop(grade_side=grader, horizon=1)
        model = ScriptedModel("m", [prog("BAD")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'GOOD'")
        assert traj.turns[1].accepted
        assert traj.turns[1].active_program_sha == traj.turns[1].program_sha

    def test_gate_accepts_improvement(self):
        task = make_task()
        grader = Grader({"WEAK": (1, 1), "BETTER": (3, 4)})
        loop = RepairLoop(grade_side=grader, horizon=1)
        model = ScriptedModel("m", [prog("BETTER")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-G"],
                        turn0_program="def f():\n    return 'WEAK'")
        assert traj.turns[1].accepted

    def test_rejected_candidate_is_still_graded(self):
        # Model-behaviour view: what the model produced is recorded even when
        # the loop discards it. Prevents selection-censored quality analysis.
        task = make_task()
        grader = Grader({"GOOD": (3, 4), "BAD": (1, 1)})
        loop = RepairLoop(grade_side=grader, horizon=1)
        model = ScriptedModel("m", [prog("BAD")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-G"],
                        turn0_program="def f():\n    return 'GOOD'")
        assert traj.turns[1].visible["n_passed"] == 1
        assert traj.turns[1].program_sha != traj.turns[1].active_program_sha

    def test_rollback_baseline_does_not_drift(self):
        # After a rejection, the NEXT turn is compared against the accepted
        # program, not the rejected one -- otherwise recovery would read as
        # improvement over a baseline the loop never adopted.
        task = make_task()
        grader = Grader({"GOOD": (3, 4), "BAD": (1, 1)})
        loop = RepairLoop(grade_side=grader, horizon=2)
        model = ScriptedModel("m", [prog("BAD"), prog("BAD")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-G"],
                        turn0_program="def f():\n    return 'GOOD'")
        assert not traj.turns[1].accepted and not traj.turns[2].accepted
        assert traj.turns[2].gate_reason and "fell from 3 to 1" in traj.turns[2].gate_reason


class TestOverfitEvent:
    def test_flagged_when_visible_holds_and_hidden_regresses(self):
        task = make_task()
        # visible stays at 3, hidden drops 4 -> 2: the phenomenon under study.
        grader = Grader({"A": (3, 4), "B": (3, 2)})
        loop = RepairLoop(grade_side=grader, horizon=1)
        model = ScriptedModel("m", [prog("B")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert traj.turns[1].overfit_event
        assert traj.to_record()["n_overfit_events"] == 1

    def test_not_flagged_when_both_improve(self):
        task = make_task()
        grader = Grader({"A": (1, 1), "B": (3, 4)})
        loop = RepairLoop(grade_side=grader, horizon=1)
        model = ScriptedModel("m", [prog("B")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert not traj.turns[1].overfit_event


class TestChannels:
    def test_control_arm_prompt_carries_no_test_information(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (1, 1)}), horizon=1)
        model = ScriptedModel("m", [prog("A")])
        loop.run(task, model, ARMS_BY_KEY["N"], turn0_program="def f():\n    return 'A'")
        last_user = model.calls[-1][-1].content
        assert "test" not in last_user.lower()
        assert "fail" not in last_user.lower()

    def test_control_wording_variant_reaches_the_prompt(self):
        from repairloop.feedback.formatters import CONTROL_WORDINGS

        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (1, 1)}), horizon=1,
                          control_wording="v3")
        model = ScriptedModel("m", [prog("A")])
        loop.run(task, model, ARMS_BY_KEY["N"], turn0_program="def f():\n    return 'A'")
        last_user = model.calls[-1][-1].content
        assert CONTROL_WORDINGS["v3"] in last_user
        assert CONTROL_WORDINGS["v1"] not in last_user
        # Every wording must stay information-free, like the main control.
        for wording in CONTROL_WORDINGS.values():
            assert "test" not in wording.lower()
            assert "fail" not in wording.lower()

    def test_default_wording_is_the_main_experiments(self):
        from repairloop.feedback.formatters import CONTROL_WORDINGS, control_instruction

        assert control_instruction() == CONTROL_WORDINGS["v1"]
        assert control_instruction() == "Please review the code and improve it if you can."

    def test_default_post_green_wording_is_the_main_experiments(self):
        from repairloop.feedback.formatters import POST_GREEN_WORDINGS, post_green_instruction

        assert post_green_instruction() == POST_GREEN_WORDINGS["v1"]
        assert post_green_instruction() == (
            "All checks currently pass. Review the code once more and finalise it; "
            "make a change only if you are confident it is an improvement."
        )
        # v2 is byte-identical to the control arm's own sentence, so the only
        # difference between N(v1) and EXEC-F(v2) on a green cell is the report.
        from repairloop.feedback.formatters import CONTROL_WORDINGS
        assert POST_GREEN_WORDINGS["v2"] == CONTROL_WORDINGS["v1"]

    def test_post_green_wording_variant_reaches_the_prompt_only_when_green(self):
        from repairloop.feedback.formatters import POST_GREEN_WORDINGS

        task = make_task()
        # Visible side fully passing from turn 0: every feedback turn is green.
        loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), horizon=2,
                          post_green_wording="v3")
        model = ScriptedModel("m", [prog("A"), prog("A")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert len(traj.turns) == 3  # turn 0 plus two feedback turns: no early stop
        for call in model.calls:
            last_user = call[-1].content
            assert last_user.startswith("All visible tests pass.")
            assert POST_GREEN_WORDINGS["v3"] in last_user
            assert POST_GREEN_WORDINGS["v1"] not in last_user
            assert "Fix the issues above." not in last_user
        # Under a failing visible side the wording is irrelevant and the
        # failing-state text is unchanged.
        loop = RepairLoop(grade_side=Grader({"A": (0, 0)}), horizon=1,
                          post_green_wording="v3")
        model = ScriptedModel("m", [prog("A")])
        loop.run(task, model, ARMS_BY_KEY["EXEC-F"], turn0_program="def f():\n    return 'A'")
        last_user = model.calls[-1][-1].content
        assert last_user.endswith("Fix the issues above.")
        assert POST_GREEN_WORDINGS["v3"] not in last_user
        # No wording may mention the hidden side.
        for wording in POST_GREEN_WORDINGS.values():
            assert "hidden" not in wording.lower()

    def test_exec_arm_reports_actual_failures(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (1, 1)}), horizon=1)
        model = ScriptedModel("m", [prog("A")])
        loop.run(task, model, ARMS_BY_KEY["EXEC-F"], turn0_program="def f():\n    return 'A'")
        last_user = model.calls[-1][-1].content
        assert "visible test(s) failed" in last_user
        assert "assert failed" in last_user  # the real reason, not a placeholder

    def test_all_arm_adds_static_findings(self):
        task = make_task()
        analyse = lambda _p: (  # noqa: E731
            [Finding("flake8", "E501", "line too long", 3)],
            [Finding("bandit", "B303", "insecure hash", 7, "MEDIUM")],
        )
        loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), analyse=analyse, horizon=1)
        model = ScriptedModel("m", [prog("A")])
        loop.run(task, model, ARMS_BY_KEY["ALL-F"], turn0_program="def f():\n    return 'A'")
        last_user = model.calls[-1][-1].content
        assert "E501" in last_user and "B303" in last_user

    def test_exec_arm_never_sees_static_findings(self):
        task = make_task()
        analyse = lambda _p: ([Finding("flake8", "E501", "line too long", 3)], [])  # noqa: E731
        loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), analyse=analyse, horizon=1)
        model = ScriptedModel("m", [prog("A")])
        loop.run(task, model, ARMS_BY_KEY["EXEC-F"], turn0_program="def f():\n    return 'A'")
        assert "E501" not in model.calls[-1][-1].content


class TestTruncationIsUniform:
    def test_execution_feedback_caps_failure_list(self):
        result = SideResult(status="ok", passed=[],
                            failed={f"t{i}": "boom" for i in range(20)})
        text, truncated = format_execution(result)
        assert truncated
        assert text.count("\n- ") == MAX_FAILING_TESTS
        assert "20 visible test(s) failed" in text

    def test_static_feedback_caps_each_tool(self):
        lint = [Finding("flake8", f"E{i}", "x") for i in range(30)]
        text, truncated = format_static(lint, [])
        assert truncated
        assert sum(1 for ln in text.splitlines() if ln.startswith("- ")) == MAX_LINT_FINDINGS

    def test_truncation_is_recorded_on_the_turn(self):
        task = make_task(n_visible=20)
        loop = RepairLoop(grade_side=Grader({"A": (0, 0)}), horizon=1)
        model = ScriptedModel("m", [prog("A")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert traj.turns[1].feedback_truncated


class TestTokenAccounting:
    def test_tokens_accumulate_across_turns(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), horizon=3)
        model = ScriptedModel("m", [prog("A")] * 3, tokens_per_call=50)
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert traj.to_record()["total_tokens"] > 150


class TestProgramExtraction:
    def test_fenced_block_wins(self):
        assert extract_program("blah\n```python\nx = 1\n```\nmore") == "x = 1"

    def test_longest_block_wins_over_usage_example(self):
        text = "```python\nf()\n```\nreal:\n```python\ndef f():\n    return 1\n```"
        assert "def f()" in extract_program(text)

    def test_bare_code_is_kept(self):
        assert extract_program("def f():\n    return 1") == "def f():\n    return 1"

    def test_unterminated_fence_still_yields_content(self):
        # A response cut off at the token limit still has a partial program,
        # and that partial is what the next turn would operate on.
        assert extract_program("```python\ndef f():\n    return 1") == "def f():\n    return 1"


def test_scripted_model_exhaustion_is_loud():
    # A silent empty response would look like a legitimate degenerate turn.
    task = make_task()
    loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), horizon=3)
    model = ScriptedModel("m", [prog("A")])
    with pytest.raises(AssertionError, match="more completions"):
        loop.run(task, model, ARMS_BY_KEY["N"], turn0_program="def f():\n    return 'A'")


class TestRecordedPromptsAreAuditable:
    """The no-leak claim must be checkable from the released data.

    Source-level guards prove the code cannot leak; they cannot prove the
    published trajectories came from that code. Recording the feedback text
    per turn lets a reviewer verify the claim directly against the artifact,
    which is what scripts/audit_prompts.py does over a whole run.
    """

    def test_feedback_text_is_recorded_for_every_post_zero_turn(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (3, 2)}), horizon=3)
        model = ScriptedModel("m", [prog("A")] * 3)
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        assert traj.turns[0].feedback_text == "" and traj.turns[0].prompt_sha == ""
        for t in traj.turns[1:]:
            assert t.feedback_text, f"turn {t.turn} recorded no feedback"
            assert len(t.prompt_sha) == 16

    @pytest.mark.parametrize("arm", ARMS, ids=lambda a: a.key)
    def test_recorded_feedback_contains_no_hidden_identifier(self, arm):
        task = make_task()
        loop = RepairLoop(grade_side=MarkedGrader({"A": (3, 0)}), horizon=3)
        model = ScriptedModel("m", [prog("A")] * 3)
        traj = loop.run(task, model, arm, turn0_program="def f():\n    return 'A'")
        for t in traj.turns:
            blob = t.feedback_text
            for unit in task.hidden_tests:
                assert unit.uid not in blob
            assert "HIDDEN_REASON_SENTINEL" not in blob
            assert "hidden" not in blob.lower()

    def test_prompt_sha_changes_when_feedback_changes(self):
        # A constant hash would make the trail useless as evidence.
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (1, 0), "B": (3, 2)}), horizon=3)
        model = ScriptedModel("m", [prog("B"), prog("A"), prog("B")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                        turn0_program="def f():\n    return 'A'")
        shas = [t.prompt_sha for t in traj.turns[1:]]
        assert len(set(shas)) > 1, "prompt hash never varied across differing feedback"


class TestPolicyFactorIsCompoundAndDocumented:
    """The gate arms add a rejection NOTICE as well as a rollback.

    That is a deliberate operationalisation -- a silent rollback would leave
    the model inferring from a program that inexplicably reverted -- but it
    means the policy factor carries two manipulations, and the arm registry
    must say so rather than describe a pure contrast.
    """

    def test_registry_names_the_compound(self):
        from repairloop.loop import arms as arms_mod

        assert "compound" in arms_mod.__doc__.lower()
        assert "compound" in ARMS_BY_KEY["EXEC-G"].description.lower()

    def test_notice_is_sent_by_default_and_suppressible(self):
        task = make_task()
        # Turn 1 regresses visible (2 -> 0), so the gate fires on turn 2.
        table = {"A": (2, 2), "B": (0, 0)}
        for notify, expect in ((True, True), (False, False)):
            loop = RepairLoop(grade_side=Grader(table), horizon=3,
                              notify_on_rejection=notify)
            model = ScriptedModel("m", [prog("B")] * 3)
            loop.run(task, model, ARMS_BY_KEY["EXEC-G"],
                     turn0_program="def f():\n    return 'A'")
            blob = "\n".join(m.content for msgs in model.calls for m in msgs)
            assert ("rolled back" in blob) is expect, (
                f"notify_on_rejection={notify} but notice present={not expect}")

    def test_ungated_arms_never_see_a_rejection_notice(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (2, 2), "B": (0, 0)}), horizon=3)
        model = ScriptedModel("m", [prog("B")] * 3)
        loop.run(task, model, ARMS_BY_KEY["EXEC-F"],
                 turn0_program="def f():\n    return 'A'")
        blob = "\n".join(m.content for msgs in model.calls for m in msgs)
        assert "rolled back" not in blob


class TestHarnessCorrections:
    """Two harness corrections introduced after the main run, both default off.

    `newline_fix` analyses the program with a trailing newline (the extractor
    strips it, which raised a missing-newline finding on every program and
    kept the ALL arms' static block from ever being clean). `aligned_feedback`
    builds the execution block after a gate rejection from the restored
    program's grading instead of the rejected candidate's. Every recorded store
    must reproduce with both off, so the defaults are pinned.
    """

    def test_defaults_are_off_and_recorded(self):
        task = make_task()
        loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), horizon=1)
        model = ScriptedModel("m", [prog("A")])
        traj = loop.run(task, model, ARMS_BY_KEY["EXEC-F"], turn0_program="def f():\n    return 'A'")
        assert traj.to_record()["harness"] == {"newline_fix": False, "aligned_feedback": False}

    def test_newline_fix_analyses_text_with_trailing_newline_only_when_on(self):
        seen = []

        def analyse(program):
            seen.append(program)
            return [], []

        task = make_task()
        for fix in (False, True):
            seen.clear()
            loop = RepairLoop(grade_side=Grader({"A": (3, 4)}), analyse=analyse, horizon=1,
                              newline_fix=fix)
            model = ScriptedModel("m", [prog("A")])
            traj = loop.run(task, model, ARMS_BY_KEY["ALL-F"], turn0_program="def f():\n    return 'A'")
            assert seen and all(p.endswith("\n") == fix for p in seen)
            # The stored program is untouched either way, so pairing and digests hold.
            assert not traj.turns[0].program.endswith("\n")
            assert traj.to_record()["harness"]["newline_fix"] is fix

    def test_aligned_feedback_reports_the_restored_program_after_a_rejection(self):
        task = make_task()
        # turn 0 passes all 3 visible; turn 1 candidate passes 1 and is rejected.
        grader = Grader({"GOOD": (3, 4), "BAD": (1, 1)})
        for aligned in (False, True):
            loop = RepairLoop(grade_side=grader, horizon=2, aligned_feedback=aligned)
            model = ScriptedModel("m", [prog("BAD"), prog("GOOD")])
            traj = loop.run(task, model, ARMS_BY_KEY["EXEC-G"], turn0_program="def f():\n    return 'GOOD'")
            assert not traj.turns[1].accepted
            turn2_prompt = model.calls[1][-1].content
            assert "rejected and has been rolled back" in turn2_prompt
            if aligned:
                # The restored program passes every visible test, and the block says so.
                assert "All visible tests pass." in turn2_prompt
                assert "visible test(s) failed" not in turn2_prompt
            else:
                # Main-run behaviour: the block describes the rejected candidate.
                assert "visible test(s) failed" in turn2_prompt
                assert "All visible tests pass." not in turn2_prompt

    def test_aligned_feedback_changes_nothing_without_a_rejection(self):
        task = make_task()
        grader = Grader({"A": (2, 2), "B": (3, 4)})
        prompts = {}
        for aligned in (False, True):
            loop = RepairLoop(grade_side=grader, horizon=2, aligned_feedback=aligned)
            model = ScriptedModel("m", [prog("B"), prog("B")])
            loop.run(task, model, ARMS_BY_KEY["EXEC-G"], turn0_program="def f():\n    return 'A'")
            prompts[aligned] = [c[-1].content for c in model.calls]
        assert prompts[False] == prompts[True]
