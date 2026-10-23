"""The repair loop.

Protocol, and the reasoning behind each rule:

  SHARED TURN 0. One initial solution per (model, task), reused by all five
  arms. Arms therefore differ only in what happens *after* the first attempt,
  so any divergence is attributable to the arm. Generating turn 0 per arm would
  confound arm effects with generation noise and cost five times as much.

  FIXED HORIZON. Every arm runs exactly K turns. No arm stops when its own
  signal goes clean: arm-specific stopping would give arms different exposure
  and different task subsets, and would make a gate partly true by
  construction. Analysis is intent-to-treat at fixed k.

  THE HIDDEN SIDE IS NEVER SHOWN. Hidden results are recorded per turn for
  analysis and never enter a prompt. Feedback is built solely from visible
  results and static analysis.

  EVERY CANDIDATE IS GRADED. Including ones a gate rejects. That yields both a
  deployment view (what the loop would ship) and a model-behaviour view (what
  the model actually produced), and pre-empts the selection-censoring objection.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..feedback.formatters import (
    Finding,
    control_instruction,
    format_execution,
    format_gate_rejection,
    format_static,
    post_green_instruction,
)
from ..grading.runner import SideResult
from ..substrates.base import Task
from .arms import Arm, Channel, Policy
from .model import Completion, Message, ModelClient, extract_program

#: Grades one program against one side of a task. Injected so the driver is
#: substrate-agnostic and testable without executing anything.
SideGrader = Callable[[Task, str, Sequence], SideResult]

#: Runs static analysis over a program: (lint_findings, scanner_findings).
StaticAnalyser = Callable[[str], tuple[list[Finding], list[Finding]]]

#: How many per-test failure reasons a turn record retains. Feedback shows at
#: most MAX_FAILING_TESTS of them, so storing a few extra costs little and
#: leaves headroom if that cap is ever raised.
_STORED_FAILURES = 10

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Respond with the complete, corrected "
    "program in a single ```python code block. Do not explain."
)


@dataclass
class TurnRecord:
    """One turn of one arm: what was produced, what it scored, what it cost."""

    turn: int
    program: str
    program_sha: str
    accepted: bool
    #: Program in force after this turn -- differs from `program` when a gate
    #: rejected the candidate and rolled back.
    active_program_sha: str
    visible: dict
    hidden: dict
    #: Actual visible-side failures (uid -> reason), retained because they ARE
    #: the feedback the next turn shows. Capped on write so a pathological
    #: task cannot bloat the run log; the full detail stays in the grading
    #: record. Hidden-side reasons are deliberately NOT retained here -- there
    #: is no legitimate consumer of them inside the loop.
    visible_failures: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    feedback_truncated: bool = False
    gate_reason: str | None = None
    #: SHA-256 of the full rendered message list, and the feedback instruction
    #: itself. The paper's central validity claim is that the hidden side never
    #: reaches the model; without an audit trail a reviewer can only inspect the
    #: code and trust that the released data came from it. Only the instruction
    #: is stored, because it is the sole part that carries feedback -- the
    #: system prompt is constant and the rest is the task prompt plus the active
    #: program, both already recorded. Turn 0 has no feedback, so both are empty.
    prompt_sha: str = ""
    feedback_text: str = ""
    #: Which backend served this turn, per the provider's own response.
    served_by: str = ""
    served_model: str = ""

    @property
    def overfit_event(self) -> bool:
        """Visible improved (or held) while hidden regressed.

        Computed per turn from the recorded counts rather than derived later,
        so the definition lives in one place and is visible in the raw record.
        """
        return bool(self.visible.get("improved_or_equal")) and bool(self.hidden.get("regressed"))


@dataclass
class Trajectory:
    task_id: str
    substrate: str
    model: str
    arm: str
    split_fingerprint: str
    turn0_sha: str
    turns: list[TurnRecord] = field(default_factory=list)
    #: Harness corrections in force for this trajectory (see RepairLoop).
    harness: dict = field(default_factory=dict)

    def to_record(self) -> dict:
        return {
            "key": f"{self.substrate}::{self.task_id}::{self.model}::{self.arm}",
            "harness": dict(self.harness),
            "task_id": self.task_id,
            "substrate": self.substrate,
            "model": self.model,
            "arm": self.arm,
            "split_fingerprint": self.split_fingerprint,
            "turn0_sha": self.turn0_sha,
            "turns": [vars(t) for t in self.turns],
            "total_tokens": sum(t.prompt_tokens + t.completion_tokens for t in self.turns),
            "n_overfit_events": sum(1 for t in self.turns if t.overfit_event),
        }


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _counts(result: SideResult) -> dict:
    return {
        "status": result.status,
        "n_passed": len(result.passed),
        "n_failed": len(result.failed),
        "all_passed": result.all_passed,
        # Stored for both sides to make failures debuggable after the fact.
        # Only the visible side's copy is ever READ for feedback -- enforced
        # structurally, since prompt construction cannot reference the hidden
        # side at all (tests/test_driver.py asserts this at source level).
        "stderr_tail": result.stderr_tail[-400:] if result.status != "ok" else "",
    }


def _delta(prev: dict | None, cur: dict) -> dict:
    """Annotate a side's result with movement since the previous turn."""
    out = dict(cur)
    if prev is None:
        out["improved_or_equal"] = True
        out["regressed"] = False
    else:
        out["improved_or_equal"] = cur["n_passed"] >= prev["n_passed"]
        out["regressed"] = cur["n_passed"] < prev["n_passed"]
    return out


class RepairLoop:
    """Runs one (task, model, arm) trajectory."""

    def __init__(
        self,
        *,
        grade_side: SideGrader,
        analyse: StaticAnalyser | None = None,
        horizon: int = 5,
        max_tokens: int = 4096,
        notify_on_rejection: bool = True,
        control_wording: str = "v1",
        post_green_wording: str = "v1",
        newline_fix: bool = False,
        aligned_feedback: bool = False,
    ) -> None:
        self.grade_side = grade_side
        self.analyse = analyse or (lambda _p: ([], []))
        self.horizon = horizon
        self.max_tokens = max_tokens
        #: Whether a gated arm TELLS the model its candidate was rejected.
        #: True is the main experiment: a silent rollback is not a safeguard
        #: anyone deploys. Setting it False isolates the notice from the
        #: rollback, which is the pre-registered ablation for the compound
        #: policy factor documented in arms.py.
        self.notify_on_rejection = notify_on_rejection
        #: Which CONTROL_WORDINGS entry the N arm's prompt uses. "v1" is the
        #: main experiment; anything else is the control-wording probe and
        #: must run under its own run id, recorded in the manifest.
        self.control_wording = control_wording
        #: Which POST_GREEN_WORDINGS entry follows a clean report in the
        #: feedback arms. "v1" is the main experiment; anything else is the
        #: post-green wording probe and must run under its own run id.
        self.post_green_wording = post_green_wording
        #: Harness corrections introduced after the main run, both default off
        #: so every recorded store reproduces. `newline_fix` analyses the
        #: program with a single trailing newline, which is how the model's
        #: fenced block reads; without it the extractor's stripped text raises
        #: a missing-newline finding on every program, so the ALL arms' static
        #: block was never clean in the main run. `aligned_feedback` builds the
        #: execution block after a gate rejection from the ACTIVE program's
        #: last grading rather than the rejected candidate's, so the report
        #: describes the program the model is shown. Both are recorded in the
        #: manifest and in every trajectory record.
        self.newline_fix = newline_fix
        self.aligned_feedback = aligned_feedback

    # ---- turn 0, shared across arms ------------------------------------

    def initial_program(self, task: Task, model: ModelClient) -> tuple[str, Completion]:
        """Generate the one initial solution every arm branches from."""
        messages = [
            Message("system", SYSTEM_PROMPT),
            Message("user", self._initial_user_prompt(task)),
        ]
        completion = model.complete(messages, max_tokens=self.max_tokens)
        return extract_program(completion.text), completion

    @staticmethod
    def _initial_user_prompt(task: Task) -> str:
        return (
            f"Complete the following Python task.\n\n{task.prompt}\n\n"
            "Return the complete program."
        )

    # ---- the loop ------------------------------------------------------

    def run(
        self,
        task: Task,
        model: ModelClient,
        arm: Arm,
        *,
        turn0_program: str,
        turn0_completion: Completion | None = None,
    ) -> Trajectory:
        traj = Trajectory(
            task_id=task.task_id,
            substrate=task.substrate,
            model=model.name,
            arm=arm.key,
            split_fingerprint=task.split_fingerprint,
            turn0_sha=sha(turn0_program),
            harness={"newline_fix": self.newline_fix,
                     "aligned_feedback": self.aligned_feedback},
        )

        active = turn0_program
        prev_visible: dict | None = None
        prev_hidden: dict | None = None

        for turn in range(0, self.horizon + 1):
            prompt_sha = feedback_text = ""
            if turn == 0:
                candidate = turn0_program
                completion = turn0_completion
            else:
                messages = self._build_messages(task, active, traj, arm)
                prompt_sha = sha("\x00".join(f"{m.role}:{m.content}" for m in messages))
                feedback_text = messages[-1].content
                completion = model.complete(messages, max_tokens=self.max_tokens)
                candidate = extract_program(completion.text)

            vis = self.grade_side(task, candidate, task.visible_tests)
            hid = self.grade_side(task, candidate, task.hidden_tests)
            vis_c = _delta(prev_visible, _counts(vis))
            hid_c = _delta(prev_hidden, _counts(hid))

            accepted, gate_reason = self._gate(arm, prev_visible, vis_c, candidate, active, turn)
            if accepted:
                active = candidate

            rec = TurnRecord(
                turn=turn,
                program=candidate,
                program_sha=sha(candidate),
                accepted=accepted,
                active_program_sha=sha(active),
                visible=vis_c,
                hidden=hid_c,
                visible_failures=dict(list(vis.failed.items())[:_STORED_FAILURES]),
                prompt_tokens=completion.prompt_tokens if completion else 0,
                completion_tokens=completion.completion_tokens if completion else 0,
                finish_reason=completion.finish_reason if completion else "n/a",
                gate_reason=gate_reason,
                prompt_sha=prompt_sha,
                feedback_text=feedback_text,
                served_by=completion.served_by if completion else "",
                served_model=completion.served_model if completion else "",
            )
            rec.feedback_truncated = getattr(self, "_last_feedback_truncated", False)
            traj.turns.append(rec)

            # Deltas are measured against the ACTIVE program's last grading, so
            # a rejected candidate does not become the baseline for the next
            # turn -- otherwise a rollback would look like a regression.
            if accepted:
                prev_visible, prev_hidden = vis_c, hid_c

        return traj

    # ---- gating --------------------------------------------------------

    @staticmethod
    def _gate(
        arm: Arm,
        prev_visible: dict | None,
        vis_c: dict,
        candidate: str,
        active: str,
        turn: int,
    ) -> tuple[bool, str | None]:
        """Accept or reject a candidate.

        Turn 0 is always accepted: it is the shared starting point, and there is
        nothing to compare it against. Gates judge only the VISIBLE side, which
        is what a real safeguard could observe.

        The same rule applies in BOTH gated arms, including ALL-G. Letting ALL-G
        also gate on lint/security findings would be more lifelike, but it would
        make the acceptance policy differ between rows of the factorial, so the
        policy effect could no longer be told apart from the channel effect. The
        arms therefore differ only in what the model is TOLD, never in how its
        output is judged.
        """
        if turn == 0 or arm.policy is Policy.ACCEPT_ALL:
            return True, None
        if prev_visible is None:
            return True, None
        if vis_c["n_passed"] < prev_visible["n_passed"]:
            return False, (
                f"visible tests passing fell from {prev_visible['n_passed']} "
                f"to {vis_c['n_passed']}"
            )
        if vis_c["status"] in ("setup_error", "timeout") and prev_visible["status"] == "ok":
            return False, f"program became unrunnable ({vis_c['status']})"
        return True, None

    # ---- prompt construction -------------------------------------------

    def _build_messages(
        self, task: Task, active: str, traj: Trajectory, arm: Arm
    ) -> list[Message]:
        last = traj.turns[-1]
        truncated = False
        # The execution block describes `reported`: in the main run this was
        # always the last candidate, even after a gate rejection, so the prompt
        # then showed the restored program beside the rejected candidate's
        # failures. With aligned_feedback it describes the program the model
        # is shown, i.e. the last ACCEPTED turn's grading.
        reported = last
        if self.aligned_feedback and not last.accepted:
            reported = next(t for t in reversed(traj.turns) if t.accepted)

        if arm.channel is Channel.NONE:
            instruction = control_instruction(self.control_wording)
        else:
            exec_text, exec_trunc = format_execution(
                SideResult(
                    status=reported.visible["status"],
                    passed=[""] * reported.visible["n_passed"],
                    failed=dict(reported.visible_failures),
                    stderr_tail=reported.visible.get("stderr_tail", ""),
                )
            )
            truncated |= exec_trunc
            parts = [exec_text]
            if arm.channel is Channel.ALL:
                lint, scanner = self.analyse(active + "\n" if self.newline_fix else active)
                static_text, static_trunc = format_static(lint, scanner)
                truncated |= static_trunc
                parts.append(static_text)
            clean = reported.visible["all_passed"] and (
                arm.channel is not Channel.ALL or "No style" in parts[-1]
            )
            parts.append(post_green_instruction(self.post_green_wording) if clean
                         else "Fix the issues above.")
            instruction = "\n\n".join(parts)

        if self.notify_on_rejection and not last.accepted and last.gate_reason:
            instruction = format_gate_rejection(last.gate_reason) + "\n\n" + instruction

        self._last_feedback_truncated = truncated
        return [
            Message("system", SYSTEM_PROMPT),
            Message("user", self._initial_user_prompt(task)),
            Message("assistant", f"```python\n{active}\n```"),
            Message("user", instruction),
        ]
