"""Turning grading signals into the text a model sees next turn.

Two rules govern everything here, and both exist to protect the comparison
rather than to make the feedback maximally helpful:

1. HIDDEN RESULTS NEVER APPEAR. Formatters accept visible-side results and
   static-analysis findings only. The hidden suite is the grading instrument;
   leaking any part of it into the prompt would destroy the study's central
   measurement. The type signatures make the hidden side unreachable from here.

2. TRUNCATION IS ARM-UNIFORM. Every channel is capped by the same constants.
   If one arm could send unbounded feedback it would also spend unbounded
   tokens, and the cost-normalised comparison in RQ4 would compare arms on
   unequal terms. Caps are stated in the paper exactly as written below.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..grading.runner import SideResult

#: Arm-uniform caps. Chosen so a feedback block stays a small fraction of a
#: typical prompt; the loop reports how often each cap actually bites, so the
#: paper can state whether truncation was load-bearing.
MAX_FAILING_TESTS = 5
MAX_REASON_CHARS = 300
MAX_LINT_FINDINGS = 10
MAX_SCANNER_FINDINGS = 5
MAX_BLOCK_CHARS = 4000


@dataclass(frozen=True)
class Finding:
    """One static-analysis result. Tool-agnostic so channels compose."""

    tool: str
    code: str
    message: str
    line: int | None = None
    severity: str | None = None

    def render(self) -> str:
        where = f" (line {self.line})" if self.line is not None else ""
        sev = f" [{self.severity}]" if self.severity else ""
        return f"- {self.tool}:{self.code}{sev}{where}: {self.message}"


def _cap(text: str) -> str:
    if len(text) <= MAX_BLOCK_CHARS:
        return text
    return text[:MAX_BLOCK_CHARS] + "\n[feedback truncated]"


def format_execution(result: SideResult) -> tuple[str, bool]:
    """Render visible-test outcomes. Returns (text, truncated).

    Only failures are listed: a passing-test roll-call adds tokens without
    adding information the model can act on.
    """
    if result.status == "timeout":
        return ("Your program timed out while running the tests.", False)
    if result.status == "setup_error":
        detail = result.stderr_tail.strip().splitlines()[-1:] or ["(no detail)"]
        return (f"Your program failed before any test ran:\n{detail[0][:MAX_REASON_CHARS]}", False)
    if not result.failed:
        return ("All visible tests pass.", False)

    items = list(result.failed.items())
    shown, hidden_count = items[:MAX_FAILING_TESTS], max(0, len(items) - MAX_FAILING_TESTS)
    lines = [f"{len(items)} visible test(s) failed:"]
    lines += [f"- {uid}: {reason[:MAX_REASON_CHARS]}" for uid, reason in shown]
    if hidden_count:
        lines.append(f"...and {hidden_count} more failing test(s) not shown.")
    text = "\n".join(lines)
    return (_cap(text), bool(hidden_count) or len(text) > MAX_BLOCK_CHARS)


def format_static(lint: list[Finding], scanner: list[Finding]) -> tuple[str, bool]:
    """Render lint/complexity and security findings under their own caps."""
    truncated = False
    sections: list[str] = []

    if lint:
        shown = lint[:MAX_LINT_FINDINGS]
        truncated |= len(lint) > MAX_LINT_FINDINGS
        block = [f"{len(lint)} style/complexity finding(s):"]
        block += [f.render() for f in shown]
        if len(lint) > MAX_LINT_FINDINGS:
            block.append(f"...and {len(lint) - MAX_LINT_FINDINGS} more not shown.")
        sections.append("\n".join(block))

    if scanner:
        shown = scanner[:MAX_SCANNER_FINDINGS]
        truncated |= len(scanner) > MAX_SCANNER_FINDINGS
        block = [f"{len(scanner)} security finding(s):"]
        block += [f.render() for f in shown]
        if len(scanner) > MAX_SCANNER_FINDINGS:
            block.append(f"...and {len(scanner) - MAX_SCANNER_FINDINGS} more not shown.")
        sections.append("\n".join(block))

    if not sections:
        return ("No style, complexity, or security findings.", False)
    text = "\n\n".join(sections)
    return (_cap(text), truncated or len(text) > MAX_BLOCK_CHARS)


def format_gate_rejection(reason: str) -> str:
    """Told to the model when a gate rejects its attempt and rolls back.

    The gate is part of the environment the model operates in, so its decision
    is stated plainly. Saying nothing would leave the model to infer from a
    silently unchanged program -- an incoherent loop, and not the safeguard any
    practitioner would deploy.
    """
    return (
        "Your previous change was rejected and has been rolled back, because it "
        f"made things worse: {reason}. The code below is the last accepted "
        "version."
    )


#: Wordings for the no-signal arm's prompt. "v1" is the main experiment; the
#: others exist only for the control-wording robustness probe. They are chosen
#: to span the space a reviewer would worry about: v2 paraphrases v1 with the
#: same intent, and v3 explicitly licenses returning the code unchanged, the
#: wording most likely to suppress the aggressive rewriting the reversal
#: finding rests on. All three carry no information about program behaviour.
CONTROL_WORDINGS: dict[str, str] = {
    "v1": "Please review the code and improve it if you can.",
    "v2": "Take another look at your solution and revise it if anything could be better.",
    "v3": ("Reconsider the code. If you see nothing that needs to change, "
           "return it unchanged."),
}


def control_instruction(wording: str = "v1") -> str:
    """The no-signal arm's prompt.

    Deliberately generic: it must keep the loop running for the same number of
    turns as every other arm while carrying no information about the program's
    behaviour. It isolates how much of any improvement comes from iteration
    alone rather than from the feedback content.
    """
    return CONTROL_WORDINGS[wording]


#: What the loop says AFTER a clean report ("All visible tests pass." and, in
#: the ALL arms, no static findings). "v1" is the main experiment. The other
#: entries exist only for the post-green wording probe, which asks whether the
#: silent_wrong stall is caused by the factual report or by the v1 sentence
#: that accompanied it: v1 asks the model to finalise and to change the code
#: only if confident (a licence to stop); v2 is the control arm's own
#: revision-pressing sentence, so the report is the only difference from N;
#: v3 asks for a review of cases the visible tests do not cover while still
#: permitting an unchanged return. All three carry no information about the
#: program's behaviour beyond the report they follow.
POST_GREEN_WORDINGS: dict[str, str] = {
    "v1": ("All checks currently pass. Review the code once more and finalise it; "
           "make a change only if you are confident it is an improvement."),
    "v2": "Please review the code and improve it if you can.",
    "v3": ("The visible tests do not exercise every case. Check the code against "
           "inputs they do not cover, and change it only where you find a fault; "
           "if you find none, return it unchanged."),
}


def post_green_instruction(wording: str = "v1") -> str:
    """Used once an arm's own signal is clean, so all arms run the full horizon.

    Arms must not stop early: stopping when an arm's signal goes clean would
    give the arms different exposure and different task sets, which two
    reviewers independently flagged as a design flaw. Instead the loop
    continues with a fixed instruction and the analysis is intent-to-treat.
    The instruction's wording is a probe setting (POST_GREEN_WORDINGS).
    """
    return POST_GREEN_WORDINGS[wording]
