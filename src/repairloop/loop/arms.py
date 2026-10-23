"""The five experimental arms.

The design is a 2x2 factorial plus a control, separating two things that prior
work bundles together:

    FEEDBACK CHANNEL  -- what the model is told about its last attempt
    ACCEPTANCE POLICY -- whether the loop keeps that attempt

                       feedback-only (-F)      gate + rollback (-G)
    execution           EXEC_F                  EXEC_G
    execution+static    ALL_F                   ALL_G
    (no signal)         N  (control)

Holding the channel fixed and varying only the policy is what isolates the
gate's contribution; that contrast is the paper's central claim, so the two
factors must never be varied together in a single arm.

For the same reason the acceptance policy is the SAME operation in both gated
arms: reject on a visible-test regression. It would be more lifelike for ALL-G
to gate on lint and security findings too, since a team collecting those signals
would plausibly act on them -- but the policy factor would then differ between
rows and its effect could no longer be separated from the channel's. Keeping the
gate identical is what makes EXEC-G vs EXEC-F and ALL-G vs ALL-F estimate the
same quantity. Gating on static findings is named as future work rather than
folded in silently.

THE POLICY FACTOR IS COMPOUND, AND MUST BE REPORTED AS SUCH. When a gate fires,
a gated arm differs from its ungated control in three ways, not one:

  1. the candidate is discarded and the previous program restored;
  2. the conversation continues from that restored program, so the model is
     working from a different state;
  3. the model is TOLD its change was rejected, and why.

(1) and (2) are the rollback itself and cannot be separated -- rolling back IS
continuing from the earlier state. (3) is a genuine second manipulation: it adds
information to the feedback channel inside what is nominally the policy factor.
It is kept because the alternative is worse as an operationalisation. A silent
rollback leaves the model to infer from a program that inexplicably reverted,
which is neither a coherent loop nor a safeguard anyone deploys; the estimand
would be cleaner and would no longer correspond to anything real.

So the factor is named for what it is -- "gate, rollback and rejection notice"
-- rather than described as a pure policy contrast, and `notify_on_rejection`
on RepairLoop makes the notice-free variant runnable as a pre-registered
ablation that isolates (3). Claiming purity here would have been the easier
thing to write and would not have survived a reviewer reading _build_messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Channel(str, Enum):
    """What the model is shown after an attempt."""

    NONE = "none"
    EXEC = "exec"
    ALL = "all"


class Policy(str, Enum):
    """What the loop does with the attempt the model produces."""

    ACCEPT_ALL = "accept_all"
    GATE_ROLLBACK = "gate_rollback"


@dataclass(frozen=True)
class Arm:
    key: str
    channel: Channel
    policy: Policy
    description: str

    @property
    def uses_static_analysis(self) -> bool:
        return self.channel is Channel.ALL

    @property
    def gates(self) -> bool:
        return self.policy is Policy.GATE_ROLLBACK


#: Fixed registry. Order is stable because it is the reporting order in the
#: paper's tables and figures; appending is safe, reordering is not.
ARMS: tuple[Arm, ...] = (
    Arm(
        key="N",
        channel=Channel.NONE,
        policy=Policy.ACCEPT_ALL,
        description="Control: generic 'review and improve', no signal, every candidate accepted.",
    ),
    Arm(
        key="EXEC-F",
        channel=Channel.EXEC,
        policy=Policy.ACCEPT_ALL,
        description="Visible-test failure output as feedback; every candidate accepted.",
    ),
    Arm(
        key="EXEC-G",
        channel=Channel.EXEC,
        policy=Policy.GATE_ROLLBACK,
        description=("Same feedback as EXEC-F; candidate rejected and rolled back if it "
                     "regresses visible tests, and the model is told so. The policy "
                     "factor is compound -- see the module docstring."),
    ),
    Arm(
        key="ALL-F",
        channel=Channel.ALL,
        policy=Policy.ACCEPT_ALL,
        description="Visible-test failures plus lint/complexity and security-scan findings; every candidate accepted.",
    ),
    Arm(
        key="ALL-G",
        channel=Channel.ALL,
        policy=Policy.GATE_ROLLBACK,
        description=("Same feedback as ALL-F; candidate rejected and rolled back on a "
                     "visible-test regression -- the identical gate EXEC-G applies, "
                     "including the rejection notice."),
    ),
)

ARMS_BY_KEY: dict[str, Arm] = {a.key: a for a in ARMS}

#: The four planned contrasts, pre-registered before any run.
#: Written here rather than in the analysis script so the hypothesis set is
#: fixed in the artifact itself and cannot drift after results are seen.
PLANNED_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("EXEC-F", "N", "Does execution feedback help at all?"),
    ("ALL-F", "EXEC-F", "Does adding static-analysis feedback help beyond execution?"),
    ("EXEC-G", "EXEC-F", "What does gating add, execution feedback held constant?"),
    ("ALL-G", "ALL-F", "What does gating add, full feedback held constant?"),
)


def validate_registry() -> list[str]:
    """Structural checks on the design. Empty list == the factorial is intact."""
    problems: list[str] = []
    cells = {(a.channel, a.policy) for a in ARMS}
    required = {
        (Channel.EXEC, Policy.ACCEPT_ALL),
        (Channel.EXEC, Policy.GATE_ROLLBACK),
        (Channel.ALL, Policy.ACCEPT_ALL),
        (Channel.ALL, Policy.GATE_ROLLBACK),
    }
    missing = required - cells
    if missing:
        problems.append(f"factorial incomplete, missing cells: {sorted(map(str, missing))}")
    if len({a.key for a in ARMS}) != len(ARMS):
        problems.append("duplicate arm keys")
    for a, b, _ in PLANNED_CONTRASTS:
        for key in (a, b):
            if key not in ARMS_BY_KEY:
                problems.append(f"contrast references unknown arm: {key}")
    return problems
