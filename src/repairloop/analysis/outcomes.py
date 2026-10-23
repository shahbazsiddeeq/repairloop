"""Deriving outcomes from trajectories.

One distinction dominates this module and must not be blurred, because the
primary endpoint depends on it:

  DEPLOYMENT VIEW (`active_outcome`) -- the program actually in force at the end
  of the loop. In a gated arm a rejected candidate is rolled back, so the final
  program is the last ACCEPTED one, which may be several turns old. This is what
  a practitioner would ship, and it is the primary endpoint: hidden-test
  correctness at turn K, intent-to-treat.

  MODEL-BEHAVIOUR VIEW (`final_candidate_outcome`) -- what the model produced on
  the last turn, accepted or not. This is what the model *did*, and it is the
  right lens for questions about generation behaviour and quality drift.

Reporting the final candidate as if it were the deployed program would credit
gated arms with work their gates rejected -- and in the pilot the two already
diverge, so the distinction is load-bearing rather than theoretical.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    """One trajectory reduced to the quantities the analysis models."""

    task_id: str
    substrate: str
    model: str
    arm: str
    #: Turn whose program is in force at the end (deployment view).
    final_turn: int
    hidden_passed: int
    hidden_total: int
    visible_passed: int
    visible_total: int
    hidden_all_passed: bool
    #: Turn-0 baseline, so "did the loop help?" is answerable per trajectory.
    hidden_passed_turn0: int
    hidden_all_passed_turn0: bool
    n_rejected: int
    #: Every recorded overfit event, INCLUDING ones on candidates a gate threw
    #: away. Kept for the model-behaviour view -- the model did produce them.
    n_overfit_events: int
    #: Overfit events on candidates the loop actually KEPT. This is the one to
    #: compare across arms: only a gated arm can reject, so counting rejected
    #: candidates credits gated arms with overfitting they never deployed, and
    #: the miscount is arm-correlated by construction rather than by chance.
    n_overfit_events_deployed: int
    total_tokens: int
    #: True when the loop finished no better than it started on hidden tests.
    no_gain: bool
    #: True when the loop finished WORSE than it started -- the failure mode
    #: the control arm is expected to exhibit.
    net_regression: bool


def _totals(side: dict) -> tuple[int, int]:
    return side["n_passed"], side["n_passed"] + side["n_failed"]


def active_turn(record: dict) -> dict:
    """The last turn whose candidate was accepted (deployment view).

    Turn 0 is always accepted, so this never returns None for a well-formed
    trajectory.
    """
    accepted = [t for t in record["turns"] if t.get("accepted")]
    if not accepted:
        raise ValueError(f"{record.get('key')}: no accepted turn, not even turn 0")
    return accepted[-1]


def final_candidate_turn(record: dict) -> dict:
    """The last turn's candidate, regardless of acceptance (behaviour view)."""
    return record["turns"][-1]


def outcome(record: dict) -> Outcome:
    """Reduce a trajectory record to its analysable outcome (deployment view)."""
    active = active_turn(record)
    turn0 = record["turns"][0]
    h_pass, h_tot = _totals(active["hidden"])
    v_pass, v_tot = _totals(active["visible"])
    h0_pass, _ = _totals(turn0["hidden"])

    return Outcome(
        task_id=record["task_id"],
        substrate=record["substrate"],
        model=record["model"],
        arm=record["arm"],
        final_turn=active["turn"],
        hidden_passed=h_pass,
        hidden_total=h_tot,
        visible_passed=v_pass,
        visible_total=v_tot,
        hidden_all_passed=bool(active["hidden"]["all_passed"]),
        hidden_passed_turn0=h0_pass,
        hidden_all_passed_turn0=bool(turn0["hidden"]["all_passed"]),
        n_rejected=sum(1 for t in record["turns"] if not t.get("accepted")),
        n_overfit_events=record.get("n_overfit_events", 0),
        n_overfit_events_deployed=sum(
            1 for turn in record["turns"]
            if turn.get("accepted")
            and turn["visible"].get("improved_or_equal")
            and turn["hidden"].get("regressed")
        ),
        total_tokens=record.get("total_tokens", 0),
        no_gain=h_pass <= h0_pass,
        net_regression=h_pass < h0_pass,
    )


def divergence_series(record: dict) -> list[dict]:
    """Per-turn visible/hidden pass RATES and their gap.

    Rates rather than counts: the two sides have different sizes (EvalPlus
    hidden suites can be hundreds of times larger than their visible ones), so
    raw counts are not comparable and their difference is meaningless.
    The gap is the per-turn overfitting signal plotted in the paper.
    """
    out = []
    for t in record["turns"]:
        v_pass, v_tot = _totals(t["visible"])
        h_pass, h_tot = _totals(t["hidden"])
        v_rate = v_pass / v_tot if v_tot else 0.0
        h_rate = h_pass / h_tot if h_tot else 0.0
        out.append({
            "turn": t["turn"],
            "accepted": bool(t.get("accepted")),
            "visible_rate": round(v_rate, 4),
            "hidden_rate": round(h_rate, 4),
            "gap": round(v_rate - h_rate, 4),
            "overfit_event": bool(t["visible"].get("improved_or_equal")
                                  and t["hidden"].get("regressed")),
        })
    return out


def repair_eligible(record: dict) -> bool:
    """Narrow eligibility: was there a VISIBLE failure for the loop to act on?

    Kept because it is the natural reading of "had something to repair", but it
    is NOT the screening definition -- see `analysable`, and the pilot evidence
    recorded there.
    """
    return not record["turns"][0]["visible"]["all_passed"]


def has_hidden_headroom(record: dict) -> bool:
    """Could the primary endpoint move at all?

    A task already passing every hidden test at turn 0 has a saturated
    endpoint: no arm can improve it, and the only detectable movement is
    damage.
    """
    return not record["turns"][0]["hidden"]["all_passed"]


def analysable(record: dict) -> bool:
    """Screening definition: visible failure OR hidden headroom.

    Pilot measurement forced this. On BigCodeBench-Hard, visible-failure
    eligibility and hidden headroom turned out to be nearly disjoint: of 30
    (task, model) cells only 2 had both, while 6 had hidden headroom with NO
    visible failure -- the model is told "all tests pass" on precisely the
    tasks whose endpoint has room to move.

    Screening on visible failure alone would discard those 6, and they are the
    purest observations of the phenomenon under study: a program that satisfies
    the weak visible suite while failing the strengthened hidden one is exactly
    what overfitting to visible tests looks like. The union keeps both the
    "can the loop fix it" cases and the "does the loop notice it is wrong"
    cases, and the analysis reports the two strata separately rather than
    pooling them.
    """
    return repair_eligible(record) or has_hidden_headroom(record)


def eligibility_stratum(record: dict) -> str:
    """Which of the four turn-0 cells a trajectory falls in.

    Reported as a stratum rather than collapsed, because the cells answer
    different questions and pooling them would average away both.
    """
    vis_fail = repair_eligible(record)
    hid_room = has_hidden_headroom(record)
    if vis_fail and hid_room:
        return "repairable"          # signal to act on, endpoint can move
    if vis_fail and not hid_room:
        return "signal_only"         # can be damaged; cannot improve
    if not vis_fail and hid_room:
        return "silent_wrong"        # already overfit at turn 0
    return "saturated"               # nothing to measure either way


def quality_series(record: dict, metric: str) -> list[float | None]:
    """One quality metric across turns, for the RQ4 drift plots.

    None where a snapshot did not parse: substituting a number would invent a
    measurement that was never taken.
    """
    series: list[float | None] = []
    for t in record["turns"]:
        q = t.get("quality") or {}
        series.append(q.get(metric) if q.get("parses") else None)
    return series
