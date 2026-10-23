"""Outcome-derivation tests.

The deployment-vs-behaviour distinction is the primary endpoint's definition,
so these tests pin it directly: crediting a gated arm with a rejected
candidate's score would inflate exactly the contrast the paper reports.
"""

from __future__ import annotations

import pytest

from repairloop.analysis.outcomes import (
    active_turn,
    divergence_series,
    final_candidate_turn,
    outcome,
    quality_series,
    repair_eligible,
)


def side(n_pass, n_fail, *, improved=True, regressed=False, all_passed=None):
    return {
        "n_passed": n_pass,
        "n_failed": n_fail,
        "all_passed": (n_fail == 0) if all_passed is None else all_passed,
        "status": "ok",
        "improved_or_equal": improved,
        "regressed": regressed,
    }


def turn(n, vis, hid, accepted=True, quality=None):
    return {
        "turn": n, "visible": vis, "hidden": hid, "accepted": accepted,
        "program": "x", "program_sha": f"s{n}", "active_program_sha": f"a{n}",
        "quality": quality or {"parses": True, "complexity_mean": 1.0 + n},
    }


def record(turns, **kw):
    base = {
        "key": "k", "task_id": "t/1", "substrate": "s", "model": "m", "arm": "A",
        "turns": turns, "n_overfit_events": 0, "total_tokens": 100,
    }
    base.update(kw)
    return base


class TestDeploymentView:
    def test_active_turn_is_last_accepted_not_last_turn(self):
        rec = record([
            turn(0, side(2, 0), side(3, 0), accepted=True),
            turn(1, side(1, 1), side(0, 3), accepted=False),
            turn(2, side(1, 1), side(0, 3), accepted=False),
        ])
        assert active_turn(rec)["turn"] == 0
        assert final_candidate_turn(rec)["turn"] == 2

    def test_outcome_reports_the_deployed_program_not_the_rejected_one(self):
        # The failure this guards: a gated arm credited with a candidate its
        # own gate threw away.
        rec = record([
            turn(0, side(2, 0), side(3, 0), accepted=True),
            turn(1, side(1, 1), side(0, 3), accepted=False),
        ])
        o = outcome(rec)
        assert o.hidden_passed == 3 and o.final_turn == 0
        assert o.n_rejected == 1

    def test_accepted_improvement_is_reported(self):
        rec = record([
            turn(0, side(1, 1), side(1, 2), accepted=True),
            turn(1, side(2, 0), side(3, 0), accepted=True),
        ])
        o = outcome(rec)
        assert o.hidden_passed == 3 and o.final_turn == 1
        assert not o.no_gain and not o.net_regression

    def test_net_regression_detected(self):
        # The control arm's expected failure mode: loop makes things worse.
        rec = record([
            turn(0, side(2, 0), side(3, 0), accepted=True),
            turn(1, side(0, 2), side(0, 3), accepted=True),
        ])
        o = outcome(rec)
        assert o.net_regression and o.no_gain
        assert o.hidden_passed == 0 and o.hidden_passed_turn0 == 3

    def test_no_gain_when_flat(self):
        rec = record([turn(0, side(1, 1), side(1, 2)), turn(1, side(1, 1), side(1, 2))])
        o = outcome(rec)
        assert o.no_gain and not o.net_regression

    def test_missing_accepted_turn_is_an_error_not_a_silent_zero(self):
        rec = record([turn(0, side(1, 1), side(1, 2), accepted=False)])
        with pytest.raises(ValueError, match="no accepted turn"):
            outcome(rec)


class TestDivergence:
    def test_gap_uses_rates_not_counts(self):
        # Sides differ hugely in size (EvalPlus hidden can be ~1000 vs 7
        # visible); a count difference would be meaningless.
        rec = record([turn(0, side(7, 0), side(500, 500))])
        s = divergence_series(rec)[0]
        assert s["visible_rate"] == 1.0
        assert s["hidden_rate"] == 0.5
        assert s["gap"] == 0.5

    def test_overfit_event_flagged_per_turn(self):
        rec = record([
            turn(0, side(2, 0), side(3, 0)),
            turn(1, side(2, 0, improved=True), side(1, 2, improved=False, regressed=True)),
        ])
        s = divergence_series(rec)
        assert not s[0]["overfit_event"]
        assert s[1]["overfit_event"]

    def test_zero_sized_side_does_not_divide_by_zero(self):
        rec = record([turn(0, side(0, 0), side(0, 0))])
        assert divergence_series(rec)[0]["gap"] == 0.0


class TestEligibility:
    def test_task_already_passing_visible_at_turn0_is_not_repair_eligible(self):
        rec = record([turn(0, side(2, 0), side(3, 0))])
        assert not repair_eligible(rec)

    def test_failing_task_is_eligible(self):
        rec = record([turn(0, side(1, 1), side(1, 2))])
        assert repair_eligible(rec)


class TestQualitySeries:
    def test_metric_extracted_per_turn(self):
        rec = record([turn(0, side(1, 0), side(1, 0)), turn(1, side(1, 0), side(1, 0))])
        assert quality_series(rec, "complexity_mean") == [1.0, 2.0]

    def test_unparsable_snapshot_yields_none_not_a_number(self):
        # Substituting a value would invent a measurement never taken.
        rec = record([turn(0, side(1, 0), side(1, 0), quality={"parses": False})])
        assert quality_series(rec, "complexity_mean") == [None]


class TestEligibilityStrata:
    """The four turn-0 cells.

    Pilot evidence: visible-failure eligibility and hidden headroom are nearly
    disjoint on BigCodeBench-Hard (2 of 30 cells had both; 6 had hidden
    headroom with no visible signal). Screening on visible failure alone would
    discard the purest overfitting observations, so the strata are kept
    distinct and the screen takes their union.
    """

    def _rec(self, vis_all, hid_all):
        return record([turn(0,
                            side(2, 0) if vis_all else side(1, 1),
                            side(3, 0) if hid_all else side(1, 2))])

    def test_repairable(self):
        from repairloop.analysis.outcomes import eligibility_stratum
        assert eligibility_stratum(self._rec(False, False)) == "repairable"

    def test_signal_only_cannot_improve(self):
        # Visible failure to act on, but the endpoint is already maxed.
        from repairloop.analysis.outcomes import eligibility_stratum
        assert eligibility_stratum(self._rec(False, True)) == "signal_only"

    def test_silent_wrong_is_the_purest_overfitting_case(self):
        # Passes every visible test while failing hidden ones: the model is
        # told "all tests pass" precisely when it is wrong.
        from repairloop.analysis.outcomes import eligibility_stratum
        assert eligibility_stratum(self._rec(True, False)) == "silent_wrong"

    def test_saturated(self):
        from repairloop.analysis.outcomes import eligibility_stratum
        assert eligibility_stratum(self._rec(True, True)) == "saturated"

    def test_screen_keeps_repairable_and_silent_wrong(self):
        from repairloop.analysis.outcomes import analysable
        assert analysable(self._rec(False, False))   # repairable
        assert analysable(self._rec(True, False))    # silent_wrong
        assert analysable(self._rec(False, True))    # signal_only (damage-only)
        assert not analysable(self._rec(True, True))  # saturated

    def test_narrow_definition_would_discard_silent_wrong(self):
        # Documents exactly what the old screen threw away.
        from repairloop.analysis.outcomes import analysable, repair_eligible
        silent = self._rec(True, False)
        assert not repair_eligible(silent) and analysable(silent)


class TestOverfitEventsAreComparableAcrossArms:
    """Overfit events on rejected candidates must not be compared across arms.

    Only a gated arm can reject, so counting events on discarded candidates
    credits gated arms with overfitting they never shipped -- an arm-correlated
    miscount, not noise. The deployed count is the comparable one; the
    all-candidate count is kept for the model-behaviour view.
    """

    @staticmethod
    def _rec(turns):
        return {
            "key": "s::t::m::EXEC-G", "task_id": "t", "substrate": "s",
            "model": "m", "arm": "EXEC-G", "turns": turns,
            "n_overfit_events": sum(
                1 for x in turns
                if x["visible"].get("improved_or_equal") and x["hidden"].get("regressed")),
        }

    @staticmethod
    def _turn(n, accepted, v_pass, h_pass, improved, regressed):
        return {
            "turn": n, "accepted": accepted, "program": "p", "program_sha": "x",
            "visible": {"n_passed": v_pass, "n_failed": 0, "all_passed": True,
                        "status": "ok", "improved_or_equal": improved, "regressed": False},
            "hidden": {"n_passed": h_pass, "n_failed": 1, "all_passed": False,
                       "status": "ok", "improved_or_equal": not regressed,
                       "regressed": regressed},
        }

    def test_rejected_candidate_events_excluded_from_the_deployed_count(self):
        from repairloop.analysis.outcomes import outcome

        rec = self._rec([
            self._turn(0, True, 2, 2, True, False),
            self._turn(1, False, 3, 1, True, True),   # overfit, but REJECTED
        ])
        o = outcome(rec)
        assert o.n_overfit_events == 1, "the model-behaviour count must still see it"
        assert o.n_overfit_events_deployed == 0, "it was never deployed"

    def test_accepted_events_are_counted_in_both(self):
        from repairloop.analysis.outcomes import outcome

        rec = self._rec([
            self._turn(0, True, 2, 2, True, False),
            self._turn(1, True, 3, 1, True, True),    # overfit, ACCEPTED
        ])
        o = outcome(rec)
        assert o.n_overfit_events == 1 and o.n_overfit_events_deployed == 1
