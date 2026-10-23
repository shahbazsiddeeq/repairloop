"""Quality-measurement tests.

These numbers become the paper's RQ4 side-effect results, so the tests pin
behaviours whose silent failure would produce plausible-looking but wrong
measurements: unparsable programs reported as clean, a crashed tool reported as
zero findings, or a raw count used where a rate is required.
"""

from __future__ import annotations

import pytest

from repairloop.grading.quality import QualityReport, analyser, measure, measure_cached

SIMPLE = "def f(a, b):\n    return a + b\n"

BRANCHY = (
    "def f(a, b):\n"
    "    if a > b:\n"
    "        return a\n"
    "    elif a == b:\n"
    "        return 0\n"
    "    elif a < 0:\n"
    "        return -a\n"
    "    else:\n"
    "        return b\n"
)

INSECURE = (
    "import hashlib\n"
    "import subprocess\n"
    "def f(cmd, s):\n"
    "    subprocess.call(cmd, shell=True)\n"
    "    return hashlib.md5(s.encode()).hexdigest()\n"
)

MESSY = "def f(a,b) :\n    x = a+b \n    return x\n"


class TestBasics:
    def test_simple_program_measures(self):
        report, lint, sec = measure(SIMPLE)
        assert report.parses
        assert report.lloc > 0
        assert report.complexity_mean >= 1
        assert isinstance(lint, list) and isinstance(sec, list)

    def test_unparsable_program_is_recorded_not_raised(self):
        # Model output is often broken; those turns are data, not errors.
        report, lint, sec = measure("def f(:\n  return")
        assert report.parses is False
        assert "parse" in report.errors
        assert lint == [] and sec == []

    def test_unparsable_program_does_not_report_zero_as_measured(self):
        # A zeroed report with no error flag would read as "perfectly clean".
        report, _, _ = measure("!!! not python")
        assert report.errors, "unparsable program must carry an error marker"


class TestComplexity:
    def test_branchy_program_scores_higher_than_simple(self):
        simple, _, _ = measure(SIMPLE)
        branchy, _, _ = measure(BRANCHY)
        assert branchy.complexity_max > simple.complexity_max

    def test_complexity_max_is_reported_alongside_mean(self):
        report, _, _ = measure(BRANCHY)
        assert report.complexity_max >= report.complexity_mean


class TestStyle:
    def test_messy_program_yields_violations(self):
        report, lint, _ = measure(MESSY)
        assert report.style_violations > 0
        assert len(lint) == report.style_violations

    def test_clean_program_yields_few_or_none(self):
        report, _, _ = measure(SIMPLE)
        assert report.style_violations == 0

    def test_rate_is_normalised_per_100_lloc(self):
        # Programs grow across turns; a raw count would record growth as a
        # style regression, so the comparable figure is the rate.
        report, _, _ = measure(MESSY)
        expected = round(100 * report.style_violations / report.lloc, 3)
        assert report.style_per_100_lloc == expected

    def test_whitespace_only_violations_are_split_out(self):
        report, _, _ = measure(MESSY)
        assert report.style_whitespace_only <= report.style_violations
        assert report.style_whitespace_only > 0


class TestSecurity:
    def test_insecure_program_is_flagged(self):
        report, _, sec = measure(INSECURE)
        assert report.security_findings > 0
        assert len(sec) == report.security_findings
        codes = {f.code for f in sec}
        assert any(c.startswith("B") for c in codes)

    def test_severity_breakdown_sums_to_total(self):
        report, _, _ = measure(INSECURE)
        assert sum(report.security_by_severity.values()) == report.security_findings

    def test_clean_program_has_no_findings(self):
        report, _, _ = measure(SIMPLE)
        assert report.security_findings == 0

    def test_findings_carry_tool_code_and_severity(self):
        _report, _lint, sec = measure(INSECURE)
        f = sec[0]
        assert f.tool == "bandit" and f.code and f.severity
        assert "bandit:" in f.render()


class TestDriverAdapter:
    def test_analyser_returns_lint_and_security_separately(self):
        lint, sec = analyser(INSECURE)
        assert isinstance(lint, list) and isinstance(sec, list)
        assert all(f.tool == "bandit" for f in sec)

    def test_analyser_is_safe_on_broken_code(self):
        lint, sec = analyser("def (:")
        assert lint == [] and sec == []


class TestReportShape:
    def test_serialises_to_plain_dict(self):
        report, _, _ = measure(SIMPLE)
        d = report.to_dict()
        assert isinstance(d, dict) and d["parses"] is True
        import json

        json.dumps(d)  # must be storable in the run log

    def test_default_report_is_explicitly_unmeasured(self):
        r = QualityReport(parses=False)
        assert r.lloc == 0 and r.security_findings == 0


@pytest.mark.parametrize("program", [SIMPLE, BRANCHY, INSECURE, MESSY])
def test_measurement_is_deterministic(program):
    a, _, _ = measure(program)
    b, _, _ = measure(program)
    assert a.to_dict() == b.to_dict()


class TestCache:
    def test_cached_result_matches_uncached(self, tmp_path):
        direct, dlint, dsec = measure(INSECURE)
        cached, clint, csec = measure_cached(INSECURE, tmp_path)
        assert cached.to_dict() == direct.to_dict()
        assert [f.render() for f in clint] == [f.render() for f in dlint]
        assert [f.render() for f in csec] == [f.render() for f in dsec]

    def test_second_call_hits_the_cache(self, tmp_path):
        measure_cached(BRANCHY, tmp_path)
        files = list(tmp_path.rglob("*.json"))
        assert len(files) == 1
        again, _, _ = measure_cached(BRANCHY, tmp_path)
        assert again.complexity_max > 1
        assert len(list(tmp_path.rglob("*.json"))) == 1  # no duplicate entry

    def test_different_programs_get_different_entries(self, tmp_path):
        measure_cached(SIMPLE, tmp_path)
        measure_cached(BRANCHY, tmp_path)
        assert len(list(tmp_path.rglob("*.json"))) == 2

    def test_damaged_entry_is_recomputed_not_trusted(self, tmp_path):
        measure_cached(INSECURE, tmp_path)
        entry = next(tmp_path.rglob("*.json"))
        entry.write_text("{ this is not json")
        report, _, sec = measure_cached(INSECURE, tmp_path)
        assert report.security_findings > 0 and sec
