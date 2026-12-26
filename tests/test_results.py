"""Claims test: RESULTS.md and the README numbers must be exactly what reports/*.json say."""
import pytest

from src.gridcast.data import ROOT
from src.gridcast.forecast import REPORTS

NEEDED = ["forecast", "battery", "india", "battery_sensitivity", "countries"]
pytestmark = pytest.mark.skipif(not all((REPORTS / f"{n}.json").exists() for n in NEEDED),
                                reason="reports not built yet (run setup/run_all.sh)")


def test_results_and_readme_match_reports():
    from src.gridcast import make_results
    results, block = make_results.build()
    assert (ROOT / "RESULTS.md").read_text(encoding="utf-8") == results, "run python -m src.gridcast.make_results"
    assert make_results.readme_block((ROOT / "README.md").read_text(encoding="utf-8")) == block


def test_perfect_foresight_is_the_best_plan():
    from src.gridcast.make_results import load
    m = load("battery")["methods"]
    best = m["perfect foresight, one day at a time"]["bill_eur"]
    planned = [v["bill_eur"] for k, v in m.items() if k not in ("simple rule", "no battery")]
    assert all(b >= best - 1e-6 for b in planned)
    assert all(v["share_of_best_possible"] <= 1 for v in m.values())
