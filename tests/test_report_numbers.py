"""The numbers written in the report match the result files (scripts/check_report_numbers.py, W5-9)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / "results" / f / "stats.json" for f in ("clean_test", "clean_test2", "clean_test3")]


@pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="result files of the three tests not present")
def test_report_numbers_match_results(capsys):
    spec = importlib.util.spec_from_file_location("check_report_numbers", ROOT / "scripts" / "check_report_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc = mod.main()
    assert rc == 0, capsys.readouterr().out
