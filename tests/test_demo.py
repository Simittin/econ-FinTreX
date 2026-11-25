"""The scripted demo (scripts/demo_harness.py) runs end to end: it is what is shown live, so a harness change that
breaks it must fail a test (observed: removing the evidence label broke the demo and nothing noticed)."""
import importlib.util
from pathlib import Path


def test_demo_runs_end_to_end(tmp_path, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts" / "demo_harness.py"
    spec = importlib.util.spec_from_file_location("demo_harness", path)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    assert demo.main(["--auto-review", "--db", str(tmp_path / "demo.db")]) == 0
    out = capsys.readouterr().out
    assert "unexpected refusal" not in out and "analysis id:" in out
