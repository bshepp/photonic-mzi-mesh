import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_launch():
    spec = importlib.util.spec_from_file_location(
        "launch_study", os.path.join(ROOT, "infra", "launch_study.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_launch_modules_exist_and_prefix():
    mod = _load_launch()
    assert mod.PREFIX == "photonic-mzi-mesh"
    assert "field_pde.py" not in mod.MODULES          # sweep uses the lumped Medium only
    assert "sweep.py" in mod.MODULES
    for m in mod.MODULES:
        assert os.path.exists(os.path.join(ROOT, m)), f"missing runtime module {m}"


def test_launch_dry_run_does_not_call_aws():
    res = subprocess.run(
        [sys.executable, os.path.join(ROOT, "infra", "launch_study.py"), "--dry-run"],
        capture_output=True, text=True)
    assert res.returncode == 0
    assert "DRY RUN" in res.stdout


def test_userdata_runs_scaled_sweep():
    with open(os.path.join(ROOT, "infra", "userdata.sh"), encoding="utf-8") as f:
        ud = f.read()
    assert "sweep.py" in ud
    assert "sweep_scaled.json" in ud
    assert "OMP_NUM_THREADS" in ud
    assert "--modes 4,6,8" in ud
