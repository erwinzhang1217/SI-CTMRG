"""End-to-end smoke test: run a tiny optimization on CPU and check the energy.

Fast (seconds), no GPU required. Confirms the full pipeline — config loading,
tensor init, CTM iteration, projector construction, observables, and the LBFGS
optimizer — runs and produces a physically sane energy.

Run with `pytest` or directly: `python tests/test_smoke.py`.
"""
import os
import re
import sys
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _run_tiny(tmpdir):
    cfg = yaml.safe_load(open(REPO / "config_default.yaml"))
    cfg["experiment"]["device"] = "cpu"
    cfg["experiment"]["out_dir"] = str(Path(tmpdir) / "runs")
    cfg["model"]["D"] = 2
    cfg["model"]["A_init"] = "random"  # the shipped A_file is D=4
    cfg["ctm"]["chi"] = 8
    cfg["ctm"]["max_iter"] = 4
    cfg["ctm"]["use_fxpt"] = False
    cfg["optimizer"]["use_class_lbfgs_defaults_with_recycle"] = False
    cfg["optimizer"]["max_iter"] = 2  # 2 LBFGS closures is enough to smoke-test
    cfg_path = Path(tmpdir) / "smoke.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    res = subprocess.run(
        [sys.executable, str(REPO / "run_optimization.py"), str(cfg_path)],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    assert res.returncode == 0, f"run_optimization.py failed:\n{res.stderr[-3000:]}"
    # Each closure prints a line starting with "<energy per site>,..."
    energies = re.findall(r"^(-?\d\.\d+),", res.stdout, re.M)
    assert energies, f"no energy lines in output:\n{res.stdout[-2000:]}"
    e = float(energies[-1])
    assert -1.0 < e < 1.0, f"energy out of physical range: {e}"
    return e


def test_smoke(tmp_path):
    e = _run_tiny(tmp_path)
    print(f"smoke test OK: final energy/site = {e}")


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        e = _run_tiny(d)
    print(f"smoke test OK: final energy/site = {e}")
