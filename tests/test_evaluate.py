"""Offline tests for the pure helpers in scripts/evaluate.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_evaluate():
    spec = importlib.util.spec_from_file_location("evaluate_script", ROOT / "scripts" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ssim_psnr_identical_images():
    ev = _load_evaluate()
    pytest.importorskip("skimage")
    img = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
    ssim, psnr = ev.ssim_psnr(img, img)
    assert ssim == pytest.approx(1.0, abs=1e-6)
    assert psnr > 100


def test_list_pairs_matches_by_file_name(tmp_path):
    ev = _load_evaluate()
    src, edit = tmp_path / "src", tmp_path / "edit"
    src.mkdir()
    edit.mkdir()
    for name in ["a.png", "b.jpg", "c.png"]:
        (src / name).write_bytes(b"x")
    (edit / "a.png").write_bytes(b"x")
    (edit / "c.png").write_bytes(b"x")
    pairs = ev.list_pairs(src, edit)
    assert [p[0] for p in pairs] == ["a.png", "c.png"]


def test_paired_tests_on_csv(tmp_path):
    ev = _load_evaluate()
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    n = 30
    base = {"name": [f"{i}.png" for i in range(n)]}
    run = {"name": base["name"]}
    for m in ev.METRICS:
        values = rng.random(n)
        base[m] = values
        run[m] = values - 0.05  # run is consistently better by 0.05
    pd.DataFrame(base).to_csv(tmp_path / "base.csv", index=False)
    pd.DataFrame(run).to_csv(tmp_path / "run.csv", index=False)
    res = ev.paired_tests(tmp_path / "run.csv", tmp_path / "base.csv", tmp_path / "tests.csv")
    assert set(res["metric"]) == set(ev.METRICS)
    assert (res["n"] == n).all()
    assert np.allclose(res["mean_diff"].to_numpy(), -0.05, atol=1e-6)
    assert (tmp_path / "tests.csv").exists()
