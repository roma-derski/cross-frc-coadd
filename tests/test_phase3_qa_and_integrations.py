"""Phase 3 unit tests: `--qa-report` diagnostics (monolithic & tiled), CLI integration,
Siril standalone fallback, and the two-stage biharmonic + Cross-FRC example.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import irfft2, rfft2

from cross_frc_coadd import (
    cross_frc_proper_coadd,
    cross_frc_proper_coadd_tiled,
    generate_qa_report,
)
from cross_frc_coadd.cli import main as cli_main

REPO_DIR = Path(__file__).resolve().parent.parent
HAS_MPL = importlib.util.find_spec("matplotlib") is not None


def _make_stack(n_frames: int = 8, size: int = 192, seed: int = 301) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    scene = 0.25 * np.exp(-0.5 * ((xx - size / 2.0) ** 2 + (yy - size / 2.0) ** 2) / (size * 0.18) ** 2)
    for sy, sx, fl in zip(rng.uniform(20, size - 20, 30), rng.uniform(20, size - 20, 30), rng.uniform(0.6, 2.5, 30)):
        scene += fl * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / 0.7**2)
    F_sc = rfft2(scene)
    ky = np.fft.fftfreq(size)[:, None]
    kx = np.fft.rfftfreq(size)[None, :]
    k2 = kx * kx + ky * ky

    frames = np.empty((n_frames, size, size), dtype=np.float32)
    for i in range(n_frames):
        fw = 1.9 if i < 3 else 4.0
        sig_p = fw / 2.35482
        otf = np.exp(-2.0 * (np.pi**2) * (sig_p**2) * k2)
        frames[i] = (irfft2(F_sc * otf, s=(size, size)) + rng.normal(0.0, 0.015, (size, size)) + 0.1).astype(np.float32)
    frames[2, 30:140, size // 2] += 0.9
    return frames


def test_qa_data_monolithic_and_tiled_json_serializable() -> None:
    cube = _make_stack(n_frames=8, size=192, seed=301)
    _, info_m = cross_frc_proper_coadd(cube, n_angles="auto", reject_sigma=4.5, phase_mode="shift", return_qa=True)
    qa_m = info_m["qa"]
    assert len(qa_m["t_low"]) == 8
    assert len(qa_m["sig"]) == 8
    assert len(qa_m["rejected_frac_per_frame"]) == 8
    assert qa_m["rejected_frac_per_frame"][2] > 0.0
    assert len(qa_m["q_radial"]) == 8
    assert len(qa_m["k_cyc_per_px"]) == len(qa_m["med_frc_radial"])
    # Must be strictly JSON-serializable
    json.dumps(info_m)

    # Tiled QA diagnostics (2x2 tile grid)
    cube_big = _make_stack(n_frames=6, size=320, seed=302)
    _, info_t = cross_frc_proper_coadd_tiled(
        cube_big, tile_size=192, overlap=48, guard_px=24, n_angles="auto", reject_sigma=4.5, return_qa=True
    )
    qa_t = info_t["qa"]
    assert "tile_grid_n_angles" in qa_t
    assert "tile_grid_shift_max_px" in qa_t
    assert len(qa_t["tile_grid_n_angles"]) == info_t["tile_grid"][0]
    assert len(qa_t["tile_grid_n_angles"][0]) == info_t["tile_grid"][1]
    json.dumps(info_t)


def test_generate_qa_report_and_cli_flag() -> None:
    cube = _make_stack(n_frames=6, size=192, seed=303)
    _, info_m = cross_frc_proper_coadd(cube, n_angles="auto", reject_sigma=4.5, return_qa=True)
    _, info_t = cross_frc_proper_coadd_tiled(
        _make_stack(n_frames=5, size=320, seed=304),
        tile_size=192,
        overlap=48,
        guard_px=24,
        n_angles="auto",
        return_qa=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        if HAS_MPL:
            png_m = generate_qa_report(info_m, tmp_p / "qa_mono.png")
            png_t = generate_qa_report(info_t, tmp_p / "qa_tiled.png")
            assert png_m.exists() and png_m.stat().st_size > 10_000
            assert png_t.exists() and png_t.stat().st_size > 10_000

            # CLI end-to-end test with --qa-report + --json
            in_npy = tmp_p / "stack.npy"
            out_npy = tmp_p / "out.npy"
            out_json = tmp_p / "meta.json"
            out_qa = tmp_p / "cli_qa.png"
            np.save(in_npy, cube)
            rc = cli_main([
                str(in_npy), "-o", str(out_npy), "--json", str(out_json),
                "--reject-sigma", "4.5", "--qa-report", str(out_qa),
            ])
            assert rc == 0
            assert out_qa.exists() and out_qa.stat().st_size > 10_000
            meta = json.loads(out_json.read_text(encoding="utf-8"))
            assert "qa" in meta
        else:
            # Verify informative ImportError when matplotlib is absent
            try:
                generate_qa_report(info_m, tmp_p / "qa_fail.png")
            except ImportError as exc:
                assert "matplotlib" in str(exc)
            else:
                raise AssertionError("Expected ImportError when matplotlib is not installed")


def test_two_stage_example_demo_and_siril_script_syntax() -> None:
    # Verify two-stage synthetic demo executes cleanly end-to-end
    demo_script = REPO_DIR / "examples" / "two_stage_biharmonic_cross_frc.py"
    assert demo_script.exists()
    env = {**os.environ, "PYTHONPATH": str(REPO_DIR / "src")}
    proc = subprocess.run(
        [sys.executable, str(demo_script), "--demo"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Stage 2 complete" in proc.stdout

    # Verify Siril script CLI parser loads cleanly without requiring sirilpy at import time
    siril_script = REPO_DIR / "integrations" / "siril" / "cross_frc_coadd_siril.py"
    assert siril_script.exists()
    proc2 = subprocess.run(
        [sys.executable, str(siril_script), "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert "Siril 1.4+" in proc2.stdout


if __name__ == "__main__":
    test_qa_data_monolithic_and_tiled_json_serializable()
    test_generate_qa_report_and_cli_flag()
    test_two_stage_example_demo_and_siril_script_syntax()
    print("ALL PHASE 3 TESTS PASSED")
