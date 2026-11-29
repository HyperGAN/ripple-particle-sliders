from pathlib import Path
import sys

import pytest
import torch

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def optimized_probe(filename):
    path = TOOLS / filename
    namespace = {"__name__": "probe_under_test", "__file__": str(path)}
    exec(compile(path.read_bytes(), str(path), "exec", optimize=2), namespace)
    return namespace


def test_optimized_probe_rejects_incorrect_decoder():
    probe = optimized_probe("probe_real_nvfp4.py")
    packed = torch.zeros(24, 8, dtype=torch.uint8)
    scales = torch.ones(24, 1).to(torch.float8_e4m3fn)

    def incorrect_reference(first, last, dtype):
        return torch.ones(last - first, 16, dtype=dtype)

    with pytest.raises(AssertionError):
        probe["check_decoder"](packed, scales, torch.tensor(.1), incorrect_reference)


def test_optimized_planner_rejects_incomplete_headers(tmp_path, monkeypatch):
    probe = optimized_probe("plan_nvfp4_resources.py")
    report = tmp_path / "estimate.json"
    monkeypatch.setattr(sys, "argv", ["plan", "--headers", str(tmp_path), "--out", str(report)])
    with pytest.raises(ValueError, match="complete equal-sized storage"):
        probe["main"]()
    assert not report.exists()
