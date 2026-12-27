from __future__ import annotations

import math

import pytest

from src.summarize import interpolate_flops_at_validity


def test_interpolation_reaches_first_point_and_interpolates_log_flops():
    pts = [
        {"label": "a", "mean_inference_flops": 100.0, "valid_rate": 0.4},
        {"label": "b", "mean_inference_flops": 1000.0, "valid_rate": 0.6},
        {"label": "c", "mean_inference_flops": 10000.0, "valid_rate": 0.9},
    ]
    r_low = interpolate_flops_at_validity(pts, 0.3)
    assert r_low["reached"] and r_low["flops"] == 100.0 and r_low["method"] == "lowest_compute_point"
    r_mid = interpolate_flops_at_validity(pts, 0.5)
    assert r_mid["reached"] and math.isclose(r_mid["flops"], 10**2.5, rel_tol=1e-9)
    assert r_mid["bracketing_labels"] == ["a", "b"]
    r_high = interpolate_flops_at_validity(pts, 0.8)
    assert r_high["reached"] and r_high["bracketing_labels"] == ["b", "c"]
    expected = 10 ** (math.log10(1000) + ((0.8 - 0.6) / (0.9 - 0.6)) * (math.log10(10000) - math.log10(1000)))
    assert math.isclose(r_high["flops"], expected, rel_tol=1e-9)


def test_interpolation_unreached_is_null_not_extrapolated():
    pts = [
        {"label": "a", "mean_inference_flops": 100.0, "valid_rate": 0.2},
        {"label": "b", "mean_inference_flops": 1000.0, "valid_rate": 0.4},
    ]
    r = interpolate_flops_at_validity(pts, 0.8)
    assert not r["reached"] and r["flops"] is None
    empty = interpolate_flops_at_validity([], 0.5)
    assert not empty["reached"] and empty["flops"] is None


def test_interpolation_sorts_by_flops():
    pts = [
        {"label": "b", "mean_inference_flops": 1000.0, "valid_rate": 0.6},
        {"label": "a", "mean_inference_flops": 100.0, "valid_rate": 0.4},
    ]
    r = interpolate_flops_at_validity(pts, 0.5)
    assert r["bracketing_labels"] == ["a", "b"]
