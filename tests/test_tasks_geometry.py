from __future__ import annotations

import itertools
import random

import numpy as np
import pytest

from src import tasks_geometry as G
from src.tasks_geometry import build_geometry_datasets, decode_geometry_trace, geometry_trace_tokens


def test_vocabulary_ids_are_consistent():
    assert G.PROMPT_LEN == 14
    assert G.VOCAB_SIZE == G.CELL_IDS[-1] + 1
    assert max(G.TRACE_ALLOWED[3]) == G.DC_BASE + 8
    assert G.POINT_BASE > max(G.TRACE_ALLOWED[3])
    assert G.CELL_BASE == G.POINT_BASE + 3 * G.N_CELLS
    assert G.CELL_BASE > G.POINT_BASE + 3 * G.N_CELLS - 1
    assert len(G.DR_IDS) == len(G.DC_IDS) == 9


def test_transform_classes_are_balanced_and_disjoint():
    c = G.get_transform_classes()
    assert len(c["iid_d4_only"]) == 7
    assert len(c["iid_translation"]) == 28
    assert len(c["iid"]) == 35
    assert len(c["ood"]) == 196
    for cls in c["iid_d4_only"]:
        assert cls.d4 != 0 and cls.dr == 0 and cls.dc == 0
    for cls in c["iid_translation"]:
        assert cls.d4 == 0 and (cls.dr != 0 or cls.dc != 0)
    for cls in c["ood"]:
        assert cls.d4 != 0 and (cls.dr != 0 or cls.dc != 0)
    assert set(c["iid"]).isdisjoint(set(c["ood"]))
    for cls in c["iid"] + c["ood"]:
        cells = G.feasible_cells(*cls.transform)
        assert len(cells) >= G.MIN_FEASIBLE_CELLS
        assert G._has_noncollinear_triple(cells)


def _all_matching_transforms(a, b):
    matches = []
    for d4 in range(8):
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                if G.apply_transform_panel(a, d4, dr, dc) == b:
                    matches.append((d4, dr, dc))
    return matches


def _check_example(ex):
    a, b, c, d = ex["panel_a"], ex["panel_b"], ex["panel_c"], ex["panel_d"]
    d4, dr, dc = ex["transform"]
    assert ex["family"] in {"d4_only", "translation", "composition"}
    assert not (d4 == 0 and dr == 0 and dc == 0)
    assert all(G.in_grid(p) for p in a + b + c + d)
    assert len(set(a)) == 3 and len(set(c)) == 3
    assert G._is_non_collinear(a) and G._is_non_collinear(c)
    assert G.apply_transform_panel(a, d4, dr, dc) == b
    assert G.apply_transform_panel(c, d4, dr, dc) == d
    # g is uniquely determined by coloured A->B.
    matches = _all_matching_transforms(a, b)
    assert matches == [(d4, dr, dc)]
    # Encoding shapes and consistency.
    assert len(ex["prompt"]) == G.PROMPT_LEN
    assert len(ex["direct_target"]) == G.DIRECT_TARGET_LEN
    assert len(ex["cot_target"]) == G.COT_TARGET_LEN
    assert ex["cot_target"][-1] == ex["direct_target"][-1]
    assert G.decode_geometry_trace(ex["cot_target"][:4]) == (d4, dr, dc)
    assert ex["cot_target"][4] == G.ANSWER_MARK
    truth_cells = [G.rc_to_cell(*d[color]) for color in range(3)]
    assert ex["answer_cells"] == truth_cells
    assert ex["direct_target"] == [G.CELL_BASE + cell for cell in truth_cells]
    assert ex["panel_c"] != ex["panel_a"]
    assert max(ex["prompt"] + ex["direct_target"] + ex["cot_target"]) < G.VOCAB_SIZE


def test_generated_examples_are_valid_unique_and_split_disjoint():
    seen: set = set()
    train = G.generate_geometry_split("train", 124, seed=101, seen=seen)
    val = G.generate_geometry_split("val", 40, seed=102, seen=seen)
    iid = G.generate_geometry_split("test_iid", 80, seed=103, seen=seen)
    ood = G.generate_geometry_split("test_ood", 90, seed=104, seen=seen)
    for ex in train + val + iid + ood:
        _check_example(ex)
    for split in (train, val, iid, ood):
        keys = [ex["key"] for ex in split]
        assert len(keys) == len(set(keys))
    prompts = [tuple(ex["prompt"]) for split in (train, val, iid, ood) for ex in split]
    assert len(prompts) == len(set(prompts))
    # IID family split is ~50/50; OOD is all compositions.
    assert sum(ex["family"] == "d4_only" for ex in iid) == 40
    assert sum(ex["family"] == "translation" for ex in iid) == 40
    assert all(ex["family"] == "composition" for ex in ood)
    iid_transforms = {ex["transform"] for ex in iid}
    ood_transforms = {ex["transform"] for ex in ood}
    assert iid_transforms.isdisjoint(ood_transforms)
    assert not (ood_transforms & {c.transform for c in G.get_transform_classes()["iid"]})


def test_geometry_trace_roundtrip_for_all_transform_classes():
    for cls in G.get_transform_classes()["iid"] + G.get_transform_classes()["ood"]:
        toks = geometry_trace_tokens(*cls.transform)
        assert len(toks) == 4
        assert toks[0] in G.ROT_IDS and toks[1] in G.REFL_IDS and toks[2] in G.DR_IDS and toks[3] in G.DC_IDS
        assert decode_geometry_trace(toks) == cls.transform
    assert decode_geometry_trace([0, 0, 0, 0]) is None


def test_build_geometry_datasets_and_training_samples_small():
    cfg = {
        "geometry": {
            "max_seq_len": 24,
            "train_size": 100,
            "val_size": 30,
            "test_iid_size": 40,
            "test_ood_size": 50,
        }
    }
    data = build_geometry_datasets(cfg, seed=7)
    splits = data["splits"]
    assert {k: len(v) for k, v in splits.items()} == {"train": 100, "val": 30, "test_iid": 40, "test_ood": 50}
    all_prompts = [tuple(ex["prompt"]) for v in splits.values() for ex in v]
    assert len(all_prompts) == len(set(all_prompts))
    for mode in ("direct", "cot"):
        samples = G.geometry_training_samples(splits["train"], mode)
        assert len(samples) == len(splits["train"])
        for ex, (inp, labels) in zip(splits["train"], samples):
            target = ex["direct_target"] if mode == "direct" else ex["cot_target"]
            full = ex["prompt"] + target
            assert inp == full[:-1]
            assert len(inp) == len(labels)
            assert labels[: len(ex["prompt"]) - 1] == [-100] * (len(ex["prompt"]) - 1)
            assert labels[len(ex["prompt"]) - 1 :] == target
            assert len(inp) <= 21  # fits max_seq_len=24 input after removing last target token
