from __future__ import annotations

from collections import Counter
from pathlib import Path

from phase3.core import data as D


def _cfg(train_size=300, eval_sizes=None):
    return {
        "pool_seed_offset": 9001,
        "train_pool_size": 31104,
        "train_k": [1, 2, 3, 4, 5, 6, 7, 8],
        "train_size": train_size,
        "eval_sizes": eval_sizes or {"iid": 120, "ood_mid": 60, "ood_long": 60},
        "eval_k_ranges": {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]},
    }


def test_table_pools_deterministic_disjoint_and_exhaustive():
    p1 = D.build_table_pools(20261226 + 9001, 31104)
    p2 = D.build_table_pools(20261226 + 9001, 31104)
    assert p1["train_pool"] == p2["train_pool"] and p1["eval_pool"] == p2["eval_pool"]
    assert p1["train_pool_sha256"] == p2["train_pool_sha256"] and p1["eval_pool_sha256"] == p2["eval_pool_sha256"]
    assert p1["train_pool_size"] == 31104 and p1["eval_pool_size"] == 15552
    tr, ev = set(p1["train_pool"]), set(p1["eval_pool"])
    assert not (tr & ev)
    assert tr | ev == set(range(D.N_TABLES))
    assert len(tr) == 31104 and len(ev) == 15552
    p3 = D.build_table_pools(20261226 + 9002, 31104)
    assert p3["train_pool_sha256"] != p1["train_pool_sha256"]
    assert p3["eval_pool_sha256"] != p1["eval_pool_sha256"]


def test_clean_dataset_disjointness_balance_and_metadata():
    data = D.build_clean_datasets(_cfg(), 20261226)
    meta = data["meta"]
    splits = data["splits"]
    assert meta["dataset_schema"] == "phase3-clean-table-disjoint-v1"
    assert meta["sizes"] == {"train": 300, "iid": 120, "ood_mid": 60, "ood_long": 60}
    pools = D.build_table_pools(meta["pool_seed"], meta["train_pool_size"])
    train_pool, eval_pool = set(pools["train_pool"]), set(pools["eval_pool"])
    assert meta["train_pool_sha256"] == pools["train_pool_sha256"]
    assert meta["eval_pool_sha256"] == pools["eval_pool_sha256"]

    # table pools: train tables only in train pool, eval tables only in eval pool, zero train/eval overlap
    tables = {s: {int(e["table_id"]) for e in exs} for s, exs in splits.items()}
    assert tables["train"] <= train_pool
    for s in D.SPLITS:
        assert tables[s] <= eval_pool
        assert not (tables["train"] & tables[s])
    assert all(v == 0 for v in meta["overlap_counts"]["table_id"].values())
    assert set(meta["overlap_counts"]["table_id"]) == {"train__iid", "train__ood_mid", "train__ood_long"}
    assert meta["table_pool_usage"]["train_table_ids_inside_eval_pool"] == 0
    assert meta["table_pool_usage"]["eval_table_ids_inside_train_pool"] == 0

    # prompt keys unique within split and zero overlap across all splits
    keys = {s: [(int(e["table_id"]), int(e["start"]), int(e["k"])) for e in exs] for s, exs in splits.items()}
    for s, ks in keys.items():
        assert len(set(ks)) == len(ks)
    assert all(v == 0 for v in meta["overlap_counts"]["prompt_key"].values())
    names = list(keys)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (set(keys[names[i]]) & set(keys[names[j]]))

    # balanced k histograms
    assert meta["k_histograms"]["iid"] == {str(k): 15 for k in range(1, 9)}
    assert meta["k_histograms"]["ood_mid"] == {str(k): 15 for k in range(9, 13)}
    assert meta["k_histograms"]["ood_long"] == {str(k): 15 for k in range(13, 17)}
    assert sum(meta["k_histograms"]["train"].values()) == 300
    assert set(meta["k_histograms"]["train"]) <= {str(k) for k in range(1, 9)}

    # unique tables / reuse stats match data
    for s, exs in splits.items():
        tc = Counter(int(e["table_id"]) for e in exs)
        ru = meta["table_reuse"][s]
        assert ru["unique_tables"] == len(tc) == meta["unique_tables"][s]
        assert ru["max_prompts_per_table"] == max(tc.values())
        assert ru["tables_with_multiple_prompts"] == sum(1 for c in tc.values() if c > 1)
        assert ru["unique_table_start_pairs"] == len({(int(e["table_id"]), int(e["start"])) for e in exs})
    # deterministic rebuild
    data2 = D.build_clean_datasets(_cfg(), 20261226)
    assert data2["meta"]["split_key_sha256"] == meta["split_key_sha256"]
    assert data2["meta"]["train_pool_sha256"] == meta["train_pool_sha256"]
    # different pool seed changes pools and splits
    cfg_other = _cfg()
    cfg_other["pool_seed_offset"] = 9002
    data3 = D.build_clean_datasets(cfg_other, 20261226)
    assert data3["meta"]["train_pool_sha256"] != meta["train_pool_sha256"]
    assert data3["meta"]["split_key_sha256"]["train"] != meta["split_key_sha256"]["train"]


def test_nested_train_size_reproducibility():
    cfg_small = _cfg(train_size=120)
    cfg_large = _cfg(train_size=300)
    ds = D.build_clean_datasets(cfg_small, 20261226)
    dl = D.build_clean_datasets(cfg_large, 20261226)
    ks_small = [(int(e["table_id"]), int(e["start"]), int(e["k"])) for e in ds["splits"]["train"]]
    ks_large = [(int(e["table_id"]), int(e["start"]), int(e["k"])) for e in dl["splits"]["train"]]
    assert ks_large[:120] == ks_small
    for s in D.SPLITS:
        assert ds["meta"]["split_key_sha256"][s] == dl["meta"]["split_key_sha256"][s]
        assert [e["prompt"] for e in ds["splits"][s]] == [e["prompt"] for e in dl["splits"][s]]
    assert ds["meta"]["split_key_sha256"]["train"] != dl["meta"]["split_key_sha256"]["train"]


def test_clean_dataset_save_load_and_reuse(tmp_path: Path):
    cfg = _cfg()
    data = D.load_or_build_clean_dataset(tmp_path, cfg, 20261226)
    meta_path = tmp_path / "data" / "split_meta.json"
    assert meta_path.exists()
    for s in ("train", *D.SPLITS):
        assert (tmp_path / "data" / f"{s}.npz").exists()
    loaded = D.load_clean_dataset(tmp_path)
    assert loaded["meta"]["split_key_sha256"] == data["meta"]["split_key_sha256"]
    for s in ("train", *D.SPLITS):
        assert [e["prompt"] for e in loaded["splits"][s]] == [e["prompt"] for e in data["splits"][s]]
        assert [e["cot_target"] for e in loaded["splits"][s]] == [e["cot_target"] for e in data["splits"][s]]
    mtime = meta_path.stat().st_mtime_ns
    again = D.load_or_build_clean_dataset(tmp_path, cfg, 20261226)
    assert again["meta"]["split_key_sha256"] == data["meta"]["split_key_sha256"]
    assert meta_path.stat().st_mtime_ns == mtime
    # changing train_size triggers rebuild (eval splits stay identical)
    changed = D.load_or_build_clean_dataset(tmp_path, _cfg(train_size=360), 20261226)
    assert changed["meta"]["sizes"]["train"] == 360
    assert changed["meta"]["split_key_sha256"]["iid"] == data["meta"]["split_key_sha256"]["iid"]
    assert changed["meta"]["config_signature"]["train_size"] == 360


def test_official_size_clean_split_metadata():
    cfg = _cfg(train_size=12000, eval_sizes={"iid": 2000, "ood_mid": 2000, "ood_long": 2000})
    data = D.build_clean_datasets(cfg, 20261226)
    meta = data["meta"]
    assert meta["sizes"] == {"train": 12000, "iid": 2000, "ood_mid": 2000, "ood_long": 2000}
    assert meta["k_histograms"]["iid"] == {str(k): 250 for k in range(1, 9)}
    assert meta["k_histograms"]["ood_mid"] == {str(k): 500 for k in range(9, 13)}
    assert meta["k_histograms"]["ood_long"] == {str(k): 500 for k in range(13, 17)}
    assert all(v == 0 for v in meta["overlap_counts"]["table_id"].values())
    assert all(v == 0 for v in meta["overlap_counts"]["prompt_key"].values())
    assert meta["unique_tables"]["train"] > 9000 and 1800 < meta["unique_tables"]["iid"] <= 2000
    # prompt keys unique
    for s, exs in data["splits"].items():
        ks = [(int(e["table_id"]), int(e["start"]), int(e["k"])) for e in exs]
        assert len(set(ks)) == len(ks) == meta["sizes"][s]
