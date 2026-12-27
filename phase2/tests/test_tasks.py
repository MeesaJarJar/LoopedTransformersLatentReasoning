from __future__ import annotations

import random
from pathlib import Path

import pytest

from phase2.core import tasks as T
from phase2.core.config import load_config, validation_errors


def test_vocabulary_sizes_and_ids():
    assert T.VOCAB_SIZE == 50
    assert T.VALUE_IDS == tuple(range(8, 14))
    assert len(T.EDGE_IDS) == 36
    assert T.EDGE_IDS[0] == 14 and T.EDGE_IDS[-1] == 49
    assert len(set(T.VALUE_IDS) | set(T.EDGE_IDS) | {T.PAD, T.BOS, T.TABLE, T.START, T.STEPS, T.STEP, T.QUERY, T.ANSWER_MARK}) == T.VOCAB_SIZE
    for i in range(6):
        for v in range(6):
            tok = T.edge_token(i, v)
            assert T.decode_edge_token(tok) == (i, v)
            assert tok in T.EDGE_IDS
    for v in range(6):
        assert T.decode_value_token(T.value_token(v)) == v
    assert T.decode_value_token(T.STEP) is None
    assert T.decode_edge_token(T.VALUE_BASE) is None
    with pytest.raises(ValueError):
        T.edge_token(6, 0)
    with pytest.raises(ValueError):
        T.value_token(6)


def test_table_id_roundtrip_and_space_size():
    assert T.N_TABLES == 6**6 == 46656
    for tid in [0, 1, 5, 6, 46655, 12345, 31337]:
        assert T.table_to_id(T.id_to_table(tid)) == tid
    rng = random.Random(0)
    for _ in range(100):
        table = tuple(rng.randrange(6) for _ in range(6))
        assert T.id_to_table(T.table_to_id(table)) == table


def test_prompt_encoding_structure_and_roundtrip():
    table = (1, 2, 0, 3, 4, 5)
    for k in range(1, 17):
        for start in range(6):
            prompt = T.prompt_tokens(table, start, k)
            assert len(prompt) == 12 + k
            assert prompt[T.BOS_POS] == T.BOS
            assert prompt[T.TABLE_MARK_POS] == T.TABLE
            for i in range(6):
                assert T.decode_edge_token(prompt[2 + i]) == (i, table[i])
            assert prompt[T.START_MARK_POS] == T.START
            assert prompt[T.START_VALUE_POS] == T.value_token(start)
            assert prompt[T.STEPS_MARK_POS] == T.STEPS
            assert prompt[11 : 11 + k] == [T.STEP] * k
            assert prompt[-1] == T.QUERY
            assert T.QUERY_OFFSET + k == len(prompt) - 1
            dec = T.decode_prompt_tokens(prompt)
            assert dec == {"table": table, "start": start, "k": k}
            assert all(0 <= tok < T.VOCAB_SIZE for tok in prompt)


def test_oracle_iterated_function_and_cycles():
    # 3-cycle 0->1->2->0, fixed points 3,4,5
    table = (1, 2, 0, 3, 4, 5)
    vals = T.iterated_values(table, 0, 8)
    assert vals == [1, 2, 0, 1, 2, 0, 1, 2]
    assert T.orbit(table, 0, 4) == [0, 1, 2, 0, 1]
    info = T.cycle_info(table, 0)
    assert info["tail_len"] == 0 and info["cycle_len"] == 3 and info["on_cycle"] is True
    assert info["cycle_type"] == "c3_oncycle" and info["cycle_class"] == "c3"

    # fixed point
    info = T.cycle_info(table, 3)
    assert info["cycle_len"] == 1 and info["tail_len"] == 0 and info["cycle_type"] == "c1_oncycle"
    assert T.iterated_values(table, 3, 5) == [3, 3, 3, 3, 3]

    # 2-cycle 0<->1 with tail 2->0 (start 2 has tail length 1)
    table2 = (1, 0, 0, 3, 4, 5)
    assert T.iterated_values(table2, 2, 6) == [0, 1, 0, 1, 0, 1]
    info = T.cycle_info(table2, 2)
    assert info["tail_len"] == 1 and info["cycle_len"] == 2 and info["on_cycle"] is False
    assert info["cycle_type"] == "c2_tail"

    # pure tail into a fixed point: 0->1->2->2
    table3 = (1, 2, 2, 3, 4, 5)
    assert T.iterated_values(table3, 0, 6) == [1, 2, 2, 2, 2, 2]
    info = T.cycle_info(table3, 0)
    assert info["tail_len"] == 2 and info["cycle_len"] == 1 and info["cycle_type"] == "c1_tail"

    # 6-cycle
    table4 = (1, 2, 3, 4, 5, 0)
    assert T.iterated_values(table4, 0, 6) == [1, 2, 3, 4, 5, 0]
    assert T.iterated_values(table4, 0, 16)[-1] == 4
    assert T.cycle_info(table4, 0)["cycle_len"] == 6

    # self-loop table
    table5 = (5, 5, 5, 5, 5, 5)
    assert T.iterated_values(table5, 5, 12) == [5] * 12


def test_direct_and_cot_targets():
    table = (1, 2, 0, 3, 4, 5)
    start = 0
    # k=1
    assert T.direct_target_tokens(table, start, 1) == [T.value_token(1)]
    assert T.cot_target_tokens(table, start, 1) == [T.ANSWER_MARK, T.value_token(1)]
    # k=3: x1=1, x2=2, x3=0
    assert T.direct_target_tokens(table, start, 3) == [T.value_token(0)]
    assert T.cot_target_tokens(table, start, 3) == [
        T.value_token(1),
        T.value_token(2),
        T.ANSWER_MARK,
        T.value_token(0),
    ]
    for k in range(1, 17):
        traj = T.iterated_values(table, start, k)
        cot = T.cot_target_tokens(table, start, k)
        assert len(cot) == k + 1
        assert cot[k - 1] == T.ANSWER_MARK
        assert cot[-1] == T.value_token(traj[-1])
        assert cot[: k - 1] == [T.value_token(v) for v in traj[:-1]]
        assert T.direct_target_tokens(table, start, k) == [T.value_token(traj[-1])]


def test_make_causal_sample_loss_mask():
    x, y = T.make_causal_sample([1, 2, 3], [4, 5, 6])
    assert x == [1, 2, 3, 4, 5]
    assert y == [-100, -100, 4, 5, 6]
    # loss only on target positions >= loss_start (2): only target[2]=6 is supervised
    x2, y2 = T.make_causal_sample([1, 2, 3], [4, 5, 6], loss_start=2)
    assert x2 == [1, 2, 3, 4, 5]
    assert y2 == [-100, -100, -100, -100, 6]


def test_dataset_disjointness_k_ranges_and_determinism():
    data_cfg = {
        "train_k": list(range(1, 9)),
        "train_size": 2000,
        "eval_sizes": {"iid": 400, "ood_mid": 200, "ood_long": 200},
        "eval_k_ranges": {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]},
    }
    data = T.build_datasets(data_cfg, 20261226)
    splits = data["splits"]
    assert {s: len(v) for s, v in splits.items()} == {"train": 2000, "iid": 400, "ood_mid": 200, "ood_long": 200}

    # k ranges
    assert all(1 <= ex["k"] <= 8 for ex in splits["train"])
    assert all(1 <= ex["k"] <= 8 for ex in splits["iid"])
    assert all(9 <= ex["k"] <= 12 for ex in splits["ood_mid"])
    assert all(13 <= ex["k"] <= 16 for ex in splits["ood_long"])
    # balanced eval k counts
    iid_hist = data["meta"]["k_histograms"]["iid"]
    assert iid_hist == {str(k): 50 for k in range(1, 9)}
    assert data["meta"]["k_histograms"]["ood_mid"] == {str(k): 50 for k in range(9, 13)}
    assert data["meta"]["k_histograms"]["ood_long"] == {str(k): 50 for k in range(13, 17)}
    assert sum(data["meta"]["k_histograms"]["train"].values()) == 2000

    # disjoint prompt keys by construction metadata AND by actual prompt tokens
    assert all(v == 0 for v in data["meta"]["overlap_counts"].values())
    keys = {s: {(ex["table_id"], ex["start"], ex["k"]) for ex in exs} for s, exs in splits.items()}
    assert all(len(keys[s]) == len(exs) for s, exs in splits.items())
    names = list(keys)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (keys[names[i]] & keys[names[j]])
    prompt_sets = {s: {tuple(ex["prompt"]) for ex in exs} for s, exs in splits.items()}
    for s, exs in splits.items():
        assert len(prompt_sets[s]) == len(exs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (prompt_sets[names[i]] & prompt_sets[names[j]])

    # deterministic
    data_b = T.build_datasets(data_cfg, 20261226)
    assert data["meta"]["split_key_sha256"] == data_b["meta"]["split_key_sha256"]
    data_c = T.build_datasets(data_cfg, 999)
    assert data_c["meta"]["split_key_sha256"]["train"] != data["meta"]["split_key_sha256"]["train"]

    # train-size growth preserves the first train examples and eval sets
    data_small = T.build_datasets({**data_cfg, "train_size": 500}, 20261226)
    assert data_small["meta"]["split_key_sha256"]["iid"] == data["meta"]["split_key_sha256"]["iid"]
    assert data_small["meta"]["split_key_sha256"]["ood_mid"] == data["meta"]["split_key_sha256"]["ood_mid"]
    assert data_small["meta"]["split_key_sha256"]["ood_long"] == data["meta"]["split_key_sha256"]["ood_long"]
    small_train = T.build_datasets({**data_cfg, "train_size": 50}, 20261226)
    assert [e["table_id"] for e in small_train["splits"]["train"]] == [e["table_id"] for e in splits["train"][:50]]


def test_dataset_save_load_and_reuse(tmp_path: Path):
    data_cfg = {
        "train_k": [1, 2, 3, 4],
        "train_size": 60,
        "eval_sizes": {"iid": 24, "ood_mid": 12, "ood_long": 12},
        "eval_k_ranges": {"iid": [1, 4], "ood_mid": [9, 12], "ood_long": [13, 16]},
    }
    data = T.load_or_build_dataset(tmp_path, data_cfg, 777)
    meta_path = tmp_path / "data" / "split_meta.json"
    assert meta_path.exists()
    for s in ("train", "iid", "ood_mid", "ood_long"):
        assert (tmp_path / "data" / f"{s}.npz").exists()
    loaded = T.load_dataset(tmp_path)
    assert loaded["meta"]["split_key_sha256"] == data["meta"]["split_key_sha256"]
    for s in ("train", "iid", "ood_mid", "ood_long"):
        assert [e["prompt"] for e in loaded["splits"][s]] == [e["prompt"] for e in data["splits"][s]]
        assert [e["direct_target"] for e in loaded["splits"][s]] == [e["direct_target"] for e in data["splits"][s]]
        assert [e["cot_target"] for e in loaded["splits"][s]] == [e["cot_target"] for e in data["splits"][s]]
    mtime = meta_path.stat().st_mtime_ns
    again = T.load_or_build_dataset(tmp_path, data_cfg, 777)
    assert again["meta"]["split_key_sha256"] == data["meta"]["split_key_sha256"]
    assert meta_path.stat().st_mtime_ns == mtime
    # changing config rebuilds
    changed = T.load_or_build_dataset(tmp_path, {**data_cfg, "train_size": 61}, 777)
    assert changed["meta"]["sizes"]["train"] == 61


def test_max_seq_len_for_k16_cot_and_prompt():
    table = (1, 2, 0, 3, 4, 5)
    start = 4
    prompt = T.prompt_tokens(table, start, 16)
    assert len(prompt) == 28
    cot = T.cot_target_tokens(table, start, 16)
    assert len(cot) == 17
    x, y = T.make_causal_sample(prompt, cot)
    assert len(x) == 44  # full sequence 45 tokens minus 1
    assert len(x) <= T.MAX_SEQ_LEN == 48
    assert sum(1 for v in y if v != -100) == 17
    # inference at budget T=16: max forward context = prompt(28) + 16 trace + marker = 45
    assert len(prompt) + 16 + 1 == 45 <= T.MAX_SEQ_LEN

    cfg = load_config("phase2/configs/pilot.json")
    assert validation_errors(cfg) == []
    bad = {**cfg, "model": {**cfg["model"], "max_seq_len": 44}}
    assert any("max_seq_len" in e for e in validation_errors(bad))
    ok = {**cfg, "model": {**cfg["model"], "max_seq_len": 45}}
    assert validation_errors(ok) == []
