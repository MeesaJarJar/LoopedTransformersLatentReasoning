from __future__ import annotations

import json
from pathlib import Path

from src import tasks_coloring as C
from src import tasks_geometry as G
from src.flops import forward_flops
from src.models import ModelSpec, build_model, count_parameters, spec_from_dict
from src.exp_geometry import get_geometry_param_match, make_geometry_spec
from src.exp_coloring import get_coloring_param_match, make_coloring_spec

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _load(name: str) -> dict:
    with (CONFIG_DIR / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def test_configs_parse_and_respect_context_limits():
    for name in ("smoke.json", "default.json"):
        cfg = _load(name)
        assert cfg["loops"] == [1, 2, 4, 8]
        assert cfg["geometry"]["max_seq_len"] >= G.PROMPT_LEN + G.COT_TARGET_LEN
        # Full CoT training sequence: prompt + max trace + ANSWER_MARK + 6 colors.
        assert cfg["coloring"]["max_seq_len"] >= C.PROMPT_LEN + int(cfg["coloring"]["trace_max_len"]) + 1 + 6
        # Budget inference: prompt + max budget + marker + 6 colors, input context to last token minus one.
        max_budget = max(int(b) for b in cfg["coloring"]["cot_budgets"])
        assert cfg["coloring"]["max_seq_len"] >= C.PROMPT_LEN + max_budget + 1 + 6
        assert cfg["coloring"]["cot_budgets"] == [0, 8, 16, 32, 64]
        # Diversity cannot request more graphs than the test split or more samples than available unique graphs.
        assert cfg["diversity"]["n_graphs"] <= cfg["coloring"]["test_size"]
        assert cfg["diversity"]["cot_budgets"] and set(cfg["diversity"]["cot_budgets"]) <= set(cfg["coloring"]["cot_budgets"])
        total_graphs = cfg["coloring"]["train_size"] + cfg["coloring"]["val_size"] + cfg["coloring"]["test_size"]
        assert total_graphs <= 19135
        assert cfg["training"]["batch_size"] > 0 and cfg["seed"] >= 0


def test_model_param_counts_and_flops_for_both_configs():
    for name in ("smoke.json", "default.json"):
        cfg = _load(name)
        gm = get_geometry_param_match(cfg)
        cm = get_coloring_param_match(cfg)
        for pm, maker, task_name, vocab, max_seq in (
            (gm, make_geometry_spec, "geometry", G.VOCAB_SIZE, G.MAX_SEQ_LEN),
            (cm, make_coloring_spec, "coloring", C.VOCAB_SIZE, C.MAX_SEQ_LEN),
        ):
            assert pm["relative_diff_percent"] < 2.0
            assert pm["params"] <= 300_000
            assert pm["target_params"] <= 300_000
            std_p_spec = spec_from_dict(pm["spec"])
            assert std_p_spec.task == task_name and std_p_spec.n_layers == 1
            # All looped and compute-matched standard headline models stay at or below 0.3M parameters.
            for R in cfg["loops"]:
                for variant in ("looped", "standard"):
                    spec = maker(cfg, variant, R)
                    params = count_parameters(build_model(spec))
                    assert params <= 300_000, (name, task_name, variant, R, params)
                loop_spec = maker(cfg, "looped", R)
                std_spec = maker(cfg, "standard", R)
                # Same FLOPs at equal R (compute-matched), and exact formula sanity.
                assert forward_flops(17, R, loop_spec) == forward_flops(17, R, std_spec)
                assert forward_flops(17, R, loop_spec) > 0
