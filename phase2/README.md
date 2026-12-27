# Phase 2 — Latent Pointer Chasing (iterated finite function, m = 6)

Self-contained Phase 2 package for the approved research extension. It does not import or modify Phase 1 code (`src/`, `tests/`, `configs/`, `results/default/`, `results/smoke/`, `results/pilot_validation/`).

## Interactive atlas (final deliverable)

The final single self-contained offline interactive paper is **[`../LATENT_REASONING_ATLAS.html`](../LATENT_REASONING_ATLAS.html)**. It integrates the 19-item theory atlas, 20 verified references, official three-seed pointer-chasing results and diagnostics, three-seed colouring replication with optimistic KV-cache sensitivity, the exploratory D4 stretch, the approved front-matter TL;DR and ELI5 summary panels beneath the Abstract, and the chronological lab notebook (`LAB_NOTEBOOK.md`). Open it directly in a browser; no server or network is needed.

```powershell
# Rebuild the full manifest-driven paper and validate the final root atlas
D:\python312\python.exe phase2\paper\build_paper.py --out LATENT_REASONING_ATLAS.html --phase2-manifest phase2\paper\phase2_manifest.json
D:\python312\python.exe phase2\paper\validate_preview.py --target LATENT_REASONING_ATLAS.html

# Rebuild/validate the in-paper preview
D:\python312\python.exe phase2\paper\build_paper.py --phase2-manifest phase2\paper\phase2_manifest.json
D:\python312\python.exe phase2\paper\validate_preview.py --target phase2\paper\preview.html
```

Manifest: `phase2/paper/phase2_manifest.json`. Final root validation: **216/216** offline checks, 0 errors/warnings, 0 non-file requests, 37 screenshots and a 75-page PDF (including the approved TL;DR/ELI5 front-matter panels directly beneath the Abstract); report at `phase2/paper/validation_report.json`, provenance and hashes in `phase2/paper/SOURCES.md`.

Phase 2 asks whether a weight-looped causal Transformer can learn to chase pointers through a random function table `f: {0..5} -> {0..5}` for `k` steps and answer `f^k(s)` directly (no written trace), how that compares with untied standard baselines of matched compute/parameters, how it compares with explicit CoT under trace-token budgets, whether it extrapolates to more loops / longer horizons at test time, and what its loop-wise internal states look like.

## Layout

```
phase2/
  README.md
  PILOT_NOTES.md
  PILOT_RETRY_NOTES.md
  configs/            pilot.json (calibrated pilot), pilot_retry.json (adaptive / auxiliary-loss variants),
                      official.json (canonical 3-seed official config), full.json (exact alias of official.json),
                      full_proposed.json (retry-informed proposal before adding hrt)
  core/
    tasks.py          vocab, prompt/target encoding, oracle, deterministic datasets, split metadata
    models.py         fixed sinusoidal positional/loop-step encodings, looped/std/hrt-capable models
    costs.py          analytic no-KV-cache (actual) and KV-cache (hypothetical) inference FLOPs
    train.py          sample construction, AdamW/cosine training, HRT, checkpoints
    generate.py       constrained direct / CoT decoding, metrics, cycle-coincidence analysis
    config.py         config loading, condition expansion, param matching, run selection
    utils.py          seeding, device selection (memory+utilization+tiny speed check), JSON/IO, logger
  experiments/
    run_experiment.py CLI runner (train + evaluate + summarize + diagnostics), resume-safe
    summarize.py      summary.json / summary.md / CSV builder (also standalone CLI)
    diagnostics.py    loop-wise logit lens, probes, attention, PCA (also standalone CLI)
    scaling.py        scaling-suite config builder + CLI (loops/width/combined)
  tests/              53 pytest tests
results/phase2/iteration/pilot/   pilot artifacts (data, checkpoints, conditions, diagnostics, summaries)
```

## Commands (run from repository root)

```powershell
# Unit tests
D:\python312\python.exe -m pytest phase2/tests -q

# Pilot (config is calibrated; see PILOT_NOTES.md)
D:\python312\python.exe -m phase2.experiments.run_experiment --config phase2/configs/pilot.json

# Useful flags
#   --output-dir <dir>  --device auto|cpu|cuda  --force  --only looped_r8,cot_l2  --skip-diagnostics
D:\python312\python.exe -m phase2.experiments.run_experiment --config phase2/configs/pilot.json --only looped_r8 --force

# Rebuild summary files from existing per-run artifacts
D:\python312\python.exe -m phase2.experiments.summarize --config phase2/configs/pilot.json --output-dir results/phase2/iteration/pilot

# Standalone diagnostics from a saved checkpoint
D:\python312\python.exe -m phase2.experiments.diagnostics --config phase2/configs/pilot.json --output-dir results/phase2/iteration/pilot --device cpu

# Scaling suite (derived from a base config; not run in pilot)
D:\python312\python.exe -m phase2.experiments.scaling --config phase2/configs/pilot.json --suite loops --output-dir results/phase2/scaling/loops
```

Outputs under `<output_dir>/`:
- `data/{train,iid,ood_mid,ood_long}.npz` + `data/split_meta.json` (split metadata, hashes, overlap counts, k histograms)
- `checkpoints/<condition>__s<seed_index>.pt`
- `conditions/<run_id>.json` (full metrics + training history) and `conditions/<run_id>.npz` (per-example predictions, correctness, trace stats, costs, non-coincidence masks)
- `diagnostics/aggregate.json`, `diagnostics/examples.json`
- `summary.json`, `summary.md`, `direct_metrics.csv`, `direct_by_k.csv`, `cot_metrics.csv`, `cot_by_k.csv`, `training_runs.csv`
- `run_meta.json`, `run_timings.json`, `run.log`

Resume semantics: a run whose condition JSON + NPZ already exist is skipped unless `--force`; if a checkpoint exists without results it is loaded and only evaluation runs. `--only` matches condition ids (e.g. `looped_r8`), run ids (`looped_r8__s0`) or `cond:sN` (`looped_r8:s1`). `--force` retrains/re-evaluates selected runs only. Diagnostics always reloads the canonical checkpoint + saved data and rewrites `diagnostics/`.

## Task

Domain and values `0..5`. Vocabulary size 50:

| ids | token |
|---|---|
| 0–7 | `PAD, BOS, TABLE, START, STEPS, STEP, QUERY, ANSWER_MARK` |
| 8–13 | `VALUE(v) = 8+v`, v = 0..5 |
| 14–49 | `EDGE(i,v) = 14 + 6*i + v`, i,v = 0..5 ("f(i) = v") |

Prompt (length `12 + k`):
`BOS TABLE EDGE(0,f(0)) ... EDGE(5,f(5)) START VALUE(s) STEPS STEP×k QUERY`

Fixed prompt positions: table edges at absolute positions 2..7, `START` 8, `VALUE(s)` 9, `STEPS` 10, `STEP`s 11..10+k, `QUERY` at `11+k` (last position).

- Direct target: `VALUE(f^k(s))` (one token, no trace).
- CoT target: `VALUE(x_1) ... VALUE(x_{k-1}) ANSWER_MARK VALUE(x_k)` with `x_t = f^t(s)`.
- `MAX_SEQ_LEN = 48`: k=16 CoT has 45 tokens total (44-token training input); inference at k=16, budget T=16 has maximum forward context `28 + 16 + 1 = 45`. Longer prompts use no unseen token types — only more `STEP` repeats and longer positions — and fixed sinusoidal positional encodings.

### CoT budget protocol (evaluation)

Trace budget `T` = maximum number of trace `VALUE` tokens. At each trace step the allowed tokens are `{VALUE(0..5), ANSWER_MARK}`.
- If `ANSWER_MARK` is emitted voluntarily, go to the final answer.
- If `T` trace tokens are generated without a marker, force-append `ANSWER_MARK`.
- Then generate one final `VALUE` token from `{VALUE(0..5)}`.
- `T = 0`: force `ANSWER_MARK` immediately, then the final `VALUE` token.

All decoding is greedy (`temperature = 0`) in the official evaluation; constrained argmax over the allowed set. Sampling support exists for ad-hoc use.

### CoT training samples and train/inference mismatch

For every training example one full sample is created: `prompt + full CoT target`, loss on all target positions. With probability 0.5 a second truncated-prefix sample is added: `prompt + trace[:c] + ANSWER_MARK -> final VALUE`, where `c` is drawn uniformly from configured budgets strictly smaller than `k-1` (including 0 when `k-1 > 0`); the truncated prefix and forced `ANSWER_MARK` are context-only and loss applies only to the final `VALUE` token. For training `k = 1..8`, trace length `k-1 <= 7`, so only cutoffs `{0, 1, 2, 4}` can be drawn (8/12/16 are never `< k-1`); `k=1` has no truncated sample.

Mismatch (documented): at inference the model may emit `ANSWER_MARK` voluntarily at **any** trace step `0..T-1`, whereas training places voluntary markers only after the full trace (`k-1` steps) and forced markers only at cutoffs from `{0,1,2,4}` below `k-1`. Voluntary markers at other lengths (and at inference budgets beyond training traces) are off-protocol. At a forced cutoff, the model is never trained to predict the forced marker itself; it is trained to answer the final `VALUE` with marker in context.

### Data and splits

- Training `k` uniform over `{1..8}`; deterministic train set (pilot 6000, full 12000).
- Disjoint evaluation sets: `iid` k∈1..8 (2000; balanced 250/k), `ood_mid` k∈9..12 (2000; 500/k), `ood_long` k∈13..16 (2000; 500/k).
- Prompt uniqueness key = `(table_id, start, k)`, where `table_id` is the base-6 encoding of the 6-entry table (46,656 tables). Rejection sampling guarantees zero prompt overlap within/across all splits; `data/split_meta.json` stores sizes, k histograms, cycle-class histograms, per-split key SHA-256, and pairwise overlap counts (all zero).
- Independent RNG streams per split (`base_seed + 101/102/103/104`), eval splits generated before train, so growing `train_size` preserves the eval splits and the train prefix. Same data is shared across all conditions and seeds.

## Models

All models: pre-LN decoder block with manual multi-head causal self-attention, GELU FFN, dropout 0, fixed sinusoidal positional encodings (no learned positional embeddings), tie-free LM head (`head.weight` independent of token embeddings). Default `d_model=64, n_heads=4, d_ff=128`.

Sinusoidal encoding: channel `2k = sin(pos / 10000^(2k/d))`, channel `2k+1 = cos(pos / 10000^(2k/d))`, computed on the fly for any position (deterministic, prefix-consistent, extrapolates to arbitrary lengths).

- `looped`: one shared block applied `t` times. Before each block application, a fixed sinusoidal **loop-step encoding** for step index `t-1` (0-based) is added: `x <- block(x + loop_enc_scale * sinusoidal(t-1))`. Parameter-free, so test-time loop counts `1..16` (or any `t >= 1`) are defined even if `R_train < 16`. Configs use `loop_enc_scale = 0.1` (pilot-calibrated amplitude; still fixed sinusoids; see PILOT_NOTES). `R_train = spec.n_layers` is the default loop count.
- `standard` (`std_c`): `R` untied standard blocks, same width/FFN; early exit after the first `t` blocks (`1 <= t <= R`). Params: R1 40,000; R2 73,472; R8 274,304.
- `std_p`: one-block standard model searched over `d_model`/`d_ff` to match looped-R8 parameter count. **Finding with parameter-free encodings:** Looped-R8 has exactly 40,000 parameters, identical to one-block Std (d=64, ff=128, 40,000). The search returns that exact match (0% diff), so `std_p` is architecturally identical to a standard 1-block model (i.e. the `std_c R1` architecture). It was not forced wider because that would break parameter matching.
- `hrt` (horizon-randomised training, exploratory): looped model with sinusoidal loop-step encodings and `R_train_max = 12`. Every epoch, each direct training example gets `R_eff` sampled uniformly from `{k, ..., R_train_max}` (fresh per epoch from a seeded RNG) passed as a per-row `n_steps` tensor; the shared block is only applied to rows still active at each step. The output after exactly `R_eff` loops is supervised against `f^k(s)`. Evaluation runs fixed `t = 1..16`; headline `t = 12` (`R_train_max`), sweep is the primary object. Params 40,000.
- CoT baselines: standard untied Transformers trained on the CoT target. `cot_l1` = Std 1 block (40,000 params, same as Looped-R8); `cot_l2` = Std 2 blocks (73,472 params = 1.84x Looped-R8; the design note called it ~1.5x). Both evaluated at trace budgets `T ∈ {0,1,2,4,8,12,16}`.

### Pilot-retry latent-loop variants (extended after pilot)

All three use the same looped block (40,000 params), fixed sinusoidal encodings, `loop_enc_scale=0.1`, final-VALUE-only inference, and the same data/seed as `looped_r8` seed 0:

- `looped_adaptive` (`arch: "looped_adaptive"`): each example runs exactly `k` loops at training and evaluation (per-row `n_steps=k`; `spec.n_layers=8` is only the nominal training horizon). Direct final-VALUE loss only. Headline evaluation runs `t=k` per example on IID (k 1..8) and OOD_MID/OOD_LONG (k 9..16, requiring 9–16 test-time loops); fixed-t early-exit sweeps `t=1..16` are also evaluated with raw + non-coincident metrics.
- `looped_r8_aux` (`arch: "looped_aux"`, `aux_lambda=1.0`): fixed 8 loops. The shared readout (`ln_f + head`, same weights as final) is applied to the QUERY/last-token residual state after every loop `t=1..8` to predict `VALUE(x_{min(t,k)})` (intermediate iterate `x_t` for `t<k`, `x_k` held for `t>=k`). Per-example aux loss = mean over `t=1..8` of CE; batch aux = mean over examples; total = `CE_final(t=8) + 1.0 * aux`. Auxiliary readouts are training-only; inference emits only the final loop's answer. Loop sweep `t=1..8`, headline `t=8`.
- `looped_adaptive_aux` (`arch: "looped_adaptive_aux"`, `aux_lambda=1.0`): adaptive loops `t=k` plus the same shared aux readout after every loop `t=1..k` predicting `VALUE(x_t)`. Per-example aux = `mean_{t=1..k} CE_t`; total = `CE_final(t=k) + 1.0 * aux`. Headline `t=k` on all splits; fixed-t sweep `1..16`.

Because `t=k` per example, adaptive headlines have `t >= k` always and therefore zero cycle-coincident examples (non-coincident accuracy equals raw accuracy). Auxiliary training modes are implemented in `phase2.core.train.looped_aux_loss` / `train_model(adaptive=..., aux=..., sample_traj=...)`; result rows for adaptive headlines use `t: "k"` and `eval_mode: "adaptive_k"`.

Looped-R and standard models at equal effective depth `t` have identical per-example FLOPs under the counting conventions below.

## Training

- AdamW, lr `2e-3`, weight decay `0.01`, linear warmup 5% + cosine decay to 5% of lr (`min_lr_frac=0.05`), grad clip 1.0, batch 128, dropout 0, MSE-free cross-entropy ignoring padding/unsupervised positions.
- Data seed = `cfg.seed + data.data_seed_offset`; run seed = `cfg.seed + condition.seed_offset + seed_index * cfg.seed_stride` (`seed_stride=10007`). Same data for all conditions; seed offset per condition; multi-seed indices in full config.
- CoT sample list has ~1.5x examples (full + truncation); epochs for CoT are controlled by `training.cot_overrides` (condition-level `training` overrides are also supported). CoT truncation RNG seed = `data_seed + 409`, shared by all CoT conditions.
- Model seeding is done immediately before model construction (`set_seed(run_seed)`); CPU training is deterministic run-to-run for the same seed.

## Evaluation

### Direct models

Greedy constrained decoding (argmax over VALUE tokens) at the last `QUERY` position. For each split (IID, OOD_MID, OOD_LONG) and each `t` in the sweep:
- `looped`: `t ∈ {1,2,3,4,5,6,7,8,9,10,12,14,16}` (config `direct_loop_sweep`). `hrt`: `t = 1..16` (`hrt_loop_sweep`). Uses the first `t` sinusoidal loops. Headline `t = R_train` for looped, `R_train_max=12` for HRT.
- `std_c`: `t = 1..R` using the first `t` blocks. Headline `t = R`.
- `std_p`: `t = 1` only.

Saved per row: overall accuracy, accuracy by `k`, both cost kinds, and **cycle-coincidence metrics** (below).

#### Pilot-revealed nuance: cycle coincidence (documented design addition)

On a random function over 6 values, orbits collapse into cycles quickly. For an example with `t < k`, an oracle that only applies `t` steps and returns `f^t(s)` still returns the correct final answer `f^k(s)` whenever the cycle period divides `k - t`. This is frequent: on `ood_long`, `P(f^t(s) = f^k(s))` is 53.0% (t=1), 61.1% (t=2), 71.4% (t=4), 67.9% (t=8), 67.3% (t=12); at `t=8` by `k`: 50.8% (k=13), **90.4% (k=14)**, 49.4% (k=15), **81.0% (k=16)**. So final-answer accuracy at `t < k` is *not* zero and a model that computes `t` steps and stops can score highly on long-horizon OOD by periodicity alone. Conversely, an `std_c_r8` model cannot chase more than 8 pointers, yet its raw `ood_long` accuracy at `t=8` is ~50%.

We keep the required raw exact accuracy by `(k, t)` and add a clearly labelled **non-coincident accuracy**: accuracy restricted to examples where `k <= t` or `f^t(s) != f^k(s)` (examples where returning `f^t(s)` would be wrong). Also recorded: `coincidence_rate_overall`, `n_noncoincident`, `oracle_shortcut_accuracy` (accuracy of always answering `f^t(s)`: coincidence rate for `t<k` plus 1 for `k<=t`), and per-`k` coincidence/non-coincident fields. Per-example `noncoincident` masks are in each run's NPZ. This is an evaluation-only addition; task/data definitions are unchanged.

### CoT models

For each split and budget `T`:
- Final-answer accuracy overall and by `k`.
- `mean_trace_len` (number of emitted trace VALUE tokens), `marker_emitted_rate` (voluntary `ANSWER_MARK` before budget), `forced_marker_rate` (`marker_emitted + forced = 1` always; T=0 always forced).
- `trace_prefix_exact_rate`: emitted trace (decoded VALUES) equals `true_trace[:ell]` (vacuous True for `ell=0`); `trace_prefix_exact_nonempty_rate`: same among examples with `ell>0` (None if none).
- `trace_full_exact_rate`: emitted trace length `k-1` and equals the full intermediate chain `x_1..x_{k-1}`.
- `trace_step_accuracy_micro`: total correct emitted trace steps / total emitted trace steps (None if zero emitted steps); `trace_step_fraction_mean_nonempty`: per-example correct fraction averaged over examples with `ell>0`.
- Both cost kinds, and per-example arrays in NPZ (final prediction/correctness, trace length, marker flags, prefix/full exactness, step counts, costs).

Note: final-answer raw accuracy at trace lengths `ell < k` is subject to the same cycle-coincidence effect; trace prefix/step metrics measure the genuine written chain. (CoT rows do not have a separate non-coincident final-answer column in this iteration.)

## Costs (both kinds, stored per eval row)

Conventions (full text in `phase2/core/costs.py` and every `cost_conventions` block):
- 1 multiply-add = 2 FLOPs; only matmuls: QKV, attention scores, attention weighted sum, output projection, FFN, LM head. Embeddings, sinusoids, LayerNorm, softmax, GELU, dropout, biases, sampling excluded.
- One block over `S` tokens in a full forward: `8*S*d^2 + 4*S^2*d + 4*S*d*d_ff`; full no-cache forward with `L` blocks: `L*block(S) + 2*S*d*vocab`.
- **No-KV-cache (`no_cache_flops`, `no_kv_cache_actual`)**: matches the implemented decoding path. Direct = one forward at prompt length `P`. CoT = one forward per trace decision on growing contexts (`P..P+ell` if marker emitted at step `ell`; `P..P+T-1` if forced at `T`) plus one forward at `P+ell+1` for the final VALUE.
- **KV-cache (`kv_cache_flops`, `kv_cache_optimistic_hypothetical`)**: analytic, *not implemented at runtime*. Prefill counts all `P` prompt tokens through all blocks plus a last-position head only when a sample decision is made from prefill (`T>0`). Each incremental token counts projections/FFN `8*d^2 + 4*d*d_ff` plus attention over current cache `4*context_len*d` per block; head only at positions from which a token is sampled. Forced/emitted tokens extend the cache and are processed as context (a forced marker is processed incrementally before sampling the final VALUE; the last allowed trace token at budget `T` is processed for its KV without a head since no sample is made from it). For `T=0` no prefill head; the forced marker is processed as context with a head to sample the final VALUE. Final emitted VALUE is not processed. Direct cached = `L*block(P) + 2*d*vocab`.
- `cot_inference_costs(...)` validates path consistency (emitted requires `trace_len < budget`; forced requires `trace_len == budget`) and asserts cached <= no-cache. Tests cover exact formulas and exhaustive paths.

## Diagnostics

`phase2/experiments/diagnostics.py` runs from the canonical checkpoint (`diagnostics.condition`, default `looped_r8`, seed index 0) and saved data splits:
- **Selected examples** stratified across `k` and functional-graph cycle types: IID examples covering every `k=1..8` and as many `(cycle_len, on_cycle)` classes as possible, plus (when `n_examples >= 10`) one `ood_mid` k=12 and one `ood_long` k=16 example when available. For each: prompt tokens/labels, trajectory `x_0..x_tmax` (`t_max = R_train` default), and for each loop `t=1..t_max`: QUERY hidden state (residual stream), `delta_norm = ||h_t - h_{t-1}||`, `hidden_norm`, logit-lens top VALUE / full-vocab prob / VALUE-softmax prob vs true `x_t = f^t(s)` and `within_k`, pointer `f^{t-1}(s)` (t=1: start `s`), QUERY attention rows per head over all prompt positions, mass on table positions 2..7 by table index 0..5, other-position mass, argmax table value, per-head alignment, `aligned_by_head`.
- **PCA**: sklearn `PCA(n_components=2, svd_solver='full')` over all selected-example loop hidden states; explained variance ratio + 2D coords per example/t.
- **Loop-wise logit lens on IID eval pool** (2000): `head(ln_f(h_t))` top VALUE vs `f^t(s)` restricted to `k >= t`, plus accuracy over all examples.
- **Linear probes**: standardized multinomial `LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')` on QUERY hidden state `h_t`, decoding `f^t(s)` for `t <= k`; split **by function table** (70/30 unique `table_id`s; all examples sharing a table stay on one side), deterministic seed.
- **Attention lookup aggregate**: per loop `t`, per head and mean over heads: mean table-position attention 0..5, other mass, alignment rate (`argmax` table position == `f^{t-1}(s)`), any/all-head alignment rates, mean target-table mass. Chance alignment = 1/6 ≈ 16.7%.
- Writes `diagnostics/aggregate.json` (protocol, variant info, selection summary, PCA, logit-lens curves, probes, attention aggregates, saved-evaluation reference) and `diagnostics/examples.json` (vocab, layout, per-example loops with hidden states and attention matrices). Adaptive-k models are supported; logit-lens and probes restricted to `k >= t` are on-protocol, while selected-example entries at `t > k` are off-protocol extrapolation.
- **Diagnostics targets / report hook**: `diagnostics` config accepts either the original single target `{"condition": "looped_r8", "seed_index": 0}`, or `{"targets": [{"condition": ..., "seed_index": ...}, ...]}` (or `{"conditions": [...]}`). A single target writes to `diagnostics/aggregate.json` + `examples.json`; multiple targets write to `diagnostics/<condition>/aggregate.json` + `examples.json`. `run_meta.json` records per-target status/files, `summary.json/.md` aggregate all targets, and the standalone CLI supports `--condition X --output-subdir Y`. `full_proposed.json` lists `looped_r8`, `looped_adaptive`, `looped_r8_aux`, `looped_adaptive_aux`.

## Configs and calibration

- `phase2/configs/pilot.json`: 1 seed (index 0); 6000 train; 40 direct epochs, 24 CoT epochs; `loop_enc_scale=0.1`; conditions `looped_r2, looped_r8, std_c_r2, std_c_r8, std_p, cot_l1, cot_l2`; diagnostics on `looped_r8` with 16 examples. Ran in 3.8 min wall on CPU.
- `phase2/configs/pilot_retry.json`: focused follow-up pilot; 1 seed (same run seed as pilot `looped_r8` seed 0: base + seed_offset 8 = 20261234); 6000 train; 40 direct epochs; same width/encodings; conditions `looped_adaptive, looped_r8_aux, looped_adaptive_aux` (lambda 1.0); diagnostics targets all three, 16 examples each. Ran in 3.3 min wall on CPU. Output: `results/phase2/iteration/pilot_retry/`.
- `phase2/configs/official.json` (canonical) and `phase2/configs/full.json` (byte-identical alias; one source of truth, enforced by test): official 3-seed run, 3 seeds `[0,1,2]`, base seed 20261226, 12000 train, 2000 each eval split, 40 direct / 20 CoT epochs, `loop_enc_scale=0.1`; 9 conditions × 3 seeds = 27 runs: `looped_r8, looped_adaptive, looped_r8_aux, looped_adaptive_aux, hrt (R_train_max=12), std_c_r8, std_p, cot_l1, cot_l2`. Low-horizon `looped_r2` / `std_c_r2` stay pilot-only. Diagnostics targets: `looped_r8`, `looped_adaptive`, `looped_r8_aux`, `looped_adaptive_aux`, `hrt` (40 selected examples each, IID probes). Output dir `results/phase2/official/`. Estimated ~43–44 min on CPU.
- `phase2/configs/full_proposed.json`: earlier retry-informed 8-condition proposal (without `hrt`; superseded by `official.json`).
- Device selection (`--device auto`): uses CUDA only if available, free memory >= `cuda_min_free_gb` (8.0 GiB in configs for this shared 12 GiB RTX 4070), `nvidia-smi` utilization <= `cuda_max_utilization_pct` (10%), and a tiny 4-loop warmup benchmark shows CUDA at least as fast as CPU (`cuda_speed_check`). Otherwise CPU. Explicit `--device cuda` / `cpu` overrides. CUDA OOM falls back to CPU per run.
- `scaling.py` suites: `loops` (looped R∈{1,2,4,8,12} + std_c_r8), `width` (looped R8 d_model/d_ff 48/96, 64/128, 96/192, 128/256 + std_c_r8), `combined` (loops + widths). Derived conditions can override `d_model/d_ff/n_heads` per condition. Outputs go to `results/phase2/scaling/<suite>/`; diagnostics disabled, single seed by default.

## Design deviations from the initial brief (documented)

1. `loop_enc_scale = 0.1` instead of unscaled (1.0) fixed sinusoidal loop encodings. Pilot calibration showed faster/better learning for looped models (`looped_r2` 40 epochs at 6000 data: IID t=2 57.5% vs 52.5%, OOD_LONG t=16 28.2% vs 20.5%, final loss 0.76 vs 1.00). Encodings remain fixed, parameter-free sinusoids of the loop index, defined for arbitrary `t`.
2. `std_p` parameter search selects the exact 1-block d=64/ff=128 model (40,000 params), i.e. the same architecture as `std_c R1`, because parameter-free sinusoidal encodings make Looped-R8 and 1-block Std parameter counts identical. Documented in summaries/notes instead of forcing a wider block that would no longer be parameter-matched.
3. Added cycle-coincidence / non-coincident accuracy (see above) after pilot revealed that final-answer accuracy at `t<k` is heavily inflated by short cycles. Task, data, and raw metrics are unchanged.
4. Added GPU utilization + tiny-model speed checks to auto device selection; this machine is a shared GPU whose free memory and throughput fluctuated, making CPU faster and far more stable (3.8 min vs 16.7 min for the same pilot).
5. `full.json` uses 12,000 train examples and 20 CoT epochs (within the 12–16k range) to keep the estimated CPU runtime inside the 25–35 min target; see PILOT_NOTES for the trade-off.
6. Pilot calibration also uses an optional `train_model(callback=...)` hook (not used by configs/official runs) for mid-training evaluation.

## Known risks / limitations

- Direct models learn slowly at pilot scale; pilot checkpoints are under-trained/partially memorizing rather than solving the task reliably. Multi-seed full run is needed before any comparative claim.
- Cycle coincidence inflates raw OOD accuracy for early exit (`t<k`), including `std_c_r8` at `t=8` and CoT at short trace lengths; always report non-coincident accuracy / trace correctness alongside raw final accuracy.
- In pilot `looped_r8` attention alignment with `f^{t-1}(s)` is only ~11–28% (chance 16.7%) though QUERY attention mass is concentrated on table positions and hidden states partially encode `f^t(s)` (logit lens/probe up to ~57% at t=7-8).
- CoT train/inference mismatch on voluntary marker timing (any step at inference vs trained only at k-1 and forced cutoffs {0,1,2,4}).
- KV-cache FLOPs are hypothetical analytic numbers, not a cached runtime; all FLOPs are matmul counts, not wall-clock/energy.
- Tiny models (40k–274k params), synthetic task, greedy decoding, single task variant.
