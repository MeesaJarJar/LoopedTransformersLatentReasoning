# Phase 2 Stretch Notes — D4 Word Reduction (finite-group word problem)

**Status:** exploratory **single-seed** pilot (`seed = 20261226`), optional math probe for the Phase 2 atlas. It is **not** part of the official pointer-chasing study, has **no multi-seed variance estimates**, and should be read as a tentative mixed signal only.

**Final command:** `D:\python312\python.exe -m phase2.stretch.run_stretch --out results/phase2/stretch --device auto --force` (run from `D:\repos\NovelAI\looped-latent-poc`)  
**Artifacts:** `results/phase2/stretch/` (data splits + meta, 5 checkpoints, 5 per-condition JSON + NPZ, `summary.json`, `summary.md`, `run.log`, `run_meta.json`, `run_timings.json`, plus `calibration/` with the preserved 30/20-epoch run and `calibration_summary.json`)  
**Code:** `phase2/stretch/{d4_word.py, stretch_train.py, stretch_eval.py, run_stretch.py, test_stretch.py, README.md}` (`README.md` documents files, commands, outputs)  
**Device:** `auto` → **CPU** (`CUDA free memory 6.54 GiB < threshold 8.00 GiB`; GPU also at ~74–75% utilization). GPU was not used.  
**Runtime:** final run **336.3 s = 5.6 min** CPU wall (training 330.8 s + eval 4.0 s + data/summary 0.2 s). Including calibration runs (~3.0 min: 51.4 s initial run + 60.2 s aux + 36.9 s adaptive + 26.8 s CoT + eval overhead) and one ~10 s overfit diagnostic, total CPU spent is ~8.9 min, within the ~10–12 min box.  
**Tests:** `D:\python312\python.exe -m pytest phase2/stretch/test_stretch.py -q` → **13 passed** (~4 s); combined with existing Phase 2 tests `pytest phase2/tests phase2/stretch/test_stretch.py -q` → **66 passed** (53 existing + 13 new). No files outside `phase2/stretch/`, `results/phase2/stretch/`, and this note were modified; no installs, no git commit.

---

## 1. Task, D4 convention, and verification

- **Group:** 8-element dihedral group D4 imported from root `src/tasks_geometry.py` (`D4_MATS`, `D4_DECOMP`). Element `0` is the identity matrix. `compose(a, b)` = "apply `b`, then `a`" = matrix product `M[a] @ M[b]` (`D4_MUL` table). `D4_DECOMP` (`g = R^k F^f`) matches `D4_MATS` for all 8 elements, and the `(k,f)` product formula `(ka + (-1)^fa kb mod 4, fa xor fb)` matches the matrix table for all 64 pairs.
- **Word semantics:** word `[g1, ..., gL]` means **apply g1, then g2, ..., then gL**. With `x_0 = identity` and `x_t = g_t ∘ x_{t-1}`, the matrix path is `X_0 = I`, `X_t = M[g_t] @ X_{t-1}` and the answer is `x_L` (matrix `M[g_L] @ ... @ M[g_1]`). Verified pointwise on 2-D vectors. Non-commutativity is real: word `[1, 4] -> 7`, word `[4, 1] -> 6`; a model cannot reorder generators.
- **Axiom checks (run at data build and in tests):** 8 distinct matrices; closure on all 64 pairs; associativity on all `8^3 = 512` triples (both element table and matrix multiplication); two-sided identity; unique two-sided inverses for all 8 elements; `D4_DECOMP` consistency; all 64 two-letter words match `M[a] @ M[b]`. Report stored in `data/split_meta.json → d4_axioms`.
- **Vocabulary (13):** `PAD=0, BOS=1, WORD=2, QUERY=3, ELEM_BASE=4` (tokens `4..11` = `ELEM(0)..ELEM(7)`, used both as generator symbols and as output group elements), `ANSWER_MARK=12`.
- **Prompt (`3+L`):** `BOS WORD ELEM(g1) ... ELEM(gL) QUERY`. **Direct target:** `[ELEM(x_L)]`. **CoT target:** `[ELEM(x_1), ..., ELEM(x_{L-1}), ANSWER_MARK, ELEM(x_L)]`.
- **Encodings / limit:** fixed sinusoidal positional encodings + fixed sinusoidal loop-step encodings (`loop_enc_scale=0.1`), `max_seq_len=48` (max eval CoT context 28 tokens for L=8, T=16). `d_model=64, 4 heads, d_ff=128, dropout=0`, tie-free LM head.

## 2. Data splits (and a documented feasibility deviation)

The literal brief — train `L` uniform in `{1,2,3,4}`, 3000 unique words, plus 1500 unique IID test words from `L1..4` disjoint from train — is **not feasible** for L=1 and L=2: the L≤4 universe has only `8` words of length 1 and `64` words of length 2 (`8+64+512+4096 = 4680`). Balanced 3000/1500 unique splits with many L=1/L=2 words do not exist. Chosen deterministic, feasible partition (`data_seed=20261226`, independent RNG streams per split; JSON `data/split_meta.json` + `data/splits.json`):

| Split | n | L histogram | Construction |
|---|---:|---|---|
| train | 3000 | `{1: 4, 2: 32, 3: 256, 4: 2708}` | all L≤3 words split 50/50 with IID; rest filled with L=4 |
| iid | 1500 | `{1: 4, 2: 32, 3: 256, 4: 1208}` | disjoint from train; 180 L=4 words unused |
| ood_mid | 1500 | `{5: 750, 6: 750}` | exactly balanced |
| ood_long | 1500 | `{7: 750, 8: 750}` | exactly balanced |

- All within-split duplicates = 0; all six pairwise overlap counts = 0; used L≤4 words 4500/4680; unused `{1:0, 2:0, 3:0, 4:180}`.
- **Consequence:** train and IID are heavily L=4-dominated. IID overall (micro) is dominated by L=4 (1208/1500 = 80.5%); we report IID macro-by-L and by-L cells alongside. **IID L=1 has n=4 and L=2 has n=32**, so those cells are noisy (one example = 25 pp at L=1, 3.1 pp at L=2).
- OOD_MID/OOD_LONG use words of lengths 5–8, disjoint by length; all splits balanced/evaluated by L.

## 3. Conditions, losses, evaluation protocols

All models share the Phase 2 architecture (`phase2.core.models`), encodings, and optimizer: AdamW `lr=2e-3`, `wd=0.01`, linear warmup 5% + cosine to 5% of lr, grad clip 1.0, batch 128, dropout 0, seed `20261226` reset immediately before each model build. Params: looped variants **35,264** (one shared block; difference from Phase 2's 40,000 is exactly the smaller vocab 13 vs 50 in embeddings/head), `std_c_r8` **269,568**, `cot_l2` **68,736**.

1. **`looped_adaptive`** — one shared block, run **exactly L loops per example** via per-row `n_steps=L` in training and eval (L from prompt length `/ stored L`); direct final-token CE only on `ELEM(x_L)`. Headline `t=L` adaptive. Also evaluated with a logit-lens loop-state readout after every loop `t=1..L` (no aux training).
2. **`looped_adaptive_aux`** — same adaptive loops; at every loop `t=1..L_i` the shared readout (`ln_f + head`, same weights) at the QUERY position predicts `ELEM(x_t)`; per-example aux loss `mean_{t=1..L_i} CE_aux(t)`; total `CE_final + 1.0 * aux`. Aux readouts are **training-only**; inference emits only the final ELEM token. Headline `t=L`. Same logit-lens readout recorded at eval (this is the supervised readout).
3. **`looped_r8`** — one shared block, fixed 8 loops, direct final CE only. Headline `t=8`; fixed early-exit sweep `t=1..8`.
4. **`std_c_r8`** — 8 untied blocks, direct final CE only. Headline `t=8`; fixed early-exit sweep `t=1..8`.
5. **`cot_l2`** — 2 untied blocks trained on the CoT target. Full samples: `prompt + [ELEM(x_1)..ELEM(x_{L-1}), ANSWER_MARK, ELEM(x_L)]`, loss on all target positions. Truncated-prefix samples: with probability 0.5, `prompt + trace[:c] + ANSWER_MARK -> ELEM(x_L)` with `c` drawn from `{0,1,2,4}` restricted to `c < L-1` (effective `{0,1,2}`; 1515 truncated + 3000 full = 4515 samples/epoch; histogram `{0:538, 1:548, 2:429}`), loss only on the final ELEM. Eval budget `T=8` and `T=16`: greedy; at each trace step choose from `{ELEM(0..7), ANSWER_MARK}`; voluntary marker ends trace; if `T` trace tokens emitted, force-append `ANSWER_MARK`; then final ELEM from `ELEM_IDS`.

Direct decoding is greedy constrained argmax over ELEM tokens at the last prompt token (QUERY). Full-vocab CE is used in training (ignore_index = -100 for prompt/pad/context-only positions). Aux targets are `ELEM(x_t) = 4 + trajectory[t-1]`; tests verify this against manual stepwise computation.

### Calibration (honest post-hoc schedule change on the same seed)

The brief suggested "~30 direct epochs / 20 CoT epochs (calibrate small pilot if needed)". The **initial 30/20-epoch run** (preserved under `results/phase2/stretch/calibration/s30/`, 51.4 s total) left **every** condition at chance:
- Direct conditions converged to `CE ≈ ln 8 = 2.0794`: IID 11.0% (macro-by-L 14.2%) for all three non-aux conditions, OOD ~12.3–12.9%. `looped_r8` collapsed to a constant predictor (all 1500 predictions per split = `ELEM(3)`). `looped_adaptive_aux` reached IID 18.9% (macro 49.0%: L1 100% n=4, L2 53.1%, L3 27.0%, L4 16.1%), OOD_MID 14.2%, OOD_LONG 12.3% (final CE 1.856, aux CE 1.155). `cot_l2` final 11.0% / 12.7% / 11.7% (IID after T=8) with marker learned (100% IID), mean trace len 2.78, but trace step accuracy ~chance (11.8%) and prefix exact 0.6%.
- **Overfit diagnostic:** `looped_adaptive` on a 128-word mixed subset (L counts 4/8/16/100), batch 64, 300 epochs → train loss `2.60 → 2.06 (ep30) → 2.02 (ep60) → 1.63 (ep90) → 1.10 (ep120) → 0.54 (ep150) → 0.30 (ep180) → 0.08 (ep210) → 0.022 (ep300)`; adaptive train accuracy **100%**; fixed-t train accuracy `t=1 18.8%, t=2 47.7%, t=3 73.4%, t=4 94.5%, t=8 60.9%`. This showed the code/loss/eval are learnable and that 30 epochs was severe under-training, not a bug.
- **Calibration runs (recorded in `calibration/calibration_summary.json`):** `looped_adaptive_aux` 200 epochs → 100% IID, 48.8% OOD_MID (L5 78.4%, L6 19.2%), 11.7% OOD_LONG (metric-for-metric identical to the final run's `looped_adaptive_aux`, confirming CPU determinism); `looped_adaptive` 150 epochs still 9.8% IID (final loss 2.075); `cot_l2` 100 epochs mid-learning (IID final 20.9%, step acc 50.1%, loss 0.874).
- **Final schedule chosen:** **200 direct epochs** (4800 steps; 5.3–6.7× the initial example budget) for all direct conditions and **250 CoT epochs** (9000 steps) for `cot_l2`, with every other hyperparameter and the seed unchanged. This is a post-hoc calibration on the same seed, so the final run is exploratory/descriptive, not a pre-registered test. Calibration artifacts are preserved for transparency.

## 4. Headline results (final calibrated run, single seed 20261226)

Chance = 1/8 = 12.5% (8 ELEM outputs).

| Condition | Headline | Params | Epochs | Train s | Eval s | IID | IID macro-by-L | OOD_MID | OOD_LONG | Final train loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_adaptive` | t=L (adaptive) | 35,264 | 200 | 46.4 | 0.4 | 21.8% | 21.9% | 13.7% | 12.7% | 1.3915 |
| **`looped_adaptive_aux`** | **t=L (adaptive)** | 35,264 | 200 | 58.6 | 0.4 | **100.0%** | **100.0%** | **48.8%** | 11.7% | 0.0001 (final CE 0.0000, aux CE 0.0001) |
| `looped_r8` | t=8 | 35,264 | 200 | 71.5 | 1.2 | 11.0% | 14.2% | 12.7% | 12.9% | 2.0788 |
| `std_c_r8` | t=8 | 269,568 | 200 | 86.8 | 1.2 | 21.2% | 20.5% | 16.5% | 13.3% | 1.3849 |
| `cot_l2` (T=8) | CoT budget T=8 | 68,736 | 250 | 67.5 | 0.7 | 86.6% | n/a | 15.3% | 12.9% | 0.0227 |
| `cot_l2` (T=16) | CoT budget T=16 | 68,736 | 250 | 67.5 | 0.7 | 86.6% | n/a | 15.3% | 12.9% | 0.0227 |

**Headline reading:** only `looped_adaptive_aux` clearly learns the task: **100% IID** (all 1500 held-out words, including 1208 unseen L=4 words), **48.8% OOD_MID** (78.4% at L=5, 19.2% at L=6), and chance-level **11.7% OOD_LONG**. `looped_adaptive` and `std_c_r8` are only modestly above chance on IID (~21–22%) and near chance on OOD; `looped_r8` collapsed to a constant predictor (`ELEM(3)` for all 4500 eval examples). `cot_l2` is strong on IID trace tokens and on L=4 final answers (99.6%) but fails OOD and has a short-L final-answer anomaly (below).

### Accuracy by L (headline)

IID test n by L: L1=4, L2=32, L3=256, L4=1208. OOD_MID: L5=750, L6=750. OOD_LONG: L7=750, L8=750.

| Condition | Split | L=1 | L=2 | L=3 | L=4 | L=5 | L=6 | L=7 | L=8 | Overall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_adaptive` | iid | 25.0% | 18.8% | 21.9% | 21.9% | n/a | n/a | n/a | n/a | 21.8% |
| `looped_adaptive` | ood_mid | n/a | n/a | n/a | n/a | 14.9% | 12.4% | n/a | n/a | 13.7% |
| `looped_adaptive` | ood_long | n/a | n/a | n/a | n/a | n/a | n/a | 12.3% | 13.1% | 12.7% |
| **`looped_adaptive_aux`** | **iid** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | n/a | n/a | n/a | n/a | **100.0%** |
| **`looped_adaptive_aux`** | **ood_mid** | n/a | n/a | n/a | n/a | **78.4%** | **19.2%** | n/a | n/a | **48.8%** |
| **`looped_adaptive_aux`** | **ood_long** | n/a | n/a | n/a | n/a | n/a | n/a | **11.7%** | **11.6%** | **11.7%** |
| `looped_r8` | all three | 25.0% | 9.4% | 11.7% | 10.8% | 12.7% | 12.7% | 13.2% | 12.7% | 11.0 / 12.7 / 12.9% |
| `std_c_r8` | iid | 25.0% | 12.5% | 23.8% | 20.9% | n/a | n/a | n/a | n/a | 21.2% |
| `std_c_r8` | ood_mid | n/a | n/a | n/a | n/a | 18.1% | 14.8% | n/a | n/a | 16.5% |
| `std_c_r8` | ood_long | n/a | n/a | n/a | n/a | n/a | n/a | 14.1% | 12.4% | 13.3% |
| `cot_l2` T=8/T=16 | iid | 0.0% | 40.6% | 32.4% | 99.6% | n/a | n/a | n/a | n/a | 86.6% |
| `cot_l2` T=8/T=16 | ood_mid | n/a | n/a | n/a | n/a | 16.3% | 14.3% | n/a | n/a | 15.3% |
| `cot_l2` T=8/T=16 | ood_long | n/a | n/a | n/a | n/a | n/a | n/a | 12.9% | 12.9% | 12.9% |

(`looped_r8`: IID histogram = all 1500 predictions `ELEM(3)`; counts by L: L1 1/4=25%, L2 3/32=9.4%, L3 30/256=11.7%, L4 130/1208=10.8% — a constant-output collapse, not a learned rule. Probability of matching `ELEM(3)` is ~1/8 for random products. `looped_adaptive` prediction histogram on IID is biased `[47,0,11,680,395,204,3,160]` for elements 0..7 (45% predict element 3), and `std_c_r8` never predicts elements 1 or 5 — both are partial/biased fits, not clean algorithms.)

## 5. Early-exit / fixed-t sweep and adaptive loop-state readout

### Fixed-t sweep (`looped_r8`, `std_c_r8`; fixed t loops/blocks for every example)

| Condition | Split | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_r8` | iid | 11.0% | 11.0% | 11.0% | 11.0% | 11.0% | 11.0% | 11.0% | 11.0% |
| `looped_r8` | ood_mid | 12.7% | 12.7% | 12.7% | 12.7% | 12.7% | 12.7% | 12.7% | 12.7% |
| `looped_r8` | ood_long | 12.9% | 12.9% | 12.9% | 12.9% | 12.9% | 12.9% | 12.9% | 12.9% |
| `std_c_r8` | iid | 13.1% | 15.3% | 15.7% | 16.9% | 19.3% | 19.9% | 21.1% | 21.2% |
| `std_c_r8` | ood_mid | 13.5% | 14.8% | 14.8% | 14.5% | 14.1% | 14.1% | 15.6% | 16.5% |
| `std_c_r8` | ood_long | 12.5% | 11.9% | 12.1% | 11.7% | 12.8% | 12.1% | 12.5% | 13.3% |

(`looped_r8` is constant across t, consistent with constant-output collapse. `std_c_r8` improves gradually with depth on IID to 21.2% at t=8, but stays near chance on OOD.)

### Adaptive loop-state readout (logit lens after loop t; rows with L≥t; accuracy vs true intermediate `x_t`)

| Condition | Split | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_adaptive` | iid | 16.9% | 11.9% | 15.0% | 21.9% | n/a | n/a | n/a | n/a |
| `looped_adaptive` | ood_mid | 12.5% | 10.2% | 12.3% | 13.5% | 12.9% | 12.4% | n/a | n/a |
| `looped_adaptive` | ood_long | 14.5% | 10.1% | 12.7% | 12.1% | 13.0% | 12.0% | 11.7% | 13.1% |
| **`looped_adaptive_aux`** | **iid** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | n/a | n/a | n/a | n/a |
| **`looped_adaptive_aux`** | **ood_mid** | **100.0%** | **100.0%** | **100.0%** | 75.2% | 61.1% | 19.2% | n/a | n/a |
| **`looped_adaptive_aux`** | **ood_long** | **100.0%** | **100.0%** | 75.1% | 43.2% | 30.1% | 15.9% | 12.5% | 11.6% |

`n` (rows with L≥t, same for both adaptive conditions): IID 1500, 1496, 1464, 1208, 0, 0, 0, 0; OOD_MID 1500, 1500, 1500, 1500, 1500, 750, 0, 0; OOD_LONG 1500, 1500, 1500, 1500, 1500, 1500, 1500, 750.

- For `looped_adaptive_aux`, every loop step on IID tracks the true intermediate product exactly (100% at t=1..4, and readout at t=L equals the adaptive direct answer; asserted in eval). On OOD, steps 1–2 are 100%, step 3 drops to 75.1%, then degrades monotonically to chance by t=7–8. **Important:** the t=5 OOD_MID cell (61.1% vs `x_5`) mixes L=5 rows (`x_5 = x_L`, final acc 78.4%) and L=6 rows (`x_5` is intermediate, not final); use the by-L final table for per-L accuracy. At `t=6`, only L=6 rows remain → 19.2%, matching headline.
- `looped_adaptive` (no aux) shows no intermediate iterate structure above chance at any t, even at its final t=L (21.9% IID is only slightly above the 12.5% chance floor).

## 6. CoT results (`cot_l2`, greedy, budgets T=8 and T=16)

Protocol mirrors Phase 2: trace allowed `{ELEM(0..7), ANSWER_MARK}`; voluntary marker ends trace; if `T` trace tokens are emitted without a marker, marker is force-appended; finally one ELEM token is generated from `ELEM_IDS`. `prefix` counts an empty emitted trace as exact (Phase 2 convention); `prefix+` restricts to nonempty traces. `early` = voluntary marker with `trace_len < L-1`; `early oracle` = fraction of early rows where the oracle prefix product `x_ell` already equals `x_L` (for a random remaining generator product this is ~1/8).

| T | Split | Final acc | Mean trace len | Marker emitted | Forced marker | Early marker | Early final acc | Early oracle shortcut | Prefix exact (all) | Prefix exact (nonempty) | Full exact | Step acc (micro) | No-cache FLOPs | KV FLOPs* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | iid | 86.6% | 2.78 | 100.0% | 0.0% | 0.0% | n/a | n/a | 99.5% | 99.5% | 99.5% | 99.8% | 5.737e6 | 1.433e6 |
| 8 | ood_mid | 15.3% | 1.50 | 100.0% | 0.0% | 100.0% | 15.3% | 14.3% | 10.9% | 10.9% | 0.0% | 24.7% | 4.682e6 | 1.498e6 |
| 8 | ood_long | 12.9% | 0.45 | 99.7% | 0.3% | 99.7% | 13.0% | 13.3% | 70.2% | 9.3% | 0.0% | 11.3% | 3.880e6 | 1.636e6 |
| 16 | iid | 86.6% | 2.78 | 100.0% | 0.0% | 0.0% | n/a | n/a | 99.5% | 99.5% | 99.5% | 99.8% | 5.737e6 | 1.433e6 |
| 16 | ood_mid | 15.3% | 1.50 | 100.0% | 0.0% | 100.0% | 15.3% | 14.3% | 10.9% | 10.9% | 0.0% | 24.7% | 4.682e6 | 1.498e6 |
| 16 | ood_long | 12.9% | 0.45 | 100.0% | 0.0% | 99.7% | 13.0% | 13.3% | 70.2% | 9.3% | 0.0% | 11.2% | 3.902e6 | 1.636e6 |

*KV FLOPs are analytic hypotheticals (phase2.core.costs convention), not implemented runtime; no-cache counts actual sequential no-KV forwards. CoT no-cache FLOPs are *lower* on OOD because the model exits early with a marker, not because it solves OOD.

### By L (T=8; T=16 identical on IID and nearly identical on OOD_LONG)

| Split | L | n | Final acc | Mean trace len | Marker emitted | Prefix exact | Full exact | Step acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iid | 1 | 4 | 0.0% | 0.25 | 100.0% | 75.0% | 75.0% | 0.0% (one row emitted 1 wrong trace token; 3 rows had empty traces and no steps) |
| iid | 2 | 32 | 40.6% | 1.00 | 100.0% | 100.0% | 100.0% | 100.0% |
| iid | 3 | 256 | 32.4% | 2.00 | 100.0% | 99.6% | 99.6% | 99.8% |
| iid | 4 | 1208 | 99.6% | 3.00 | 100.0% | 99.6% | 99.6% | 99.9% |
| ood_mid | 5 | 750 | 16.3% | 2.00 | 100.0% | 7.9% | 0.0% | 30.2% |
| ood_mid | 6 | 750 | 14.3% | 1.00 | 100.0% | 13.9% | 0.0% | 13.9% |
| ood_long | 7 | 750 | 12.9% | 0.09 | 100.0% | 93.1% | 0.0% | 22.4% |
| ood_long | 8 | 750 | 12.9% | 0.81 | 99.5% | 47.3% | 0.0% | 10.1% |

**Reading CoT:**
- **IID trace is essentially solved:** prefix/full exact 99.5% overall (99.6–100% for L=2–4), step micro-accuracy 99.8%, mean trace length 2.78 = mean `L-1` on the IID test set (2.779); marker emitted voluntarily 100%, never forced on IID.
- **IID final-answer anomaly (short L):** overall IID final is 86.6%, but by L it is `L1 0/4`, `L2 40.6%`, `L3 32.4%`, `L4 99.6%` — even though the trace tokens for L2/L3 are ~100% correct. On the **train** split the same model gets final accuracy L1 100%, L2 100%, L3 89.5%, L4 100% (all with trace exact 100%). So the final-after-marker readout generalizes to unseen words at the dominant L=4 (2708 train words; 1208 unseen test words), but at L=1–3 (only 4/32/256 train words, disjoint 4/32/256 test words) it largely fails to generalize off the training words for the final token. The trace-generation mechanism *does* generalize at all lengths. Also at context length 7 and 9 the final-after-marker call shares sequence length with truncated training samples (e.g., L4 cutoff-0 final at len 8, etc.) and trace-step calls of L4; we did not run a mechanism diagnostic (no attention/probe analysis), so this is an observed distribution/position-overlap correlate, not a proven cause.
- **OOD CoT fails with early voluntary markers:** OOD_MID mean trace len 1.50 (100% early markers; true mean L-1 = 4.5), OOD_LONG mean trace len 0.45 (99.7% early; true mean 6.5); step accuracy 24.7% / 11.3% (near chance 12.5%); full exact 0%; nonempty prefix exact 10.9% / 9.3%. `prefix exact (all)` at OOD_LONG (70.2%) is inflated by empty emitted traces counting exact; `prefix+` 9.3% is the honest number. Early-marker oracle shortcut rates (14.3% / 13.3%) are close to the ~1/8 expected by chance; final accuracy on OOD is ~chance. T=16 adds almost nothing (OOD_LONG forced rate 0.3% → 0%; final accuracy unchanged).
- **Anomaly: IID L=1 has one test example (of 4) where the model emitted a nonempty trace** (mean trace len 0.25; prefix exact 75%): for word `[6]` it emitted `ELEM(6)` before the marker, producing no correct final. On train, L=1 had trace len 0.00 (all 4 emitted marker immediately).

## 7. Costs (analytic matmul FLOPs; no-cache actual / KV-cache hypothetical*)

| Condition | Headline | Split | Mean no-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---:|---:|
| `looped_adaptive`, `looped_adaptive_aux` | t=L | iid | 1.750e6 | 1.741e6 |
| `looped_adaptive`, `looped_adaptive_aux` | t=L | ood_mid | 3.198e6 | 3.185e6 |
| `looped_adaptive`, `looped_adaptive_aux` | t=L | ood_long | 5.408e6 | 5.393e6 |
| `looped_r8`, `std_c_r8` | t=8 | iid | 3.660e6 | 3.650e6 |
| `looped_r8`, `std_c_r8` | t=8 | ood_mid | 4.619e6 | 4.607e6 |
| `looped_r8`, `std_c_r8` | t=8 | ood_long | 5.749e6 | 5.733e6 |
| `cot_l2` | T=8 | iid / ood_mid / ood_long | 5.737e6 / 4.682e6 / 3.880e6 | 1.433e6 / 1.498e6 / 1.636e6 |
| `cot_l2` | T=16 | iid / ood_mid / ood_long | 5.737e6 / 4.682e6 / 3.902e6 | 1.433e6 / 1.498e6 / 1.636e6 |

\*KV-cache numbers are optimistic analytic hypotheticals from `phase2.core.costs` (not implemented). Per-example costs are saved in each `conditions/*__s0.npz`. Adaptive direct compute scales with L (mean L=4.5 on IID, 5.5 OOD_MID, 7.5 OOD_LONG). `looped_adaptive_aux` at 100% IID costs 1.75e6 no-cache FLOPs, roughly half of fixed-R8 (3.66e6) and ~31% of `cot_l2` T=8 no-cache (5.74e6) on IID; under the hypothetical KV cache, `cot_l2` (1.43e6) is cheaper than adaptive aux (1.74e6) on IID because CoT prefills once and caches.

## 8. Runtime (final run, CPU, seconds)

| Stage | Train s | Eval s | Wall s |
|---|---:|---:|---:|
| data (build + save) | - | - | 0.1 |
| `looped_adaptive` | 46.4 | 0.4 | 47.8 |
| `looped_adaptive_aux` | 58.6 | 0.4 | 59.0 |
| `looped_r8` | 71.5 | 1.2 | 72.8 |
| `std_c_r8` | 86.8 | 1.2 | 88.0 |
| `cot_l2` | 67.5 | 0.7 | 68.3 |
| summary | - | - | 0.0 |
| **total** | | | **336.3 s (5.6 min)** |

Calibration spend: 51.4 s (initial 30/20-epoch full run) + 60.2 s (aux 200 ep) + 36.9 s (adaptive 150 ep) + 26.8 s (CoT 100 ep) + ~10 s (overfit diagnostic) + eval/setup ≈ 3.1–3.3 min → total ~8.9 min CPU. Device was CPU (`auto`: CUDA free 6.54 GiB < 8.0 GiB and GPU 74–75% utilized); 8 torch threads.

## 9. Anomalies and caveats

1. **Single seed, post-hoc calibration.** All numbers are one seed (`20261226`) after a schedule change from 30/20 epochs (all chance, preserved in `calibration/s30/`) to 200/250 epochs motivated by calibration runs on the same seed. No variance estimates, no pre-registration. Differences of a few points are noise.
2. **Data feasibility deviation.** Unique-word counts for L=1 (8) and L=2 (64) make the literal uniform-L unique split impossible; train/IID are L=4-dominated (2708/3000 and 1208/1500). IID L=1 (n=4) and L=2 (n=32) cells are tiny; the IID macro-by-L is a more balanced summary than IID micro but still weights `100%` on 4 L=1 examples equally with 1208 L=4 examples. `looped_adaptive_aux`'s 100% IID is genuine held-out-word generalization (1208 unseen L=4 words plus unseen halves of L≤3), but its L=1 cell is only 4/4.
3. **Direct-only conditions were still moving at the end of the schedule.** `looped_adaptive` and `std_c_r8` sat at chance through ~125–150 epochs, then train loss fell to ~1.39 by epoch 200 (still far from fitting train; adaptive loss dropped mostly between epochs 150 and 175). IID 21–22% is well above the 12.5% chance but far below the aux model; OOD is essentially chance. With more epochs they might learn more — this budget does **not** show they *cannot* learn. `looped_r8` collapsed to a constant class (`ELEM(3)`) and did not recover by epoch 200.
4. **Aux is training-only supervision.** `looped_adaptive_aux` inference runs t=L loops and emits one ELEM token; its 100% loop-state readout is the supervised shared readout at eval, not extra inference-time output. The gain over `looped_adaptive` is confounded with escaping the optimization plateau (aux supplies gradients at every step; direct-only was still near chance through 150 epochs).
5. **OOD is weak everywhere.** `looped_adaptive_aux` gets one-step extrapolation (L=5: 78.4%) but drops at L=6 (19.2%) and is at chance for L=7–8 (11.7%, 11.6%); readout tracks x_t at 100% for t=1–2 on OOD, 75.1% at t=3, then decays to chance by t=7–8. Since L=4→5 loses 21.6 pp already and L=5→6 collapses, "extrapolation" here is limited to one extra step; the failure at L=6/L≥7 could be positional-length or loop-index OOD (not diagnosed).
6. **CoT short-L final anomaly** (see §6): IID trace is solved (~99.5% full exact, 99.8% step acc) and L4 final is 99.6%, but IID final at L=1/2/3 is 0%/40.6%/32.4% on unseen words while train final is 100%/100%/89.5%. Do not report the 86.6% IID final for CoT without this breakdown and the trace metrics. On OOD, CoT exits early with markers (mean trace 1.50/0.45 vs true 4.5/6.5), step acc 24.7%/11.3%, full exact 0%; `prefix exact (all)` on OOD_LONG (70.2%) is mostly vacuous empty-trace matches (nonempty 9.3%). Early-exit final accuracy is not evidence of genuine chain solving; oracle prefix-shortcut rates ~13–14% are consistent with ~1/8 chance.
7. **Costs:** only analytic FLOPs; KV-cache numbers are hypothetical, not implemented. CoT OOD no-cache costs are low because of early exit (failure), not efficiency at solving.
8. **Not diagnosed:** no attention/linear-probe/mechanism analysis was run (out of scope/time box); explanations for the L5→L6 drop, constant-collapse of `looped_r8`, and CoT short-L final anomaly are observations/correlates, not established mechanisms.

## 10. Interpretation — signal: mixed / partial positive (single seed)

- **Positive (clear, for one condition):** `looped_adaptive_aux` learns algorithmic D4 word reduction on the training length range: **100% IID** on 1500 held-out words, with the latent loop readout matching every intermediate group product `x_t` at 100% for `t=1..4`. Under an explicit, training-only per-loop auxiliary readout, one shared block with adaptive loop count `t=L` genuinely composes non-commutative group elements. It also makes a **first step** of genuine length extrapolation: **78.4% at L=5** (vs chance 12.5%).
- **Mixed/weak:** extrapolation collapses at L=6 (19.2%) and is at chance for L=7–8 (11.7%); the aux advantage is confounded with optimization (adaptive-only was still at chance through epoch 150). Direct-only `looped_adaptive` and `std_c_r8` reach only ~21–22% IID and chance OOD at 200 epochs; fixed-R8 `looped_r8` collapses to a constant predictor. CoT `cot_l2` solves the written trace on IID (99.5% full exact, 99.8% step acc) and the final answer at dominant L=4 (99.6%), but fails final generalization on unseen short L (L1–3) and fails OOD with early markers (final ~13–15%, trace full exact 0%).
- **Bottom line:** this exploratory probe yields a **positive signal for auxiliary-supervised adaptive looping on IID D4 word reduction and one-step length extrapolation (L=5), and a negative/weak signal for longer OOD (L≥6), direct-only/fixed-depth baselines within budget, and CoT length generalization**. It is one seed, single dataset, tiny models, with a post-hoc calibrated schedule; treat as a promising pilot for a multi-seed follow-up, not a settled result.

## 11. Artifacts checklist (`results/phase2/stretch/`)

- `data/splits.json`, `data/split_meta.json`
- `checkpoints/{looped_adaptive, looped_adaptive_aux, looped_r8, std_c_r8, cot_l2}__s0.pt`
- `conditions/{...}__s0.json` and `conditions/{...}__s0.npz` (per-example predictions/correctness/depths/FLOPs, readout arrays, CoT trace arrays)
- `summary.json`, `summary.md` (tables reproduced/expanded above), `run.log`, `run_meta.json`, `run_timings.json`
- `calibration/s30/` (preserved initial 30/20-epoch run: summary, conditions, checkpoints, data, log) and `calibration/calibration_summary.json` (recorded calibration diagnostics)
