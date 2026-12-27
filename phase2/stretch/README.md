# Phase 2 Stretch Probe — D4 Word Reduction (exploratory, single seed)

Self-contained exploratory math probe for the Phase 2 atlas. **This is an optional single-seed pilot, not part of the official Phase 2 study and not multi-seed.** All new code lives in `phase2/stretch/`; all artifacts live in `results/phase2/stretch/`; the write-up is `phase2/STRETCH_NOTES.md`. No files outside those locations were modified.

## Files

| File | Role |
|---|---|
| `d4_word.py` | D4 group from root `src/tasks_geometry.py` (`D4_MATS`/`D4_DECOMP`) with exhaustive axiom checks, vocabulary (size 13), prompt/target encodings, deterministic word splits, direct/CoT causal samples with loss masking |
| `stretch_train.py` | Phase 2 `ModelSpec`/`build_model` reuse, loss functions (`fixed_forward_loss`, `adaptive_aux_loss`), AdamW + warmup/cosine training loop, checkpoint save/load reuse |
| `stretch_eval.py` | Direct decoding (adaptive `t=L`, fixed `t`, per-L metrics), adaptive loop-state readout (logit lens), CoT greedy decoding under trace budget `T`, trace/early-exit metrics, analytic FLOP costs |
| `run_stretch.py` | CLI runner: data → train → evaluate → checkpoints → per-condition JSON/NPZ → `summary.json`/`summary.md` → `run.log`/`run_meta.json`/`run_timings.json`; also `run_smoke()` used by tests |
| `test_stretch.py` | 13 pytest tests covering D4 algebra/oracle, prompt/target/loss alignment, data disjointness/determinism, aux targets/loss, adaptive loop mechanics/eval, CoT protocol/metrics, deterministic seeding, tiny end-to-end smoke |
| `README.md` | This file |

Related artifacts and notes: `results/phase2/stretch/` (full run + `calibration/`), `phase2/STRETCH_NOTES.md` (protocol, metrics, anomalies, interpretation).

## Task and conventions

- **Group:** 8-element dihedral group D4 imported from root `src/tasks_geometry.py` (`D4_MATS`, `D4_DECOMP`). Element `0` is the identity. `compose(a, b)` = "apply `b`, then `a`" = matrix product `M[a] @ M[b]` (`D4_DECOMP`: `g = R^k F^f`; `(ka,fa)*(kb,fb) = (ka + (-1)^fa kb mod 4, fa xor fb)`). Verified exhaustively at import/data build: closure (64 pairs), associativity (all 512 triples at element and matrix level), two-sided identity, unique inverses, `D4_DECOMP` vs `R^k F^f`, and all 64 two-letter words against `M[a] @ M[b]`.
- **Word semantics:** word `[g1, ..., gL]` means *apply g1, then g2, ..., then gL*: `x_0 = identity`, `x_t = compose(g_t, x_{t-1})`, matrix path `X_0 = I`, `X_t = M[g_t] @ X_{t-1}`; answer `x_L`. Non-commutativity matters: `[1, 4] -> 7`, `[4, 1] -> 6`.
- **Vocabulary (13):** `PAD=0, BOS=1, WORD=2, QUERY=3, ELEM_BASE=4` (tokens `4..11` = `ELEM(0)..ELEM(7)`, used both as generator symbols and as output group elements), `ANSWER_MARK=12`.
- **Prompt (len `3+L`):** `BOS WORD g1 ... gL QUERY`. **Direct target:** `[ELEM(x_L)]`. **CoT target:** `[ELEM(x_1), ..., ELEM(x_{L-1}), ANSWER_MARK, ELEM(x_L)]`.
- **Sequence limit:** `max_seq_len=48`; worst-case CoT eval context `prompt(11) + trace(16) + marker(1) = 28` for L=8, T=16 (fits with headroom).

## Data splits (deterministic seed 20261226)

The literal brief ("train L uniform in {1,2,3,4}, 3000 unique words" + "IID test 1500 unique words from L1..4 disjoint from train") is infeasible: the L≤4 universe contains only 8 words of length 1 and 64 of length 2 (`8+64+512+4096 = 4680`). Chosen feasible partition (documented in `data/split_meta.json → split_design`):

| Split | n | L histogram | Notes |
|---|---:|---|---|
| train | 3000 | `{1:4, 2:32, 3:256, 4:2708}` | all L≤3 words split 50/50 with IID; rest filled with L=4 |
| iid | 1500 | `{1:4, 2:32, 3:256, 4:1208}` | disjoint from train; 180 L=4 words unused |
| ood_mid | 1500 | `{5:750, 6:750}` | exactly balanced |
| ood_long | 1500 | `{7:750, 8:750}` | exactly balanced |

All within-split duplicates and all six pairwise overlap counts are zero. IID overall (micro) is dominated by L=4 (1208/1500); report per-L and macro-by-L accuracy alongside it. IID L=1 (`n=4`) and L=2 (`n=32`) cells are small and noisy.

## Models and conditions

All models: tiny decoder, `d_model=64`, 4 heads, `d_ff=128`, dropout 0, tie-free LM head, fixed sinusoidal positional encodings + fixed sinusoidal loop-step encodings (`loop_enc_scale=0.1`), AdamW lr 2e-3, wd 0.01, 5% linear warmup + cosine to 5% lr, clip 1.0, batch 128, seed 20261226. Calibrated schedule: **200 direct epochs / 250 CoT epochs** (initial 30/20-epoch schedule was at chance for all conditions; calibration details in `phase2/STRETCH_NOTES.md` and `results/phase2/stretch/calibration/`).

| Condition | Arch | Target / loss | Headline |
|---|---|---|---|
| `looped_adaptive` | 1 shared block (nominal `n_layers=8`), per-row `n_steps=L` | direct final ELEM CE only | `t=L` adaptive |
| `looped_adaptive_aux` | same + shared-readout aux after every loop `t=1..L` | `CE_final + 1.0 * mean_t CE_aux(t)` predicting `ELEM(x_t)` (training only) | `t=L` adaptive |
| `looped_r8` | 1 shared block, fixed 8 loops | direct final ELEM CE only | `t=8` |
| `std_c_r8` | 8 untied standard blocks | direct final ELEM CE only | `t=8` |
| `cot_l2` | 2 untied standard blocks | full-vocab CE on CoT target; truncated-prefix samples (fraction 0.5, cutoffs `{0,1,2,4}` restricted `< L-1`) with loss only on final ELEM | greedy CoT budgets `T=8, 16` |

Direct evaluation is greedy constrained argmax over ELEM tokens at the QUERY position. `looped_r8`/`std_c_r8` also get a fixed early-exit sweep `t=1..8`. Both adaptive conditions get a logit-lens loop-state readout after every loop `t=1..L` (accuracy vs true `x_t` on rows with `L>=t`). CoT decoding mirrors the Phase 2 protocol: at each trace step choose greedily from `{ELEM(0..7), ANSWER_MARK}`; a voluntary marker ends the trace; if `T` trace tokens are produced, `ANSWER_MARK` is force-appended; then one final ELEM token is chosen. Metrics: final accuracy, trace length, marker/forced rates, early-marker rate, prefix exact (all/nonempty), full exact, step accuracy micro, and early-marker oracle-shortcut rate (`x_ell == x_L` when marker comes before the true trace length).

## Commands (run from repository root)

```powershell
# Unit tests (13 tests, ~4 s)
D:\python312\python.exe -m pytest phase2/stretch/test_stretch.py -q

# Full single-seed run (~5.6 min CPU; device auto selects CPU while the shared GPU is busy)
D:\python312\python.exe -m phase2.stretch.run_stretch --out results/phase2/stretch --device auto

# Tiny end-to-end smoke run (~2 s, small dims/subset/1 epoch)
D:\python312\python.exe -m phase2.stretch.run_stretch --smoke --out C:\Users\meesa\AppData\Local\Temp\opencode\stretch_smoke

# Resume / subset / rerun
D:\python312\python.exe -m phase2.stretch.run_stretch --out results/phase2/stretch --only looped_adaptive_aux --force
```

## Outputs (`results/phase2/stretch/`)

- `data/splits.json`, `data/split_meta.json` — word splits + full metadata (hashes, L histograms, overlap counts, split feasibility design, D4 axiom report)
- `checkpoints/<condition>__s0.pt` — checkpoints (same payload format as Phase 2: `condition_id`, `model_spec`, `state_dict`, `extra`)
- `conditions/<condition>__s0.json` — raw per-condition JSON (model spec, training history, headline/by-L, loop sweep, readout, CoT metrics)
- `conditions/<condition>__s0.npz` — per-example predictions, correctness, depths, FLOPs, readout arrays, CoT trace arrays
- `summary.json`, `summary.md` — aggregate tables
- `run.log`, `run_meta.json`, `run_timings.json`
- `calibration/s30/` — preserved initial 30 direct / 20 CoT epoch run (all conditions at chance)
- `calibration/calibration_summary.json` — recorded calibration diagnostics and reasoning for the final schedule

## Tests (`test_stretch.py`, 13 tests)

D4 closure/associativity (all `8^3` triples)/identity/inverses/decomp consistency; oracle vs matrix path and apply order `[1,4]`/`[4,1]`; prompt/target alignment and direct loss masking (padding, ignore_index, final-token-only CE); CoT target alignment and truncated-sample construction; dataset sizes/histograms/uniqueness/disjointness/feasibility/determinism/save-load; trajectories and aux targets `x_t`; `adaptive_aux_loss` vs manual stepwise computation (and `lambda=0`/`lambda=2` linearity); adaptive per-row `n_steps` equivalence to individual forwards, `evaluate_direct` adaptive/fixed correctness, readout-at-`t=L` equals direct eval; direct metrics macro/by-L; CoT forced/voluntary-marker decoding and cost protocol with fake logits; CoT output metrics (prefix/full/early/oracle shortcut); deterministic seeding/init/training; tiny end-to-end smoke artifact validation.
