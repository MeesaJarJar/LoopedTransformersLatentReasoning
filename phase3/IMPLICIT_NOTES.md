# Phase 3 Implicit-Depth Pilot Notes — Target-Stop Pointer Chasing ("follow until target, report step count")

> **Revision note (independent audit corrections; no numbers changed, no retraining):**
> - The learned-halting objective is a **simplified PonderNet-style** mixture CE + β·E[t] scheme (`λ_T=1`, zero-bias hazard head, no per-loop reconstruction loss / KL prior / explicit exploration). It is **not** canonical PonderNet; the failure observed here does not show that canonical PonderNet fails.
> - **Stale log lines:** the early `[result]` lines in `results/phase3/implicit/run.log` precede the evaluation 0-based/1-based index fix. They are marked stale in `run.log` (top warning + `[STALE pre-fix]`), and the **authoritative values are the `[reeval]` lines and `conditions/*.json`, `summary.json`, `summary.md`, CSVs**. `run.log` preserves the original train-time lines for traceability.
> - Actual hard-halt fraction at `t*=1` is **98.45% for `looped_halt_b0`** (1,969/2,000; 31 at `t*=2`) and **100% for β≥0.02** (2,000/2,000; per-K 97.3–100% for b0, 100% for β≥0.02); the headline 20%/80% exact/early figures classify those `t*=1` halts by K=1 vs K>1.
> - `oracleK` is 100% **time-feature confounded** (harness/readout sanity check only, not a meaningful pointer-chasing upper bound); no `oracleK_no_time_feature` ablation was run.
> - BCE/fixed12 failures are scoped to this pilot setup (single seed, 6k train, 40 epochs, 41.5k params, CPU, K∈{1..5} only, no std_c_r12/CoT baselines). Informal overfit checks are unverified, unsaved diagnostics.

**Command (from repo root):**
`D:\python312\python.exe -m phase3.implicit.run_pilot --output-dir results/phase3/implicit --train-size 6000 --eval-size 2000 --epochs 40 --batch-size 128 --lr 2e-3 --t-max 12 --device auto --log-every 5`

**Artifacts:** `results/phase3/implicit/` — `data/` (`split_meta.json`, `table_pools.npz`, `train.npz`, `iid.npz`), `conditions/*.json` + `*_per_example.npz`, `checkpoints/*.pt`, `summary.json`, `summary.md`, `metrics.csv`, `by_k.csv`, `halt_timing.csv`, `training_curves.csv`, `run_meta.json`, `run_timings.json`, `run.log`.  
**Device:** `auto` → **CPU** (`CUDA free memory 4.78 GiB < threshold 8.00 GiB; using CPU`; CUDA util 37%, RTX 4070; CPU policy same as Phase 2: free ≥ 8 GiB, util ≤ 10%, tiny speed check).  
**Wall time:** **446.0 s = 7.43 min** pilot (training + initial eval; re-evaluation from checkpoints after the eval off-by-one fix took 0.9 s). CPU per-condition train time 59–79 s (halting/fixed12), 23.6 s (oracleK).  
**Tests:** `D:\python312\python.exe -m pytest phase3/implicit/tests -q` → **8 passed** (3.2 s).  
**Scope:** Only `phase3/implicit/`, `results/phase3/implicit/`, and this note were written. No Phase 2/core/tests/configs/README or other-agent folders touched. No git commit, no installs.

---

## 0. Mandatory feasibility deviation: K ∈ {1..5}, not {1..8}

The requested protocol says m=6 values and `K ∈ {1..8}`, target `g = f^K(s)`, with `g NOT in {s, f(s), …, f^{K-1}(s)}` so that K is the unique first hitting time. **This is mathematically impossible for K ≥ 6 with m=6:**

- Unique first hitting at step K requires the K+1 states `s, f(s), …, f^K(s)` to be pairwise distinct (all previous K states plus g).
- With only 6 values, at most 6 distinct states exist, so `K+1 ≤ 6` ⇒ **K ≤ 5**.
- Equivalently, the distinct orbit prefix `orbit_until_repeat(f, s)` has length `r ≤ 6`; a valid unique-first-hit K must satisfy `K < r`, hence `K ≤ 5`. For K=6, `x_0..x_5` already use all 6 values, so `x_6` must repeat an earlier state, contradicting `g ∉ {x_0..x_5}`.

**Resolution used:** maximal feasible balanced range **K ∈ {1,2,3,4,5}**, answer tokens **COUNT_1..COUNT_5**, vocabulary size **53** (not 51/56), no unseen count tokens. The deviation is recorded in `data/split_meta.json`, `summary.json/.md`, `run_meta.json`, `run.log`, and asserted by tests (`build_example(..., k=6)` raises; every sampled orbit has `len(orbit_until_repeat) ≤ 6`). There is **no length/k OOD**; OOD here is only unseen tables and unseen prompts. A true K=1..8 version would need m≥9 or a different target-stop definition (e.g. allowing revisits, which loses unique first-hit semantics).

---

## 1. Protocol

### Data
- Task: m=6 values, 46,656 random function tables `f: {0..5}→{0..5}` (table_id = base-6 encoding of `f(0..5)`).
- Prompt (fixed length **13**, no k / STEP / STEPS):
  `BOS TABLE EDGE(0,f(0)) … EDGE(5,f(5)) START VALUE(s) TARGET VALUE(g) QUERY`
  Positions: BOS 0, TABLE 1, EDGE 2..7, START 8, VALUE(s) 9, TARGET 10, VALUE(g) 11, QUERY 12 (readout at QUERY).
- Vocabulary 53: `PAD=0, BOS=1, TABLE=2, START=3, TARGET=4, QUERY=5`, `VALUE(v)=6+v` (6..11), `EDGE(i,v)=12+6i+v` (12..47), `COUNT_k=48+(k−1)` (48..52, k=1..5).
- Table-disjoint split: all 46,656 table IDs deterministically shuffled (seed 20261226+9001) and partitioned 80/20 → **train pool 37,325 / eval pool 9,331**, intersection 0, union 46,656. Train prompts sampled only from train-pool tables; eval prompts only from eval-pool tables.
- Sampling: K schedule balanced then shuffled; rejection sampling on `(table_id, start)` until `K < len(orbit_until_repeat)`; `g = orbit[K]`; unique prompt key `(table_id,start,target)` enforced globally; every example checked `first_hit_time(f,s,g)==K` and all orbit states distinct.
- Sizes: **train 6,000** (pilot size; 1,200 per K), **held-out IID eval 2,000** (400 per K); K ∈ {1..5} exactly balanced. Unique tables train 5,141 / eval 1,645; unique prompt keys 6,000 / 2,000; train↔eval prompt-key overlap 0 and table overlap 0; rejection draws train 116,090 / eval 42,788.
- No k/length OOD splits; only unseen tables/prompts.

### Models (all 41,542 parameters; looped variant uses one shared block)
- Conventions from Phase 2: `d_model=64`, 4 heads, `d_ff=128`, dropout 0, pre-LN causal block, tie-free readout, fixed sinusoidal positional encodings (no learned positions), fixed sinusoidal loop-step encodings added before each block with **`loop_enc_scale=0.1`**, `max_seq_len=16`, `T_max=12`.
- **Readout:** at QUERY position after shared `ln_f`, hidden `h`; add a fixed sinusoidal **readout time feature** for the 1-based loop step `t` (also scaled by 0.1), then a 2-layer GELU MLP (`64→64→5`) produces COUNT logits. Halting head is a linear logit on the same time-featured vector. The loop time feature is what allows the model to output `t` as COUNT_t.
- Same seed (`20261226`) and same per-epoch data order for every condition; `set_seed(seed)` before model construction so all looped conditions share identical initial weights.
- Training: AdamW, lr 2e-3, weight decay 0.01, 5% linear warmup + cosine to 5% of lr, grad clip 1.0, batch 128, **40 epochs**, 6,000 train examples.

### Conditions
1. **`looped_halt_b0`, `b0.02`, `b0.05`, `b0.1`** (**simplified PonderNet-style** learned halting, β ∈ {0, 0.02, 0.05, 0.1}; not canonical PonderNet):
   - Run T=12 loops, get answer logits `a_t` (B,12,5) and halt logits at t=1..12. Hazards `λ_t=sigmoid(halt_logit_t)` for t=1..11, **`λ_12=1`**. Halt pmf `p_t = λ_t ∏_{s<t}(1−λ_s)`, t=1..12. Mixture answer `q = Σ_t p_t softmax(a_t)`.
   - Loss = **CE(q, COUNT_K) + β·E[t]** with t=1..12 (1-based; note E[t] ∈ [1,12], so β>0 favors halting at 1). No per-loop answer supervision, no per-loop reconstruction loss, no KL prior, no explicit exploration term. Zero-bias hazard head (zero-init linear + small random hidden) gives initial λ≈0.5; both initialization and β·E[t] favor early halting.
   - Inference hard halt: first t where cumulative halt mass ≥ **0.5** (fallback T=12, unreachable mathematically since λ_12=1); answer = argmax `a_t` at halted loop. Mixture prediction = argmax q over all 12 loops (always runs all 12 loops). Threshold sensitivity reported at 0.3/0.5/0.7.
2. **`looped_halt_bce`** (supervised-halting upper-bound analogue):
   - Exact definition chosen: hazard BCE target 1 at `t=K`, 0 at all other `t∈{1..12}`; mean BCE over all 12 steps + CE of answer logits at **loop t=K** against COUNT_K. No β/E[t] term, no mixture.
   - Inference: first loop with marginal hazard `λ_t ≥ 0.5`; fallback T=12; answer = argmax answer logits at halted loop. (Note K≤5 so target-1 hazards exist only at loops 1..5; the model must suppress hazards at all other loops.)
3. **`oracleK`** (oracle depth / readout **sanity check**; NOT learned halting and **NOT a meaningful pointer-chasing upper bound** — time-feature confounded):
   - Each example runs exactly K loops (`forward_per_row` per-row loop counts); readout at the final loop K **with readout time feature t=K**; CE against COUNT_K at loop K only. Inference at per-example K; cost loops = K (mean 3.0 on balanced eval). Because the readout time feature directly encodes t=K, the count head can map t→COUNT_K without reading the prompt; 100% therefore only checks the loop schedule/readout harness. No `oracleK_no_time_feature` ablation was run.
4. **`fixed12`** (direct hard baseline):
   - Every example runs all 12 loops; single readout at final loop t=12 (time feature constant t=12 across examples, so it carries no per-example information); CE against COUNT_K.
5. **Not run:** `std_c_r12` (optional untied standard baseline; skipped to stay inside pilot CPU time box), CoT value-trace baseline (optional; skipped per task guidance), `oracleK_no_time_feature` (not requested; see caveat).

---

## 2. Results

### Headline (held-out IID eval, 2,000 examples, balanced K=1..5; chance = 20.0%)

| Condition | β | Acc (hard) | Mixture acc | Halt exact | Early (<K) | Late (>K) | MAE t*−K | Mean t* | P(t*=1) | Halt pmf entropy (nats) | Expected t | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_halt_b0` | 0 | **28.1%** | **28.2%** | 20.1% | 79.8% | 0.1% | 1.99 | 1.02 | **98.45%** (1,969/2,000) | 0.858 | 1.46 | 72.3 |
| `looped_halt_b0.02` | 0.02 | 29.5% | 29.5% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 | **100.0%** | 0.031 | 1.01 | 79.3 |
| `looped_halt_b0.05` | 0.05 | 27.7% | 27.7% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 | **100.0%** | 0.008 | 1.00 | 71.6 |
| `looped_halt_b0.1` | 0.1 | 27.4% | 27.4% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 | **100.0%** | 0.009 | 1.00 | 67.9 |
| `looped_halt_bce` | — | 21.9% | — | 0.0% | 0.0% | 100.0% | 9.00 | 12.00 | 0.0% (fallback T=12) | — (hazard binary entropy 0.202) | — | 70.8 |
| `oracleK` | — | **100.0%** (time-feature confounded; sanity check) | — | — | — | — | — | — | — | — | — | 23.6 |
| `fixed12` | — | 20.0% | — | — | — | — | — | — | — | — | — | 59.0 |

All conditions: 41,542 parameters. **Halting fraction at t*=1:** `b0` 1,969/2,000 = **98.45%** (remaining 31 at t*=2, per-K t*=1 fraction 97.3–100%); β≥0.02 all 2,000/2,000 = **100%** at t*=1. The 20.0–20.1% exact and 79.8–80.0% early rates are the K=1 vs K>1 classification of these t*=1 halts, not a separate ~80% halting-at-1 rate. `looped_halt_bce` mean hazard at K = 0.228 vs non-K = 0.072; fallback T=12 rate 100%. `oracleK` 100% is a time-feature-confounded harness/readout sanity check, not evidence of pointer chasing. `fixed12` train loss 1.60945 ≈ ln 5 and eval predictions are **constant COUNT_2** on every example (so 100% on K=2, 0% on other K; overall 20.0% chance).

### Accuracy by K (%)

| Condition | K=1 | K=2 | K=3 | K=4 | K=5 |
|---|---:|---:|---:|---:|---:|
| `looped_halt_b0` hard | 52.5 | 0.0 | 18.2 | 0.0 | 69.5 |
| `looped_halt_b0` mixture | 55.5 | 0.0 | 13.2 | 0.0 | 72.5 |
| `looped_halt_b0.02` | 46.8 | 5.8 | 2.0 | 0.8 | 92.5 |
| `looped_halt_b0.05` | 54.0 | 0.0 | 0.0 | 3.0 | 81.5 |
| `looped_halt_b0.1` | 44.8 | 0.0 | 6.5 | 4.2 | 81.5 |
| `looped_halt_bce` | 0.0 | 0.0 | 0.0 | 20.8 | 89.0 |
| `oracleK` | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| `fixed12` | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |

### Halting timing by K (simplified PonderNet-style hard halt, threshold 0.5): mean t* / exact / early / late / MAE

| Condition | K=1 | K=2 | K=3 | K=4 | K=5 |
|---|---|---|---|---|---|
| `b0` | 1.01 / 99% / 0% / 1% / 0.01 | 1.01 / 1% / 99% / 0% / 0.99 | 1.01 / 0% / 100% / 0% / 1.99 | 1.02 / 0% / 100% / 0% / 2.98 | 1.03 / 0% / 100% / 0% / 3.97 |
| `b0.02` | 1.00 / 100% / 0% / 0% / 0.00 | 1.00 / 0% / 100% / 0% / 1.00 | 1.00 / 0% / 100% / 0% / 2.00 | 1.00 / 0% / 100% / 0% / 3.00 | 1.00 / 0% / 100% / 0% / 4.00 |
| `b0.05` | 1.00 / 100% / 0% / 0% / 0.00 | 1.00 / 0% / 100% / 0% / 1.00 | 1.00 / 0% / 100% / 0% / 2.00 | 1.00 / 0% / 100% / 0% / 3.00 | 1.00 / 0% / 100% / 0% / 4.00 |
| `b0.1` | 1.00 / 100% / 0% / 0% / 0.00 | 1.00 / 0% / 100% / 0% / 1.00 | 1.00 / 0% / 100% / 0% / 2.00 | 1.00 / 0% / 100% / 0% / 3.00 | 1.00 / 0% / 100% / 0% / 4.00 |

Threshold sensitivity (simplified PonderNet-style): only `b0` at threshold 0.7 moves off t=1 at all (mean t*=1.43, exact 21.1%, early 73.3%, late 5.7%, MAE 1.69, acc 29.0%); at 0.3/0.5 all conditions halt at t*=1.00–1.02 (b0: 98.45% at exactly t*=1; others 100% at t*=1). Full table in `halt_timing.csv`.

### Runtime / cost

| Condition | Train s | Eval s | Final train loss | Mean realized loops (hard) | Mean hard block FLOPs |
|---|---:|---:|---:|---:|---:|
| `looped_halt_b0` | 72.3 | 0.13 | 1.5222 (CE) | 1.02 | 9.09e5 |
| `looped_halt_b0.02` | 79.3 | 0.12 | 1.5277 | 1.00 | 8.95e5 |
| `looped_halt_b0.05` | 71.6 | 0.12 | 1.5838 | 1.00 | 8.95e5 |
| `looped_halt_b0.1` | 67.9 | 0.12 | 1.6237 | 1.00 | 8.95e5 |
| `looped_halt_bce` | 70.8 | 0.14 | 0.1987 (BCE+CE) | 12.00 | 1.074e7 |
| `oracleK` | 23.6 | 0.04 | ~0.00003 | 3.00 | 2.686e6 |
| `fixed12` | 59.0 | 0.11 | 1.6094 | 12.00 | 1.074e7 |

Block FLOPs/loop (seq 13, d=64, d_ff=128, matmuls only) = 895,232. Halting models compute readout at every loop during training; hard inference costs ~1 loop because 98.45–100% halt at t*=1 (mean 1.00–1.02 loops; a consequence of failed stopping, not efficiency success). Mixture inference always uses all 12 loops.

---

## 3. Problems encountered

1. **Protocol infeasibility (K≥6 impossible with m=6 under unique first-hit).** Resolved with K=1..5 and documented; this is the main deviation from the requested spec.
2. **Evaluation off-by-one caught and fixed.** Initial eval compared 0-based argmax count indices (0..4) directly to K values (1..5), understating all count accuracies (e.g. oracleK reported 0.0%, looped_halt_b0 14.5%). Fixed in `train.py` so predictions are 1-based COUNT values; **all condition metrics/per-example files/summary were recomputed from the saved checkpoints** without retraining. Added regression tests with dummy one-hot models (`test_eval_prediction_alignment_uses_one_based_count_labels`). `run.log` records the note and recomputed lines.
3. **Learned halting collapses to t=1.** `b0`: **1,969/2,000 = 98.45%** halt at exactly `t*=1` (remaining 31 at `t*=2`; per-K fraction at `t*=1` is 97.3–100%); β≥0.02: **2,000/2,000 = 100%** halt at `t*=1` (entropy ≤0.031, E[t]≈1.0). Once `p_1≈1`, later loops get almost no mixture gradient and the model does not explore later halting times. The objective is a **simplified PonderNet-style** mixture CE + β·E[t] scheme (`λ_T=1`, zero-bias hazard head, no per-loop reconstruction loss, KL prior, or explicit exploration); zero-bias initialization (initial λ≈0.5) and 1-based β·E[t] (minimum at t=1) both favor early halting. This is a failure of this pilot setup, **not** evidence that canonical PonderNet fails, and not an inference bug.
4. **Partial answer accuracy is driven by shortcuts, not target-hit timing.** `looped_halt` reaches 27–30% overall vs 20% chance, but almost entirely from K=1 (45–54%) and K=5 (70–93%), with K=2/K=4 accuracy near zero. Predictions are heavily concentrated on counts **1 and 5** (not simply odd counts): hard prediction supports are `b0` {1,2,3,5} (mixture {1,3,5}), `b0.02` {1,2,3,4,5} (K=2 5.8%, K=3 2.0%, K=4 0.8%), `b0.05` {1,4,5}, `b0.1` {1,3,4,5}. `b0` mixture accuracy (28.2%) ≈ hard (28.1%). Because 98.45–100% of hard halts are at `t*=1`, the 20.0–20.1% exact / 79.8–80.0% early rates are simply the K=1 vs K>1 classification of `t*=1` halts; the halting timing is not aligned with K except when K=1.
5. **Supervised-halting BCE also fails to fire in this pilot setup.** Train BCE plateaus at 0.199; on eval mean λ at K=0.228 vs non-K 0.072 (some ranking signal) but max hazard <0.5 everywhere → 100% fallback to T=12, exact 0%, late 100%, answer head only predicts counts 4/5 (21.9%≈chance). Thus even direct hazard supervision at this budget/setup did not calibrate a threshold halt; this is budget/setup-specific and not a general claim about BCE halting.
6. **`fixed12` collapses to a constant class in this pilot setup.** Train loss stays ≈ln 5 (1.6094) and eval predicts COUNT_2 for all 2,000 examples. A quick informal optimization check (64 train examples, 300 epochs) gave 53.1% train accuracy for fixed12 and 89.1% answer accuracy / 25% halt-exact for `looped_halt` β=0; these checks are **unverified/informal, single-seed, and not saved artifacts**, and only suggest the code/labels can fit tiny data. They do **not** establish representational capability or impossibility; the full-data 40-epoch fixed12 collapse may reflect optimization failure, and any negative claim is scoped to this pilot budget.
7. **`oracleK` 100% is time-feature confounded, not a pointer-chasing upper bound.** Because readout adds the loop time feature t and runs exactly K loops, the answer head can map `t=K→COUNT_K` directly and ignore the prompt; it reaches 100% (train CE→3e-5) and serves only as a **harness/readout sanity check** for loop scheduling and count-head wiring. It is **not** evidence of pointer chasing or of identifying target-hit time. No `oracleK_no_time_feature` ablation was run; that would be the meaningful next control.
8. **Pilot scope / budget caveats.** Single seed (20261226), 6,000 train examples, 40 epochs, 41,542 parameters, CPU execution (auto policy), K∈{1..5} only (no length/k OOD), and no `std_c_r12` or CoT baselines. Runtime 7.4 min fits the 8–10 min box; this is a pilot, not a mastery or generality claim. BCE/fixed12 failures and the halting failure are scoped to this setup; informal overfit diagnostics are unverified and unsaved.

---

## 4. Interpretation / verdict

**Does learned halting without k show anything?** **No meaningful learned stopping in this pilot — negative/mixed result scoped to this setup.** The **simplified PonderNet-style** halting head does not learn to identify the target-hit time at this budget: across β ∈ {0, 0.02, 0.05, 0.1} it halts at `t*=1` on **98.45% of eval examples for β=0** (1,969/2,000; remaining 31 at `t*=2`) and **100% for β≥0.02** (2,000/2,000; per-K 97.3–100% and 100% respectively). The headline exact rates (20.0–20.1%) and early rates (79.8–80.0%) are the K=1 vs K>1 classification of those `t*=1` halts (mean |t*−K| ≈ 2.0 = "always halt at 1" MAE since mean K=3), not a separate 80% early-halt rate. Increasing β only accelerates collapse to `t*=1` (entropy 0.858 → 0.008). This is a **simplified PonderNet-style** scheme (mixture CE + β·E[t] with λ_T=1, zero-bias hazard head, no per-loop reconstruction loss/KL prior); β·E[t] and initialization favor halting early, so this empirical failure **does not show canonical PonderNet fails**. Accuracy is modestly above chance (27–30% vs 20%) and mixtures do not beat hard halting, but per-K breakdown shows predictions concentrated on counts 1 and 5 with K=2/K=4 near zero — partial prompt/topology shortcut signal, not a correct stop-and-count mechanism. The supervised-hazard BCE variant also fails to produce a timed halt in this setup (fallback T=12 100%, λ at K only 0.23). `oracleK` 100% is **time-feature confounded** (harness/readout sanity check only; no `oracleK_no_time_feature` ablation); `fixed12` collapses to constant COUNT_2 (20%). Thus **this pilot provides no evidence that learned halting without k solves implicit-depth target-stop counting at this setup** (single seed, 6k train, 40 epochs, 41.5k params, CPU, K∈{1..5} only, no std_c_r12/CoT baselines); BCE/fixed12 failures are budget/setup-specific, informal overfit checks are unverified and unsaved, and no representational impossibility is implied. The pilot documents concrete failure modes (β·E[t]/init early collapse, no exploration of later loops, weak hazard calibration, fixed-depth optimization plateau) and a clean tested harness for follow-up.

### Suggested follow-up (not run)
- Test canonical PonderNet-style ingredients: per-loop reconstruction/answer loss and/or KL prior, remove/anneal β or penalize t−1 / delay cost; initialize hazard late (negative bias) or add hazard entropy/exploration; calibrate/sweep the halt threshold. Add per-loop answer supervision or auxiliary readouts so later loops receive gradient.
- Add `oracleK_no_time_feature` (loops=K, readout without loop feature) to test whether hidden state at K carries the count/target-hit signal without trivial time leakage.
- Consider m≥9 (or relaxed target semantics) if K up to 8 is scientifically required; with m=6 only K≤5 is well-defined for unique first hit.
- Multi-seed and longer/curriculum training for `fixed12`; add `std_c_r12` and CoT value-trace baseline.

### Test coverage (`phase3/implicit/tests/test_implicit.py`, 8 passed)
- Vocab/prompt encoding: exact length 13, fixed positions, TARGET marker, no STEP/k token, decode round-trip, count-token IDs.
- Unique-first-hit generation: sampled examples verified `first_hit_time==K`, target absent from previous states, all orbit states distinct; K=6 rejected; max orbit prefix ≤6 proof check; balanced K histograms.
- Table-disjoint split: pools partition all 46,656 deterministically, train/eval pools and used tables disjoint, prompt keys unique and zero overlap, save/load round-trip and metadata.
- Halting pmf/inference: pmf sums to 1, λ_T=1, expected steps/entropy bounds, deterministic halt, threshold crossing and fallback, T=1 edge, simplified PonderNet-style mixture loss = CE + βE[t], gradients.
- Halting BCE loss/manual check, hazard threshold inference/fallback, oracleK per-row schedule equals standalone forwards, deterministic init.
- Evaluation label alignment regression with dummy one-hot halting/oracle models (1-based COUNT_K vs K).
- Tiny deterministic end-to-end for all five model kinds, checkpoint round-trip, metrics JSON-serializable, per-example shapes; tiny pilot-runner CLI artifacts (summary JSON/MD, CSVs, condition JSON, checkpoints, per-example NPZ, run.log).
