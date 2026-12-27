# Looped-Latent Reasoning POC — Final Report

**Official run:** `configs/default.json` (unchanged) → `results/default/`  
**Run date:** 2026-12-26  
**Command:** `D:\python312\python.exe -m src.run_all --config configs/default.json`  
**Seed:** 20261226  
**Device:** auto → **CUDA (NVIDIA GeForce RTX 4070)**; 2.66 GiB free at start (threshold 1.50 GiB). No CUDA OOM and no CPU fallback occurred.  
**Wall time:** **1253.5 s = 20.9 min** (geometry 908.6 s / 15.1 min; coloring 238.3 s / 4.0 min; diversity 106.6 s / 1.8 min).  
**Tests:** `D:\python312\python.exe -m pytest -q` → **41 passed**.

This report uses only the official outputs in `results/default/` (`summary.md`, `summary.json`, per-condition JSON/CSV). The earlier validation pilot is kept separately in `results/pilot_validation/` and smoke outputs in `results/smoke/`.

---

## 1. What was tested, in plain language

The project tests a narrow question: **does weight-looped depth help a tiny Transformer reason internally without writing out chain-of-thought (CoT)?**

We used only small synthetic tasks — no external datasets, no downloaded models, no internet data, and no forecasting or trend fitting.

- **Models (~44k–286k parameters each):**
  - **Looped-R:** one shared Transformer block applied R times, with learned per-loop-step embeddings. It emits its answer directly with no intermediate text.
  - **Std_c-R (compute-matched):** R separate untied blocks at the same width. It uses the same forward FLOPs as Looped-R, but has about R× as many parameters.
  - **Std_p (parameter-matched):** one untied block whose width/FFN size was searched to match Looped-R8 parameters (within 0.5–0.6%).
  - **CoT (Std_c-R8):** the 8-layer standard model, trained to emit an explicit oracle trace before the answer, and evaluated under trace-token budgets.
  - Results are reported against **both** standard baselines because no untied model can match both parameters and FLOPs of a weight-tied model.

- **Experiment 1 — geometry analogy (no CoT):** Each panel A, B, C has three coloured points on a 5×5 grid. A hidden isometry `g` (D4 rotation/reflection + translation) maps A to B; the model must output `D = g(C)`. Only unique-transform, non-collinear, non-trivial instances were used.
  - IID mixture: 50% D4-only transforms (7 classes, no translation) and 50% pure translations (28 classes). 20,000 train, 2,000 IID test, 2,000 OOD test.
  - OOD: 196 held-out composition classes (rotation/reflection + non-zero translation), never seen as net transforms in training. This is a deliberately hard zero-shot composition split.
  - CoT emits a 4-token transform trace before the three answer cells.

- **Experiment 2 — graph-colouring search cost:** Six-node graphs encoded as 15 edge bits; output a valid 3-colouring. The graph pool has 19,135 unique non-bipartite graphs with 2–12 canonical solutions. 12,000 train / 1,000 test.
  - Direct/latent models emit six colour tokens.
  - CoT emits a deterministic DFS trace (TRY/CHECK tokens) then an explicit `ANSWER_MARK` then six colours. Trace budgets: T ∈ {0, 8, 16, 32, 64}; at T=0 the answer marker is forced immediately. The model was trained on full traces plus truncated-prefix examples whose forced-marker cutoffs were drawn from the configured budgets {0, 8, 16, 32} below each trace's length; at inference the model may emit `ANSWER_MARK` voluntarily at any even step before the budget cutoff.
  - Cost is measured with an analytic, no-KV-cache inference-FLOPs counter that counts projections, FFN, quadratic attention, LM head, loops/blocks, prompt context, and generated tokens (including forced/extra CoT tokens). Per-example counts exclude batch padding.

- **Experiment 3 — side tests (colouring only):**
  - **Diversity:** 200 test graphs × 64 samples at temperature 1.0, fixed-valid-sample protocol. Raw validity is recorded over all 64 draws; diversity is measured among the first K=8 valid samples per graph (if fewer occur, all valid samples are used and the graph is marked as not reaching K). Metrics: unique valid canonical colourings, coverage of the graph's full canonical solution set, and normalised Shannon entropy. Each row used its own deterministic sampling seed (derived from the row ID). Conditional means are computed over graphs with **at least one** valid sample (not only graphs that reached K); graphs with fewer than K valid draws contribute fewer samples, and normalised entropy depends on how many valid draws were collected.
  - **Toy linear probes:** controlled candidate colourings are fed in each model's native format: direct models see prompt + candidate, while CoT probes use an oracle-trace prefix (not the model's own generated trace) + `ANSWER_MARK` + candidate. Candidates are six valid colour permutations plus invalid single-vertex recolorings; classes are **not balanced** (about 37% of candidates are valid: train positive rate 0.373, test 0.370). Logistic regression on the final-layer hidden state **after the complete candidate answer** predicts validity and violated edges (graph-level 70/30 split; edge probes on graphs containing that edge); this is not an internal loop-state feature or an online monitor. 11 rows, 3,223 candidates per model (2,249 train / 974 test).

**Why this is not a progress forecast.** The METR-style chart that prompted this work shows one high-leverage point with a wide range; a one-off architectural jump can look the same as acceleration. This POC therefore tests a mechanism on toy tasks and never fits curves, extrapolates, or projects dates. It cannot establish exponential progress.

---

## 2. Claim-by-claim scorecard

| Claim / concern | Verdict for this POC | Short reason from the official run |
|---|---|---|
| **A.** Looped latent computation improves reasoning that is hard to serialise (geometry analogy) without CoT. | **Not supported** as a comparative claim in this POC. | Looped models can solve IID geometry without CoT (R2 100.0%, R4 99.9%), and R2/R4 beat the parameter-matched single block std_p (41.2%). But the **compute-matched** std_c is roughly as good at R2/R4 (97.5%/99.9% vs 100.0%/99.9%) and far better at R8 (99.7% vs 73.6%) at the same FLOPs. OOD zero-shot composition is near floor for every model, including CoT (0.1–1.9% exact). |
| **B.** Latent reasoning is orders of magnitude cheaper than CoT for exploring many candidates. | **Partly supported at toy scale; the "orders of magnitude" framing is not supported.** | On graph colouring, CoT costs ~10.9× more FLOPs than Looped at 50% validity, and ~23.8× more (25.6× vs Std_c) at 80% validity. These are finite, tens-of-times ratios on one synthetic task — not thousands/billions — and part of the gap reflects the 8-layer CoT baseline and oracle trace supervision. **No-KV-cache caveat:** the FLOPs match this repo's decoding, which re-runs the whole growing prefix on every generated token; KV-cached decoding would charge far less for the long CoT answer phase, so these ratios are implementation-specific and would be smaller under KV caching. They are analytic matmul counts, not wall-clock/energy or production-LLM costs. CoT also reaches a higher ceiling (99.3% vs 85.0% best looped, 91.4% best direct standard). |
| **C.** Latent reasoning yields greater diversity / more novel ideas than written CoT. | **Partly supported as a narrow toy diversity signal; "novel ideas" is not tested.** | Among collected valid samples (first K=8 valid per graph, or fewer if not enough; means over graphs with at least one valid sample), Looped rows produce 1.96–2.40 unique valid colourings (coverage 0.50–0.61, normalised entropy 0.31–0.49), whereas CoT at T≥8 produces 1.01–1.35 unique (coverage 0.29–0.38, entropy 0.004–0.14) while achieving higher raw validity. Looped's raw validity (0.49–0.80) and reach-K (94–99.5%) are lower than Std_c-R8 (0.889, 99.5%) and Std_p (0.710, 100%). No open-ended generation, training-data repetition analysis, or creativity measure was done. |
| **Monitoring caveat** (Anthropic-style concern that more internal reasoning makes monitoring/harmful-action detection harder). | **Not tested.** Only toy probes were run. | Logistic probes give validity AUROC 0.62–0.76 and violated-edge macro AP 0.22–0.33 across rows; there is no consistent degradation with loop count (Looped R1/R2/R4/R8 validity AUROC 0.675/0.717/0.681/0.695). These are controlled-candidate probes on the final-layer hidden state after the complete candidate answer of a <0.3M-parameter model, and say nothing about real misalignment, deception, or harmful-action monitoring. |
| **Exponential progress / acceleration** (METR chart interpretation). | **Not tested; not supported by this POC.** | No trend fitting or forecasting is performed. Results are from one ~21-minute run on synthetic tasks with tiny models and one training seed per condition. |

---

## 3. Official results

### 3.1 Experiment 1 — geometry analogy

Test set sizes: 2,000 IID and 2,000 OOD. `IID D4` and `IID Trans` are exact-match subsets of the IID test set (1,000 each). FLOPs are mean inference FLOPs per example. Parameter counts are shown for reference; Looped and Std_c have the same FLOPs at equal R.

| Condition | Params | Mean inf. FLOPs | IID exact | OOD exact | IID cell acc. | OOD cell acc. | IID D4 only | IID pure trans. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Looped R1 | 51,968 | 3.877e6 | 60.2% | 0.1% | 73.3% | 15.9% | 34.3% | 86.0% |
| Looped R2 | 52,032 | 6.999e6 | **100.0%** | 0.3% | 100.0% | 17.5% | 99.9% | 100.0% |
| Looped R4 | 52,160 | 1.324e7 | 99.9% | 1.8% | 100.0% | 20.6% | 99.9% | 99.9% |
| Looped R8 | 52,416 | 2.573e7 | 73.6% | 0.9% | 85.2% | 16.8% | 50.8% | 96.4% |
| Std_c R1 | 51,904 | 3.877e6 | 68.0% | 0.4% | 79.2% | 15.2% | 44.5% | 91.4% |
| Std_c R2 | 85,376 | 6.999e6 | 97.5% | 0.7% | 98.7% | 18.7% | 96.0% | 98.9% |
| Std_c R4 | 152,320 | 1.324e7 | 99.9% | 1.6% | 100.0% | 19.2% | 100.0% | 99.7% |
| Std_c R8 | 286,208 | 2.573e7 | 99.7% | 1.4% | 99.9% | 18.9% | 99.9% | 99.5% |
| Std_p (param-matched) | 52,680 | 4.037e6 | 41.2% | 0.1% | 52.2% | 12.7% | 32.5% | 49.9% |
| CoT Std_c R8 | 286,208 | 7.045e7 | 99.8% | 0.7% | 99.9% | 9.0% | 99.7% | 99.9% |

CoT trace accuracy: 99.8% IID, **0.0% OOD**. (A trace is correct only if it decodes to the true transform; OOD compositions were never seen as net transforms.)

What this shows and does not show:

- **IID is learnable without CoT.** Looped-R2 and -R4 reach 99.9–100% IID exact match, far above the parameter-matched single block Std_p (41.2%) — but they use 1.7–3.3× more FLOPs than Std_p and more serial passes.
- **Compute-matched standard depth is comparable or better.** At the same FLOPs: R1 Std_c 68.0% vs Looped 60.2%; R2 Std_c 97.5% vs Looped 100.0% (Looped 2.5 points higher); R4 both 99.9%; R8 Std_c 99.7% vs Looped 73.6%. Weight looping saves parameters (~44–52k vs 52–286k), but in this run it did **not** buy a consistent IID geometry accuracy advantage per FLOP over untied depth.
- **Looped R8 is under-trained/optimisation-limited**, not numerically broken: its training loss falls from 3.79 to 0.294, whereas Looped R2/R4 reach ~0.0001–0.0002 under the same 48-epoch schedule. Its IID exact match (73.6%) is much lower than R2/R4 and Std_c-R8.
- **OOD zero-shot composition fails for every model.** Exact match is 0.1–1.9% and cell accuracy 9–21% (cell chance is 4%), including the perfect-IID CoT model. This is an honest negative result for compositional generalisation in this tiny setup.
- **CoT is not needed to fit IID**, but it is the most reliable IID solver here and costs 70.4M FLOPs per example versus 7.0M for Looped-R2.

### 3.2 Experiment 2 — graph-colouring search cost

Direct conditions output six colours with no trace; CoT rows are the single trained CoT model evaluated at different trace budgets. All 10 trained model conditions are shown (14 evaluation rows because the single CoT condition has five budgets).

| Condition | Kind / budget | Params | Validity (n=1000) | Mean inf. FLOPs | Mean trace len |
|---|---|---:|---:|---:|---:|
| Looped R1 | direct | 43,520 | 58.3% | 8.691e6 | — |
| Looped R2 | direct | 43,584 | 85.0% | 1.695e7 | — |
| Looped R4 | direct | 43,712 | 82.0% | 3.346e7 | — |
| Looped R8 | direct | 43,968 | 84.1% | 6.648e7 | — |
| Std_c R1 | direct | 43,456 | 68.5% | 8.691e6 | — |
| Std_c R2 | direct | 76,928 | 84.8% | 1.695e7 | — |
| Std_c R4 | direct | 143,872 | 90.7% | 3.346e7 | — |
| Std_c R8 | direct | 277,760 | 91.4% | 6.648e7 | — |
| Std_p (param-matched) | direct | 44,216 | 79.0% | 8.699e6 | — |
| CoT Std_c R8 | T=0 | 277,760 | 45.5% | 7.014e7 | 0.0 |
| CoT Std_c R8 | T=8 | 277,760 | 60.7% | 1.939e8 | 8.0 |
| CoT Std_c R8 | T=16 | 277,760 | 80.3% | 3.594e8 | 16.0 |
| CoT Std_c R8 | T=32 | 277,760 | **99.3%** | 5.609e8 | 22.8 |
| CoT Std_c R8 | T=64 | 277,760 | 99.3% | 5.609e8 | 22.8 |

- **Latent direct models:** Looped validity ranges 58.3–85.0%; Std_c 68.5–91.4%; Std_p 79.0%. R2–R8 are clustered around 82–91%, and extra loops beyond R2 do not improve colouring validity. Looped-R2 matches Std_c-R2 (85.0% vs 84.8%) at the same FLOPs; Std_c is higher at R1, R4, and R8. Again, looping mainly saves parameters.
- **CoT validity rises with trace budget**, from 45.5% with no trace to 99.3% at T=32, but at much higher FLOPs. T=64 is identical to T=32 because the model emits the answer marker after about 22.8 trace tokens; the official maximum greedy trace length is **30 tokens (1 example)** (corrected from 28 by the Phase 2 replication re-evaluation; see erratum note below) and the budget was never the binding constraint above 23.

> **Erratum note (2026-12-26, Phase 2 replication re-evaluation).** The original version of this bullet stated that no test trace exceeded 28 tokens. Re-evaluating every saved colouring checkpoint for the Phase 2 KV-cache sensitivity showed that the official seed's longest greedy CoT trace is **30 tokens (1 example)**, not 28. T=32 and T=64 remained identical on the official seed (seed 20261228 also has maximum 28 with identical T=32/T=64; on seed 20261227 one example forced at 32 emits voluntarily at 36 under T=64 with unchanged validity). The Phase 1 tables and JSON were generated from the checkpoint data and are unchanged; only this stated maximum was inaccurate.
- **CoT has the higher ceiling** (99.3% vs 85.0% for the best looped direct model and 91.4% for Std_c-R8), so latent cheapness is about reaching the 50–80% validity regime, not about dominating at all compute levels.
- **CoT protocol caveat (train/inference mismatch and trace faithfulness):** training forced `ANSWER_MARK` only at cutoffs drawn from the configured budgets {0, 8, 16, 32} below each trace's length (plus full traces), whereas inference lets the model emit `ANSWER_MARK` voluntarily at any even step. This mismatch likely matters more for temperature-1 sampling than for the greedy evaluation reported here, but it is a protocol limitation. Also, for colouring only final-answer validity under constrained syntax is scored; CoT trace faithfulness/correctness is **not** evaluated (unlike geometry, where trace accuracy is reported).

#### Cost at matched validity (official, interpolated; no extrapolation)

| Target validity | Looped FLOPs | Std_c FLOPs | CoT FLOPs | CoT / Looped | CoT / Std_c |
|---:|---:|---:|---:|---:|---:|
| 50% | 8.691e6 | 8.691e6 | 9.478e7 | **10.91×** | **10.91×** |
| 80% | 1.495e7 | 1.392e7 | 3.560e8 | **23.81×** | **25.57×** |

Method notes:

- At 50%, both Looped-R1 (58.3%) and Std_c-R1 (68.5%) already exceed the target at the lowest evaluated compute, so their 8.691M FLOPs are the lowest-point boundary, not interpolated values. CoT is interpolated between T=0 (45.5% at 70.14M) and T=8 (60.7% at 193.87M).
- At 80%, all three curves are interpolated in `log10(FLOPs)` between bracketing configurations: Looped R1→R2, Std_c R1→R2, CoT T8→T16 (60.7%→80.3%).
- Ratios are **CoT FLOPs divided by direct FLOPs**; >1 means CoT used more inference compute. A ratio of 10.9× is roughly one order of magnitude; 23.8–25.6× is about 1.4 orders. These are **not** hundreds, thousands, or billions of times, and they are not "orders of magnitude" in the plural sense.
- **Decomposition of the gap:** CoT is a full 8-layer standard model even at T=0, so its cost at 45.5% validity is already 70.1M FLOPs, versus 8.69M for 1-layer Looped-R1 (58.3%) or Std_c-R1 (68.5%). Most of the gap to CoT comes from the 8-layer CoT baseline and generated trace tokens; looping itself adds little or no advantage over untied direct depth at equal FLOPs (Std_c-R2 reaches 84.8% at 16.95M, versus Looped-R2's 85.0% at 16.95M).
- **No-KV-cache accounting caveat:** the reported FLOPs match this repo's implemented decoding, which re-runs the whole growing prefix on every generated token. A KV-cached implementation would charge far less for the long CoT trace+answer phase (and would also reduce direct-answer cost, but by less), so the 10.91×/23.81×/25.57× ratios are implementation-specific and would be **smaller** under KV-cache decoding. These are analytic matmul counts, not wall-clock, energy, or production-LLM costs.

### 3.3 Experiment 3 — diversity and toy probes

#### Diversity (fixed-valid-sample protocol, 200 graphs × 64 samples, T=1.0, K=8)

| Row | Raw valid rate | Graphs reaching K=8 | Unique valid (collected; ≤K) | Coverage (collected; ≤K) | Norm. entropy |
|---|---:|---:|---:|---:|---:|
| Looped R1 | 0.494 | 94.0% | 2.400 | 0.613 | 0.492 |
| Looped R2 | 0.802 | 98.5% | 1.955 | 0.501 | 0.313 |
| Looped R4 | 0.768 | 99.5% | 2.080 | 0.531 | 0.371 |
| Looped R8 | 0.785 | 99.0% | 2.195 | 0.561 | 0.396 |
| Std_p | 0.710 | 100.0% | 2.505 | 0.636 | 0.530 |
| Std_c R8 | 0.889 | 99.5% | 1.477 | 0.392 | 0.160 |
| CoT T=0 | 0.338 | 78.0% | 1.980 | 0.510 | 0.353 |
| CoT T=8 | 0.551 | 86.5% | 1.352 | 0.377 | 0.140 |
| CoT T=16 | 0.763 | 92.5% | 1.227 | 0.345 | 0.097 |
| CoT T=32 | 0.989 | 100.0% | 1.020 | 0.294 | 0.007 |
| CoT T=64 | 0.988 | 100.0% | 1.010 | 0.291 | 0.004 |

- **Comparable validity is enforced only by conditioning on valid samples**, not by matching raw validity. Raw validity and reach-K differ across rows and must be read alongside the diversity columns.
- **Averaging and sampling caveats:** the “given valid” columns are averaged over graphs with **at least one** valid sample, not only graphs that reached K=8. Graphs with fewer than K valid draws contribute fewer samples, and normalised entropy is computed over the collected valid draws, so it depends on how many valid draws were collected. Each row used its own deterministic sampling seed (derived from the row ID), not shared common random numbers.
- Among the rows, Std_p has the highest conditional spread on every metric (2.505 unique, displayed 2.50; coverage 0.636; entropy 0.530) with 100% reach-K at 8.70M FLOPs. Looped-R1 is a close second (2.40 unique, 0.613 coverage, 0.492 entropy) but has the lowest raw validity among the direct rows (0.494) and only 94% of graphs reach K=8. Std_c-R8 is the highest-validity direct model (0.889) but the least diverse direct model (1.48, 0.392, 0.160).
- High-budget CoT (T=16–64) achieves the highest raw validity (up to 98.9%) but very low conditional diversity (1.01–1.23 unique, coverage 0.29–0.35, entropy 0.004–0.097). It is nearly deterministic and repeatedly emits the same valid colouring.
- So there **is** a toy diversity difference in the direction of Claim C for latent-vs-high-budget-CoT, but it is not a clean win for looping: Std_p and Looped-R1 are the most diverse rows, Std_c-R8 is not, and all of this is on a graph-colouring task where each graph has at most 12 canonical solutions. It is **not** evidence about open-ended novelty, creativity, or training-data memorisation.

#### Toy linear probes (native-format controlled candidates, 3,223 candidates; 2,249 train / 974 test; graph-level split)

| Row | Validity AUROC | Validity accuracy | Violated-edge macro AP |
|---|---:|---:|---:|
| Looped R1 | 0.675 | 0.644 | 0.318 |
| Looped R2 | 0.717 | 0.684 | 0.283 |
| Looped R4 | 0.681 | 0.662 | 0.253 |
| Looped R8 | 0.695 | 0.682 | 0.257 |
| Std_p | 0.704 | 0.677 | 0.332 |
| Std_c R8 | 0.699 | 0.648 | 0.273 |
| CoT T=0 | 0.757 | 0.706 | 0.311 |
| CoT T=8 | 0.684 | 0.660 | 0.241 |
| CoT T=16 | 0.624 | 0.606 | 0.215 |
| CoT T=32 | 0.648 | 0.633 | 0.249 |
| CoT T=64 | 0.648 | 0.633 | 0.249 |

- **Probe caveats:** candidate classes are **not balanced**: each graph contributes 6 valid colour permutations plus invalid single-vertex recolorings, and about 37% of probe candidates are valid (train positive rate 0.373, test 0.370). The feature is the final-layer hidden state after the **complete** candidate answer — not internal loop states, intermediate activations, or an online monitor reading. CoT probe inputs use an oracle trace prefix for the budget (`oracle_trace[:T]`), not the model's own generated trace.

All 15 graph edges were evaluable in every row. Validity is decodable above chance from the final hidden state in all models (AUROC 0.62–0.76), and violated edges are moderately predictable (macro AP 0.22–0.33). Loop count does **not** show a consistent downward trend (R2 is the highest looped row at 0.717; R4 is 0.681; R8 is 0.695). The probe task is small, controlled, and far from real monitoring; it neither confirms nor refutes the Anthropic monitoring concern.

---

## 4. Negative results, confounds, and what not to conclude

1. **Do not conclude "looping beats standard Transformers" from geometry or colouring.** Compute-matched Std_c equals or beats Looped at every R on colouring, and beats Looped at R1 and R8 on geometry (Looped is slightly higher at R2 and effectively tied at R4). Looped R2/R4 do beat the parameter-matched single block Std_p on geometry IID (and Looped R2 beats Std_p on colouring, 85.0% vs 79.0%, at ~2× FLOPs), so weight tying is parameter-efficient and can be competitive, but that is not evidence of a looping-specific reasoning gain.
2. **The geometry IID result is not compositional generalisation.** OOD zero-shot compositions fail for all models, including CoT (trace accuracy 0.0%). This split is intentionally adversarial; passing IID does not show geometric reasoning in any general sense.
3. **The CoT baseline is not a like-for-like architectural control.** It uses 8 layers to be compute-matched to Looped-R8, so its per-token cost is high even at T=0, and it receives oracle-transform/DFS-trace supervision that direct models do not. The measured 10.9–25.6× cost ratios are real for this setup, but they are not evidence of "orders of magnitude" savings inherent to latent reasoning. A 1-layer CoT baseline or a CoT model trained without oracle traces could look very different.
4. **"Orders of magnitude" is not supported by the measured numbers.** The cost ratios are 10.9× at 50% validity and 23.8–25.6× at 80% validity on one synthetic graph task. CoT also reaches a higher validity ceiling (99.3% vs 85.0–91.4%).
5. **Colouring does not reward more loops.** Looped validity peaks at R2 (85.0%); R4 (82.0%) and R8 (84.1%) are no better and use 2–4× more FLOPs. OOD-like graph-size generalisation was not tested.
6. **Diversity is conditional, partial, and narrow.** The “given valid” metrics average over graphs with at least one valid sample, not only graphs that reached K=8; graphs with fewer than K valid draws contribute fewer samples, and normalised entropy depends on how many valid draws were collected. Raw validity is not matched, each row used its own deterministic sampling seed, and results are bounded by ≤12 solutions per graph. They are not a novelty/creativity test.
7. **Probes are not a safety or monitoring test.** They use controlled, non-balanced candidates and a single final-layer hidden state after the complete candidate answer (CoT probes use oracle-trace prefixes), not internal loop states or an online monitor. No harmful-action, deception, or real-world deployment scenario was evaluated.
8. **Single training seed; no confidence intervals.** Direct and geometry results reproduced exactly between pilot and official run, but the CoT colouring model did not (see §5), and R-curves are non-monotonic. Small single-seed differences should not be treated as reliable.
9. **CoT protocol mismatch and unscored colouring traces.** Training placed forced `ANSWER_MARK` cutoffs only at configured budgets {0, 8, 16, 32} below the trace length, while inference allows the model to emit `ANSWER_MARK` at any even step. This mismatch likely matters more for temperature-1 sampling than for greedy evaluation, but it remains a limitation. Colouring CoT trace faithfulness/correctness is not evaluated; only final-answer validity under constrained syntax is scored.
10. **No-KV-cache FLOPs are not production-LLM costs.** The counter matches this repo's no-KV-cache decoding, which re-runs the whole growing prefix at every generated token. KV-cached decoding would charge far less for the long CoT trace+answer phase, so the 10.91×/23.81×/25.57× ratios are implementation-specific and would be smaller under KV caching. They are analytic matmul counts, not wall-clock, energy, or production-LLM cost measurements.

---

## 5. Verification, anomalies, and comparison with pilot

### Artifact verification

- **Experiment 1:** 10 condition JSONs (Looped R1/2/4/8, Std_c R1/2/4/8, Std_p, CoT Std_c R8) + `dataset_meta.json` + `param_match.json`; 10 checkpoints.
- **Experiment 2:** 10 trained-condition JSONs (same 9 direct conditions + 1 CoT condition) + `dataset_meta.json` + `param_match.json`; 10 checkpoints. The summary/CSV has **14 evaluation rows** because the single CoT condition has 5 budget rows.
- **Experiment 3:** **11 diversity rows and 11 probe rows** (4 Looped + Std_p + Std_c-R8 + 5 CoT budgets = 11). `exp3_side_tests/protocol.json` is an extra file; each directory has 11 JSONs.
- **Summaries:** `summary.md`, `summary.json`, `exp1_geometry.csv` (10 rows), `exp2_coloring.csv` (14 rows), `exp3_diversity.csv` (11 rows), `exp3_probes.csv` (11 rows), both plots (`exp1_accuracy_vs_flops.png`, `exp2_validity_vs_flops.png`), `run_meta.json`, `run_timings.json`, and `run.log` are present.
- **Training audit:** all 20 trained conditions ran on `cuda`; every loss history has the configured number of epochs (geometry 48 latent / 10 CoT; colouring 20 latent / 16 CoT), all losses and metrics are finite, and there are no NaNs, constant-loss runs, or `[oom]` events in the log.
- **Notable training behaviour:** geometry Looped-R8 ends at training loss 0.294 versus ~0.0001–0.0002 for Looped-R2/R4 and Std_c-R2/R4/R8; it is underfit at the fixed 48-epoch schedule, not divergent. Geometry CoT training loss ends at 0.0016. All runs exit with code 0.
- **Independent audit:** a separate read-only audit found no blocking bugs and independently reran pytest (41 passed); the remaining honest-reporting caveats it raised are documented in §§3.2–3.3, 4, and 6.

### Official vs validation pilot (`results/pilot_validation/`)

`results/pilot_validation/` holds compact summary artifacts only (`summary.md`, `summary.json`, CSVs, `run_meta.json`, `run_timings.json`), not raw per-condition JSONs or checkpoints; the raw official artifacts are in `results/default/`.

The official config was unchanged from the pilot; no training hyperparameters or seeds were tuned after the pilot. Official runtime was **20.9 min** vs pilot **18.6 min**; both selected CUDA. Individual geometry training times varied substantially due to a shared GPU (e.g., Looped-R1 188.6 s official vs 48.4 s pilot; Std_c-R8 138.8 s vs 177.1 s), so wall-clock times are noisy and not used for cost claims.

- **Identical:** all 10 geometry rows (IID/OOD exact, cell accuracy, per-family, FLOPs), all 9 direct colouring rows, and all geometry/direct-colouring probe and diversity rows match the pilot exactly.
- **Different:** the CoT colouring model produced a different local result despite the same config, seed, and training code:

| CoT budget | Pilot validity | Official validity | Pilot FLOPs | Official FLOPs |
|---:|---:|---:|---:|---:|
| T=0 | 50.6% | 45.5% | 70.14M | 70.14M |
| T=8 | 64.9% | 60.7% | 193.87M | 193.87M |
| T=16 | 79.6% | 80.3% | 359.38M | 359.38M |
| T=32 | 95.1% | 99.3% | 560.43M | 560.90M |
| T=64 | 95.1% | 99.3% | 560.43M | 560.90M |

  The interpolated CoT/looped ratio is therefore **10.91× official vs 8.07× pilot at 50%**, and **23.81× official vs 24.31× pilot at 80%** (CoT/Std_c 25.57× vs 26.11×). The official CoT model also shifts the CoT diversity/probe rows (e.g., T=32 raw validity 0.989 official vs 0.951 pilot; conditional unique valid 1.02 vs 1.05). The direct rows are unaffected. The most plausible explanation is run-to-run GPU nondeterminism in training (variable-length CoT batches / non-deterministic CUDA reductions), which changed the optimisation trajectory for this one model; it was **not** investigated with additional reruns, and it is a reason to treat small CoT differences cautiously. The official numbers in this report are the as-run official results.

### Suspicious or scope-limiting observations

- Geometry OOD is near floor for all rows, and CoT OOD trace accuracy is exactly 0.0%; the task is too hard to show compositional generalisation with these models/training budgets.
- Looped-R8 geometry underfits at the same schedule where R2/R4 saturate; R-sweep results are confounded by optimisation speed.
- CoT T=32 and T=64 are identical in evaluation because the model always finishes its trace before 32 tokens; T=64 adds no information and its extra budget is unused.
- The 50%-validity cost ratios are boundary values at the lowest evaluated compute for direct models, not interior interpolations.
- No code changes were required to complete the official run; `configs/default.json` was not modified.

---

## 6. Limitations

- Tiny models (44k–286k parameters), synthetic tasks, single training seed, no confidence intervals or multiple random initialisations.
- One geometry task and one graph-colouring task; colouring tests a constrained 6-node space with ≤12 canonical solutions.
- OOD in geometry is zero-shot composition only; no systematic OOD in colouring.
- CoT baselines use 8-layer standard models with oracle trace supervision, and CoT cost includes generated tokens. Training placed forced `ANSWER_MARK` cutoffs only at configured budgets {0, 8, 16, 32} below the trace length, whereas inference allows `ANSWER_MARK` at any even step; this train/inference mismatch likely matters more for temperature-1 sampling than for greedy evaluation. For colouring, CoT trace faithfulness/correctness is not scored — only final-answer validity under constrained syntax. Conclusions depend on these baseline and protocol choices.
- Analytic FLOPs count matmuls only and match this repo's **no-KV-cache** decoding, which re-runs the whole growing prefix on every generated token. A KV-cached implementation would charge far less for the long CoT trace+answer phase, so the reported 10.91×/23.81×/25.57× ratios are implementation-specific and would be smaller under KV caching. They are not wall-clock, energy, or production-LLM cost measurements; padding, embeddings, softmax/LayerNorm, biases, and sampling overhead are excluded. Wall-clock times were noisy on shared hardware.
- Diversity is conditional and partial: the “given valid” means average over graphs with at least one valid sample (not only graphs reaching K=8); graphs with fewer than K valid draws contribute fewer samples; normalised entropy depends on how many valid draws were collected; each row used its own deterministic sampling seed; raw validity is not matched. It is not a measure of open-ended novelty.
- Probes use controlled, non-balanced candidate inputs (6 valid permutations + invalid single-vertex recolorings; about 37% valid), a single final-layer hidden state after the complete candidate answer (not internal loop states or an online monitor), and oracle-trace prefixes for CoT probes (not model-generated traces). They are not a real monitorability, deception, or harmful-action evaluation.
- No trend fitting or forecasting was performed; this POC cannot say anything about frontier-model progress rates or the METR chart's extrapolation.

---

## 7. What a next, more informative POC would change

1. **Multi-seed and deterministic runs** (≥3–5 seeds, confidence intervals, `torch.use_deterministic_algorithms` where practical) to separate architecture effects from optimisation noise, especially for CoT and deep loops.
2. **Fairer CoT baselines:** same width/layer count as the latent model (e.g., CoT with 1-layer and 2-layer bases), matched training supervision (learned/verified traces rather than oracle-only), and matched total training/inference budgets.
3. **Separate looping from depth:** compare Looped-R against Std_c at matched FLOPs and parameters via width/depth trade-offs, and give deep loops a matched optimisation budget or learning-rate sweep so R8 is not undertrained.
4. **Harder, more diagnostic OOD:** train on some compositions and hold out systematic subsets; vary grid size, number of points, and graph size; measure compositional generalisation rather than only zero-shot net transforms.
5. **Real monitoring/safety tasks:** harmful-action or deception scenarios with realistic tools/trajectories, monitors that must detect bad actions, and tests of whether performance degrades with more internal computation — not toy linear probes.
6. **Open-ended diversity / novelty:** many-solution or generative tasks with raw-validity matching, larger solution sets, and novelty measures beyond unique valid colourings.
7. **Larger models and cache-aware FLOPs/energy measurement**, plus a task where latent search has a clear real-world analogue (e.g., planning or constraint satisfaction), before making claims beyond this toy setting.

---

## 8. Reproduce

From `D:\repos\NovelAI\looped-latent-poc`:

```powershell
# 1. Unit tests
D:\python312\python.exe -m pytest -q

# 2. Official full run (same command that produced results/default/)
D:\python312\python.exe -m src.run_all --config configs/default.json

# 3. Fast smoke run (pipeline check only)
D:\python312\python.exe -m src.run_all --config configs/smoke.json --output-dir results/smoke --force
```

Official artifacts: `results/default/` (`summary.md`, `summary.json`, CSVs, plots, 20 checkpoints, raw per-condition JSONs, `run.log`, `run_meta.json`, `run_timings.json`).  
Validation pilot summary: `results/pilot_validation/`. Smoke artifacts: `results/smoke/`.
