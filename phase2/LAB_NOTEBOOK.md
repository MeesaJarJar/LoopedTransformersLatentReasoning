# Phase 2 Lab Notebook — Looped-Latent Reasoning Atlas

| Field | Record |
|---|---|
| Project | Looped-latent reasoning POC and Phase 2 extension (`D:\repos\NovelAI\looped-latent-poc`) |
| Dates | All recorded work: 2026-12-26 |
| Environment | Windows; Python 3.12.10; PyTorch 2.11.0+cu128; NumPy 2.4.6; RTX 4070 12 GiB shared with other workloads including ComfyUI; deterministic CPU fallback; Playwright 1.61.0 / Chromium 149.0.7827.55; Plotly 6.9.0 / Plotly.js 3.7.0; MathJax 3.2.2 |
| Epistemic status | Research log synthesised after the fact from saved notes and artifacts, not a polished results section. Corrections and failed attempts stay visible. |

## 1. Phase 1 recap

Phase 1 asked whether weight-looped depth — one shared causal Transformer block applied $R$ times before emitting a token, without written chain-of-thought (CoT) — helps on synthetic tasks versus fair standard baselines. See the [Phase 1 report](../REPORT.md), [README](../README.md), and [official summary](../results/default/summary.md).

**Built.** Tiny decoder-only Transformers (44k–286k parameters) on a 5×5 geometry analogy (D4 + translation; IID 7 D4-only + 28 translation classes, OOD 196 compositions) and 6-node graph 3-coloring (19,135 graphs, 2–12 canonical solutions, DFS traces ≤40 tokens). Conditions: `looped_rR`, compute-matched `std_c_rR`, parameter-matched one-block `std_p`, and oracle-trace `cot_std_c_r8` under trace budgets. Added a no-KV-cache analytic FLOP counter, fixed-valid-sample diversity sampling, and toy linear probes.

**Official run.** Seed 20261226, unchanged `configs/default.json`, 2026-12-26: 20.9 min (1,253.5 s) on the RTX 4070 via CUDA (2.66 GiB free, no OOM/fallback); 41 tests passed. The 18.6 min pilot matched geometry/direct-coloring rows; CoT coloring differed (T=0 50.6% vs 45.5%), plausibly from GPU nondeterminism.

| Claim | Outcome |
|---|---|
| **A. Looped latent reasoning helps without CoT** | Not supported comparatively. Geometry IID: looped R1/2/4/8 60.2/100.0/99.9/73.6%; std_c 68.0/97.5/99.9/99.7%; std_p 41.2%; CoT 99.8%. OOD exact stayed 0.1–1.9%. |
| **B. Latent reasoning is far cheaper than CoT** | Partly at toy scale, not “orders of magnitude”. Coloring validity: looped 58.3–85.0%, std_c 68.5–91.4%, std_p 79.0%, CoT 45.5%→99.3%. No-cache CoT/direct FLOP ratios: 10.91× at 50%, 23.81× vs looped and 25.57× vs std_c at 80%. |
| **C. Looped reasoning is more diverse** | Narrow conditional signal. Among collected valid samples, looped gave 1.96–2.40 unique colorings (coverage 0.50–0.61, entropy 0.31–0.49), high-budget CoT 1.01–1.35; raw validity/reach-K were unmatched and std_p was similarly diverse. |
| **Monitoring / progress** | Not tested. Probes: validity AUROC 0.62–0.76, violated-edge macro AP 0.22–0.33, no loop-count trend. No forecasting/trend fitting. |

**Audit and caveats.** An independent read-only audit found no blocking bugs and reran 41 tests; caveats were incorporated: no-KV-cache accounting, conditional-diversity averaging, probe imbalance/final-state/oracle-prefix limits, CoT marker mismatch, unscored coloring traces, and `std_p` coinciding with the one-block standard model. Also carried: one seed, tiny models, 8-layer oracle-supervised CoT, analytic FLOPs, no production/monitoring claims.

## 2. Phase 2 plan — Full Atlas scope

The approved Full Atlas scope combined: a 19-item proof atlas and finite checker; a 20-entry verified literature synthesis; a three-seed pointer-chasing study with loop-state diagnostics; a two-extra-seed coloring replication with KV-cache sensitivity and erratum check; an exploratory D4 word-reduction task; and a single-file interactive paper plus this notebook. Questions: can a shared block iterate lookup, extrapolate past its training horizon, beat matched controls, and expose interpretable loop states? Concepts: exact unrolling, finite orbits/cycle coincidence, lookup readout, contraction, cost accounting, occupancy/entropy, D4 geometry.

Compute was deliberately small and deterministic: CPU for pilots, official run, and stretch because the shared GPU was unreliable; CUDA only for the two extra coloring seeds when genuinely free. Initial full estimate ~32 min; after adding `hrt`, ~43–44 min.

## 3. Chronological entries

### 3.1 Theory and proof atlas

Nineteen items in six themes (3 theorems, 3 lemmas, 9 propositions, 4 corollaries); `THEORY.md` and `proofs.json` share one source. `check_theory.py` ran C01–C19 on 2026-12-26: **19 passed, 0 failed, 0 skipped**, covering text sync, bitwise unrolling, exhaustive finite maps/permutations, occupancy, repository parameters/FLOPs, and D4/grid checks.

An independent math audit produced corrections and a re-audit PASS:

- **Unrolling/counting:** the unrolled comparison includes the same step shifts $U_t$; `std_c` has none. Finite-precision strictness needs integer $b\ge1$; counting does not prove strict function-class inclusion.
- **Horizon/softmax:** $\mu_*\le m-1$, so each orbit reaches its own cycle by $t\ge m-1$, not every cycle. The attention margin is the post-scaling logit gap $\Delta=\beta/\sqrt{d_h}$; the lookup register/one-head bound is not a Transformer construction.
- **Entropy:** $\ln\min(m,C)$ is a universal upper bound, attained only with equal counts on $\min(m,C)$ categories (for full support $C$, $C\mid m$). For $\min(K,C)>1$, $0\le\widehat H_{\mathrm{norm}}\le \ln\min(m,C)/\ln\min(K,C)\le1$; convention 0 when $\min(K,C)=1$. The ceiling can equal 1 with $m<K$.
- **Contraction:** finite strict contractions collapse to a constant; non-contraction is necessary for a nonconstant finite-state update but does not force nontrivial cycles. Perturbation bounds assume a uniform one-step defect; $F(x)=x/2+x^2/4$ on $[0,3/2]$ is hand-checked.
- **Isometry:** uniqueness allows possibly singular linear parts, proved by subtracting the affine equations. The collinear witness $F(r,c)=(r,4-c)$ fixes **column $c=2$**, not a row.
- **Occupancy/cost/geometry closure:** fixed K=1/index edge cases ($v>0$ where required); a forced marker adds $O(1)$ token feeds, not $O(1)$ FLOPs; block-pass parity is not FLOP parity. Translations use feasible count $\max(5-|dr|,0)\max(5-|dc|,0)$ on $\mathbb Z^2$, zero outside the box, formalising closure and the 196 mixed OOD classes.

Proof-only boundaries are explicit; see [CHECK_RESULTS.md](theory/CHECK_RESULTS.md).

### 3.2 Literature verification

Twenty references in five themes (5/3/2/8/2), checked against arXiv API metadata, abs pages (all HTTP 200 on 2026-12-26), and venue records. Disclosed caveats include title differences (Snell, Coconut, Giannou), preprints (Ouro, Liang), and a workshop paper (Lu). Twelve verified works were omitted for the 20-entry cap; wrong Coconut ID `2412.05178` (physics) and an informal title were rejected. Novelty is modest: a matched-baseline harness, transparent integration, and interactive atlas — not weight tying, latent reasoning, or a new general theorem. See [REFERENCES.md](literature/REFERENCES.md).

### 3.3 Tooling, shared GPU, and pilot 1

The shared RTX 4070 fluctuated between ~0.7–8.3 GiB free and 13–100% utilization. A first pilot with a 2 GiB threshold chose CUDA and took 16.7 min under contention; those artifacts were discarded. Auto policy became ≥8 GiB free, ≤10% utilization, and a tiny speed check, else CPU.

Pilot 1: 6,000 train ($k$ uniform 1..8), 2,000 each IID/OOD_MID/OOD_LONG, width 64, 4 heads, `d_ff` 128, `loop_enc_scale=0.1`, 40 direct / 24 CoT epochs, seven conditions. CPU wall 226.0 s (3.8 min); 38 tests. Direct models were weak: IID raw 47.1–55.1% (headline non-coincident 41.9–51.3%), OOD_LONG non-coincident 24.0–38.0%, losses 0.76–1.07. `cot_l2` reached 98.0% IID at T=8 with 100% trace exactness, but OOD_LONG raw 45.8% had early markers (mean trace 1.23 vs 12–15 required per example, mean 13.5). Looped R8 at t=16 kept 45.1% IID and 46.9% genuine OOD_LONG.

**Cycle coincidence.** On random maps over six values, an oracle applying only $t$ steps already matches $f^k(s)$ when the cycle period divides $k-t$. OOD_LONG $P(f^t(s)=f^k(s))$ was 53.0/61.1/71.4/67.9/67.3% at t=1/2/4/8/12; at t=8 by k=13..16 it was 50.8/90.4/49.4/81.0%. Raw accuracy at $t<k$ was inflated. Response: keep raw accuracy, add non-coincident accuracy, per-k coincidence, oracle-shortcut accuracy, and per-example masks; task/data unchanged. Weak-checkpoint diagnostics showed logit-lens readability rising ~29%→~57% (chance 16.7%) but attention alignment only 11–28%; read as a weak single-seed pilot.

### 3.4 Pilot retry: oracle-horizon loops, auxiliary readouts, HRT

Three variants on the same seed/6k data: `looped_adaptive` runs exactly $k$ loops per example (oracle horizon from prompt; no learned halting); `looped_r8_aux` adds a shared-readout loss after each loop predicting $x_t$ (or $x_{\min(t,8)}$); `looped_adaptive_aux` combines both. Aux was training-only: $CE_{\text{final}}+1.0\cdot\text{mean}_t CE_t$. CPU wall 197.9 s (3.3 min); tests 52. At 6k, `looped_adaptive_aux` reached **55.5/56.7/56.0%** (IID/OOD_MID/OOD_LONG, genuine at $t=k$), adaptive-only 51.0/51.1/45.1%, fixed-R8 aux 55.2% IID but 32.1/24.8% non-coincident OOD. Horizon-randomised training (HRT, per-epoch $R_{\text{eff}}\in\{k,\dots,R_{\max}\}$) was proposed as a middle case.

**Decision.** Official config: three seeds, 12,000 train, 40 direct / 20 CoT epochs, AdamW lr 2e-3, batch 128, nine conditions — `looped_adaptive_aux`, `looped_adaptive`, `looped_r8_aux`, `looped_r8`, `std_c_r8`, `std_p`, `cot_l1`, `cot_l2`, `hrt` (`R_train_max=12`). Low-horizon R2 controls stayed pilot-only. At 12k ordering persisted; config was fixed before results.

### 3.5 Official pointer-chasing run (3 seeds)

27 runs (9 conditions × 3 seeds; base 20261226, indices 0/1/2, stride 10007; one shared dataset). Auto chose CPU (GPU 100% utilized). Wall **2,501.7 s = 41.7 min** (train 2,354.4 s, eval 136.9 s, diagnostics 5.6 s). All 27 completed first try; no OOM/NaN/rerun. Tests: 53 passed. Four looped variants share offset 8 (paired init); controls are unpaired.

Direct headline accuracy (mean ± SD; non-coincident; raw in parentheses):

| Condition | t | IID | OOD_MID | OOD_LONG |
|---|---:|---:|---:|---:|
| `looped_adaptive_aux` | k | **69.2 ± 7.3** | **63.9 ± 1.2** | **61.1 ± 1.5** |
| `looped_adaptive` | k | 62.5 ± 1.3 | 62.6 ± 2.2 | 60.9 ± 0.9 |
| `looped_r8` | 8 | 64.5 ± 5.1 | 34.7 ± 1.9 (60.6) | 35.4 ± 2.6 (61.0) |
| `looped_r8_aux` | 8 | 63.2 ± 5.2 | 37.8 ± 4.0 (59.6) | 33.3 ± 6.2 (56.1) |
| `hrt` | 12 | 59.0 ± 1.7 | 59.6 ± 3.0 | 33.7 ± 1.6 (61.0) |
| `std_c_r8` | 8 | 54.8 ± 2.2 | 31.3 ± 0.9 (52.6) | 32.8 ± 3.2 (54.5) |
| `std_p` | 1 | 46.6 ± 1.8 (55.1) | 45.7 ± 2.1 (53.3) | 39.4 ± 3.6 (48.6) |
| `cot_l2` | T=8 | 99.4 ± 0.7 (final) | 62.4 ± 12.8 (final) | 54.4 ± 6.0 (final) |

- **Oracle horizon drove the result.** Aux added +6.7 pp IID (69.2 vs 62.5), +1.3 OOD_MID, +0.2 OOD_LONG; the latter two are not distinguishable at n=3. Best IID spread was 61.9–76.3% (SD 7.3); OOD ranges were tight (62.7–65.1, 59.4–62.0). Best model still made ~31% IID and ~39% OOD_LONG errors.
- **Fixed depth did not genuinely extrapolate.** Looped R8 OOD_LONG fell from 61.0% raw to 35.4% non-coincident; `hrt` at t=12 gave 61.0% raw/33.7% non-coincident. At fixed t=16 HRT reached 58.3/59.3/60.2% genuine, comparable to adaptive variants (58.2/62.1/60.6%; adaptive_aux 61.3/62.3/60.9%) but below adaptive_aux at on-protocol t=k.
- **CoT had the highest IID ceiling and variable OOD.** `cot_l2` T=8 reached 99.4% IID with 100% trace prefix/full exactness and step accuracy. OOD_MID spread was 51.9–76.7% (SD 12.8). OOD_LONG final 54.4% came with early markers (mean trace 1.84 vs 12–15 required per example, mean 13.5; prefix exact 62.0%, non-empty prefix 60.7%, full chain exact 0.0%, step 65.7%; OOD_MID emitted a mean 5.32 vs 8–11 required, mean 9.5). `cot_l1` T=8 reached 51.5% IID.
- **Costs.** Adaptive/adaptive_aux at t=k used 5.680e6/1.709e7/2.806e7 no-cache FLOPs on IID/OOD_MID/OOD_LONG versus 9.325e6/1.298e7/1.550e7 for fixed R8. `cot_l2` T=8 used 1.644e7/2.780e7/1.620e7 no-cache, or 2.978e6/4.168e6/4.272e6 with the hypothetical KV cache.
- **Diagnostics (seed 0, 40 selected examples).** Aux loop-1 logit-lens/probe 80.3%/78.6% vs adaptive-only 47.1%/53.9%; from t≥4 variants plateaued ~60–68%. Attention alignment 16.3–37.5% (any-head 92.5% at t=2).

**Audit.** No blocking or numeric errors: 0 mismatches across 720 direct rows, 3,840 per-k direct rows, 126 CoT rows, 672 CoT-by-k rows; all five diagnostics recomputed; 66 combined tests passed. Docs were patched: aux loss is the total objective (final CE 0.355–0.553; total 0.73–1.28); std_p OOD_LONG raw lift is only partly coincidence (53.0% of examples; 61.7–62.2% of correct predictions, per-seed 61.69/61.86/62.18; 39.4% non-coincident remains above chance); HRT t=9–12 are valid horizons and compared at t=16; “adaptive” is oracle $k$-conditioned; aux is training-only oracle supervision; seeds share one dataset; prompt-key overlap is zero, while ~22% of eval examples have a table ID seen in training and ~4.3–4.4% share a `(table,start)` pair with a different-$k$ training example.

### 3.6 Coloring replication and KV-cache sensitivity

Seeds 20261227 and 20261228 ran coloring plus diversity/probes on CUDA; configs copy Phase 1 except name/seed/output. External wall 208.0 s and 178.4 s (runner 203.2/174.9 s); 13 tests passed. Three-seed validity: looped 72.1/86.9/81.8/82.5% (R1/2/4/8), std_c 73.6/85.4/87.3/91.8%, std_p 78.0%, CoT 47.7/61.0/78.7/93.2/93.2% (T=0/8/16/32/64).

- **Cost.** No-cache CoT/looped ratios: 9.58× mean [8.73, 10.91] at 50%, 35.81× [23.81, 44.43] at 80% (32.83× [25.57, 43.10] vs std_c). Optimistic KV cut these to 8.44× [8.22, 8.78] and 11.52× [8.01, 13.63] vs looped (10.55× vs std_c at 80%). Cached numbers are unimplemented analytic estimates.
- **Diversity/probes.** Direction replicated: Looped R1 and std_p most diverse (unique 2.68/2.64; entropy 0.541/0.548), std_c R8 and high-budget CoT least (1.48/1.09; 0.168/0.033), raw validity unmatched. Probe AUROC means 0.68–0.72 direct, 0.75 CoT T=0.
- **Anomalies/fixes.** Each seed regenerates its coloring split (`seed+22000`), so cross-seed SD includes data-sampling variance; direct FLOPs are identical across seeds, validity is not. On seed 20261227 one example forced at 32 emitted voluntarily at 36 under T=64, validity unchanged at 0.929 (mean trace 22.894→22.898); T=64 therefore remains non-binding on all three seeds, and what is exceptional is that T=32 forced that example. The official seed's longest greedy trace is **30 tokens (1 example), not 28 as Phase 1 `REPORT.md` said**; seed 20261228's max is 28. Phase 1 tables/JSON stayed unchanged. Probe counts were corrected from a constant to per-seed 3,223/3,184/3,191 (train/test split in artifacts). Re-evaluation verified 30 checkpoints and 42,000 paths with zero validity/no-cache-FLOP diff.

### 3.7 Stretch — D4 word reduction

Single-seed exploratory task: multiply a word in non-commutative D4 and output the element (8 classes, chance 12.5%); train L=1–4, OOD_MID 5–6, OOD_LONG 7–8. **Split deviation:** a uniform unique-word split is impossible because there are only 8 L=1 and 64 L=2 words. Feasible split: train 3,000 `{L1:4,L2:32,L3:256,L4:2708}`, IID 1,500 `{4,32,256,1208}`, OOD 1,500 each (750/750); zero overlaps; 4,500 of 4,680 words used.

The initial **30 direct / 20 CoT epochs left every condition at chance**, preserved in `calibration/s30/`; an overfit diagnostic reached 100% train accuracy by 300 epochs, so the code was learnable and the schedule undertrained. Post-hoc calibration on the same seed led to **200 direct / 250 CoT epochs**. Final run: **336.3 s (5.6 min)** CPU, **~8.9 min including calibration**; 13 tests (66 combined). `looped_adaptive_aux` reached **100% IID** (1,500 held-out words; L1 n=4), **48.8% OOD_MID** (L5 78.4%, L6 19.2%) and **11.7% OOD_LONG**; its readout tracked intermediates 100% through t=4 on IID, then decayed OOD. `looped_adaptive` and `std_c_r8` stayed ~21–22% IID, near chance OOD; `looped_r8` collapsed to constant `ELEM(3)`. `cot_l2` solved IID trace (99.5% full exact, 99.8% step) and got 86.6% IID final, but final by L=1/2/3/4 was 0/40.6/32.4/99.6% despite correct traces, and OOD failed with early markers (full exact 0%). IID no-cache cost: adaptive_aux 1.750e6 vs fixed R8 3.660e6 vs CoT 5.737e6. Exploratory single-seed mixed signal.

### 3.8 Paper and HTML build (Phase 2 hand-off build)

A single offline HTML file with data-driven tables, Plotly charts plus fallback tables, MathJax proof cards, interactive exhibits/explorer, themes, mobile layout, sorting, and print CSS. Vendored and inlined: Plotly.js 3.7.0 (MIT) and MathJax 3.2.2 (Apache-2.0); no external fonts or network. Playwright checks cover static invariants, console/page errors, requests, mobile 390 px overflow, math layout, interactions, print PDF, and screenshots.

The approved content addition places two visible, print-eligible front-matter panels directly beneath the Abstract: a seven-bullet **TL;DR — main findings** box and a four-paragraph **ELI5 — the whole thing in very simple words** box, in that order before the keywords and the existing “How to read this paper” flow. Their wording, DOM order, default visibility, print rendering and 390 px fit are checked; research results are unchanged.

Three passes: pass 1 framework preview validated **75/75**; pass 2 theory+references recorded **131/131** passed (2026-12-26T22:04:53Z) with 0 console/page errors, 19 theory cards, 20 references, 1,415 MathJax containers/0 errors, 11 Plotly charts, 51-page PDF. Pass 3 (empirical integration, diagnostics, replication, erratum, stretch, lab notebook, final audit hardening and the approved TL;DR/ELI5 front-matter panels) passed **216/216** offline Playwright/static/loader checks on both the in-paper preview and the **Phase 2 hand-off root** `LATENT_REASONING_ATLAS.html`: **0** console/page errors, **0** warnings, **0** non-file requests (one local `file://` request only), 19 theory cards and 20 references, **1,628 MathJax containers / 0 errors**, **26 Plotly charts** (including the Phase 2 comparison explorer and trajectory PCA), **20 fallback tables**, **37 screenshots**, and a **75-page PDF**. The checklist includes the comparison explorer (split/cost/metric live updates reconciled to `summary.json`), 390px mobile clipping regressions for Exhibit 2 and lab-notebook tables, and the two front-matter panels. The Phase 2 hand-off root file is a single self-contained 8.57 MiB HTML file; the chronological lab notebook itself is integrated in §9.3 of that build (8 entries, 4 tables), and no unresolved placeholder remained in that validation. **Status note:** these Phase 2 hand-off facts are superseded for the final deliverable by the Phase 3 continuation notebook (`phase3/LAB_NOTEBOOK_PHASE3.md`) and the final `phase2/paper/validation_report.json`; this Phase 2 notebook is retained as the chronology of the hand-off build.

## 4. Validation and audit ledger

| Workstream | Checks / tests | Result | Auditor |
|---|---|---|---|
| Phase 1 code/official | 41 pytest; read-only audit | 41 passed; no blockers; caveats patched | Project + independent |
| Theory atlas | C01–C19; audit then re-audit | 19/19; corrections; re-audit PASS | Project + independent math |
| Literature | 20 entries vs arXiv/venues | 20/20 verified; rejected items excluded | Project |
| Pointer pilots | 38, then 52 tests | Passed; pilots separate | Project |
| Phase 2 official | 53 tests; 720/3,840/126/672 rows; 5 diagnostics | 0 mismatches; 66 combined tests; docs patched | Independent + project |
| Replication + KV | 13 tests; 30 checkpoints; 42,000 paths | Passed; zero diff; cached ≤ no-cache | Project |
| D4 stretch | 13 tests (66 combined); calibration kept | Passed; exploratory | Project |
| Paper pass 1 | Framework validation | 75/75 | Automated validator |
| Paper pass 2 | Offline Playwright/static/loader | 131/131 (timestamp above) | Automated validator |
| Paper pass 3 | Phase 2 hand-off root atlas offline Playwright/static/loader (superseded by Phase 3 final build) | 216/216 passed; 0 errors/warnings; 0 non-file requests; 37 screenshots; 75-page PDF; comparison explorer + mobile clipping regressions + TL;DR/ELI5 front-matter checks passed | Automated validator |

## 5. Decisions and lessons learned

- **Weight tying saves parameters, not forward FLOPs.** Neither phase found a consistent per-FLOP win; report both compute- and parameter-matched controls.
- **“Adaptive” is oracle-horizon conditioning, not learned halting.** The main pointer-chasing gain came from running each example exactly $k$ loops.
- **Cycle coincidence must be designed out of evaluation.** Report non-coincident accuracy and trace correctness; prefer $t=k$ headlines.
- **Aux supervision is not free reasoning.** It helped IID (+6.7 pp, uneven seeds) and loop readability (partly by construction), not long-horizon OOD.
- **CoT's oracle trace and 8-layer baseline explain much of its cost.** Early OOD markers and unscored trace faithfulness limit comparisons.
- **Cache accounting changes the 80% cost story ~3×.** CoT/looped fell from 35.8× to 11.5× under optimistic KV.
- **Conditional diversity is not validity-matched diversity.** Raw validity/reach-K differ, and conditional metrics can reverse production rankings.
- **Three seeds change magnitudes, not the story.** Pilot-retry ordering held, but seed 0 adaptive_aux IID rose 55.5%→69.5% from 6k→12k; official IID spread was 61.9–76.3%.
- **Split variance can masquerade as seed variance.** Coloring regenerates splits per seed; pointer chasing shares one dataset. Probe counts changed with splits (3,223/3,184/3,191); the single-constant metadata was fixed and tested.
- **Pilots and post-hoc calibration must be disclosed.** Weak pilot learning and cycle coincidence changed design; stretch's chance 30/20 result was preserved, its 200/250 extension and infeasible literal split documented.
- **Audits improve honesty even without numeric errors.** Independent audits triggered wording fixes; an erratum corrected the Phase 1 maximum trace 28→30.
- **Keep negative/partial results.** Geometry OOD near floor, fixed-R8 non-coincident OOD, stretch L≥6 failure, and CoT early exits are findings.

## 6. Reproducibility

Run from `D:\repos\NovelAI\looped-latent-poc` with `D:\python312\python.exe`. Synthetic data only; no pretrained models or external data.

```powershell
# Phase 1
D:\python312\python.exe -m pytest -q
D:\python312\python.exe -m src.run_all --config configs/default.json

# Phase 2 tests, official run, summary rebuild
D:\python312\python.exe -m pytest phase2/tests -q
D:\python312\python.exe -m phase2.experiments.run_experiment --config phase2/configs/official.json
D:\python312\python.exe -m phase2.experiments.summarize --config phase2/configs/official.json --output-dir results/phase2/official

# Theory checker (from any directory)
D:\python312\python.exe D:\repos\NovelAI\looped-latent-poc\phase2\theory\check_theory.py

# Coloring replication, aggregation, KV sensitivity, tests
D:\python312\python.exe -m src.run_all --config phase2/replication/configs/replication_seed_20261227.json --only diversity --device auto
D:\python312\python.exe -m src.run_all --config phase2/replication/configs/replication_seed_20261228.json --only diversity --device auto
D:\python312\python.exe -m phase2.replication.aggregate_replication
D:\python312\python.exe -m phase2.replication.kv_cost_sensitivity
D:\python312\python.exe -m pytest phase2/replication/test_replication.py -q -p no:cacheprovider

# D4 stretch and tests
D:\python312\python.exe -m phase2.stretch.run_stretch --out results/phase2/stretch --device auto --force
D:\python312\python.exe -m pytest phase2/stretch/test_stretch.py -q

# Phase 2 hand-off root atlas build and validation (superseded by Phase 3 final build)
D:\python312\python.exe phase2\paper\build_paper.py --out LATENT_REASONING_ATLAS.html --phase2-manifest phase2\paper\phase2_manifest.json
D:\python312\python.exe phase2\paper\validate_preview.py --target LATENT_REASONING_ATLAS.html

# In-paper preview build and validation
D:\python312\python.exe phase2\paper\build_paper.py --phase2-manifest phase2\paper\phase2_manifest.json
D:\python312\python.exe phase2\paper\validate_preview.py --target phase2\paper\preview.html
```

**Artifact map.** Phase 1: `results/default/`, `REPORT.md`, `results/pilot_validation/`, `results/smoke/`. Theory/literature: `phase2/theory/`, `phase2/literature/`. Pointer chasing: `results/phase2/{iteration/pilot,iteration/pilot_retry,official}/` (official: 27 checkpoints, 5 diagnostics). Replication/cache: `results/phase2/replication/` plus two seed dirs. Stretch: `results/phase2/stretch/` with `calibration/`. Paper: `phase2/paper/`, `preview.html`, `validation_report.json`, `screenshots/`; final root `LATENT_REASONING_ATLAS.html`.

## 7. Open limitations and next experiments

This was the Phase 2 hand-off snapshot: a tiny synthetic study with analytic FLOPs and no forecast, in which geometry remains single-seed, coloring has three seeds with regenerated splits, pointer chasing supplied $k$ by oracle with training-only aux supervision, diagnostics are seed-0 selected, and the split is prompt-key rather than table-level disjoint. Phase 3 later added a clean table-disjoint benchmark, learned-halting arms, an implemented KV cache with measured CPU latency, causal-monitoring experiments and an implicit-depth pilot; see `phase3/LAB_NOTEBOOK_PHASE3.md` for what changed and what remained open.

Next experiments mirror the paper: learn horizon selection instead of supplying $k$; seek a consistent per-FLOP looping win across seeds and schedules; test composition and length extrapolation beyond the same function distribution; compare CoT with an implemented KV cache, wall-clock timing, matched depth/supervision, and scored trace faithfulness; test validity-matched diversity on larger solution spaces; run causal multi-seed diagnostics; scale to independent datasets and more seeds. Stretch needs multi-seed replication with a pre-registered schedule and balanced feasible length split.
