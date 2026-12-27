# Vendored sources and data provenance

**Final deliverable:** `LATENT_REASONING_ATLAS.html` at the repository root is the single offline-capable **Phase 3 final** HTML paper — **9,739,553 bytes (9.29 MiB)**, SHA-256 `5cf7e85a0e3ec7024da6771b82ac2e66ddcdd3ffb5733ecafa36b688957a9ea8`. `phase2/paper/preview.html` is byte-identical for this build. At build time `build_paper.py` + `phase2_data.py` + `phase3_data.py` inline every runtime asset listed below; validation makes zero network requests when opened via `file://` (one local `file://` request only). The full manifest loads all Phase 2 and Phase 3 workstreams, official Phase 3 clean-split + learned-halting results, both lab notebooks, and the additive W.O.F.T. hero verdict badge linked to the claim scorecard.

Final validation: **277/277 checks passed** on the root target; 0 console errors, 0 page errors, 0 warnings, 0 failed/non-file requests; 26 theory cards (19 Phase 2 + 7 Phase 3), 20 references, 2,089 MathJax containers / 0 errors, 33 Plotly charts, 25 fallback tables, 64 screenshots and a 106-page PDF.

## Vendored runtime libraries

| Library | Version | Local file | Size (bytes) | SHA-256 | License | Source |
|---|---|---:|---:|---|---|---|
| MathJax `tex-svg.js` | 3.2.2 | `vendor/mathjax/tex-svg.js` | 2,108,580 | `d4295dc33744836935c1399feece5159577b34c5c8ffb9f1c6324cd82e03a882` | Apache-2.0 (`vendor/mathjax/LICENSE.txt`) | Downloaded 2026-12-26 from the official MathJax npm package; declared version in `tex-svg.js` |
| Plotly.js bundle (`plotly.min.js`) | plotly.js v3.7.0 (shipped in Plotly Python 6.9.0) | `vendor/plotly/plotly.min.js` | 4,851,164 | `8ef4c6ab1369f0019611cbcd2d5b8aafef23e5d19ef58c39d4b4249831fe2180` | MIT (`vendor/plotly/LICENSE.txt`) | Copied from the installed Plotly Python 6.9.0 package (`plotly/package_data/plotly.min.js`) |

License notices are kept next to the vendored files. MathJax is configured for `tex-svg` with global SVG font cache and no menu; glyphs are embedded in SVG so no webfont requests occur. Plotly is initialised with `displayModeBar: false`, `responsive: true` and themed by `static/charts.js`. No external fonts are used: typography relies only on system serif, sans-serif and monospace stacks.

## Phase 1 data and narrative sources (read-only)

| Source | Used for | Notes |
|---|---|---|
| `results/default/summary.json` | Every Phase 1 table, all six Phase 1 figures, headline ratios and counts in prose, data hashes in Appendix 10.1 | Loaded at build time; SHA-256 prefix recorded in the page |
| `configs/default.json` | Phase 1 model/run configuration, seed, parameter/FLOP calculator defaults | Read-only |
| `REPORT.md` | Phase 1 claim scorecard, protocol caveats, verification notes, official-run facts; erratum claim text (`no test trace exceeded 28 tokens`) parsed to build the erratum callout | Narrative only; not modified; Phase 1 erratum record retained |
| `README.md` | Phase 1 model summary, FLOP counter description, task descriptions, limitations; Phase 3 atlas pointer at top | Narrative only |
| `src/tasks_geometry.py` | \(D_4\) matrix order (indices 0–7), split counts (7 / 28 / 196), transform conventions; also the \(D_4\) group imported by the stretch probe | Read-only |
| `src/models.py` | Exact Phase 1 parameter accounting for Exhibit 1 | Read-only |
| `src/flops.py` | Analytic per-block and LM-head FLOP formulas for Exhibit 1 | Read-only |

## Manifest and loaded Phase 2 artifacts

Manifest: `phase2/paper/phase2_manifest.json` is **`phase3-paper-manifest-v2`** — **3,540 bytes**, SHA-256 `8882468247994945cb6630a15c69c6bcbeea9aadc7b59e7f886bf5d7aad589f8`. It supplies the Phase 2 artifacts below plus the Phase 3 block (theory, cost, monitoring, implicit, official with `status: "integrated"`, and `phase3.lab_notebook`). Paths are resolved relative to `phase2/paper/`. `phase2/paper/phase2_static_manifest.json` (399 bytes, SHA-256 `a55f00fdb1e7dc67d8fded2b6976869af10c0d39f7795101ca8ae3a4a365041f`) remains only the legacy partial manifest (theory + literature; empirical sections unsupplied) exercised by the validator.

### Theory and literature

| Artifact | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `phase2/theory/proofs.json` | 83,178 | `8c185d28bc8c9fd37dcfad9ceb2f46124cd68fd9c80194f7010b39db96c15655` | All 19 Phase 2 proof cards in §6.1; rendered through Markdown+MathJax |
| `phase2/theory/THEORY.md` | 129,011 | companion (read-only) | Scope caveats and framing distilled in `THEORY_CAVEATS` |
| `phase2/theory/CHECK_RESULTS.md` | 13,694 | companion (read-only) | 19/19 checker result (C01–C19), post-audit revision 2026-12-26 |
| `phase2/theory/README.md` | 8,055 | companion (read-only) | Schema notes and careful-wording caveats |
| `phase2/literature/references.json` | 17,375 | `30001b165c4fe7acadb7029e5d2941e845b0ed4537f96d749bc10ac2a1547589` | 20 verified entries in §2 and §9 |
| `phase2/literature/REFERENCES.md` | 27,606 | companion (read-only) | Five-theme organisation, positioning note, excluded/unverified list |

### Official 3-seed pointer-chasing results (Section 6.2)

| Artifact | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `results/phase2/official/summary.json` | 5,286,092 | `8131b912e8cd36781bc20959125268a511fd482cb30cfc672940d5f7d27fa02c` | Source for all Phase 2 outcome tables/figures (schema `phase2-summary-v2`): 27 runs, 9 conditions, 3 seeds, aggregates, costs |
| `results/phase2/official/summary.md` | 24,408 | `5d9f46ca14b747228a64b38f5684af36e9097c3b48d1bcf9f54238720145fbab` | Human-readable companion loaded for provenance only; numbers come from JSON |
| `results/phase2/official/data/{train,iid,ood_mid,ood_long}.npz` | small arrays | (not embedded) | Read at build time to compute table-ID reuse (~22%) and `(table,start)` pair reuse (~4.3–4.4%); prompt-key overlap is zero in `split_meta.json` |
| `results/phase2/official/data/split_meta.json` | — | (not directly loaded) | Split metadata mirrored in `summary.json → meta.data` |

The build derives Phase 2 Tables 9–13, Figures 6–9, all §6.2 facts and captions. No-cache = logical unpadded positions; KV cached = unimplemented optimistic analytic hypothetical. Phase 2 KV prefill uses a last-position-only LM head when budget > 0, unlike the Phase 1/colouring all-prefill convention; absolute KV numbers are not conflated across phases.

### Seed-0 diagnostics and trajectory payload (Section 6.3)

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `results/phase2/official/diagnostics/looped_r8/aggregate.json` | 103,499 | `853c74243b190302fc094f824a05cdd229f58da08f0d533a938515c6bce14f21` |
| `results/phase2/official/diagnostics/looped_r8/examples.json` | 2,297,232 | `17605c61b6fe6aa9da2c3984b2ea7071e70b2bd890b8d762f45c6478696e75a3` |
| `results/phase2/official/diagnostics/looped_adaptive/aggregate.json` | 103,773 | `9099e4338f6098710a6ae9e6d36e6ea11ce8b24ff081080db8512f813639c88a` |
| `results/phase2/official/diagnostics/looped_adaptive/examples.json` | 2,285,793 | `781ab504d96649e3894b560a0731740e7bd5eb62db308c6d9dd2c1d1b96f6f49` |
| `results/phase2/official/diagnostics/looped_r8_aux/aggregate.json` | 103,317 | `cd276fe22f89446ce05bce7211621492ed03781ad8f9e0027deb4af8ee0e87e7` |
| `results/phase2/official/diagnostics/looped_r8_aux/examples.json` | 2,291,994 | `5745014c7a9b347a4fb59a2f3794eff6fd1804b36ead841bc92615e98077744e` |
| `results/phase2/official/diagnostics/looped_adaptive_aux/aggregate.json` | 103,781 | `74ba50090108ade867c55d224c42400cab15c6234ee74ca99fe00894ac41f045` |
| `results/phase2/official/diagnostics/looped_adaptive_aux/examples.json` | 2,278,628 | `fdbd35e9cdc7204898d92420c4199c12d81ce65146b3621251ccd356934c1ce8` |
| `results/phase2/official/diagnostics/hrt/aggregate.json` | 140,896 | `90e36ee869d7d038c294491e18695e3496255d02068e553bc8775e3e64447d33` |
| `results/phase2/official/diagnostics/hrt/examples.json` | 3,405,944 | `438e3bbd3f9c1637c88b8ab9033f75602352297c5f7f5dcae87ed3b488a2da98` |

The generated trajectory payload embedded in the page (`<script id="p2-trajectory-data">`) is **822,758 bytes** and is derived deterministically from these files: for each of 5 targets × 40 selected examples it retains uid/split/index/table/start/k/cycle, iterate trajectory, PCA coordinates, and per-loop logit-lens, norm/cosine, pointer, attention table masses/argmax/aligned-heads plus target mean series. Raw 64-d hidden vectors, full `4 × prompt` attention rows and prompt token arrays are pruned. Seed-0 selection only: 38 IID + 1 OOD_MID k=12 + 1 OOD_LONG k=16.

### 3-seed colouring replication + optimistic KV sensitivity (Section 6.4)

| Artifact | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `results/phase2/replication/replication_summary.json` | 174,885 | `42c6ac6cf991647ca81c66072f65ca1c7476eb1c09787955aedc887dacf23f4f` | 3-seed validity, matched-validity no-cache ratios, diversity, probes, caveats |
| `results/phase2/replication/replication_summary.md` | 15,227 | `5d2508ff8c74eb233af84b34efb9fe5835564de206b4a9af92c9eea3a39e6c78` | Companion loaded for provenance only |
| `results/phase2/replication/kv_sensitivity.json` | 134,716 | `cc038d8bcb363dcbf73467898810ecb54dc88b022e1f7f4ee0542c7afcfd3c07` | Re-evaluated cached FLOPs, cached/no-cache matched ratios, verification, trace histograms used for erratum |
| `results/phase2/replication/kv_sensitivity.md` | 14,465 | `31b6523722a4933b3fc394c1a657ed741d81c8f6ea5c0db9c9f13452290804b6` | Companion loaded for provenance only |

These drive Phase 2 Tables 15–18, Figures 13–15, §6.4 facts, the erratum in §6.5 (and the Section 4 note). Seeds 20261226 (official) and 20261227/20261228 (replication, CUDA) each have their own colouring split; SDs are descriptive (ddof=1, n=3). Optimistic cached counts assume an exact KV cache, one prefill, single-token decode, and ignore cache memory/bandwidth/kernel/sampling overhead; they are not measured runtime. Verification: 30 checkpoints re-evaluated, 42,000 example paths checked, 7/7 verification flags passed, zero max differences.

### Exploratory single-seed D4 word-reduction stretch (Section 6.6)

| Artifact | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `results/phase2/stretch/summary.json` | 99,370 | `f07e8b9c84f8d573d1d2d31f4a40d2ec7a07b842771850940437d8c7c9c53d40` | Five conditions, headline/by-L, loop sweep/readout, CoT budgets, timings |
| `results/phase2/stretch/summary.md` | 12,250 | `eb4f1e61a43fa04bf4b3359b6ace7a0278cfe761a2efed01c9ecd1a5df9a224b` | Companion loaded for provenance |
| `results/phase2/stretch/data/split_meta.json` | 5,108 | `63fcedd78f5f62a3b8d469638e91eba309ee0d8f2e24850384fb1d1a2a9d1c5e` | Split sizes, L histograms, zero overlaps, universe, D4 axiom checks |
| `results/phase2/stretch/calibration/calibration_summary.json` | 7,644 | `275cea3313c45edd650d7c7f2988d46175ef01dabd506ebb833d6ae047fea3ab` | Initial 30/20-epoch run values, calibration runs, chosen post-hoc schedule |
| `phase2/STRETCH_NOTES.md` | 28,688 | `5868354c63e79fbe2aba671918d8c9e0e24a8a92fa6b59fa886f7fa0712ccee4` | Protocol/calibration narrative; read for test counts (13 / 66) and total CPU incl. calibration (~8.9 min); numeric results come from JSON |

These drive Phase 2 Tables 19–20, Figure 16 and §6.6. The stretch is a single-seed (20261226) CPU exploratory pilot and is not part of the official Phase 2 study. The 30/20-epoch initial run is preserved under `results/phase2/stretch/calibration/s30/`; the final 200/250-epoch schedule was chosen post hoc on the same seed.

## Phase 3 final artifacts (audited and dynamically loaded)

The Phase 3 files below are read by `phase3_data.py` at build time. Official results are active (`phase3.official.status = "integrated"`). The cost artifact is schema `phase3-cost-latency-summary-v2` with the quiet CPU rerun as primary and old shared-load run1/run2 retained for provenance. `halt_ponder_b0` collapse is pilot-only single-seed and not an official arm; the pilot is shown only in a clearly labelled non-official provenance note.

| Artifact | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `phase3/theory/proofs_phase3.json` | 29,825 | `2a3f13664c286bac16b28a00a1824d33753e15ec9c6ff6349338c03ccda15a7f` | 7 Phase 3 proof cards (same 9-field schema); rendered in §7.1; D01–D08 checker 8/8, re-audit PASS |
| `phase3/theory/THEORY_PHASE3.md` | 36,045 | `2747b3c15bc808b4cd2d16022adb4521c41fe67bd9f5d98058339fe1832b32c6` | Authored notes companion |
| `phase3/theory/CHECK_RESULTS_PHASE3.md` | 7,647 | `00930b49efbec856edceb3f7c208a3126db692ef6683ce9e09a6ab50d15b5d58` | Checker D01–D08 8/8 report |
| `phase3/theory/README.md` | 7,306 | `531e8c1acd94f49c32e4c4851396bc6e40bcc14942782f4862c2da46243fd020` | Wording cautions / navigation |
| `phase3/theory/check_phase3_theory.py` | 28,808 | `8a4f3475ad54baef8cb63d9404da3bd772feef70cb10ebb947d94eae7920ceb9` | Standalone checker D01–D08 |
| `results/phase3/official/summary.json` | 938,132 | `478b2409a1ca3294c61d9753df97aede4c397e7fe78c11120e9e8720b810e7da` | Official 7-condition × 3-seed run (21 runs, 441 direct / 63 CoT / 18 halting rows, 96 by-k, 288 loop-target rows; `phase3-summary-v1`); audited 0 issues |
| `results/phase3/official/summary.md` | 17,233 | `7998374b950a5aa022b3832f590cd57fefb3e8d35ff3a7226ce40346680be1eb` | Human-readable official companion (provenance only) |
| `results/phase3/official/data/split_meta.json` | 5,250 | `f4971e2b3208d27b105aa62f43a163a3d9214be2cbca7adfb9cf11aaa0db163d` | Official clean table-disjoint split metadata/pool hashes |
| `phase3/configs/official.json` | 2,530 | `b0a52d1b3938186f4ec82aa88ecb2171a09d8af517bbdf1816165a652a57fae8` | Official 7-condition × 3-seed design |
| `phase3/OFFICIAL_NOTES.md` | 55,702 | `96161271eec5fe894d6300e6564e0c2bf943ed70766e368345e9a1f241f3d746` | Official notes with audit corrections/caveats |
| `results/phase3/pilot/summary.json` | 554,679 | `1c96c9c94175946b77d2197b8307d1b953ca3df4624eddecaef66e865fc8ddb2` | Single-seed 6k pilot; labelled non-official provenance only |
| `results/phase3/cost/latency_summary.json` | 874,086 | `08a1148c2b04e78b49f234e0ef4a9955538cfc3b96128347f89a1c3fd6dd4adc` | Cost v2: verification summary, CoT/direct timings, matched validity (quiet primary) |
| `results/phase3/cost/latency_summary.md` | 42,010 | `2bcdb4c0236a497b42f378518e6fac77317996fd28629f9a048c016736d8cef1` | Human-readable cost summary (not embedded) |
| `results/phase3/cost/verification.json` | 209,126 | `828bc441aa14c1044556ca82c0e57b16df547237822e06dd998ec9b8312d951f` | Full cached-vs-no-cache parity checks (45 rows) |
| `results/phase3/cost/benchmark_raw_quiet.json` | 492,496 | `780695000601018796574f39fa3d77d6a771dd02432a48a0293b6626396f54c2` | Primary quiet CPU benchmark raw provenance |
| `results/phase3/monitoring/monitoring_summary.json` | 685,288 | `bb49c7cc92a4fa1296e202d04dd70c00c8ce4904e7af056854d776d53ae8c6a8` | Patching, CoT corruption, hidden probe, state-only baseline; audit-corrected |
| `results/phase3/monitoring/monitoring_summary.md` | 23,194 | `b7f4be08f55f00fd83e6630e9e1d4a5567bc8873a502d067f131b5dd3d1e9128` | Human-readable companion |
| `results/phase3/monitoring/exp1_patching_pairs_s0.csv` | 1,148,908 | `f0a2a5222c113685ce6c2b6b38d409e3c5296603621f9d0ad801b894569055db` | Seed-0 pair rows; 3,926 informative rows embedded |
| `results/phase3/implicit/summary.json` | 127,297 | `95efb318d7effcb9f1931b4f8c3baf27a3cac9e1bf7c3508d6d1631ef1304adf` | Exploratory implicit-depth pilot (7 conditions) |
| `results/phase3/implicit/summary.md` | 6,518 | `282599aab453e28c5d1b1cd028edbbe1c337c3a677d320b995245cd7d3791a25` | Human-readable companion |
| `phase3/IMPLICIT_NOTES.md` | 22,628 | `2c3eae0de9af2228b5e77ed2d311abd842b9f9136bd700f31010d104afebbe7e` | Audit-corrected pilot notes/caveats |
| `phase3/MONITORING_NOTES.md` | 64,031 | `9ea3ce5ce6ae7a2399b1a821931c91e3a2cfdb2e581a8d122d5812ed16bff194` | Monitoring scope/corrections |

Key dynamically loaded facts: official run 21 runs, CPU 3,428.0 s = 57.1 min; clean split 31,104 train pool / 15,552 eval pool, 12,000 train / 2,000 per eval, 10,008 unique train tables, max reuse 5; clean-vs-Phase-2 deltas descriptive (both pools changed). Cost verification 89,985/89,986 exact + 1 diagnosed float32 near-tie (tie-aware 100%); T=0 measured speedup 0.69–0.72× (cached slower); T∈{8,12,16} measured 1.34–1.52× vs analytic 4.05–7.65× on the same budgets (measured/analytic 0.18–0.35); matched-50% measured CoT/direct ratios 0.96–2.05× (no-cache ms) and 1.33–2.40× (implemented/cached); 80% n/r.

## Chronological lab notebooks (rendered in §10.3)

| Artifact | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `phase2/LAB_NOTEBOOK.md` | 26,383 | `4b8c8485b0317a2fcb4a96f2fee93577ff42258536bf830abad23cd918c06c03` | Phase 2 hand-off notebook (8 dated entries, 3,534 words, 4 tables, 1 code block); §3.8/ledger labelled Phase 2 hand-off/superseded by final Phase 3 build; rendered as `#lab-notebook` |
| `phase3/LAB_NOTEBOOK_PHASE3.md` | 28,858 | `5a8bd34ccf4df49e7cacd420ff509f71e4d203533a4dc25a7cd9b776c7d1a640` | Phase 3 continuation notebook (7 chronological entries, 3,797 words, 3 tables, 1 code block; validation ledger, decisions, reproducibility, final build status); rendered as `#lab-notebook-phase3` |

Both notebooks are rendered at build time with Markdown+TeX, wrapped tables and root-relative source-artifact links. The Phase 3 notebook's `## Final build status` records the final validation facts (277/277, 0 errors/warnings/non-file, charts/MathJax/fallback counts, 64 screenshots, 106-page PDF) and states that final atlas/PDF byte sizes and SHA-256 live in `phase2/paper/validation_report.json`, `README.md`, this file and `phase2/paper/README.md` (embedding a file's own hash changes it). Final root: 9,739,553 bytes, SHA-256 `5cf7e85a0e3ec7024da6771b82ac2e66ddcdd3ffb5733ecafa36b688957a9ea8`; final PDF 7,026,002 bytes, SHA-256 `4a11bb8a31ca0e3bd16edc06948dabe686a52615a918216cd93cc8e25a11b5d4`; report 65,966 bytes, SHA-256 `30710ff1cb6fba3105e1c74092c4b0d039cbc50e6e4dc3397e6fd87ccdeade34`.

## Build inputs and outputs

- Generators: `phase2/paper/build_paper.py`, `phase2/paper/phase2_data.py`, `phase2/paper/phase3_data.py` (Python 3.12, Jinja2, Plotly Python 6.9.0, markdown-it-py 4.2.0, BeautifulSoup, NumPy).
- Templates: `templates/paper.html.j2`, `templates/macros.html.j2`, `templates/sections/01_*.j2`–`09_appendix.html.j2`, including `06_2_results`, `06_3_diagnostics`, `06_4_replication`, `06_5_erratum`, `06_6_stretch` and new `07_phase3.html.j2`; Discussion/References/Appendix renumbered §8/§9/§10.
- Local CSS/JS: `static/paper.css`, `charts.js`, `exhibits.js`, `trajectory.js`, `comparison.js`, `phase3.js` (new: real-cost, patching/pair, official halting/compute explorer), `paper.js`.
- Validator: `phase2/paper/validate_preview.py` (Playwright Python 1.61, Chromium 149; supports `--target`, `--report`, `--screenshots-dir`; headless loader/static/browser/mobile/print tests). **277 checks** on the final root target, including official table reconciliation, mandatory official-audit caveats, active halting explorer, clean-vs-Phase-2 chart, **all 3,926 embedded informative pair rows reconciled field-by-field against the CSV** with fail-loudly missing-column/blank-value tests and Playwright pair-inspector first/mid/last assertions, corrected trace-seed/cost-range/mirror/raw-OOD/fixed12-FLOPs copy checks, additive Phase 3 ELI5 sub-block exact-copy/order/desktop/mobile/print checks, additive W.O.F.T. hero verdict badge exact-copy/order/link-resolution/accessible-label/emblem-integrity/desktop-containment/mobile-390px/dark-theme-contrast/print checks, 26 theory cards (19+7), 11 TL;DR bullets / existing 5 ELI5 paragraphs + nested five-point sub-block + additive W.O.F.T. hero verdict badge linked to #table-scorecard, both notebooks, 390px mobile fit, print visibility and all prior regressions.
- **Final root atlas:** `LATENT_REASONING_ATLAS.html` — **9,739,553 bytes (9.29 MiB)**, SHA-256 `5cf7e85a0e3ec7024da6771b82ac2e66ddcdd3ffb5733ecafa36b688957a9ea8`. **Preview:** `phase2/paper/preview.html` — byte-identical for this build (same size/hash).
- **Final validation report:** `phase2/paper/validation_report.json` (root target; 277/277 checks; 0 console/page errors; 0 warnings; 0 failed/non-file requests; one local `file://` request; 26 theory cards; 2,089 MathJax containers / 0 errors; 33 Plotly charts; 25 fallback tables; 64 screenshots; 106-page PDF; 65,966 bytes, SHA-256 `30710ff1cb6fba3105e1c74092c4b0d039cbc50e6e4dc3397e6fd87ccdeade34`).
- **Final screenshots / print proof:** `phase2/paper/screenshots/` (64 PNGs including new Phase 3 official baseline/CoT-trace/halting/clean-vs-Phase-2/explorer/caveats/pilot/notebook and mobile captures, refreshed `01_desktop_top.png`/`09_mobile_top.png` hero captures, and dedicated `63_desktop_woft_badge.png`/`64_mobile_woft_badge.png` close-ups + 106-page `print_preview.pdf`, 7,026,002 bytes, SHA-256 `4a11bb8a31ca0e3bd16edc06948dabe686a52615a918216cd93cc8e25a11b5d4`); never embedded in the HTML.
- **Historical prep artifacts:** `phase2/paper/phase3_prep_validation_report.json` and `phase2/paper/phase3_prep_screenshots/` remain as the prior prep-pass record (259 checks, 49 screenshots, 95-page PDF) and are superseded by the final report/screenshots above.

## Explicit non-sources / caveats

- **Official audit caveats:** Ponder arm is a Ponder-style mixture loss without KL/geometric prior, reconstruction or halt labels (not canonical PonderNet); `halt_ponder_aux_b0` has no halting supervision (β=0, aux=1; hazards shaped only through mixture CE); hard accuracy uses z_t*, mixture integrates all 16 loops and is uncharged to cost. Ponder-style + aux is not an efficient-halting win and does not dominate the oracle-horizon baseline. HALT-BCE is one specific scheme (target hazard 1 only at t=k, 0 elsewhere incl. t>k; all-16-loop hold-target CE; λh=2; no per-example masking) and its weak answer accuracy / failed OOD horizon extrapolation are associations under this parameterization, not a general impossibility claim. Costs are analytic as-if-hard-halted at t*; actual `forward_loops` runs all 16 loops; mixture uncharged; savings are not measured runtime/energy; two distinct threshold rules apply; adaptive baselines run oracle t=k and are not learned halting; quote non-coincident OOD for halting/fixed-t rows.
- **Clean split / CoT:** train↔eval table IDs and all prompt keys disjoint; eval splits share common eval pool with disjoint k ranges (eval–eval overlap 236/227/221 informational); train reuse max 5; same clean dataset across seeds/conditions; looped/halting arms share offset 8, `std_c_r8` offset 18 and `cot_l2` offset 42 unpaired; n=3 descriptive, no significance claims. CoT clean T=8 IID trace exact 97.1% (seeds 99.9/89.7/89.4) vs Phase 2 100%; OOD_LONG mean trace 2.72 vs needed 12–15 (mean 13.5), prefix 51.2%, step 58.2%, full 0.0%, marker 79.5%; CoT is 2-layer with effective cutoffs {0,1,2,4} for k≤8; raw OOD final partly cycle coincidence. `oracle_horizon_accuracy_tk` and `final_t16_accuracy` are model diagnostics, not halting-policy accuracy.
- **Pilot vs official:** official 21-run 3-seed results are the only headline evidence; single-seed 6k pilot appears only as labelled non-official provenance, and `halt_ponder_b0` collapse stays pilot-only and is excluded from official arms.
- **OFFICIAL_NOTES.json errors:** original prose errors in Phase 2 `OFFICIAL_NOTES` are not used for any number; the build reads JSON artifacts. `OFFICIAL_NOTES.md` is read only for test counts/audit caveats. Phase 3 official notes were independently audited (0 issues) and minor caveat/wording fixes applied.
- **Audit split-reuse discrepancy (resolved):** the Phase 2 audit message cited “86–88% of eval examples” for `(table,start)` reuse; recomputation from `data/*.npz` gives 22.3%/22.2%/22.9% of eval examples whose table ID appears in training and 4.3%/4.4%/4.3% sharing a `(table,start)` pair with a different-k training example (prompt-key overlap zero). The project owner verified these values; the paper and root docs use them.
- **Stretch / implicit scope:** Phase 2 D4 stretch is single seed with post-hoc schedule extension and non-uniform split; Phase 3 implicit-depth pilot is single seed, 6k train, K≤5, simplified Ponder-style objective without std_c/CoT baselines; both are exploratory and do not enter official headline conclusions.
- **Cache accounting:** Phase 2 KV-cached FLOPs are optimistic analytic hypotheticals. Phase 3 §7.3 implements a real preallocated per-layer KV cache for `cot_l2` with verified output parity (89,985/89,986 exact + 1 float32 near-tie; tie-aware 100%) and single-stream CPU batch=1 timing (quiet rerun primary, robustness runs retained); measurements are toy-setup latency, not production throughput/energy/GPU latency.
- **Phase 3 audits:** theory addendum independent re-audit PASS with cleanups applied; cost quiet rerun/audit corrections incorporated (`phase3-cost-latency-summary-v2`); monitoring/implicit notes corrected per audit. All Phase 3 artifacts read dynamically at build time.
- **Root files:** `LATENT_REASONING_ATLAS.html` was rebuilt and revalidated for this final Phase 3 delivery; root `README.md` updated with the Phase 3 atlas pointer/counts/hash. `REPORT.md` is retained as the Phase 1 narrative/erratum record and does not carry the Phase 3 atlas pointer; `phase2/LAB_NOTEBOOK.md` and `phase3/LAB_NOTEBOOK_PHASE3.md` were updated as specified, and no research result JSON/CSV was modified. The additive W.O.F.T. hero verdict badge update touches only paper template/CSS/validator/docs/notebooks and the generated atlas/report/screenshots/PDF artifacts.
