# Latent Reasoning Atlas — interactive paper (Phase 3 final)

## Final deliverable

The single self-contained offline paper is

**`D:\repos\NovelAI\looped-latent-poc\LATENT_REASONING_ATLAS.html`** — **9,739,553 bytes (9.29 MiB)**, SHA-256
`5cf7e85a0e3ec7024da6771b82ac2e66ddcdd3ffb5733ecafa36b688957a9ea8`.

`phase2/paper/preview.html` is kept byte-identical to the final root atlas. Open either file directly in any modern browser; it requires no server, network or local runtime files. All tables, figures, MathJax, Plotly, interactive widgets, official Phase 3 results and both notebooks are inlined.

The final Phase 3 pass includes:

- **§7 Phase 3 — Learned Halting, Real Costs, and Causal Monitoring**:
  - **§7.1** 7-card Phase 3 theory addendum (3 themes; 1 theorem, 1 lemma, 5 propositions; D01–D08 checker 8/8 passed, independent re-audit PASS, cleanups applied). Combined proof atlas: **26 cards** (19 Phase 2 + 7 Phase 3).
  - **§7.2** Official 3-seed clean table-disjoint benchmark + learned-halting study (7 conditions × 3 seeds = **21 runs**, CPU 57.1 min, independent audit 0 issues). Active results: direct baseline table (12 rows), CoT T=8 trace metrics (3 rows), halting/compute table (6 rows; t*, mean k, MAE, under/exact/over, E[t], saved loops, analytic costs), clean-vs-Phase-2 comparison (15 rows incl. deltas and CoT T=8), active interactive halting/compute explorer, clean-split pools/hashes/reuse metadata, mandatory official-audit caveats, and a clearly labelled non-official single-seed pilot provenance note.
  - **§7.3** Real-cost lab: implemented preallocated per-layer KV cache, parity verification (89,985/89,986 exact + 1 diagnosed float32 near-tie; tie-aware 100%), quiet-primary CPU latency benchmark (`phase3-cost-latency-summary-v2`, shared-load run1/run2 retained for provenance), measured-vs-analytic explorer, matched-validity table and caveats.
  - **§7.4** Causal monitoring: toy latent-state patching (3 models × t=1..3 × 3 seeds; 3,926 informative seed-0 pairs embedded), interactive patching explorer + pair inspector, state-only probe baseline, CoT trace corruption verifier/tables and hidden-probe note; no safety claim.
  - **§7.5** Exploratory implicit-depth negative pilot (single seed, K≤5, simplified Ponder-style objective; not a headline claim).
- **Front matter / TL;DR / ELI5:** title/metadata, hero, edition, status cards, roadmap and Abstract refreshed for Phase 3. The approved **TL;DR — main findings** panel preserves the existing 7 bullets verbatim and appends 4 Phase 3 bullets (**11 total**); **ELI5 — the whole thing in very simple words** preserves the existing 4 paragraphs and appends 1 Phase 3 paragraph (**5 total**), followed inside `#eli5-main` by the additive nested **`#eli5-phase3`** sub-block (“ELI5 — the latest Phase 3 findings in plain words”: intro, five bold-lead-in points, closing “Bottom line:” line). All existing paragraphs/bullets are unchanged; both panels remain directly beneath the Abstract, print-visible and mobile-fitted. The additive **W.O.F.T.** hero verdict badge (“NOT A WASTE OF FUCKING TIME”; microcopy “Verdict · Phase 1–3 evidence”) sits inside `.emblem-wrap` directly after the looping-lattice emblem and caption, links to the claim scorecard (`#table-scorecard`), and is exposed to assistive tech while the decorative SVG is `aria-hidden`; existing title/abstract content is untouched.
- **Two notebooks in §10.3:** Phase 2 hand-off notebook (`phase2/LAB_NOTEBOOK.md`; 8 entries, 4 tables, labelled as Phase 2 hand-off/superseded) and Phase 3 continuation notebook (`phase3/LAB_NOTEBOOK_PHASE3.md`; 7 entries, 3 tables, validation ledger and final build status), plus updated provenance and manifest tabs.
- **Discussion §8:** Phase 3 findings and a dedicated Phase 3 limitations table added; prior Phase 1/2 content preserved.
- **No pending placeholders:** the manifest sets `phase3.official.status = "integrated"`; all workstreams are loaded and no pending cards/chips remain in the final root.

## Final validation (root target)

- **277 / 277 checks passed**; **0** console errors, **0** page errors, **0** warnings, **0** failed requests and **0** non-file requests (one local `file://` request to `LATENT_REASONING_ATLAS.html`).
- Rendered counts: **26 theory cards** (19 Phase 2 + 7 Phase 3; 9 theme groups), **20 references**, **2,089 MathJax containers / 0 errors**, **33 Plotly charts**, **25 fallback tables**, 13 Phase 2 tables, 40 trajectory examples, 11 TL;DR bullets, 5 existing ELI5 paragraphs plus the additive five-point Phase 3 ELI5 sub-block (5 nested points + intro + closing bottom line).
- Phase 3 payloads/tables: 12 official direct baseline rows, 3 CoT T=8 rows, 6 official halting rows, 15 clean-vs-Phase-2 comparison rows, 27 cost rows, 72 matched-validity rows, 9 patching aggregates, 3,926 embedded informative seed-0 pairs, 7 implicit rows.
- Notebooks: Phase 2 notebook 8 entries/4 tables; Phase 3 continuation notebook 7 entries/3 tables; both rendered with root-relative links and wrapped tables.
- Screenshots/print proof: **64 PNGs** and a **106-page PDF** (7,026,002 bytes, SHA-256 `4a11bb8a31ca0e3bd16edc06948dabe686a52615a918216cd93cc8e25a11b5d4`) in `phase2/paper/screenshots/`; new Phase 3 captures cover theory summary, official baseline/CoT-trace/halting tables, clean-vs-Phase-2 chart/table, active halting explorer, official caveats, pilot note, cost lab, monitoring, implicit pilot, Phase 3 notebook and mobile official/halting/clean/cost/monitoring/caveats views, plus refreshed TL;DR/ELI5 desktop and mobile panels and dedicated `61_desktop_eli5_phase3.png` / `62_mobile_eli5_phase3.png` captures, plus refreshed `01_desktop_top.png` / `09_mobile_top.png` hero captures and dedicated `63_desktop_woft_badge.png` / `64_mobile_woft_badge.png` close-ups.
- Report: `phase2/paper/validation_report.json` (65,966 bytes, SHA-256 `30710ff1cb6fba3105e1c74092c4b0d039cbc50e6e4dc3397e6fd87ccdeade34`), target recorded as the root atlas.
- Validation covers: static structure/theory (26 cards, 19/19 + 8/8)/cost/monitoring/implicit/official, official table reconciliation against `summary.json`, mandatory official-audit caveats in prose/widgets, active halting explorer interactions, clean-vs-Phase-2 chart reconciliation, **field-by-field reconciliation of all 3,926 embedded informative patching pairs against the CSV** (oracle answers, controls, flags, xdiff/logit-lens), fail-loudly missing-column/blank-value pair tests, Playwright pair-inspector first/mid/last checks, corrected trace-exact seeds/cost range/mirror denominator/raw-OOD/fixed12-FLOPs/abstract copy, TL;DR 11 bullets / existing 5 ELI5 paragraphs unchanged plus additive nested Phase 3 ELI5 sub-block exact-copy/order/desktop/mobile/print checks, additive W.O.F.T. hero verdict badge exact-copy/order/link-resolution/accessible-label/emblem-integrity/desktop-containment/mobile-390px/dark-theme-contrast/print checks, both notebooks, zero pending cards/chips, mobile 390px fit, print visibility, all prior widgets/regressions. The earlier pilot-summary fixture was removed because the official summary now loads natively.

## Rebuild and validate

```powershell
# Final root atlas + validation report/screenshots (from repo root)
D:\python312\python.exe phase2\paper\build_paper.py --out LATENT_REASONING_ATLAS.html --phase2-manifest phase2\paper\phase2_manifest.json
D:\python312\python.exe phase2\paper\validate_preview.py --target LATENT_REASONING_ATLAS.html --report phase2\paper\validation_report.json --screenshots-dir phase2\paper\screenshots

# In-paper preview (default build output; keep identical to root after final build)
D:\python312\python.exe phase2\paper\build_paper.py --phase2-manifest phase2\paper\phase2_manifest.json

# Legacy partial builds (not the final atlas; missing sections stay visibly unsupplied)
D:\python312\python.exe phase2\paper\build_paper.py --phase2-manifest phase2\paper\phase2_static_manifest.json
D:\python312\python.exe phase2\paper\build_paper.py
```

`build_paper.py` reads Phase 1 artifacts and the manifest-supplied Phase 2/Phase 3 artifacts. `phase2_data.py` handles Phase 2 loaders/views/tables/figures/fallbacks and the pruned trajectory payload; `phase3_data.py` adds strict Phase 3 loaders/views for theory, cost, monitoring, implicit pilot, official results and Phase 3 notebook; `static/phase3.js` drives the cost/patching/pair/halting widgets. Both notebooks are rendered at build time from Markdown+TeX (repository-relative links normalised to root-relative source paths; tables wrapped). The build writes only its requested output and does not modify source artifacts. Build timestamps are embedded, so rebuilding changes the hash; re-run validation and refresh docs if rebuilt.

## Manifest (`phase2/paper/phase2_manifest.json`)

Version `phase3-paper-manifest-v2`, 3,540 bytes, SHA-256 `8882468247994945cb6630a15c69c6bcbeea9aadc7b59e7f886bf5d7aad589f8`. Paths are relative to the manifest file; it supplies:

```json
{
  "theory": { "proofs_json": "../theory/proofs.json" },
  "literature": { "references_json": "../literature/references.json" },
  "results": { "summary_json": "../../results/phase2/official/summary.json", "summary_md": "..." },
  "diagnostics": { "dir": "../../results/phase2/official/diagnostics", "targets": ["looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt"] },
  "replication": { "summary_json": "...", "kv_sensitivity_json": "...", "summary_md": "...", "kv_sensitivity_md": "..." },
  "stretch": { "summary_json": "...", "summary_md": "...", "split_meta_json": "...", "calibration_json": "...", "notes_md": "../../phase2/STRETCH_NOTES.md" },
  "lab_notebook": { "markdown": "../LAB_NOTEBOOK.md" },
  "phase3": {
    "theory": { "proofs_json": "../../phase3/theory/proofs_phase3.json" },
    "cost": { "latency_summary_json": "../../results/phase3/cost/latency_summary.json", "verification_json": "...", "summary_md": "..." },
    "monitoring": { "summary_json": "...", "pairs_csv": "../../results/phase3/monitoring/exp1_patching_pairs_s0.csv", "summary_md": "..." },
    "implicit": { "summary_json": "...", "metrics_csv": "...", "by_k_csv": "...", "halt_timing_csv": "...", "notes_md": "../../phase3/IMPLICIT_NOTES.md" },
    "lab_notebook": { "markdown": "../../phase3/LAB_NOTEBOOK_PHASE3.md" },
    "official": { "status": "integrated", "summary_json": "../../results/phase3/official/summary.json", "summary_md": "...", "clean_split_meta_json": "...", "config_json": "../../phase3/configs/official.json", "pilot_summary_json": "../../results/phase3/pilot/summary.json" }
  }
}
```

`phase2_static_manifest.json` remains the legacy partial manifest (theory + literature only). Malformed paths, invalid JSON or schema violations in supplied sections fail the build visibly (exit 2). A missing official summary would render an explicit fallback design/pending card for manual builds; the final manifest supplies it with audited results, so none appears.

## Phase 3 final evidence summary and caveats

- **Official clean split + learned halting** (`results/phase3/official/summary.json`; 7 conditions × 3 seeds = 21 runs, CPU 57.1 min; independent audit 0 issues): adaptive-aux **66.52 ± 1.81% IID / 63.97 ± 1.27% OOD_MID / 59.57 ± 2.24% OOD_LONG** at t=k; adaptive-only 59.13/57.85/54.90; fixed looped R8 non-coincident OOD 33.28/34.70 (raw 60.67/56.75); std_c R8 55.63 IID and non-c 32.89/34.85; CoT T=8 93.00 ± 5.98 IID (trace exact 97.1%), 58.25/46.73 raw OOD. Ponder-style + aux 74.27 ± 2.70 raw IID (73.96 non-c) at t*=9.69 vs k=4.50, ~2.04× IID FLOPs, 44,161 params, worse genuine OOD (55.49/45.31); HALT-BCE 43.82 ± 10.99 IID, exact IID halting 99.8%, MAE 0.01, saved 71.8%, OOD_LONG t*=6.17 vs 14.50. Clean-vs-Phase-2 deltas are descriptive (both train and eval pools changed).
- **Mandatory official-audit caveats:** Ponder-style arm is a mixture loss without KL/geometric prior, reconstruction or halt labels (not canonical PonderNet); `halt_ponder_b0` collapse is pilot-only single-seed and excluded from official arms; Ponder-aux has no halting supervision (hazards shaped only through mixture CE); hard accuracy uses z_t*, mixture integrates all 16 loops and is uncharged; costs are analytic as-if-hard-halted at t* while `forward_loops` runs all 16 loops, so savings are not runtime/energy; two threshold rules (Ponder cumulative-pmf ≥0.5 vs BCE raw hazard q_t≥0.5; fallback 16; BCE expected_loops diagnostic only); clean split pairing/offset info (looped/halting offset 8, std_c 18, CoT 42; n=3 descriptive); CoT trace/cycle-coincidence caveats; `oracle_horizon_accuracy_tk`/`final_t16_accuracy` are diagnostics. Full text in §7.2 and `phase3/OFFICIAL_NOTES.md`.
- **Cost lab:** `phase3-cost-latency-summary-v2`, quiet CPU rerun primary; verification unchanged 89,985/89,986 exact + 1 float32 near-tie (tie-aware 100%); measured T∈{8,12,16} CPU speedup 1.34–1.52× vs analytic 4.05–7.65× on the same budgets (measured/analytic 0.18–0.35); T=0 slower 0.69–0.72×; matched-50% measured CoT/direct ratios 0.96–2.05× no-cache and 1.33–2.40× implemented; 80% n/r.
- **Monitoring / implicit:** toy patching/monitoring only (no safety claim; state-only AUROC 0.5 by construction; verifier 100% detection by construction; hidden probe AUROC 0.558–0.648); implicit-depth pilot is single-seed, K≤5, negative/mixed, not a headline claim.

## Source files and workflow artifacts

- Generators/templates: `phase2/paper/build_paper.py`, `phase2_data.py`, new `phase3_data.py`; `templates/paper.html.j2`, `macros.html.j2`, `sections/01_*.j2`–`09_appendix.html.j2` with new `templates/sections/07_phase3.html.j2` and renumbered §7/§8/§9/§10.
- CSS/JS: `static/paper.css`, `phase3.js` (new: real-cost, patching/pair, official halting/compute explorer), `charts.js`, `exhibits.js`, `trajectory.js`, `comparison.js`, `paper.js`.
- Validator: `phase2/paper/validate_preview.py` (Playwright/Chromium; 277 checks on final root; `--target`, `--report`, `--screenshots-dir`).
- Docs/provenance: `phase2/paper/README.md`, `phase2/paper/SOURCES.md`, `phase2/paper/phase2_manifest.json`; root `README.md`; notebooks `phase2/LAB_NOTEBOOK.md` and `phase3/LAB_NOTEBOOK_PHASE3.md`.
- Historical prep artifacts (`phase3_prep_validation_report.json`, `phase3_prep_screenshots/`) remain in the folder as the prior prep-pass record and are superseded by `validation_report.json` and `screenshots/`; no pending placeholder exists in the final HTML.
- Final validation report records root target `D:\repos\NovelAI\looped-latent-poc\LATENT_REASONING_ATLAS.html`; earlier Phase 2 216/216 report is superseded.
- Build date embedded in final root: 2026-12-27 (UTC); official run date 2026-12-27; Phase 1 official run date 2026-12-26.
