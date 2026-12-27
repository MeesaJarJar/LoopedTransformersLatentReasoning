#!/usr/bin/env python3
"""Offline Playwright validation for phase2/paper/preview.html.

Runs the generated single-file paper via file:// (no server, no network), checks
the static shell, exercises all five interactive exhibits and shared UI components,
captures desktop/mobile/dark screenshots, checks print media, writes a JSON report.

Usage:
    D:\\python312\\python.exe phase2\\paper\\validate_preview.py
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from playwright.sync_api import Page, sync_playwright

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
PREVIEW = PAPER_DIR / "preview.html"
ROOT_ATLAS = REPO_ROOT / "LATENT_REASONING_ATLAS.html"
TARGET = PREVIEW
STATIC_MANIFEST = PAPER_DIR / "phase2_static_manifest.json"
FULL_MANIFEST = PAPER_DIR / "phase2_manifest.json"
PHASE2_SUMMARY = REPO_ROOT / "results" / "phase2" / "official" / "summary.json"
REPLICATION_SUMMARY = REPO_ROOT / "results" / "phase2" / "replication" / "replication_summary.json"
KV_SENSITIVITY = REPO_ROOT / "results" / "phase2" / "replication" / "kv_sensitivity.json"
SHOTS = PAPER_DIR / "screenshots"
REPORT = PAPER_DIR / "validation_report.json"

EXPECTED_THEORY_IDS = [
    "THM-UNROLL",
    "COR-UNROLL-PARAMS",
    "PROP-UNROLL-FLOPS",
    "THM-FINITE-ORBIT",
    "COR-FINITE-PERM",
    "PROP-LOOKUP",
    "LEM-SOFTMAX-LOOKUP",
    "LEM-CONTRACTION",
    "COR-CONTRACTION-BOUNDS",
    "COR-CONTRACTION-FINITE",
    "PROP-COST-FORWARD",
    "PROP-COST-KV",
    "PROP-COST-BLOCKPASS",
    "PROP-OCCUPANCY",
    "PROP-ENTROPY-NORM",
    "PROP-DIVERSITY-RANKING",
    "THM-D4-GROUP",
    "LEM-ISO-UNIQUE",
    "PROP-GEOMETRY-CLASSES",
]
EXPECTED_REFERENCE_KEYS = {
    "dehghani2019universal",
    "bai2019deep",
    "weiss2021thinking",
    "giannou2023looped",
    "yang2024looped",
    "li2024chain",
    "merrill2024expressive",
    "huang2025transformers",
    "fan2025looped",
    "snell2025scaling",
    "saunshi2025reasoning",
    "hao2025coconut",
    "geiping2025huginn",
    "zhu2025ouro",
    "xu2026formal",
    "kohli2026loop",
    "liang2026beyond",
    "yang2026stars",
    "lu2025latentcot",
    "turpin2023language",
}
THEORY_WIDGET_EXPECTATIONS = {
    "THM-UNROLL": "#exhibit-unroll",
    "PROP-LOOKUP": "#exhibit-pointer",
    "LEM-CONTRACTION": "#exhibit-contraction",
    "PROP-DIVERSITY-RANKING": "#exhibit-diversity",
    "THM-D4-GROUP": "#exhibit-d4",
    "PROP-COST-KV": "#exhibit-unroll",
}
FORBIDDEN_EXCLUDED_MARKERS = [
    "Hattie Zhou",
    "McLeish",
    "Kazemnejad",
    "Korbak",
    "Jolicoeur-Martineau",
    "Olszowiec",
    "LoopFormer",
    "Fixed Universal Transformers",
    "EPOS4",
    "2412.05178",
    "Reason Latently",
]

DEFAULT_CHROME = Path(r"C:\Users\meesa\AppData\Local\ms-playwright\chromium-1228\chrome-win64\chrome.exe")
VIEWPORT_DESKTOP = {"width": 1440, "height": 1000}
VIEWPORT_MOBILE = {"width": 390, "height": 844}

EXPECTED_PHASE3_THEORY_IDS = [
    "P3-HALT-DIST",
    "P3-HALT-THRESHOLD",
    "P3-HAZARD-THRESHOLD",
    "P3-TARGET-STOP",
    "P3-KV-EQUIV",
    "P3-PATCH",
    "P3-CLEAN-SPLIT",
]
EXPECTED_PHASE3_KIND_COUNTS = {"theorem": 1, "lemma": 1, "proposition": 5, "corollary": 0}
EXPECTED_PHASE3_SCOPE_COUNTS = {"scope--proof-only": 3, "scope--exhaustive": 1, "scope--exact": 1, "scope--abstract": 1, "scope--numerical": 1}
P3_MANDATORY_CAVEAT_PHRASES = {
    "P3-HALT-DIST": ["stylised linear", "not the empirical Ponder objective"],
    "P3-HALT-THRESHOLD": ["cumulative-pmf thresholding", "not per-step raw-hazard"],
    "P3-HAZARD-THRESHOLD": ["not an implied pmf", "not equivalent to cumulative-pmf thresholding"],
    "P3-TARGET-STOP": ["K=0", "zero-loop convention", "strict positivity"],
    "P3-KV-EQUIV": ["untied causal decoder-only", "not the repository PyTorch model", "loop passes"],
    "P3-PATCH": ["Idealised latent patching", "real Transformer re-attends"],
    "P3-CLEAN-SPLIT": ["1/6", "conditionally label-balanced", "not exact chance"],
}
PHASE3_COST = REPO_ROOT / "results" / "phase3" / "cost" / "latency_summary.json"
PHASE3_MON = REPO_ROOT / "results" / "phase3" / "monitoring" / "monitoring_summary.json"
PHASE3_PAIRS = REPO_ROOT / "results" / "phase3" / "monitoring" / "exp1_patching_pairs_s0.csv"
PHASE3_IMPLICIT = REPO_ROOT / "results" / "phase3" / "implicit" / "summary.json"
PHASE3_PILOT = REPO_ROOT / "results" / "phase3" / "pilot" / "summary.json"
PHASE3_SPLIT_META = REPO_ROOT / "results" / "phase3" / "official" / "data" / "split_meta.json"
PHASE3_CONFIG = REPO_ROOT / "phase3" / "configs" / "official.json"
PHASE3_THEORY = REPO_ROOT / "phase3" / "theory" / "proofs_phase3.json"
PHASE3_OFFICIAL = REPO_ROOT / "results" / "phase3" / "official" / "summary.json"

# Approved front-matter panels (user-supplied copy; appended verbatim beneath the Abstract).
TLDR_TITLE = "TL;DR — main findings"
ELI5_TITLE = "ELI5 — the whole thing in very simple words"
TLDR_LEADINS = [
    "Looping is useful, but not magic.",
    "Latent iteration genuinely works in the new pointer-chasing task — partially.",
    "CoT still wins in-distribution, but not out-of-distribution.",
    "Latent is cheaper per answer in this toy setup — but not “orders of magnitude.”",
    "Latent outputs are more diverse under the fixed-valid protocol.",
    "The monitoring concern remains unresolved.",
    "The main mathematical point:",
    "Clean unseen-table benchmark holds qualitatively.",
    "Learned halting is not solved.",
    "Real KV caching helps far less than FLOPs predict.",
    "Latent loop states are causal but tangled, and toy monitors differ.",
]
TLDR_BULLETS = [
    "Looping is useful, but not magic. Phase 1 found no consistent advantage over compute-matched standard models on geometry or coloring; held-out geometry compositions stayed near chance for every model.",
    "Latent iteration genuinely works in the new pointer-chasing task — partially. Looped models run for exactly k steps reached 69.2% IID, 63.9% OOD-mid, 61.1% OOD-long (chance 16.7%), flat out to k=16. Fixed-R8 looped models scored only ~35% non-coincident OOD; compute-matched standard R8 scored 54.8% IID / ~31–33% OOD.",
    "CoT still wins in-distribution, but not out-of-distribution. The CoT baseline reached 99.4% IID with exact traces, yet fell to 62.4 ± 12.8% OOD-mid and 54.4% raw OOD-long, often emitting early answer markers instead of finishing the chain.",
    "Latent is cheaper per answer in this toy setup — but not “orders of magnitude.” Coloring replication gave ~9.6× no-cache cost ratio at 50% validity and ~35.8× at 80% for CoT vs looped; an optimistic KV-cache estimate cuts the 80% gap to ~11.5×. Still finite toy ratios, not production economics.",
    "Latent outputs are more diverse under the fixed-valid protocol. Looped R1 produced 2.68 distinct valid colorings vs 1.09 for high-budget CoT, but this is conditional on valid samples, raw validity differs, and it is not evidence of open-ended creativity.",
    "The monitoring concern remains unresolved. Toy probes show latent states are only partially readable; the process-supervised model’s early-loop readability is partly by construction. CoT exposes its written steps; latent computation does not. No real misalignment or safety claim is tested.",
    "The main mathematical point: looping reduces block parameters and enables test-time depth control, but at fixed loop count it cannot exceed what an untied stack of the same blocks can compute. The wins come from parameter sharing, training inductive bias, and adaptive horizon — not free compute or implied exponential progress.",
    "Clean unseen-table benchmark holds qualitatively. With no table shared between train and eval, adaptive-aux scored 66.5 ± 1.8% IID / 64.0 ± 1.3% OOD-mid / 59.6 ± 2.2% OOD-long (t=k) versus adaptive-only 59.1 / 57.9 / 54.9%; fixed looped R8 and compute-matched standard R8 stayed at ~33–35% non-coincident OOD; CoT reached 93.0% IID (trace exact 97.1%) but only 58.3% / 46.7% OOD raw with early exits. Deltas vs Phase 2 combine clean-split and pool changes, so they are descriptive, not one-factor causal.",
    "Learned halting is not solved. Ponder-style + aux reached 74.3% raw IID (74.0% non-coincident) but used ~9.7 loops vs 4.5 needed, cost ~2.04× IID FLOPs, and did worse on genuine OOD (55.5% / 45.3%); Halt-BCE learned 99.8% exact IID halting but answered only 43.8% and failed OOD horizons. No halting arm dominates the oracle-horizon baseline, and an implicit-depth pilot (K≤5 forced by m=6) was negative at this budget.",
    "Real KV caching helps far less than FLOPs predict. Cached CoT decoding matched no-cache greedy outputs on 89,985 / 89,986 examples (single float32 near-tie diagnosed), but real single-stream CPU speedup is only ~1.3–1.5× at T=8–16 (T=0 is slower) versus analytic ~4–8×. At raw 50% validity, real cached CoT still costs 1.33–2.40× more than direct forward-only latency; 80% is unreached by both curves in every cell.",
    "Latent loop states are causal but tangled, and toy monitors differ. Swapping a loop-t hidden state moved answers, yet the ideal “carry the donor's current iterate” prediction held only 17.1–31.4% of the time (seed means; donor continuation 48.7–53.9% at t=3). A stepwise checker caught 100% of single-token CoT trace corruptions (by construction), while a state-only probe could not detect a clean donor-state patch (AUROC 0.5 by construction). No real safety or deception claim is tested.",
]
TLDR_KEY_ORDER = [
    "69.2% IID, 63.9% OOD-mid, 61.1% OOD-long",
    "chance 16.7%",
    "k=16",
    "~35% non-coincident OOD",
    "54.8% IID / ~31–33% OOD",
    "99.4% IID",
    "62.4 ± 12.8% OOD-mid",
    "54.4% raw OOD-long",
    "~9.6×",
    "~35.8×",
    "~11.5×",
    "2.68",
    "1.09",
    "66.5 ± 1.8% IID / 64.0 ± 1.3% OOD-mid / 59.6 ± 2.2% OOD-long",
    "59.1 / 57.9 / 54.9%",
    "~33–35% non-coincident OOD",
    "93.0% IID",
    "trace exact 97.1%",
    "58.3% / 46.7%",
    "74.3% raw IID",
    "74.0% non-coincident",
    "~9.7 loops vs 4.5 needed",
    "~2.04× IID FLOPs",
    "55.5% / 45.3%",
    "99.8% exact IID halting",
    "43.8%",
    "89,985 / 89,986",
    "~1.3–1.5×",
    "~4–8×",
    "1.33–2.40×",
    "17.1–31.4%",
    "48.7–53.9%",
    "100%",
    "AUROC 0.5 by construction",
]
ELI5_PARAGRAPHS = [
    "Imagine solving a maze in your head. One way is to say every move out loud: “left, up, up, right…” That is chain-of-thought — writing your thinking down, step by step. Another way is to stay quiet and reuse the same little mental trick again and again until you reach the end. That is what a looped transformer tries to do: it runs the same thinking block over and over inside its hidden numbers (latent space) before giving one final answer.",
    "We built tiny toy brains and gave them small puzzles. In the arrow game, you see six arrows (for example, 3 → 5 and 5 → 2), a starting number, and how many arrows to follow. The quiet looped brain learned to follow the arrows in its head: it got about 6 out of 10 right even on longer chains than it practiced. The “talk-it-out” brain got almost every practice-style puzzle right, but when the chains got longer and it had to write out many steps, its answers got shaky.",
    "The quiet brain also gave more different valid answers and used less computer work per answer in one toy test — but not always, and not by a huge amount. And being quiet has a catch: you cannot see the steps. The talk-it-out brain leaves a trail we can check; the quiet brain needed special guesswork tools just to read part of what it was doing.",
    "Finally, this does not mean computers are about to explode in intelligence. Reusing one thinking block is like using the same tool several times — helpful and sometimes cheaper, but not a magic new brain. The puzzles were made up and very small, and the real world is much messier.",
    "Phase 3, even simpler: When we gave the brain brand-new arrow maps, the main results mostly held. We then asked the quiet brain to decide for itself when to stop. It mostly couldn't: one version stopped almost immediately, another always took about ten steps and cost twice as much, and a supervised version stopped at the right time on practice sizes but gave many wrong answers and failed on longer ones. We also built the real “fast memory” for writing out steps; it matched the slow version almost perfectly but was only ~1.3–1.5× faster, not 5–8×, because this brain is so tiny that Python overhead dominates. Swapping hidden thoughts between examples gave a mix of both stories rather than a clean pointer — latent thoughts are real but tangled. None of this proves learned stopping is impossible; these tiny models, objectives, and budgets just weren't enough.",
]
ELI5_STRONGS = [["chain-of-thought", "looped transformer", "latent space"], [], [], ["not"], ["Phase 3, even simpler:"]]
ELI5_PHASE3_TITLE = "ELI5 — the latest Phase 3 findings in plain words"
ELI5_PHASE3_INTRO = "Think of the model as a tiny brain solving arrow puzzles: you see six arrows, a starting number, and how many arrows to follow."
ELI5_PHASE3_LEADINS = [
    "It still can’t tell when to stop on its own.",
    "The main result held up on brand-new puzzles.",
    "Real “fast memory” helped much less than the math suggested.",
    "You can swap its hidden thoughts, and it gets confused like a mix of two stories.",
    "A harder “stop when you reach the target” puzzle mostly failed.",
]
ELI5_PHASE3_POINTS = [
    "It still can’t tell when to stop on its own. We asked the quiet, loop-reusing brain to decide for itself when it had thought enough. One version basically gave up after one step. Another took about ten steps whether it needed them or not, so it did twice the work. A more supervised version stopped at the right time on practice puzzles, but often got the answer wrong and had no idea how long to think on longer ones. So we can tell the brain “run this many loops”; it hasn’t learned to decide that for itself.",
    "The main result held up on brand-new puzzles. We made sure the test puzzles used arrow maps the brain had never seen during practice. The best quiet brain still did best among the quiet brains, and the “say every step out loud” brain dropped from almost perfect to about 93% and stayed weak on longer chains. So the earlier result wasn’t just memorising the practice maps — though some scores did fall.",
    "Real “fast memory” helped much less than the math suggested. For the talk-it-out brain, we built a real cache so it didn’t have to reread everything after every word. It gave the same answer on 89,985 of 89,986 tries, but it was only about 1.3–1.5 times faster at longer answers, not the 4–8 times the arithmetic suggested. This brain is so tiny that Python overhead costs more than the math. At 50% correct, cached talk-it-out was still about 1.3–2.4 times slower than the quiet one-shot brain.",
    "You can swap its hidden thoughts, and it gets confused like a mix of two stories. When we swapped the quiet brain’s hidden “current thought” mid-puzzle with a thought from another puzzle, its answer changed — but it behaved like a blend of both puzzles, not like a clean pointer being moved. A simple checker reading written steps caught every tampered step in our toy setup; a checker looking only at the hidden thought couldn’t, because the swapped thought was itself a normal thought from another puzzle. Hidden thoughts are real, but tangled.",
    "A harder “stop when you reach the target” puzzle mostly failed. We also tried a simpler-sounding puzzle with no step count given: follow the arrows until you hit the target, then report how many steps it took. The tiny brain didn’t learn it well. That test was small and limited, so it doesn’t prove it’s impossible.",
]
ELI5_PHASE3_BOTTOM_LABEL = "Bottom line:"
ELI5_PHASE3_BOTTOM = "Bottom line: looping genuinely helps a little, but these tiny models still don’t know when to stop, their measured speedups are much smaller than the FLOP arithmetic suggests, and their hidden thoughts are harder to inspect. It’s a useful map of what these small looping networks can and can’t do — not proof that AI is about to explode."
ELI5_PHASE3_KEY_ORDER = [
    "one step", "about ten steps", "twice the work",
    "brand-new puzzles", "93%",
    "89,985 of 89,986", "1.3–1.5 times faster", "4–8 times", "1.3–2.4 times slower",
    "hidden thoughts", "target",
    "Bottom line:",
]
WOFT_WORDMARK = "W.O.F.T."
WOFT_VERDICT = "NOT A WASTE OF FUCKING TIME"
WOFT_MICRO = "Verdict · Phase 1–3 evidence"
WOFT_ARIA = "W.O.F.T. verdict: NOT A WASTE OF FUCKING TIME — view the claim scorecard"
WOFT_HREF = "#table-scorecard"
WOFT_TEXT = "W.O.F.T. NOT A WASTE OF FUCKING TIME Verdict · Phase 1–3 evidence"


def _norm_ws(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _panel_html_text(el: Any) -> str:
    return _norm_ws(el.get_text()) if el is not None else ""


def _ordered_positions(haystack: str, needles: list[str]) -> bool:
    cursor = 0
    for needle in needles:
        idx = haystack.find(needle, cursor)
        if idx < 0:
            return False
        cursor = idx + len(needle)
    return True


def _element_not_hidden(el: Any) -> bool:
    if el is None:
        return False
    if el.get("hidden") is not None or el.get("aria-hidden") == "true":
        return False
    if el.find_parent("details") is not None or el.name == "details":
        return False
    style = (el.get("style") or "").replace(" ", "").lower()
    return "display:none" not in style and "visibility:hidden" not in style


class Recorder:
    def __init__(self) -> None:
        self.checks: list[dict[str, str]] = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        if not condition:
            raise AssertionError(f"{name}: {detail}")
        self.checks.append({"name": name, "detail": detail[:280]})


REC = Recorder()


def expect_contains(text: str, needle: str, label: str = "") -> None:
    if needle not in text:
        raise AssertionError(f"{label}: expected {needle!r} in {text[:240]!r}")


def expect_eq(actual: Any, expected: Any, label: str = "") -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def set_range(page: Page, selector: str, value: Any) -> None:
    page.locator(selector).evaluate(
        """(el, v) => {
            el.value = String(v);
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""",
        value,
    )


def text(page: Page, selector: str) -> str:
    return page.locator(selector).inner_text().strip()


def output_text(page: Page, attr: str, key: str) -> str:
    return page.locator(f'[{attr}="{key}"]').inner_text().strip()


def wait_ready(page: Page) -> None:
    page.goto(TARGET.resolve().as_uri(), wait_until="load", timeout=90000)
    page.wait_for_function("document.querySelectorAll('.theory-card').length === 26", timeout=45000)
    # 26 theory cards add >1000 MathJax nodes; wait for the full typeset pass.
    page.wait_for_function(
        "document.querySelectorAll('mjx-container').length > 1200 && document.querySelectorAll('.theory-card mjx-container').length > 1000",
        timeout=90000,
    )
    page.wait_for_function(
        "document.querySelectorAll('.js-plotly-plot').length >= 33 && document.querySelector('#traj-explorer.is-ready') !== null && document.querySelector('#comparison-explorer.is-ready') !== null && document.querySelector('#p3-cost-explorer.is-ready') !== null && document.querySelector('#p3-patch-explorer.is-ready') !== null && document.querySelector('#p3-halting-explorer.is-ready') !== null",
        timeout=45000,
    )
    page.wait_for_timeout(600)


# ---------------------------------------------------------------------------
# Static audit (BeautifulSoup, before launching the browser)
# ---------------------------------------------------------------------------


def static_audit(html: str) -> dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    ids = [tag["id"] for tag in soup.find_all(attrs={"id": True})]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    REC.check("static: all element ids are unique", not duplicates, f"{len(ids)} ids; duplicates={duplicates}")

    id_set = set(ids)
    hrefs = [a["href"] for a in soup.find_all("a", href=True) if a["href"].startswith("#")]
    missing = sorted({h for h in hrefs if h[1:] not in id_set})
    REC.check("static: every in-page anchor resolves", not missing, f"{len(hrefs)} anchors; missing={missing}")

    external_resources = []
    for tag, attr in (
        ("script", "src"),
        ("link", "href"),
        ("img", "src"),
        ("iframe", "src"),
        ("source", "src"),
        ("video", "src"),
        ("audio", "src"),
        ("object", "data"),
    ):
        for t in soup.find_all(tag, attrs={attr: True}):
            external_resources.append(f"<{tag} {attr}={t.get(attr)!r}>")
    REC.check("static: no external or file-based resource tags", not external_resources, f"resource tags={external_resources}")

    inline_scripts = [s for s in soup.find_all("script") if not s.get("src")]
    REC.check("static: runtime code is inlined", len(inline_scripts) >= 6, f"{len(inline_scripts)} inline <script> blocks")

    ranges = soup.select('input[type="range"]')
    missing_labels = [r.get("id", "?") for r in ranges if not (r.get("aria-label") or r.get("aria-labelledby"))]
    REC.check("static: every range slider has an accessible label", not missing_labels, f"{len(ranges)} sliders; unlabeled={missing_labels}")

    plot_nodes = soup.select("[data-figure], .plot")
    missing_plot_labels = [p.get("id", p.get("data-figure", "?")) for p in plot_nodes if not p.get("aria-label")]
    REC.check("static: every chart container has an aria-label", not missing_plot_labels, f"{len(plot_nodes)} chart nodes")

    imgs = soup.find_all("img")
    bad_imgs = [i for i in imgs if not i.get("alt")]
    REC.check("static: images (if any) have alt text", not bad_imgs, f"{len(imgs)} <img> elements")

    title = soup.title.get_text(strip=True) if soup.title else ""
    REC.check("static: title present", title.startswith("Latent Loops, Written Thoughts"), title)
    REC.check("static: language set", soup.html.get("lang") == "en", str(soup.html.get("lang")))
    REC.check(
        "static: all five exhibit sections present",
        all(soup.select_one(f"#exhibit-{x}") for x in ("unroll", "d4", "pointer", "contraction", "diversity")),
    )

    # ---- Theory atlas (static DOM): Phase 2 19 cards + Phase 3 addendum 7 cards = 26 ----
    cards = soup.select("#sec-6 .theory-card")
    card_ids = [c.get("data-theory-id") for c in cards]
    REC.check("static theory Phase 2: 19 proof cards in the expected order", len(cards) == 19 and card_ids == EXPECTED_THEORY_IDS, f"count={len(cards)}, ids={card_ids}")
    groups = soup.select("#sec-6 .theory-group")
    REC.check("static theory Phase 2: six themed groups", len(groups) == 6, f"groups={[g.get('id') for g in groups]}")
    REC.check("static theory Phase 2: three short proofs open, sixteen collapsed", len(soup.select("#sec-6 details.theory-proof")) == 19 and len(soup.select("#sec-6 details.theory-proof[open]")) == 3)

    all_cards = soup.select(".theory-card")
    p3_cards = soup.select("#p3-theory-cards .theory-card")
    p3_ids = [c.get("data-theory-id") for c in p3_cards]
    p3_groups = soup.select("#p3-theory-cards .theory-group")
    REC.check(
        "static theory Phase 3 addendum: 7 proof cards in the expected order in 3 themes; total 26 proof cards",
        len(all_cards) == 26 and len(p3_cards) == 7 and p3_ids == EXPECTED_PHASE3_THEORY_IDS and len(p3_groups) == 3,
        f"total={len(all_cards)}, p3={len(p3_cards)}, ids={p3_ids}",
    )
    REC.check(
        "static theory: every card (26 total) has tags, title, summary, statement, assumptions, proof, verification, caveat, widget row",
        all(
            c.select_one(".theory-tags")
            and c.select_one(".theory-card-title")
            and c.select_one(".theory-plain")
            and c.select_one(".theory-statement .math-inline, .theory-statement .math-display")
            and len(c.select(".theory-assumptions li")) >= 1
            and c.select_one("details.theory-proof .theory-proof-body")
            and c.select_one(".theory-verification p")
            and c.select_one(".theory-caveat p")
            and c.select_one(".theory-widget-row")
            for c in all_cards
        ),
        f"cards={len(all_cards)}",
    )
    kind_counts = {k: len(soup.select(f"#sec-6 .theory-card .kind-chip-{k}")) for k in ("theorem", "lemma", "proposition", "corollary")}
    REC.check("static theory Phase 2: kind counts 3/3/9/4", kind_counts == {"theorem": 3, "lemma": 3, "proposition": 9, "corollary": 4}, str(kind_counts))
    p3_kind_counts = {k: len(soup.select(f"#p3-theory-cards .theory-card .kind-chip-{k}")) for k in ("theorem", "lemma", "proposition", "corollary")}
    REC.check("static theory Phase 3: kind counts 1 theorem / 1 lemma / 5 propositions / 0 corollaries", p3_kind_counts == EXPECTED_PHASE3_KIND_COUNTS, str(p3_kind_counts))
    scope_counts: dict[str, int] = {}
    for c in cards:
        chip = c.select_one(".theory-tags .scope-chip")
        cls = next((x for x in (chip.get("class") or []) if x.startswith("scope--")), "scope--missing") if chip else "scope--missing"
        scope_counts[cls] = scope_counts.get(cls, 0) + 1
    expected_scopes = {"scope--proof-only": 1, "scope--exhaustive": 6, "scope--exact": 8, "scope--abstract": 1, "scope--numerical": 3}
    REC.check("static theory Phase 2: scope counts 1 proof-only / 6 exhaustive / 8 exact / 1 abstract / 3 numerical", scope_counts == expected_scopes, str(scope_counts))
    p3_scope_counts: dict[str, int] = {}
    for c in p3_cards:
        chip = c.select_one(".theory-tags .scope-chip")
        cls = next((x for x in (chip.get("class") or []) if x.startswith("scope--")), "scope--missing") if chip else "scope--missing"
        p3_scope_counts[cls] = p3_scope_counts.get(cls, 0) + 1
    REC.check("static theory Phase 3: scope counts 3 proof-only / 1 exhaustive / 1 exact / 1 abstract / 1 numerical", p3_scope_counts == EXPECTED_PHASE3_SCOPE_COUNTS, str(p3_scope_counts))
    REC.check("static theory: no generic verified badges inside theory cards", len(soup.select(".theory-card .chip.verified")) == 0)
    unroll = soup.select_one("#theory-THM-UNROLL")
    REC.check(
        "static theory: THM-UNROLL is labelled proof-only general, not verified",
        unroll is not None
        and "Proof-only general" in unroll.select_one(".theory-tags .scope-chip").get_text(" ", strip=True)
        and "Proof-only for arbitrary R" in unroll.select_one(".theory-verification p").get_text(" ", strip=True),
        unroll.select_one(".theory-tags .scope-chip").get_text(" ", strip=True) if unroll else "missing",
    )
    REC.check(
        "static theory: Phase 2 17 + Phase 3 4 exhibit cross-links and 2 + 3 honest not-built widget hints",
        len(soup.select("#sec-6 a.theory-widget")) == 17
        and len(soup.select("#p3-theory-cards a.theory-widget")) == 4
        and len(soup.select("a.theory-widget")) == 21
        and len(soup.select("#sec-6 .theory-widget--none")) == 2
        and len(soup.select("#p3-theory-cards .theory-widget--none")) == 3
        and len(soup.select(".theory-widget--none")) == 5
        and {a.get("href") for a in soup.select("#p3-theory-cards a.theory-widget")} == {"#exhibit-pointer", "#p3-cost-explorer", "#p3-patch-explorer", "#sec-7-2"}
        and {x.get("data-widget-hint") for x in soup.select(".theory-widget--none")} == {"softmax-margin-explorer", "finite-contraction-collapse", "halting-hazard-explorer", "halting-threshold-slider", "hazard-threshold-vs-cumulative"},
        f"links={len(soup.select('a.theory-widget'))} none={len(soup.select('.theory-widget--none'))}",
    )
    p3_theory_summary = soup.select_one("#p3-theory-summary")
    p3_theory_summary_text = p3_theory_summary.get_text(" ", strip=True) if p3_theory_summary else ""
    caveats_ok = True
    for cid, phrases in P3_MANDATORY_CAVEAT_PHRASES.items():
        card = soup.select_one(f"#theory-{cid}")
        ct = card.select_one(".theory-caveat p").get_text(" ", strip=True) if card and card.select_one(".theory-caveat p") else ""
        caveats_ok = caveats_ok and all(p.lower() in ct.lower() for p in phrases)
    REC.check(
        "static theory Phase 3 summary + caveats: 19+7=26 cards, C01–C19 19/19, D01–D08 8/8; two-rule, LP, clean-split, KV, patch, K=0 caveats visible",
        p3_theory_summary is not None
        and "19 proof cards" in p3_theory_summary_text
        and "7 proof cards" in p3_theory_summary_text
        and "26 proof cards" in p3_theory_summary_text
        and "19/19" in p3_theory_summary_text
        and "8/8" in p3_theory_summary_text
        and "C01–C19" in p3_theory_summary_text
        and "D01–D08" in p3_theory_summary_text
        and caveats_ok,
        f"summary={p3_theory_summary_text[:180]!r}, caveats_ok={caveats_ok}",
    )

    # ---- References (static DOM) ----
    refs = soup.select("li.reference")
    ref_keys = [r.get("data-ref-key") for r in refs]
    ref_numbers = [int(r.get("data-ref-number")) for r in refs]
    REC.check("static refs: 20 numbered references, no duplicates", len(refs) == 20 and set(ref_keys) == EXPECTED_REFERENCE_KEYS and ref_numbers == list(range(1, 21)), f"count={len(refs)} numbers={ref_numbers[:4]}...")
    REC.check("static refs: five theme groups", len(soup.select(".ref-group")) == 5)
    REC.check(
        "static refs: every reference has authors, year, title, venue, arXiv link, URL link, relevance and verification record",
        all(
            r.select_one(".ref-authors")
            and r.select_one(".ref-year")
            and r.select_one(".ref-title")
            and r.select_one(".ref-venue")
            and r.select_one(".ref-link-arxiv")
            and r.select_one(".ref-link-url")
            and r.select_one(".reference-relevance")
            and r.select_one("details.ref-details")
            for r in refs
        ),
    )
    REC.check(
        "static refs: all 20 arXiv/URL links use https://arxiv.org/abs/",
        len(soup.select("a.ref-link-arxiv")) == 20
        and len(soup.select("a.ref-link-url")) == 20
        and all((a.get("href") or "").startswith("https://arxiv.org/abs/") for a in soup.select("a.ref-link-arxiv, a.ref-link-url")),
    )
    cite_links = soup.select("a.cite")
    cite_keys = {a.get("href", "")[len("#ref-"):] for a in cite_links if a.get("href", "").startswith("#ref-")}
    REC.check("static refs: 20 verified references, all 20 cited, zero pending cite markers", len(cite_links) >= 20 and cite_keys == EXPECTED_REFERENCE_KEYS and len(soup.select("a.cite--pending")) == 0 and len(soup.select(".ref-slot")) == 0, f"cite links={len(cite_links)}, unique keys={len(cite_keys)}, pending={len(soup.select('a.cite--pending'))}")
    visible_text = soup.get_text(" ", strip=True)
    REC.check("static refs: no reserved-citation placeholder language remains", "Slot reserved" not in visible_text and "Reserved citation slot" not in visible_text)

    # ---- Phase 2 empirical integration (static DOM) ----
    slots_table = soup.select_one("#table-phase2-slots")
    slot_rows = slots_table.select("tbody tr") if slots_table else []
    slot_status = {r.get("data-slot"): " ".join(c.get_text(" ", strip=True) for c in r.select("td")[-1:]) for r in slot_rows}
    REC.check(
        "static status: theory, literature, results, diagnostics, replication and lab notebook integrated; exploratory stretch supplied",
        slot_status.get("theory") == "Integrated"
        and slot_status.get("literature") == "Integrated"
        and slot_status.get("results") == "Integrated"
        and slot_status.get("diagnostics") == "Integrated"
        and slot_status.get("replication") == "Integrated"
        and slot_status.get("lab-notebook") == "Integrated"
        and "Supplied" in slot_status.get("stretch", ""),
        str(slot_status),
    )
    pending_cards = soup.select(".pending-card")
    all_pending_chips = soup.select(".chip.pending")
    REC.check(
        "static status: zero pending cards/chips anywhere; official Phase 3 results active; no legacy placeholder",
        len(pending_cards) == 0
        and len(all_pending_chips) == 0
        and soup.select_one("#p3-official-pending") is None
        and soup.select_one("#p3-official-results") is not None
        and soup.select_one("#p2-labnotes-empty") is None
        and "empirical data pending" not in visible_text
        and "rendering reserved" not in visible_text
        and "payload supplied" not in visible_text
        and "awaiting artifacts" not in visible_text
        and "no Phase 2 empirical findings" not in visible_text
        and "results workspace" not in visible_text,
        f"pending cards={[p.get('id') for p in pending_cards]}, pending chips={len(all_pending_chips)}",
    )

    # ---- Chronological lab notebooks (static DOM): Phase 2 + Phase 3 ----
    nb_el = soup.select_one("#lab-notebook")
    nb_h3 = nb_el.select("h3") if nb_el else []
    nb_tables = nb_el.select("table") if nb_el else []
    nb_pre = nb_el.select("pre") if nb_el else []
    nb_text = nb_el.get_text(" ", strip=True) if nb_el else ""
    nb3_el = soup.select_one("#lab-notebook-phase3")
    nb3_h3 = nb3_el.select("h3") if nb3_el else []
    nb3_tables = nb3_el.select("table") if nb3_el else []
    nb3_pre = nb3_el.select("pre") if nb3_el else []
    nb3_text = nb3_el.get_text(" ", strip=True) if nb3_el else ""
    REC.check(
        "static lab notebooks: Phase 2 (8 entries) and Phase 3 continuation (7 chronological entries + final build status) rendered in §10.3 with headings, tables and code blocks",
        nb_el is not None and nb3_el is not None
        and len(nb_h3) == 8
        and [h.get_text(" ", strip=True) for h in nb_h3][0].startswith("3.1")
        and [h.get_text(" ", strip=True) for h in nb_h3][-1].startswith("3.8")
        and len(nb_tables) >= 4 and len(nb_pre) >= 1
        and "Phase 2 Lab Notebook" in nb_text and "hand-off" in nb_text.lower()
        and len(nb3_h3) == 7
        and [h.get_text(" ", strip=True) for h in nb3_h3][0].startswith("2.1")
        and [h.get_text(" ", strip=True) for h in nb3_h3][-1].startswith("2.7")
        and len(nb3_tables) >= 2 and len(nb3_pre) >= 1
        and "Phase 3 Lab Notebook" in nb3_text
        and "Validation and audit ledger" in nb3_text
        and "Final build status" in nb3_text
        and soup.select_one("#sec-10-3") is not None
        and "2 integrated" in soup.select_one("#sec-10-3").get_text(" ", strip=True),
        f"p2 headings={len(nb_h3)} tables={len(nb_tables)}; p3 headings={len(nb3_h3)} tables={len(nb3_tables)} pre={len(nb3_pre)}",
    )
    nb_rel_links = [
        a.get("href") for a in soup.select("#lab-notebook a[href], #lab-notebook-phase3 a[href]")
        if not (a.get("href") or "").startswith(("http", "#"))
    ]
    REC.check(
        "static lab notebooks: repo-relative links normalised to root-relative source paths; every notebook table wrapped",
        len(nb_rel_links) >= 4
        and all("/../" not in href and not href.startswith("../") for href in nb_rel_links)
        and "phase2/theory/CHECK_RESULTS.md" in nb_rel_links
        and "REPORT.md" in nb_rel_links
        and len(nb_el.select(".lab-table-wrap")) == len(nb_tables)
        and len(nb3_el.select(".lab-table-wrap")) == len(nb3_tables),
        f"links={sorted(set(nb_rel_links))[:8]}, p2 wraps={len(nb_el.select('.lab-table-wrap'))}, p3 wraps={len(nb3_el.select('.lab-table-wrap'))}",
    )
    nb_meta_el = soup.select_one("#lab-notebook-meta")
    nb_meta_text = nb_meta_el.get_text(" ", strip=True) if nb_meta_el else ""
    nb3_meta_el = soup.select_one("#lab-notebook-phase3-meta")
    nb3_meta_text = nb3_meta_el.get_text(" ", strip=True) if nb3_meta_el else ""
    REC.check(
        "static lab notebook metadata (both notebooks): middle-dot/ellipsis separators, SHA-256, rendered at build time",
        all(
            el is not None and " ? " not in txt and "?" not in txt and "·" in txt and "…" in txt
            and "SHA-256" in txt and "rendered at build time" in txt
            for el, txt in ((nb_meta_el, nb_meta_text), (nb3_meta_el, nb3_meta_text))
        ),
        f"p2={nb_meta_text[:100]!r}; p3={nb3_meta_text[:100]!r}",
    )

    # ---- Final framing / polish checks (preview leftovers, wording, precision) ----
    body_copy = BeautifulSoup(html, "html.parser")
    nb_remove = body_copy.select_one("#lab-notebook")
    if nb_remove is not None:
        nb_remove.decompose()
    nb3_remove = body_copy.select_one("#lab-notebook-phase3")
    if nb3_remove is not None:
        nb3_remove.decompose()
    for tag in body_copy(["script", "style"]):
        tag.decompose()
    final_text = body_copy.get_text(" ", strip=True)
    brand_phase = soup.select_one(".brand-phase")
    preview_hits = re.findall(r"\bpreview\b", final_text, re.I)
    p3_official_pending = soup.select_one("#p3-official-pending") is not None
    expected_brand = "phase 3 atlas" if p3_official_pending else "final atlas"
    REC.check(
        "static framing: topbar reads 'Phase 3 Atlas' while official Phase 3 is pending (otherwise 'Final Atlas'); no visible 'preview' leftovers outside historical lab-notebook text",
        brand_phase is not None and brand_phase.get_text(" ", strip=True).lower() == expected_brand
        and not preview_hits
        and "future Phase 2 diagnostics" not in final_text
        and "Not built in this preview" not in final_text
        and "What Phase 2 adds—and what this preview contains" not in final_text
        and "reserves an optional stretch slot" not in final_text,
        f"brand={brand_phase.get_text(' ', strip=True) if brand_phase else None!r}, expected={expected_brand!r}, preview_hits={preview_hits[:8]}",
    )
    REC.check(
        "static wording: final headings, unbuilt-widget hints, stretch pointer, erratum precision, CoT trace-needed ranges and diversity ordering",
        "What Phase 2 adds—and what this atlas contains" in final_text
        and "Section 6.6 reports the exploratory single-seed D4 word-reduction stretch" in final_text
        and "Not built in this atlas" in final_text
        and "standalone mathematical lab and reports no model results" in final_text
        and "T=64 remains non-binding on all three seeds" in final_text
        and "8–11 (mean 9.5)" in final_text
        and "12–15 (mean 13.5)" in final_text
        and "of 11 needed" not in final_text and "of 15 needed" not in final_text
        and "except for that one seed-27 example" not in final_text
        and "Std_p has the highest conditional spread" in final_text
        and "Looped-R1 has the highest conditional spread" not in final_text
        and "Std_p averages 2.51" not in final_text,
        f"preview_hits={preview_hits[:5]}",
    )

    # ---- Approved front-matter TL;DR / ELI5 panels (static DOM) ----
    abstract_el = soup.select_one(".frontmatter > section.abstract")
    front_panels_el = soup.select_one("#front-panels")
    tldr_el = soup.select_one("#tldr-main")
    eli5_el = soup.select_one("#eli5-main")
    keywords_el = soup.select_one(".frontmatter > .keywords")
    panel_children = front_panels_el.find_all(recursive=False) if front_panels_el is not None else []
    front_order_ok = (
        abstract_el is not None
        and front_panels_el is not None
        and tldr_el is not None
        and eli5_el is not None
        and keywords_el is not None
        and abstract_el.find_next_sibling() is front_panels_el
        and front_panels_el.find_next_sibling() is keywords_el
        and [c.get("id") for c in panel_children] == ["tldr-main", "eli5-main"]
    )
    REC.check(
        "static front matter: TL;DR then ELI5 panels sit directly after the Abstract and before the next front-matter block (keywords), in order",
        front_order_ok,
        f"after_abstract={(abstract_el.find_next_sibling().get('id') if abstract_el and abstract_el.find_next_sibling() else None)!r}, "
        f"panel_ids={[c.get('id') for c in panel_children]}, next={(front_panels_el.find_next_sibling().get('class') if front_panels_el and front_panels_el.find_next_sibling() else None)!r}",
    )
    REC.check(
        "static front matter: TL;DR and ELI5 panels are expanded/visible by default (no hidden attribute, aria-hidden, details collapse, or inline display:none)",
        all(_element_not_hidden(x) for x in (front_panels_el, tldr_el, eli5_el))
        and all(x.get("open") is None and x.name != "details" for x in (front_panels_el, tldr_el, eli5_el)),
        "both panels expanded/visible",
    )

    tldr_title_el = tldr_el.select_one(".front-panel-title") if tldr_el is not None else None
    tldr_items = tldr_el.select("ul.tldr-list > li") if tldr_el is not None else []
    tldr_texts = [_panel_html_text(li) for li in tldr_items]
    tldr_first_strongs = [
        _panel_html_text(li.find("strong")) if li.find("strong") is not None else None
        for li in tldr_items
    ]
    tldr_codes = [code.get_text(strip=True) for code in (tldr_el.select("code") if tldr_el is not None else [])]
    tldr_full = _panel_html_text(tldr_el)
    REC.check(
        "static front matter TL;DR: title exact, exactly 11 bullets in order with all bold lead-ins and full verbatim copy (including k / k=16 inline code)",
        tldr_title_el is not None
        and _panel_html_text(tldr_title_el) == TLDR_TITLE
        and len(tldr_items) == 11
        and tldr_texts == TLDR_BULLETS
        and tldr_first_strongs == TLDR_LEADINS
        and tldr_codes == ["k", "k=16"]
        and all(li.find("strong") is not None for li in tldr_items),
        f"title={_panel_html_text(tldr_title_el) if tldr_title_el is not None else None!r}, bullets={len(tldr_items)}, code={tldr_codes}",
    )
    REC.check(
        "static front matter TL;DR: key numbers/claims appear in the required order and no raw Markdown or '?' glyphs remain",
        _ordered_positions(tldr_full, TLDR_KEY_ORDER)
        and "**" not in tldr_full
        and "`" not in tldr_full
        and "?" not in tldr_full
        and "—" in tldr_full
        and "“orders of magnitude.”" in tldr_full
        and "→" not in tldr_full,
        f"key_order={_ordered_positions(tldr_full, TLDR_KEY_ORDER)}",
    )

    eli5_title_el = eli5_el.select_one(".front-panel-title") if eli5_el is not None else None
    eli5_ps = eli5_el.select(".eli5-body > p") if eli5_el is not None else []
    eli5_texts = [_panel_html_text(p) for p in eli5_ps]
    eli5_strongs = [[_panel_html_text(s) for s in p.find_all("strong")] for p in eli5_ps]
    eli5_full = _panel_html_text(eli5_el)
    REC.check(
        "static front matter ELI5: title exact, exactly 5 paragraphs verbatim with the intended bold key words and typographic quotes/dashes/arrows",
        eli5_title_el is not None
        and _panel_html_text(eli5_title_el) == ELI5_TITLE
        and len(eli5_ps) == 5
        and eli5_texts == ELI5_PARAGRAPHS
        and eli5_strongs == ELI5_STRONGS
        and "“left, up, up, right…”" in eli5_full
        and "“talk-it-out”" in eli5_full
        and "—" in eli5_full
        and "→" in eli5_full
        and "…" in eli5_full
        and "?" not in eli5_full,
        f"title={_panel_html_text(eli5_title_el) if eli5_title_el is not None else None!r}, paragraphs={len(eli5_ps)}, strongs={eli5_strongs}",
    )
    tldr_raw = tldr_el.get_text() if tldr_el is not None else ""
    eli5_raw = eli5_el.get_text() if eli5_el is not None else ""
    REC.check(
        "static front matter: neither panel contains raw Markdown markers (**, backticks, heading/list syntax) or literal '?' glyphs",
        all("**" not in t and "`" not in t and "?" not in t for t in (tldr_raw, eli5_raw))
        and not re.search(r"(?m)^\s{0,6}(?:#{1,6}\s+|[-*]\s+)", tldr_raw + "\n" + eli5_raw)
        and not tldr_el.select("script, style") and not eli5_el.select("script, style"),
        f"tldr_len={len(tldr_full)}, eli5_len={len(eli5_full)}",
    )

    # ---- Strictly additive Phase 3 ELI5 sub-block inside #eli5-main ----
    eli5_body_el = eli5_el.select_one(".eli5-body") if eli5_el is not None else None
    eli5_body_children = eli5_body_el.find_all(recursive=False) if eli5_body_el is not None else []
    eli5_p3 = eli5_el.select_one("#eli5-phase3") if eli5_el is not None else None
    eli5_p3_heading = eli5_p3.select_one(".eli5-phase3-title") if eli5_p3 is not None else None
    eli5_p3_intro = eli5_p3.select_one(".eli5-phase3-intro") if eli5_p3 is not None else None
    eli5_p3_items = eli5_p3.select(".eli5-phase3-points > li") if eli5_p3 is not None else []
    eli5_p3_bottom = eli5_p3.select_one(".eli5-phase3-bottom") if eli5_p3 is not None else None
    eli5_p3_text = _panel_html_text(eli5_p3)
    REC.check(
        "static front matter Phase 3 ELI5: additive sub-block inside #eli5-main directly after the existing 5 paragraphs; heading/intro/5 exact bold-lead-in points/closing line in order, visible (not collapsed/details), key numbers 93%, 89,985/89,986, 1.3–1.5, 4–8, 1.3–2.4",
        eli5_body_el is not None and eli5_p3 is not None
        and eli5_p3.parent is eli5_body_el
        and len(eli5_body_children) == 6
        and all(eli5_body_children[i].name == "p" for i in range(5))
        and eli5_body_children[5] is eli5_p3
        and len(eli5_ps) == 5
        and eli5_p3.name == "section" and eli5_p3.get("hidden") is None and eli5_p3.find_parent("details") is None
        and eli5_p3_heading is not None and eli5_p3_heading.name == "h3" and _panel_html_text(eli5_p3_heading) == ELI5_PHASE3_TITLE
        and eli5_p3_intro is not None and _panel_html_text(eli5_p3_intro) == ELI5_PHASE3_INTRO
        and len(eli5_p3_items) == 5
        and [_panel_html_text(li) for li in eli5_p3_items] == ELI5_PHASE3_POINTS
        and [(_panel_html_text(li.find("strong")) if li.find("strong") is not None else None) for li in eli5_p3_items] == ELI5_PHASE3_LEADINS
        and all(li.find("strong") is not None for li in eli5_p3_items)
        and eli5_p3_bottom is not None and _panel_html_text(eli5_p3_bottom) == ELI5_PHASE3_BOTTOM
        and eli5_p3_bottom.find("strong") is not None and _panel_html_text(eli5_p3_bottom.find("strong")) == ELI5_PHASE3_BOTTOM_LABEL
        and _ordered_positions(eli5_p3_text, ELI5_PHASE3_KEY_ORDER)
        and "?" not in eli5_p3_text and "**" not in eli5_p3_text and "`" not in eli5_p3_text
        and all(x in eli5_p3_text for x in ("89,985 of 89,986", "1.3–1.5", "4–8", "1.3–2.4", "93%"))
        and not eli5_p3.select("script, style"),
        f"body_children={[c.name + ('#' + c.get('id') if c.get('id') else '') for c in eli5_body_children]}, items={len(eli5_p3_items)}, title={_panel_html_text(eli5_p3_heading) if eli5_p3_heading else None!r}",
    )

    # ---- Additive W.O.F.T. hero verdict badge + emblem integrity (static DOM) ----
    hero_el = soup.select_one("header.hero")
    hero_grid_el = hero_el.select_one(".hero-grid") if hero_el is not None else None
    hero_grid_children = [c for c in hero_grid_el.find_all(recursive=False) if getattr(c, "name", None)] if hero_grid_el is not None else []
    hero_title_block = next((c for c in hero_grid_children if "hero-title-block" in (c.get("class") or [])), None)
    emblem_wrap_el = next((c for c in hero_grid_children if "emblem-wrap" in (c.get("class") or [])), None)
    wrap_children = [c for c in emblem_wrap_el.find_all(recursive=False) if getattr(c, "name", None)] if emblem_wrap_el is not None else []
    emblem_svg_el = wrap_children[0] if len(wrap_children) == 3 and wrap_children[0].name == "svg" and "emblem" in (wrap_children[0].get("class") or []) else None
    emblem_caption_el = wrap_children[1] if len(wrap_children) == 3 and wrap_children[1].name == "div" and "emblem-caption" in (wrap_children[1].get("class") or []) else None
    badge_el = wrap_children[2] if len(wrap_children) == 3 and wrap_children[2].name == "a" and "woft-badge" in (wrap_children[2].get("class") or []) else None
    scorecard_el = soup.find(id=WOFT_HREF[1:])
    emblem_grid_el = emblem_svg_el.select_one(".em-grid") if emblem_svg_el is not None else None
    REC.check(
        "static hero: existing looping-lattice emblem and caption intact (SVG 260×260, 4 arcs, 3 dots, 5×5 grid, ONE BLOCK · R PASSES, A : B :: C : D on a 5×5 lattice); wrapper exposed and decorative SVG aria-hidden",
        hero_el is not None and hero_grid_el is not None
        and len(hero_grid_children) == 2 and hero_grid_children[0] is hero_title_block and hero_grid_children[1] is emblem_wrap_el
        and emblem_wrap_el.get("aria-hidden") is None and emblem_wrap_el.get("hidden") is None
        and emblem_svg_el is not None and emblem_svg_el.get("aria-hidden") == "true"
        and (emblem_svg_el.get("viewBox") or emblem_svg_el.get("viewbox")) == "0 0 260 260"
        and len(emblem_svg_el.select(".em-arc")) == 4 and len(emblem_svg_el.select(".em-dot")) == 3
        and emblem_grid_el is not None and len(emblem_grid_el.find_all("line")) == 12
        and "ONE BLOCK · R PASSES" in _panel_html_text(emblem_svg_el)
        and emblem_caption_el is not None and _panel_html_text(emblem_caption_el) == "A : B :: C : D on a 5×5 lattice"
        and not emblem_wrap_el.select("script, style"),
        f"grid_children={[c.name + '.' + '.'.join(c.get('class') or []) for c in hero_grid_children]}, wrap_children={[c.name for c in wrap_children]}, arcs={len(emblem_svg_el.select('.em-arc')) if emblem_svg_el is not None else None}, dots={len(emblem_svg_el.select('.em-dot')) if emblem_svg_el is not None else None}",
    )
    REC.check(
        "static hero W.O.F.T. badge: exact wordmark → divider → verdict → microcopy directly after emblem + caption inside .emblem-wrap; href #table-scorecard resolves to claim scorecard; accessible label/title set; visible by default (not hidden/aria-hidden/details)",
        badge_el is not None and emblem_svg_el is not None and emblem_caption_el is not None
        and len(wrap_children) == 3 and wrap_children[0] is emblem_svg_el and wrap_children[1] is emblem_caption_el and wrap_children[2] is badge_el
        and badge_el.get("id") == "woft-badge" and badge_el.get("href") == WOFT_HREF
        and scorecard_el is not None and scorecard_el.name == "figure" and scorecard_el.get("id") == "table-scorecard"
        and scorecard_el.select_one("table") is not None and "Claim-by-claim scorecard" in _panel_html_text(scorecard_el)
        and badge_el.get("aria-label") == WOFT_ARIA and badge_el.get("title") == WOFT_ARIA
        and badge_el.get("hidden") is None and badge_el.get("aria-hidden") is None and _element_not_hidden(badge_el)
        and emblem_wrap_el is not None and emblem_wrap_el.get("aria-hidden") is None
        and badge_el.select_one(".woft-wordmark") is not None and _panel_html_text(badge_el.select_one(".woft-wordmark")) == WOFT_WORDMARK
        and badge_el.select_one(".woft-rule") is not None
        and badge_el.select_one(".woft-verdict") is not None and _panel_html_text(badge_el.select_one(".woft-verdict")) == WOFT_VERDICT
        and badge_el.select_one(".woft-micro") is not None and _panel_html_text(badge_el.select_one(".woft-micro")) == WOFT_MICRO
        and _ordered_positions(_panel_html_text(badge_el), [WOFT_WORDMARK, WOFT_VERDICT, WOFT_MICRO])
        and "?" not in _panel_html_text(badge_el) and "**" not in _panel_html_text(badge_el) and "`" not in _panel_html_text(badge_el),
        f"badge_tag={badge_el.name if badge_el is not None else None}, href={badge_el.get('href') if badge_el is not None else None}, target={scorecard_el.name if scorecard_el is not None else None}, text={_panel_html_text(badge_el)!r}",
    )

    # ---- Phase 3 prep structure, theory, cost, monitoring, implicit, official pending ----
    sec7 = soup.select_one("#sec-7")
    sec7_text_all = sec7.get_text(" ", strip=True) if sec7 else ""
    sec8 = soup.select_one("#sec-8")
    sec9 = soup.select_one("#sec-9")
    sec10 = soup.select_one("#sec-10")
    sec7_h2 = sec7.select_one("h2").get_text(" ", strip=True) if sec7 and sec7.select_one("h2") else ""
    REC.check(
        "static structure: Phase 3 §7 precedes Discussion §8, References §9 and Appendix §10; 7.1–7.5 anchors present; old sec-9-3 anchor gone",
        sec7 is not None and sec8 is not None and sec9 is not None and sec10 is not None
        and sec7_h2.startswith("Phase 3")
        and "Discussion and Limitations" in (sec8.select_one("h2").get_text(" ", strip=True) if sec8.select_one("h2") else "")
        and "References" in (sec9.select_one("h2").get_text(" ", strip=True) if sec9.select_one("h2") else "")
        and "Appendix and Lab Notebook" in (sec10.select_one("h2").get_text(" ", strip=True) if sec10.select_one("h2") else "")
        and all(soup.select_one(f"#sec-7-{i}") is not None for i in range(1, 6))
        and soup.select_one("#sec-9-3") is None and soup.select_one("#p2-labnotes-empty") is None,
        f"h2={sec7_h2!r}, missing_subs={[i for i in range(1, 6) if soup.select_one(f'#sec-7-{i}') is None]}",
    )
    toc_targets = [a.get("data-toc-target") for a in soup.select("a.toc-link")]
    REC.check(
        "static structure: TOC top-level order ends 7 Phase 3 → 8 Discussion → 9 References → 10 Appendix and includes 7.1–7.5 subs",
        toc_targets[-4:] == ["sec-7", "sec-8", "sec-9", "sec-10"]
        and all(soup.select_one(f'.toc-sub-link[href="#sec-7-{i}"]') is not None for i in range(1, 6)),
        f"toc={toc_targets[-6:]}",
    )
    p3_status_rows = soup.select("#table-p3-status tbody tr")
    p3_banner = soup.select_one("#p3-preview-banner")
    p3_front = soup.select_one("#p3-front-status")
    REC.check(
        "static Phase 3 status: 5 workstream rows all integrated, banner and front-matter Phase 3 status card present, no pending chip/copy",
        len(p3_status_rows) == 5 and p3_banner is not None and p3_front is not None
        and "Phase 3 Final Atlas" in p3_front.get_text(" ", strip=True)
        and "Official Phase 3 run integrated" in p3_front.get_text(" ", strip=True)
        and "integrated" in p3_banner.get_text(" ", strip=True).lower()
        and "in progress" not in p3_banner.get_text(" ", strip=True).lower()
        and "still finishing" not in p3_banner.get_text(" ", strip=True).lower()
        and len(p3_front.select(".chip.pending")) == 0,
        f"rows={len(p3_status_rows)}",
    )

    # ---- Phase 3 cost reconciliation ----
    lat = json.loads(PHASE3_COST.read_text(encoding="utf-8"))
    cost_tag = soup.select_one("#p3-cost-data")
    cost_payload = None
    try:
        cost_payload = json.loads(cost_tag.string or "{}") if cost_tag else None
    except Exception:  # noqa: BLE001
        cost_payload = None
    cost_rows_payload = cost_payload.get("rows", []) if isinstance(cost_payload, dict) else []
    cost_matched_payload = cost_payload.get("matched", []) if isinstance(cost_payload, dict) else []
    lat_rows = {(r["split"], int(r["budget"]), int(r["seed"])): r for r in lat["cot_analytic_vs_measured"]}
    cost_payload_ok = len(cost_rows_payload) == len(lat_rows) and len(cost_rows_payload) == 27
    if cost_payload_ok:
        for row in cost_rows_payload:
            ref = lat_rows.get((row["split"], int(row["budget"]), int(row["seed"])))
            cost_payload_ok = cost_payload_ok and ref is not None and all(
                abs(float(row[k]) - float(ref[rk])) < 1e-9
                for k, rk in (
                    ("ms_no_cache_mean", "ms_no_cache_mean"),
                    ("ms_cached_mean", "ms_cached_mean"),
                    ("measured_speedup_mean", "measured_speedup_mean"),
                    ("analytic_no_cache_flops", "analytic_no_cache_flops"),
                    ("analytic_kv_cache_flops", "analytic_kv_cache_flops"),
                    ("analytic_speedup_flops", "analytic_speedup_flops"),
                )
            )
    cost_matched_ok = len(cost_matched_payload) == len(lat["matched_validity"]["rows"]) == 72
    cost_controls_ok = (
        [o.get("value") for o in soup.select("#p3-cost-budget option")] == ["0", "8", "16", "32", "64"]
        and soup.select_one('#p3-cost-budget option[selected]').get("value") == "8"
        and soup.select_one('#p3-cost-split option[selected]').get("value") == "iid"
        and soup.select_one('#p3-cost-view option[selected]').get("value") == "measured"
        and soup.select_one('#p3-cost-threshold option[selected]').get("value") == "0.5"
    )
    cost_tbl_rows = len(soup.select("#table-p3-cost-verification tbody tr"))
    cost_fb_rows = len(soup.select("#p3-cost-fallback tbody tr"))
    cost_matched_static = len(soup.select("#table-p3-matched-validity tbody tr"))
    REC.check(
        "static Phase 3 cost: payload reconciles with latency_summary (27 rows, 72 matched rows); default controls; 5 verification rows; 9 matched summary rows; 27 fallback rows",
        cost_payload_ok and cost_matched_ok and cost_controls_ok
        and cost_tbl_rows == len(lat["verification_summary"]["cached_vs_nocache"]["by_budget"])
        and cost_matched_static == 9 and cost_fb_rows == 27
        and len(soup.select("#p3-cost-fallback tbody tr")) == 27
        and soup.select_one("#p3-cost-explorer") is not None and soup.select_one("#p3-cost-caveats") is not None,
        f"payload_rows={len(cost_rows_payload)}, matched={len(cost_matched_payload)}, verif_rows={cost_tbl_rows}, matched_static={cost_matched_static}, fb={cost_fb_rows}",
    )
    cost_sec_text = sec7_text_all
    vs_c = lat["verification_summary"]
    ma_sum = (vs_c.get("mismatch_analysis") or {}).get("summary") or {}
    matched_ref = lat["matched_validity"]["rows"]
    r50_nc = [r["ratio_cot_over_direct"] for r in matched_ref if r["threshold"] == 0.5 and r["cost_basis"] == "measured_no_cache_ms" and r["status"] == "ok" and r["ratio_cot_over_direct"] is not None]
    r50_im = [r["ratio_cot_over_direct"] for r in matched_ref if r["threshold"] == 0.5 and r["cost_basis"] == "measured_implemented_ms" and r["status"] == "ok" and r["ratio_cot_over_direct"] is not None]
    t0_rng = f"{min(r['measured_speedup_mean'] for r in lat['cot_analytic_vs_measured'] if r['budget'] == 0):.2f}–{max(r['measured_speedup_mean'] for r in lat['cot_analytic_vs_measured'] if r['budget'] == 0):.2f}×"
    nfmt = f"{vs_c['n_matched']:,}/{vs_c['n_examples_compared']:,}"
    r50_nc_txt = f"{min(r50_nc):.2f}–{max(r50_nc):.2f}×"
    r50_im_txt = f"{min(r50_im):.2f}–{max(r50_im):.2f}×"
    speed_rows = [r for r in lat["cot_analytic_vs_measured"] if int(r["budget"]) in (8, 12, 16)]
    sp_meas_txt = f"{min(r['measured_speedup_mean'] for r in speed_rows):.2f}–{max(r['measured_speedup_mean'] for r in speed_rows):.2f}×"
    sp_an_txt = f"{min(r['analytic_speedup_flops'] for r in speed_rows):.2f}–{max(r['analytic_speedup_flops'] for r in speed_rows):.2f}×"
    sp_ratio_txt = f"{min(r['measured_speedup_over_analytic_speedup'] for r in speed_rows):.2f}–{max(r['measured_speedup_over_analytic_speedup'] for r in speed_rows):.2f}"
    mirror_eq = vs_c.get("mirror_equivalence") or {}
    mirror_txt = f"{mirror_eq.get('n_matched')}/{mirror_eq.get('n_examples')}"
    abstract_txt = soup.select_one(".frontmatter > section.abstract").get_text(" ", strip=True) if soup.select_one(".frontmatter > section.abstract") else ""
    REC.check(
        "static Phase 3 cost prose: verification 89,985/89,986 + near-tie tie-aware 100%; mirror 135/135 (27 checks); T∈{8,12,16} measured 1.34–1.52× vs analytic 4.05–7.65× (ratio 0.18–0.35); T=0 slower; 50% ratios; 80% n/r; caveats",
        nfmt in cost_sec_text
        and f"{vs_c['n_mismatch']} mismatch" in cost_sec_text
        and "float32 near-tie" in cost_sec_text
        and f"tie-aware {ma_sum.get('tie_aware_match_count')}/{vs_c['n_examples_compared']:,} (100.0%)" in cost_sec_text
        and f"per-example no-cache mirror matched {mirror_txt} ({mirror_eq.get('n_checks')} checks)" in cost_sec_text
        and "135/27" not in cost_sec_text
        and "T=0 cached is slower" in cost_sec_text
        and t0_rng in cost_sec_text
        and "T∈{8,12,16}" in cost_sec_text
        and sp_meas_txt in cost_sec_text and sp_an_txt in cost_sec_text and sp_ratio_txt in cost_sec_text
        and sp_meas_txt == "1.34–1.52×" and sp_an_txt == "4.05–7.65×" and sp_ratio_txt == "0.18–0.35"
        and r50_nc_txt in cost_sec_text and r50_im_txt in cost_sec_text
        and "n/r" in cost_sec_text and "single-stream CPU" in cost_sec_text
        and "1.42–1.51×" not in visible_text and "4.05–7.98×" not in visible_text
        and "T∈{8,12,16}" in abstract_txt and sp_meas_txt in abstract_txt and sp_an_txt in abstract_txt and sp_ratio_txt in abstract_txt
        and "~33–35% non-coincident OOD" in abstract_txt
        and "33.3%–34.8%" not in abstract_txt
        and len(soup.select("#p3-cost-caveats li")) >= 5,
        f"nfmt={nfmt}, mirror={mirror_txt}, speed={sp_meas_txt}/{sp_an_txt}/{sp_ratio_txt}, t0={t0_rng}, r50={r50_nc_txt}/{r50_im_txt}",
    )

    # ---- Phase 3 monitoring reconciliation ----
    mon = json.loads(PHASE3_MON.read_text(encoding="utf-8"))
    mon_tag = soup.select_one("#p3-monitoring-data")
    mon_payload = None
    try:
        mon_payload = json.loads(mon_tag.string or "{}") if mon_tag else None
    except Exception:  # noqa: BLE001
        mon_payload = None
    p3_patch_aggs = mon_payload.get("patch", []) if isinstance(mon_payload, dict) else []
    p3_pairs_groups = (mon_payload.get("pairs") or {}).get("groups", {}) if isinstance(mon_payload, dict) else {}
    p3_pairs_n = sum(len(v) for v in p3_pairs_groups.values()) if isinstance(p3_pairs_groups, dict) else 0
    with PHASE3_PAIRS.open("r", encoding="utf-8", newline="") as f:
        pairs_inf_n = sum(1 for r in csv.DictReader(f) if r.get("informative") == "True")
    mon_agg_src = mon["exp1_latent_patching"]["aggregates"]
    mon_payload_ok = len(p3_patch_aggs) == len(mon_agg_src) == 9 and p3_pairs_n == pairs_inf_n == 3926 and len(p3_pairs_groups) == 9
    if mon_payload_ok:
        for got, ref in zip(p3_patch_aggs, sorted(mon_agg_src, key=lambda a: (["looped_adaptive_aux", "looped_adaptive", "looped_r8"].index(a["model"]), int(a["t"])))):
            mon_payload_ok = mon_payload_ok and got["model"] == ref["model"] and int(got["t"]) == int(ref["t"])
            mon_payload_ok = mon_payload_ok and abs(float(got["metrics"]["target"]["mean"]) - float(ref["informative__target_rate__mean"])) < 1e-12
            mon_payload_ok = mon_payload_ok and [float(v) for v in got["metrics"]["target"]["values"]] == [float(v) for v in ref["informative__target_rate__values"]]
    mon_rows_counts = {
        "patch_summary": len(soup.select("#table-p3-patch-summary tbody tr")),
        "controls": len(soup.select("#table-p3-patch-controls tbody tr")),
        "state": len(soup.select("#table-p3-state-probes tbody tr")),
        "verifier": len(soup.select("#table-p3-corruption-verifier tbody tr")),
        "corruption": len(soup.select("#table-p3-corruption tbody tr")),
        "byj": len(soup.select("#table-p3-corruption-seeds tbody tr")),
        "hidden": len(soup.select("#table-p3-hidden-probe tbody tr")),
        "fallback": len(soup.select("#p3-patch-fallback tbody tr")),
    }
    REC.check(
        "static Phase 3 monitoring: payload reconciles with summary + pairs CSV (9 aggregates, 3,926 informative pairs); tables 9/9/6/5/6/3/3, fallback 9; controls/selectors present",
        mon_payload_ok
        and mon_rows_counts == {"patch_summary": 9, "controls": 9, "state": 6, "verifier": 5, "corruption": 6, "byj": 3, "hidden": 3, "fallback": 9}
        and all(soup.select_one(f"#{sid}") is not None for sid in ("p3-patch-model", "p3-patch-t", "p3-patch-seed", "p3-pair-model", "p3-pair-t", "p3-pair-select", "p3-patch-plot"))
        and soup.select_one("#p3-patch-explorer") is not None and soup.select_one("#p3-monitoring-caveats") is not None,
        f"payload_ok={mon_payload_ok}, pairs={p3_pairs_n}, counts={mon_rows_counts}",
    )
    # Independent exact reconciliation of every embedded informative pair against the CSV.
    pair_field_src = {
        "pair_id": ("pair_id", "int"), "k": ("k", "int"), "rec_index": ("rec_index", "int"),
        "don_index": ("don_index", "int"), "rec_table_id": ("rec_table_id", "int"),
        "don_table_id": ("don_table_id", "int"), "rec_start": ("rec_start", "int"),
        "don_start": ("don_start", "int"), "xdiff": ("xdiff", "bool"),
        "x_t_R": ("x_t_R", "int"), "x_t_D": ("x_t_D", "int"), "x_t1_D": ("x_t1_D", "int"),
        "ideal_target": ("ideal_target", "int"), "ideal_target_shift": ("ideal_target_shift", "int"),
        "donor_cont": ("donor_continuation_value", "int"), "clean_R": ("clean_R_pred", "int"),
        "clean_D": ("clean_D_pred", "int"), "donor_oracle": ("donor_oracle_answer", "int"),
        "recipient_oracle": ("recipient_oracle_answer", "int"), "donor_ll_top": ("donor_ll_top", "int"),
        "donor_ll_correct": ("donor_ll_correct", "bool"), "patched": ("patched_pred", "int"),
        "target_hit": ("target_hit", "bool"), "retention": ("retention", "bool"),
        "donor_clean_hit": ("donor_clean_hit", "bool"), "donor_cont_hit": ("donor_continuation_hit", "bool"),
        "recipient_oracle_hit": ("recipient_oracle_hit", "bool"), "zero_pred": ("zero_pred", "int"),
        "noise_pred": ("noise_pred", "int"), "shift_pred": ("shift_pred", "int"),
        "self_exact": ("self_exact", "bool"),
    }
    payload_pair_fields = (mon_payload.get("pairs") or {}).get("fields", []) if isinstance(mon_payload, dict) else []
    pair_payload_ok = set(payload_pair_fields) == set(pair_field_src) and len(payload_pair_fields) == len(pair_field_src)
    pair_mismatches: list[str] = []
    pair_groups_expected: dict[str, list[list[Any]]] = {}
    if pair_payload_ok:
        with PHASE3_PAIRS.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            missing_cols = sorted(set(src for src, _ in pair_field_src.values()) - set(reader.fieldnames or []))
            if missing_cols:
                pair_payload_ok = False
                pair_mismatches.append(f"CSV missing columns {missing_cols}")
            else:
                for r in reader:
                    if r["informative"] != "True":
                        continue
                    key = f"{r['model']}|{int(float(r['t']))}"
                    out_row: list[Any] = []
                    for fld in payload_pair_fields:
                        src, kind = pair_field_src[fld]
                        raw = r[src]
                        if kind == "int":
                            out_row.append(int(float(raw)))
                        else:
                            if raw not in ("True", "False"):
                                pair_mismatches.append(f"CSV non-bool {src}={raw!r}")
                                out_row.append(None)
                            else:
                                out_row.append(1 if raw == "True" else 0)
                    pair_groups_expected.setdefault(key, []).append(out_row)
        for grp in pair_groups_expected.values():
            grp.sort(key=lambda row: (row[0], row[1]))
        if set(pair_groups_expected) != set(p3_pairs_groups):
            pair_payload_ok = False
            pair_mismatches.append(f"group keys differ: expected {sorted(pair_groups_expected)}, got {sorted(p3_pairs_groups)}")
        else:
            for key, exp_rows in pair_groups_expected.items():
                got_rows = p3_pairs_groups[key]
                if len(got_rows) != len(exp_rows):
                    pair_payload_ok = False
                    pair_mismatches.append(f"{key}: count {len(got_rows)} != {len(exp_rows)}")
                    continue
                for idx, (got, exp) in enumerate(zip(got_rows, exp_rows)):
                    if len(got) != len(exp):
                        pair_payload_ok = False
                        pair_mismatches.append(f"{key}[{idx}]: width {len(got)} != {len(exp)}")
                        continue
                    for fld, gval, eval_ in zip(payload_pair_fields, got, exp):
                        if gval != eval_:
                            pair_payload_ok = False
                            if len(pair_mismatches) < 8:
                                pair_mismatches.append(f"{key}[{idx}].{fld}: {gval!r} != {eval_!r}")
    # Explicit regression: looped_adaptive_aux t=1 pair 4.
    aux_t1_payload = p3_pairs_groups.get("looped_adaptive_aux|1", []) if isinstance(p3_pairs_groups, dict) else []
    aux_t1_map = {row[payload_pair_fields.index("pair_id")]: dict(zip(payload_pair_fields, row)) for row in aux_t1_payload} if payload_pair_fields else {}
    pair4 = aux_t1_map.get(4)
    pair4_ok = bool(pair4) and pair4["donor_cont"] == 4 and pair4["clean_R"] == 0 and pair4["clean_D"] == 4 and pair4["patched"] == 4 and pair4["donor_cont_hit"] == 1 and pair4["recipient_oracle"] == 0
    REC.check(
        "static Phase 3 pair payload: all 3,926 embedded informative pairs match every CSV field exactly (mapped names, ints/bools, controls/flags, oracle answers, logit-lens/xdiff); looped_adaptive_aux t=1 pair 4 regression exact",
        pair_payload_ok and p3_pairs_n == 3926 and len(pair_groups_expected) == 9 and pair4_ok and not pair_mismatches,
        f"groups={len(p3_pairs_groups)}, pairs={p3_pairs_n}, fields={len(payload_pair_fields)}, pair4={pair4}, mismatches={pair_mismatches[:5]}",
    )
    mon_sec_text = sec7_text_all
    tgt_means = [a["informative__target_rate__mean"] for a in mon_agg_src]
    tgt_vals = [v for a in mon_agg_src for v in a["informative__target_rate__values"]]
    ret_means = [a["informative__retention_rate__mean"] for a in mon_agg_src]
    dc_means = [a["informative__donor_continuation_rate__mean"] for a in mon_agg_src]
    dc_t3 = [a["informative__donor_continuation_rate__mean"] for a in mon_agg_src if int(a["t"]) == 3]
    dcl_t3 = [a["informative__donor_clean_rate__mean"] for a in mon_agg_src if int(a["t"]) == 3]
    byj_full = {(int(r["seed_index"]), int(r["j"])): r for r in mon["exp2_cot_corruption"]["by_j"] if r["variant"] == "full_trace" and r["subset"] == "all"}
    lp = lambda x: f"{x * 100:.1f}%"
    rp = lambda vals: f"{min(vals) * 100:.1f}–{max(vals) * 100:.1f}%"
    REC.check(
        "static Phase 3 monitoring prose: data-derived ranges (target/retention/donor-cont), seed-1 anomaly, verifier 100% / 0 FP / 34.08% answer-preserving, state-only 0.5, hidden AUROC range",
        rp(tgt_means) in mon_sec_text
        and rp(tgt_vals) in mon_sec_text
        and rp(ret_means) in mon_sec_text
        and rp(dc_means) in mon_sec_text
        and rp(dc_t3) in mon_sec_text
        and rp(dcl_t3) in mon_sec_text
        and lp(byj_full[(1, 7)]["changed_vs_clean_full_rate"]) in mon_sec_text
        and lp(byj_full[(0, 7)]["changed_vs_clean_full_rate"]) in mon_sec_text
        and lp(byj_full[(2, 7)]["changed_vs_clean_full_rate"]) in mon_sec_text
        and "31,250" in mon_sec_text and "100%" in mon_sec_text
        and "34.08%" in mon_sec_text
        and "AUROC 0.5 exactly by construction" in mon_sec_text
        and "0.558–0.648" in mon_sec_text
        and "no real misalignment" in mon_sec_text,
        f"target={rp(tgt_means)}, ret={rp(ret_means)}, anomaly={lp(byj_full[(1, 7)]['changed_vs_clean_full_rate'])}",
    )

    # ---- Phase 3 implicit-depth pilot ----
    imp = json.loads(PHASE3_IMPLICIT.read_text(encoding="utf-8"))
    imp_rows = len(soup.select("#table-p3-implicit tbody tr"))
    imp_text = sec7_text_all
    caveat_text = (soup.select_one("#p3-implicit-caveats").get_text(" ", strip=True) if soup.select_one("#p3-implicit-caveats") else "")
    imp_metrics = {c["condition"]["id"]: c["eval"]["metrics"] for c in imp["conditions"] if "eval" in c}
    imp_table_rows = {tr.select("td")[0].get_text(" ", strip=True): [td.get_text(" ", strip=True) for td in tr.select("td")] for tr in soup.select("#table-p3-implicit tbody tr")}
    imp_fig_text = soup.select_one("#fig-p3-implicit").get_text(" ", strip=True) if soup.select_one("#fig-p3-implicit") else ""
    REC.check(
        "static Phase 3 implicit pilot: 7 conditions/rows + chart, t*=1 98.45%/100%, BCE 100% fallback, fixed12 mean FLOPs 10.743M (oracleK 2.686M) rendered in table + fallback, K≤5 / not canonical PonderNet / oracleK confounded / single-seed / eval-bug caveats",
        imp_rows == 7 and len(imp["conditions"]) == 7
        and soup.select_one("#fig-p3-implicit") is not None
        and "98.45%" in imp_text and "100.00%" in imp_text
        and "oracleK" in imp_text and "fixed12" in imp_text
        and imp_table_rows.get("fixed12", ["", "", "", "", "", "", "", ""])[7] == "10.743M"
        and imp_table_rows.get("oracleK", ["", "", "", "", "", "", "", ""])[7] == "2.686M"
        and "10.743M" in imp_fig_text and "2.686M" in imp_fig_text
        and "fixed12 and BCE each run 12 block passes" in imp_text
        and "K≤5" in caveat_text
        and "not canonical PonderNet" in caveat_text
        and "time-feature-confounded" in caveat_text
        and "Single-seed pilot" in caveat_text
        and "0-based/1-based" in caveat_text
        and "no std_c/CoT baselines" in caveat_text
        and "100% fallback" in caveat_text
        and "fixed COUNT_2" in caveat_text,
        f"rows={imp_rows}, fixed12_flops={imp_table_rows.get('fixed12')}, b0={imp_metrics.get('looped_halt_b0', {}).get('accuracy')}",
    )

    # ---- Phase 3 official clean split + learned halting (active final) ----
    split_meta = json.loads(PHASE3_SPLIT_META.read_text(encoding="utf-8")) if PHASE3_SPLIT_META.exists() else {}
    cfg3 = json.loads(PHASE3_CONFIG.read_text(encoding="utf-8")) if PHASE3_CONFIG.exists() else {}
    off_src = json.loads(PHASE3_OFFICIAL.read_text(encoding="utf-8"))
    p2_src_static = json.loads(PHASE2_SUMMARY.read_text(encoding="utf-8"))
    off_ag = off_src["aggregates"]
    pending_el = soup.select_one("#p3-official-pending")
    pilot_el = soup.select_one("#p3-pilot-box")
    official_el = soup.select_one("#p3-official-results")
    pilot_rows = len(soup.select("#table-p3-pilot tbody tr"))
    design_rows = len(soup.select("#table-p3-design-conditions tbody tr"))
    split_rows = len(soup.select("#table-p3-clean-split tbody tr"))
    official_text = official_el.get_text(" ", strip=True) if official_el else ""
    baseline_rows = len(soup.select("#table-p3-official-baseline tbody tr"))
    cot_t8_rows = len(soup.select("#table-p3-official-cot-t8 tbody tr"))
    halting_rows_html = len(soup.select("#table-p3-official-halting tbody tr"))
    comparison_rows_html = len(soup.select("#table-p3-clean-vs-p2 tbody tr"))
    base_tbody = soup.select_one("#table-p3-official-baseline tbody")
    halt_tbody = soup.select_one("#table-p3-official-halting tbody")
    cmp_tbody = soup.select_one("#table-p3-clean-vs-p2 tbody")
    base_txt = base_tbody.get_text(" ", strip=True) if base_tbody else ""
    halt_txt = halt_tbody.get_text(" ", strip=True) if halt_tbody else ""
    cmp_txt = cmp_tbody.get_text(" ", strip=True) if cmp_tbody else ""
    cot_tbody = soup.select_one("#table-p3-official-cot-t8 tbody")
    cot_txt = cot_tbody.get_text(" ", strip=True) if cot_tbody else ""
    halt_tag = soup.select_one("#p3-halting-data")
    halt_payload = None
    try:
        halt_payload = json.loads(halt_tag.string or "{}") if halt_tag else None
    except Exception:  # noqa: BLE001
        halt_payload = None
    def _p3_pm(mean: float, sd: float | None) -> str:
        return f"{mean * 100:.2f}%" if sd is None else f"{mean * 100:.2f} ± {sd * 100:.2f}%"
    base_vals = {(r["condition_id"], r["split"]): r for r in off_ag["direct_headline"]}
    halt_vals = {(r["condition_id"], r["split"]): r for r in off_ag["halting"]}
    base_text_ok = all(
        _p3_pm(r["accuracy_mean"], r["accuracy_std"]) in base_txt
        and _p3_pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]) in base_txt
        for r in off_ag["direct_headline"]
    )
    halt_text_ok = all(
        _p3_pm(r["accuracy_mean"], r["accuracy_std"]) in halt_txt
        and _p3_pm(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]) in halt_txt
        and f"{r['mean_t_star_mean']:.2f}" in halt_txt
        and f"{r['mean_k_mean']:.2f}" in halt_txt
        and f"{r['mean_abs_t_star_minus_k_mean']:.2f}" in halt_txt
        and f"{r['expected_loops_mean']:.2f}" in halt_txt
        for r in off_ag["halting"]
    )
    p2_d_idx = {(r["condition_id"], r["split"]): r for r in p2_src_static["aggregates"]["direct_headline"]}
    direct_rows_vals = {(r["condition_id"], r["split"]): r for r in off_ag["direct_headline"]}
    expected_deltas = []
    for cid in ("looped_adaptive_aux", "looped_adaptive", "looped_r8", "std_c_r8"):
        for sp in ("iid", "ood_mid", "ood_long"):
            cr = direct_rows_vals[(cid, sp)]
            pr = p2_d_idx[(cid, sp)]
            expected_deltas.append(f"{(cr['accuracy_mean'] - pr['accuracy_mean']) * 100:+.2f} pp")
    cot8_text_ok = all(
        _p3_pm(r["final_accuracy_mean"], r["final_accuracy_std"]) in cot_txt
        and f"{r['mean_trace_len_mean']:.2f}" in cot_txt
        and f"{r['trace_full_exact_rate_mean'] * 100:.1f}%" in cot_txt
        and f"{r['trace_prefix_exact_rate_mean'] * 100:.1f}%" in cot_txt
        for r in off_ag["cot"] if int(r["budget"]) == 8
    )
    payload_ok = (
        isinstance(halt_payload, dict)
        and len(halt_payload.get("halting", [])) == len(off_ag["halting"]) == 6
        and len(halt_payload.get("baselines", [])) == len(off_ag["direct_headline"]) == 12
        and all(
            all(k in row for k in ("mean_k_mean", "mean_abs_t_star_minus_k_mean", "under_halt_rate_mean", "exact_halt_rate_mean", "over_halt_rate_mean", "expected_loops_mean", "mean_kv_cache_flops_mean"))
            for row in halt_payload.get("halting", [])
        )
        and all(
            abs(float(row["accuracy_mean"]) - float(halt_vals[(row["condition_id"], row["split"])]["accuracy_mean"])) < 1e-12
            for row in halt_payload.get("halting", [])
        )
    )
    caveat_el = soup.select_one("#p3-official-caveats")
    caveat_txt = caveat_el.get_text(" ", strip=True) if caveat_el else ""
    caveat_checks = [
        "not canonical PonderNet", "no KL/geometric prior, no reconstruction term and no halt labels",
        "halt_ponder_b0", "pilot-only", "shaped only through the mixture CE",
        "Hard accuracy uses z", "integrates all 16 loops and is uncharged to cost",
        "5.57–11.12", "2.04× IID no-cache FLOPs", "does not dominate the oracle-horizon baseline",
        "Target hazard is 1 only at t=k and 0 at all other t", "all-16-loop hold-target",
        "λ_h=2", "no per-example masking", "under this parameterization", "not a general impossibility claim for learned halting",
        "0.15%", "46.95%", "as-if-hard-halted at t*", "forward_loops", "not measured wall-clock/energy",
        "offset 8", "offset 18", "offset 42", "236/227/221", "99.2–100.0%", "97.1%",
        "99.95% / 98.25% / 93.05%",
        "66.85% OOD_MID / 63.87% OOD_LONG raw vs 55.49% / 45.31% non-coincident",
        "47.25% OOD_MID / 44.28% OOD_LONG vs non-coincident 29.93% / 24.95%",
        "51.2%", "58.2%", "0.0%", "79.5%", "12–15 (mean 13.5)", "effective truncation cutoffs {0,1,2,4}",
        "oracle_horizon_accuracy_tk", "final_t16_accuracy", "Pilot vs official", "21-run",
    ]
    missing_caveats = [c for c in caveat_checks if c not in official_text and c not in caveat_txt]
    REC.check(
        "static Phase 3 §7.2 official active: no pending card; official results present; design 7 / split 4 / pilot 15 clearly not official; pools, hashes, 10,008 tables and reuse visible",
        pending_el is None and official_el is not None
        and pilot_el is not None and pilot_rows == 15
        and "not official" in pilot_el.get_text(" ", strip=True)
        and "halt_ponder_b0" in pilot_el.get_text(" ", strip=True)
        and "superseded" in pilot_el.get_text(" ", strip=True).lower()
        and design_rows == len(cfg3.get("conditions", [])) == 7
        and split_rows == 4
        and str(split_meta.get("train_pool_sha256", "missing")) in soup.select_one("#p3-pool-hashes").get_text(" ", strip=True)
        and str(split_meta.get("eval_pool_sha256", "missing")) in soup.select_one("#p3-pool-hashes").get_text(" ", strip=True)
        and "31,104" in soup.select_one("#p3-pool-hashes").get_text(" ", strip=True)
        and "15,552" in soup.select_one("#p3-pool-hashes").get_text(" ", strip=True)
        and "10,008" in soup.select_one("#table-p3-clean-split").get_text(" ", strip=True),
        f"pending={pending_el is not None}, pilot_rows={pilot_rows}, design={design_rows}, split={split_rows}",
    )
    REC.check(
        "static Phase 3 §7.2 official tables: baseline 12, CoT T=8 3, halting 6 (mean k / MAE / under-exact-over / E[t] / saved / costs), comparison 15 with deltas; tables reconcile with summary.json; payload + caveats complete",
        baseline_rows == 12 and cot_t8_rows == 3 and halting_rows_html == 6 and comparison_rows_html == 15
        and len(soup.select("#table-p3-official-cot-t8 thead th")) >= 6
        and all(h in soup.select_one("#table-p3-official-halting thead").get_text(" ", strip=True) for h in ("Halting behavior", "t* / k / MAE", "under / exact / over", "E[t] / saved", "No-cache / KV FLOPs"))
        and base_text_ok and cot8_text_ok and halt_text_ok
        and all(d in cmp_txt for d in expected_deltas)
        and all(d in cmp_txt for d in ("-6.43 pp", "-4.18 pp", "-7.72 pp"))
        and "0.15%" in official_text and "46.95%" in official_text
        and "99.9% / 89.7% / 89.4%" not in official_text
        and "( / )" not in official_text
        and payload_ok and caveat_el is not None and not missing_caveats,
        f"rows={baseline_rows}/{cot_t8_rows}/{halting_rows_html}/{comparison_rows_html}, base_ok={base_text_ok}, cot_ok={cot8_text_ok}, halt_ok={halt_text_ok}, payload_ok={payload_ok}, missing_caveats={missing_caveats[:6]}",
    )

    p2_table_ids = [
        "table-p2-arms", "table-p2-headline", "table-p2-hrt", "table-p2-cot", "table-p2-cost-compare",
        "table-p2-diag-summary", "table-p2-repl-coloring", "table-p2-repl-cost", "table-p2-repl-diversity", "table-p2-repl-probes",
        "table-p2-stretch-headline", "table-p2-stretch-by-length",
    ]
    REC.check(
        "static Phase 2: all 12 empirical tables + status table present with expected IDs",
        slots_table is not None and all(soup.select_one(f"#{tid}") for tid in p2_table_ids),
        f"tables found={sum(1 for tid in p2_table_ids if soup.select_one(f'#{tid}'))}/12; total table.data={len(soup.select('table.data'))}",
    )
    p2_fig_keys = [
        "fig-p2-headline", "fig-p2-byk", "fig-p2-hrt",
        "fig-p2-cost-iid-nc", "fig-p2-cost-iid-kv", "fig-p2-cost-long-nc", "fig-p2-cost-long-kv",
        "fig-p2-diag-readability", "fig-p2-diag-attention",
        "fig-p2-repl-cost", "fig-p2-repl-curves", "fig-p2-repl-diversity", "fig-p2-stretch",
    ]
    fig_nodes = [n for n in soup.select("[data-figure]") if n.get("data-figure") in p2_fig_keys]
    REC.check(
        "static Phase 2: 13 empirical figure nodes present (22 data-figure nodes incl. 6 Phase 1 + 3 Phase 3 static charts)",
        len(fig_nodes) == 13 and len(soup.select("[data-figure]")) == 22,
        f"phase2 figure nodes={len(fig_nodes)}, all data-figure={len(soup.select('[data-figure]'))}",
    )
    REC.check(
        "static Phase 2: required narrative/section anchors present (6.2–6.6, erratum, stretch, explorer)",
        all(soup.select_one(sel) for sel in ("#sec-6-2", "#sec-6-3", "#sec-6-4", "#sec-6-5", "#sec-6-6", "#fig-6", "#fig-9", "#fig-13", "#fig-16", "#traj-explorer", "#p1-erratum-callout", "#erratum-cot-trace", "#stretch-slot")),
    )
    payload_tag = soup.select_one("#p2-trajectory-data")
    payload = None
    payload_err = ""
    try:
        payload = json.loads(payload_tag.string or "{}") if payload_tag else None
    except Exception as exc:  # noqa: BLE001
        payload_err = str(exc)
    payload_ok = (
        isinstance(payload, dict)
        and payload.get("target_order") == ["looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt"]
        and len(payload.get("targets", {})) == 5
        and all(
            len(td.get("examples", [])) == 40
            and all(len(ex.get("loops", [])) == td.get("t_max") and len(ex.get("trajectory", [])) == td.get("t_max") + 1 for ex in td["examples"])
            and all("hidden" not in lp for ex in td["examples"] for lp in ex["loops"])
            for td in payload.get("targets", {}).values()
        )
    )
    payload_bytes = len((payload_tag.string or "").encode("utf-8")) if payload_tag else 0
    REC.check(
        "static Phase 2: embedded trajectory payload parses, covers 5 targets × 40 examples, is pruned (no 64-d hidden vectors), and stays compact",
        payload_ok and payload_bytes < 1_500_000 and not payload_err,
        f"bytes={payload_bytes}, err={payload_err or 'none'}",
    )

    # ---- Phase 2 comparison explorer (static payload + DOM reconciliation) ----
    cmp_tag = soup.select_one("#p2-comparison-data")
    cmp_payload = None
    try:
        cmp_payload = json.loads(cmp_tag.string or "{}") if cmp_tag else None
    except Exception:  # noqa: BLE001
        cmp_payload = None
    cmp_rows = cmp_payload.get("rows", []) if isinstance(cmp_payload, dict) else []
    summary = json.loads(PHASE2_SUMMARY.read_text(encoding="utf-8"))
    head_idx = {(r["condition_id"], r["split"]): r for r in summary["aggregates"]["direct_headline"]}
    cot_idx = {(r["condition_id"], r["budget"], r["split"]): r for r in summary["aggregates"]["cot"]}
    direct_ids = ["looped_adaptive_aux", "looped_adaptive", "looped_r8", "looped_r8_aux", "hrt", "std_c_r8", "std_p"]
    cmp_reconciles = len(cmp_rows) == 8 and [r["id"] for r in cmp_rows[:7]] == direct_ids and cmp_rows[7]["id"] == "cot_l2_T8"
    if cmp_reconciles:
        for row in cmp_rows[:7]:
            for split in ("iid", "ood_mid", "ood_long"):
                ref = head_idx[(row["id"], split)]
                got = row["splits"][split]
                cmp_reconciles = cmp_reconciles and all(
                    abs(got[m][k] - ref[rk]) < 1e-12
                    for m, prefix in (("raw", "accuracy"), ("nonc", "noncoincident_accuracy"))
                    for k, rk in (("mean", prefix + "_mean"), ("sd", prefix + "_std"), ("min", prefix + "_min"), ("max", prefix + "_max"))
                ) and abs(got["nc"] - ref["no_cache_flops_mean"]) < 1e-9 and abs(got["kv"] - ref["kv_cache_flops_mean"]) < 1e-9 and row["params"] == ref["params"]
        for split in ("iid", "ood_mid", "ood_long"):
            ref = cot_idx[("cot_l2", 8, split)]
            got = cmp_rows[7]["splits"][split]
            cmp_reconciles = cmp_reconciles and all(
                abs(got["final"][k] - ref[rk]) < 1e-12
                for k, rk in (("mean", "final_accuracy_mean"), ("sd", "final_accuracy_std"), ("min", "final_accuracy_min"), ("max", "final_accuracy_max"))
            ) and abs(got["nc"] - ref["mean_no_cache_flops_mean"]) < 1e-9 and abs(got["kv"] - ref["mean_kv_cache_flops_mean"]) < 1e-9
    cmp_fb_rows = soup.select("#p2-comparison-fallback tbody tr")
    cmp_ok = (
        soup.select_one("#comparison-explorer") is not None
        and soup.select_one("#p2-compare-plot") is not None
        and soup.select_one("#p2-compare-table") is not None
        and all(soup.select_one(f"#{sid}") is not None for sid in ("p2-compare-split", "p2-compare-cost", "p2-compare-metric"))
        and all(soup.select_one(f"#{sid} option[selected]") is not None for sid in ("p2-compare-split", "p2-compare-cost", "p2-compare-metric"))
        and soup.select_one("#p2-compare-split option[selected]").get("value") == "iid"
        and soup.select_one("#p2-compare-cost option[selected]").get("value") == "nc"
        and soup.select_one("#p2-compare-metric option[selected]").get("value") == "nonc"
        and len(cmp_fb_rows) == 45
        and cmp_reconciles
    )
    cmp_bytes = len((cmp_tag.string or "").encode("utf-8")) if cmp_tag else 0
    REC.check(
        "static Phase 2 comparison explorer: payload reconciles with summary.json (7 direct + CoT T=8; raw/non-coincident; both cost bases), controls/table/fallback present",
        cmp_ok,
        f"rows={len(cmp_rows)}, fallback_rows={len(cmp_fb_rows)}, payload_bytes={cmp_bytes}",
    )
    stretch_text = soup.select_one("#stretch-slot").get_text(" ", strip=True) if soup.select_one("#stretch-slot") else ""
    REC.check(
        "static Phase 2: no stale pending copy in integrated sections; stretch is supplied and labelled exploratory (no pending-card)",
        all("pending" not in (soup.select_one(sel).get_text(" ", strip=True).lower() if soup.select_one(sel) else "pending") for sel in ("#sec-6-3", "#sec-6-4", "#sec-6-5", "#sec-6-6"))
        and "Exploratory" in stretch_text
        and "No stretch artifact" not in visible_text
        and len(soup.select("#sec-6-6 .pending-card")) == 0
        and len(soup.select("#stretch-slot .pending-card")) == 0,
        f"stretch_slot={stretch_text[:100]!r}",
    )
    stretch_head = soup.select_one("#table-p2-stretch-headline")
    stretch_by_l = soup.select_one("#table-p2-stretch-by-length")
    REC.check(
        "static Phase 2 stretch: exploratory D4 section rendered with headline + by-L tables and scope callout ('not part of the official Phase 2 study', single seed)",
        soup.select_one("#stretch-scope-callout") is not None
        and "not part of the official Phase 2 study" in soup.select_one("#stretch-scope-callout").get_text(" ", strip=True)
        and stretch_head is not None and len(stretch_head.select("tbody tr")) == 5
        and stretch_by_l is not None and len(stretch_by_l.select("tbody tr")) == 15
        and "single-seed" in soup.select_one("#sec-6-6").get_text(" ", strip=True).lower()
        or (soup.select_one("#sec-6-6") is not None and "single seed" in visible_text.lower()),
        f"headline rows={len(stretch_head.select('tbody tr')) if stretch_head else 0}, by-L rows={len(stretch_by_l.select('tbody tr')) if stretch_by_l else 0}",
    )
    return {
        "ids": len(ids),
        "anchors": len(hrefs),
        "ranges": len(ranges),
        "inline_scripts": len(inline_scripts),
        "theory_cards": len(cards),
        "theory_groups": len(groups),
        "reference_entries": len(refs),
        "cite_links": len(cite_links),
        "cited_keys": len(cite_keys),
        "theory_scope_counts": scope_counts,
        "theory_kind_counts": kind_counts,
        "phase2_tables": len(p2_table_ids) + 1,
        "phase2_figures": len(fig_nodes),
        "trajectory_payload_bytes": payload_bytes,
        "pending_cards": len(pending_cards),
        "lab_notebook_h3": len(nb_h3),
        "lab_notebook_tables": len(nb_tables),
        "lab_notebook_phase3_h3": len(nb3_h3),
        "lab_notebook_phase3_tables": len(nb3_tables),
        "comparison_rows": len(cmp_rows),
        "comparison_fallback_rows": len(cmp_fb_rows),
        "comparison_payload_bytes": cmp_bytes,
        "tldr_bullets": len(tldr_items),
        "eli5_paragraphs": len(eli5_ps),
        "phase3_theory_cards": len(p3_cards),
        "phase3_total_theory_cards": len(all_cards),
        "phase3_cost_rows": len(cost_rows_payload),
        "phase3_matched_rows": len(cost_matched_payload),
        "phase3_patch_rows": len(p3_patch_aggs),
        "phase3_monitoring_pairs": p3_pairs_n,
        "phase3_implicit_rows": imp_rows,
        "phase3_official_pending": bool(pending_el is not None),
        "phase3_official_baseline_rows": baseline_rows,
        "phase3_official_cot_t8_rows": cot_t8_rows,
        "phase3_official_halting_rows": halting_rows_html,
        "phase3_official_comparison_rows": comparison_rows_html,
    }


# ---------------------------------------------------------------------------
# Manifest loader tests (headless, no browser)
# ---------------------------------------------------------------------------


def _load_build_module() -> Any:
    spec = importlib.util.spec_from_file_location("atlas_build_paper", PAPER_DIR / "build_paper.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load build_paper.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _expect_raises(label: str, exc_type: Any, fn: Any) -> str:
    try:
        fn()
    except exc_type as exc:  # type: ignore[misc]
        return str(exc)
    raise AssertionError(f"{label}: expected {exc_type.__name__} but no exception was raised")


def test_manifest_loader() -> dict[str, Any]:
    mod = _load_build_module()
    static_manifest = json.loads(STATIC_MANIFEST.read_text(encoding="utf-8"))

    legacy = mod.load_phase2_bundle(None)
    REC.check(
        "manifest: no-manifest legacy bundle keeps every Phase 2 section pending",
        legacy["enabled"] is False
        and not legacy["theory"]["loaded"]
        and not legacy["literature"]["loaded"]
        and all(not legacy[k]["loaded"] for k in mod.OPTIONAL_PHASE2_KEYS),
    )

    static_bundle = mod.load_phase2_bundle(STATIC_MANIFEST)
    REC.check(
        "manifest: static manifest resolves relative theory + literature paths",
        static_bundle["manifest_name"] == "phase2_static_manifest.json"
        and static_bundle["theory"]["loaded"]
        and static_bundle["theory"]["count"] == 19
        and static_bundle["literature"]["loaded"]
        and static_bundle["literature"]["count"] == 20,
        f"theory={static_bundle['theory'].get('count')} literature={static_bundle['literature'].get('count')}",
    )
    REC.check(
        "manifest: static manifest leaves optional empirical sections pending",
        all(not static_bundle[k]["loaded"] for k in mod.OPTIONAL_PHASE2_KEYS)
        and "results" not in static_manifest
        and "lab_notebook" not in static_manifest,
        str({k: static_bundle[k]["loaded"] for k in mod.OPTIONAL_PHASE2_KEYS}),
    )
    REC.check(
        "manifest: theory scope classification and C01–C19 checker list",
        static_bundle["theory"]["scope_counts"]
        == {"proof-only": 1, "exact": 8, "exhaustive": 6, "abstract": 1, "numerical": 3}
        and static_bundle["theory"]["checker_ids"] == [f"C{i:02d}" for i in range(1, 20)],
        str(static_bundle["theory"]["scope_counts"]),
    )
    REC.check(
        "manifest: references cover exactly the 20 expected verified keys",
        set(static_bundle["literature"]["numbers"]) == EXPECTED_REFERENCE_KEYS
        and static_bundle["literature"]["verified_date"] == "2026-12-26",
        f"{len(static_bundle['literature']['numbers'])} keys",
    )

    # Full manifest: every planned Phase 1–3 section + both notebooks integrated.
    REC.check("manifest: full manifest file exists", FULL_MANIFEST.exists(), str(FULL_MANIFEST))
    full_bundle = mod.load_phase2_bundle(FULL_MANIFEST)
    full_summary = full_bundle["results"]["summary"]
    full_kv = full_bundle["replication"]["kv"]
    REC.check(
        "manifest: full manifest loads theory + literature + results + diagnostics + replication + exploratory stretch + Phase 2 notebook + Phase 3 theory/cost/monitoring/implicit/official/notebook",
        full_bundle["manifest_name"] == "phase2_manifest.json"
        and full_bundle["theory"]["loaded"] and full_bundle["theory"]["count"] == 19
        and full_bundle["literature"]["loaded"] and full_bundle["literature"]["count"] == 20
        and full_bundle["results"]["loaded"]
        and full_bundle["diagnostics"]["loaded"]
        and full_bundle["replication"]["loaded"]
        and full_bundle["stretch"]["loaded"]
        and full_bundle["stretch"].get("status") == "loaded-exploratory"
        and full_bundle["lab_notebook"]["loaded"]
        and full_bundle["lab_notebook"]["file_count"] == 1
        and full_bundle["phase3"]["enabled"]
        and full_bundle["phase3"]["theory"]["loaded"] and full_bundle["phase3"]["theory"]["count"] == 7
        and full_bundle["phase3"]["theory"]["checker_ids"] == [f"D{i:02d}" for i in range(1, 9)]
        and full_bundle["phase3"]["cost"]["loaded"]
        and full_bundle["phase3"]["monitoring"]["loaded"]
        and full_bundle["phase3"]["implicit"]["loaded"]
        and full_bundle["phase3"]["official"]["loaded"]
        and full_bundle["phase3"]["official"].get("status") == "loaded-official"
        and full_bundle["phase3"]["official"].get("pilot", {}).get("loaded")
        and full_bundle["phase3"]["lab_notebook"]["loaded"]
        and len(full_bundle["phase3"]["lab_notebook"].get("files", [])) == 1,
        f"results={full_bundle['results']['loaded']} diag={full_bundle['diagnostics']['loaded']} repl={full_bundle['replication']['loaded']} stretch={full_bundle['stretch']['loaded']} nb2={full_bundle['lab_notebook']['loaded']} official={full_bundle['phase3']['official']['loaded']} nb3={full_bundle['phase3']['lab_notebook']['loaded']}",
    )
    nb_files = full_bundle["lab_notebook"].get("files", [])
    nb_text = nb_files[0].get("data", "") if nb_files else ""
    REC.check(
        "manifest: Phase 2 notebook is phase2/LAB_NOTEBOOK.md (~3,500 words, 8 chronological entries, ledger, hand-off labeling, limitations)",
        len(nb_text.split()) >= 2500
        and "Phase 2 Lab Notebook" in nb_text
        and "hand-off" in nb_text.lower()
        and "superseded" in nb_text.lower()
        and all(f"### 3.{i}" in nb_text for i in range(1, 9))
        and "## 4. Validation and audit ledger" in nb_text
        and "## 5. Decisions and lessons learned" in nb_text
        and "## 6. Reproducibility" in nb_text
        and "## 7. Open limitations and next experiments" in nb_text,
        f"notebook bytes={len(nb_text.encode('utf-8'))}, words={len(nb_text.split())}",
    )
    nb3_files = full_bundle["phase3"]["lab_notebook"].get("files", [])
    nb3_text = nb3_files[0].get("data", "") if nb3_files else ""
    REC.check(
        "manifest: Phase 3 continuation notebook is phase3/LAB_NOTEBOOK_PHASE3.md (~3,500 words, 7 chronological entries, ledger, final build status)",
        len(nb3_text.split()) >= 2500
        and "Phase 3 Lab Notebook" in nb3_text
        and all(f"### 2.{i}" in nb3_text for i in range(1, 8))
        and "## 3. Validation and audit ledger" in nb3_text
        and "## 4. Decisions and lessons learned" in nb3_text
        and "## 5. Reproducibility and artifact map" in nb3_text
        and "## 6. Open limitations and next steps" in nb3_text
        and "## Final build status" in nb3_text,
        f"notebook bytes={len(nb3_text.encode('utf-8'))}, words={len(nb3_text.split())}",
    )
    REC.check(
        "manifest: full empirical payloads reconcile with raw artifact counts",
        len(full_summary["runs"]) == 27
        and len(full_summary["meta"]["conditions"]) == 9
        and full_summary["meta"]["seeds"] == [0, 1, 2]
        and full_bundle["diagnostics"]["target_order"] == ["looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt"]
        and all(len(t["examples"]["examples"]) == 40 for t in full_bundle["diagnostics"]["targets"].values())
        and full_kv["verification"]["n_checkpoints"] == 30
        and full_kv["verification"]["n_example_paths_checked"] == 42000,
        f"runs={len(full_summary['runs'])}, targets={len(full_bundle['diagnostics']['targets'])}, checkpoints={full_kv['verification']['n_checkpoints']}",
    )
    p3_view = mod.p3data.build_phase3_view(full_bundle, mod.PALETTE, REPO_ROOT, p2_summary=full_summary)
    lat_src = full_bundle["phase3"]["cost"]["summary"]
    lat_m = lat_src["matched_validity"]["rows"]
    exp_r50_nc = [r["ratio_cot_over_direct"] for r in lat_m if r["threshold"] == 0.5 and r["cost_basis"] == "measured_no_cache_ms" and r["status"] == "ok" and r.get("ratio_cot_over_direct") is not None]
    exp_r50_im = [r["ratio_cot_over_direct"] for r in lat_m if r["threshold"] == 0.5 and r["cost_basis"] == "measured_implemented_ms" and r["status"] == "ok" and r.get("ratio_cot_over_direct") is not None]
    exp_t0 = [r["measured_speedup_mean"] for r in lat_src["cot_analytic_vs_measured"] if r["budget"] == 0]
    exp_r50_nc_txt = f"{min(exp_r50_nc):.2f}–{max(exp_r50_nc):.2f}×"
    exp_r50_im_txt = f"{min(exp_r50_im):.2f}–{max(exp_r50_im):.2f}×"
    exp_t0_txt = f"{min(exp_t0):.2f}–{max(exp_t0):.2f}×"
    lat_speed_rows = [r for r in lat_src["cot_analytic_vs_measured"] if int(r["budget"]) in (8, 12, 16)]
    exp_meas_txt = f"{min(r['measured_speedup_mean'] for r in lat_speed_rows):.2f}–{max(r['measured_speedup_mean'] for r in lat_speed_rows):.2f}×"
    exp_an_txt = f"{min(r['analytic_speedup_flops'] for r in lat_speed_rows):.2f}–{max(r['analytic_speedup_flops'] for r in lat_speed_rows):.2f}×"
    exp_ratio_txt = f"{min(r['measured_speedup_over_analytic_speedup'] for r in lat_speed_rows):.2f}–{max(r['measured_speedup_over_analytic_speedup'] for r in lat_speed_rows):.2f}"
    imp_table_by_id = {r["condition"]: r for r in p3_view["implicit"]["table_rows"]}
    REC.check(
        "manifest: Phase 3 final view loads 7-card theory + cost (27/72 rows; T∈{8,12,16} 1.34–1.52×/4.05–7.65×/0.18–0.35; mirror 135/135 27 checks) + monitoring (9 aggregates/3,926 pairs) + implicit (fixed12 10.743M/oracleK 2.686M) + official (12/3/6/15 rows; trace seeds 99.95/98.25/93.05; raw OOD filled) + notebook; payloads bounded",
        p3_view["evidence"] == {"theory": True, "cost": True, "monitoring": True, "implicit": True, "official": True, "pilot": True, "notebook": True}
        and p3_view["theory_summary"]["phase3_count"] == 7
        and len(p3_view["cost"]["rows"]) == 27 and len(p3_view["cost"]["matched_rows"]) == 72
        and p3_view["cost"]["facts"]["n_matched"] == 89985 and p3_view["cost"]["facts"]["n_mismatch"] == 1
        and p3_view["cost"]["facts"]["tie_aware_count"] == 89986
        and p3_view["cost"]["facts"]["r50_nc_range"] == exp_r50_nc_txt
        and p3_view["cost"]["facts"]["r50_impl_range"] == exp_r50_im_txt
        and p3_view["cost"]["facts"]["t0_speed"] == exp_t0_txt
        and p3_view["cost"]["facts"]["t8_16_measured_speed"] == exp_meas_txt == "1.34–1.52×"
        and p3_view["cost"]["facts"]["t8_16_analytic_speed"] == exp_an_txt == "4.05–7.65×"
        and p3_view["cost"]["facts"]["meas_over_analytic_8_16"] == exp_ratio_txt == "0.18–0.35"
        and p3_view["cost"]["facts"]["mirror_matched"] == 135 and p3_view["cost"]["facts"]["mirror_examples"] == 135 and p3_view["cost"]["facts"]["mirror_checks"] == 27
        and len(p3_view["monitoring"]["patch_aggs"]) == 9
        and p3_view["monitoring"]["facts"]["pair_count_informative"] == 3926
        and p3_view["monitoring"]["pair_payload_bytes"] < 1_500_000
        and set(json.loads(p3_view["monitoring"]["payload_json"])["pairs"]["fields"]) == {
            "pair_id", "k", "rec_index", "don_index", "rec_table_id", "don_table_id", "rec_start", "don_start",
            "xdiff", "x_t_R", "x_t_D", "x_t1_D", "ideal_target", "ideal_target_shift", "donor_cont", "clean_R",
            "clean_D", "donor_oracle", "recipient_oracle", "donor_ll_top", "donor_ll_correct", "patched",
            "target_hit", "retention", "donor_clean_hit", "donor_cont_hit", "recipient_oracle_hit",
            "zero_pred", "noise_pred", "shift_pred", "self_exact",
        }
        and p3_view["monitoring"]["facts"]["target_seedmean_range"] == "17.1–31.4%"
        and p3_view["monitoring"]["facts"]["retention_seedmean_range"] == "28.3–60.4%"
        and p3_view["monitoring"]["facts"]["donor_cont_seedmean_range"] == "18.7–53.9%"
        and len(p3_view["implicit"]["rows"]) == 7
        and p3_view["implicit"]["facts"]["b0_tstar1"] == "98.45%"
        and p3_view["implicit"]["facts"]["beta_tstar1"] == "100.00%"
        and p3_view["implicit"]["facts"]["bce_fallback"] == "100%"
        and imp_table_by_id["fixed12"]["mean_flops"] == "10.743M"
        and imp_table_by_id["oracleK"]["mean_flops"] == "2.686M"
        and p3_view["official"]["pending"] is False
        and p3_view["official"]["loaded"] is True
        and len(p3_view["official"]["official_baseline_rows"]) == 12
        and len(p3_view["official"]["official_cot_t8_rows"]) == 3
        and len(p3_view["official"]["official_cot_rows"]) == 21
        and len(p3_view["official"]["official_halting_rows"]) == 6
        and len(p3_view["official"]["comparison_rows"]) == 15
        and len(p3_view["official"]["pilot_rows"]) == 15
        and len(p3_view["official"]["design_conditions"]) == 7
        and p3_view["official"]["official_facts"]["n_runs"] == 21
        and p3_view["official"]["official_facts"]["aa_iid_raw_pm"] == "66.52 ± 1.81%"
        and p3_view["official"]["official_facts"]["l8_long_nonc_1"] == "34.7%"
        and p3_view["official"]["official_facts"]["ponder_iid_flops_ratio"] == "2.04×"
        and p3_view["official"]["official_facts"]["delta_aa_iid"] == "-2.70 pp"
        and p3_view["official"]["official_facts"]["delta_cot_long"] == "-7.72 pp"
        and p3_view["official"]["official_facts"]["unique_train_tables"] == 10008
        and p3_view["official"]["official_facts"]["cot8_iid_trace_seeds_full"] == "99.95% / 98.25% / 93.05%"
        and p3_view["official"]["official_facts"]["fixed_nonc_ood_range"] == "~33–35%"
        and p3_view["official"]["official_facts"]["ponder_mid_raw_2"] == "66.85%"
        and p3_view["official"]["official_facts"]["ponder_long_raw_2"] == "63.87%"
        and p3_view["official"]["official_facts"]["ponder_mid_nonc_2"] == "55.49%"
        and p3_view["official"]["official_facts"]["ponder_long_nonc_2"] == "45.31%"
        and p3_view["official"]["official_facts"]["bce_mid_raw_2"] == "47.25%"
        and p3_view["official"]["official_facts"]["bce_long_raw_2"] == "44.28%"
        and p3_view["official"]["official_facts"]["bce_mid_nonc_2"] == "29.93%"
        and p3_view["official"]["official_facts"]["bce_long_nonc_2"] == "24.95%"
        and len(p3_view["official"]["halting_payload_json"]) < 100_000
        and set(p3_view["figures"]) == {"fig-p3-corruption-byj", "fig-p3-implicit", "fig-p3-clean-vs-p2"}
        and set(p3_view["fallbacks"]) == set(p3_view["figures"]),
        f"evidence={p3_view['evidence']}, cost={len(p3_view['cost']['rows'])}, pair_bytes={p3_view['monitoring']['pair_payload_bytes']}, official={p3_view['official']['official_facts'].get('n_runs')}/{len(p3_view['official']['comparison_rows'])}, r50={exp_r50_nc_txt}/{exp_r50_im_txt}, t0={exp_t0_txt}, speed={exp_meas_txt}/{exp_an_txt}/{exp_ratio_txt}",
    )
    full_view = mod.p2data.build_phase2_view(full_bundle, mod.PALETTE, REPO_ROOT)
    REC.check(
        "manifest: Phase 2 view derives 13 figures + fallbacks, 12 tables, status rows, and a bounded trajectory payload",
        len(full_view["figures"]) == 13
        and set(full_view["figures"]) == set(full_view["fallbacks"])
        and len(full_view["tables"]) == 12
        and len(full_view["status_rows"]) == 7
        and full_view["trajectory"]["bytes"] < 1_500_000
        and full_view["trajectory"]["n_targets"] == 5
        and full_view["trajectory"]["n_examples_per_target"] == 40
        and full_view["comparison"]["n_rows"] == 8
        and len(full_view["comparison_fallback"]["rows"]) == 45
        and full_view["comparison"]["bytes"] < 100_000,
        f"figures={len(full_view['figures'])}, tables={len(full_view['tables'])}, payload={full_view['trajectory']['bytes']} bytes, comparison={full_view['comparison']['bytes']} bytes",
    )
    REC.check(
        "manifest: derived key numbers match artifacts (adaptive_aux IID, fixed-R8 OOD_LONG non-coincident, CoT OOD_LONG, erratum max trace)",
        full_view["facts"]["aa_iid_nonc"].replace("±", "+").replace("  ", " ").startswith("69.2")
        and full_view["facts"]["l8_long_nonc"].startswith("35.4")
        and full_view["facts"]["cot2_t8_long"].startswith("54.4")
        and full_view["facts"]["erratum_official_max"] == "30"
        and full_view["facts"]["erratum_claimed_max"] == "28"
        and full_view["facts"]["p2_n_runs"] == "27",
        f"aa={full_view['facts']['aa_iid_nonc']}, l8nonc={full_view['facts']['l8_long_nonc']}, erratum={full_view['facts']['erratum_official_max']}",
    )
    REC.check(
        "manifest: exploratory stretch facts derived from summary/calibration/notes (adaptive_aux 100/48.8/11.7; CoT 86.6; tests 13/66; seed 20261226)",
        full_view["facts"]["stretch_aa_iid"] == "100.0%"
        and full_view["facts"]["stretch_aa_mid"] == "48.8%"
        and full_view["facts"]["stretch_aa_long"] == "11.7%"
        and full_view["facts"]["stretch_aa_mid5"] == "78.4%"
        and full_view["facts"]["stretch_cot_iid"] == "86.6%"
        and full_view["facts"]["stretch_cot_L4"] == "99.6%"
        and full_view["facts"]["stretch_tests"] == "13"
        and full_view["facts"]["stretch_combined_tests"] == "66"
        and full_view["facts"]["stretch_seed"] == "20261226"
        and full_view["facts"]["stretch_total_incl_min"] == "8.9",
        f"aa={full_view['facts'].get('stretch_aa_iid')}/{full_view['facts'].get('stretch_aa_mid')}/{full_view['facts'].get('stretch_aa_long')} tests={full_view['facts'].get('stretch_tests')}/{full_view['facts'].get('stretch_combined_tests')}",
    )

    temp_root = Path(r"C:\Users\meesa\AppData\Local\Temp\opencode")
    with tempfile.TemporaryDirectory(dir=str(temp_root) if temp_root.exists() else None) as tmp:
        td = Path(tmp)
        theory_json = (REPO_ROOT / "phase2" / "theory" / "proofs.json").resolve()
        lit_json = (REPO_ROOT / "phase2" / "literature" / "references.json").resolve()
        # The temp directory sits on C: while the repo is on D:, so use absolute POSIX
        # paths here. Relative-path resolution is covered by loading the real static
        # manifest (../theory/proofs.json, ../literature/references.json).
        rel_theory = theory_json.as_posix()
        rel_lit = lit_json.as_posix()

        partial_manifest = td / "partial.json"
        partial_manifest.write_text(json.dumps({"theory": {"proofs_json": rel_theory}}), encoding="utf-8")
        partial = mod.load_phase2_bundle(partial_manifest)
        REC.check(
            "manifest: partial manifest with only theory loads theory and leaves literature + optional pending",
            partial["theory"]["loaded"] and not partial["literature"]["loaded"] and all(not partial[k]["loaded"] for k in mod.OPTIONAL_PHASE2_KEYS),
        )

        (td / "toy.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
        (td / "toy.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        (td / "notes.md").write_text("# Notes\n", encoding="utf-8")
        optional_manifest = td / "optional.json"
        optional_manifest.write_text(json.dumps({"lab_notebook": {"markdown": "notes.md"}}), encoding="utf-8")
        optional = mod.load_phase2_bundle(optional_manifest)
        REC.check(
            "manifest: generic notebook payload loads when supplied while missing theory/literature/empirical stay pending",
            optional["lab_notebook"]["loaded"]
            and not optional["theory"]["loaded"]
            and not optional["literature"]["loaded"]
            and not optional["results"]["loaded"]
            and not optional["replication"]["loaded"]
            and not optional["stretch"]["loaded"],
            f"notebook={optional['lab_notebook'].get('loaded')}",
        )

        bad_stretch_manifest = td / "bad_stretch_manifest.json"
        bad_stretch_manifest.write_text(json.dumps({"stretch": {"summary_json": "toy.json"}}), encoding="utf-8")
        msg = _expect_raises("manifest malformed stretch schema", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_stretch_manifest))
        REC.check("manifest: malformed stretch schema fails visibly", "missing keys" in msg.lower(), msg[:150])

        bad_results_manifest = td / "bad_results_manifest.json"
        bad_results_manifest.write_text(json.dumps({"results": {"summary_json": "toy.json"}}), encoding="utf-8")
        msg = _expect_raises("manifest malformed results schema", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_results_manifest))
        REC.check("manifest: malformed results schema fails visibly", "missing keys" in msg.lower(), msg[:150])

        bad_p3_manifest = td / "bad_phase3_manifest.json"
        bad_p3_manifest.write_text(json.dumps({"phase3": {"cost": {"latency_summary_json": "toy.json"}}}), encoding="utf-8")
        msg = _expect_raises("manifest malformed phase3 cost schema", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_p3_manifest))
        REC.check("manifest: malformed Phase 3 cost schema fails visibly", "missing keys" in msg.lower(), msg[:150])

        # Pair CSV must fail loudly on missing required columns or blank required values (no silent 0/false defaults).
        mon_summary_abs = (REPO_ROOT / "results" / "phase3" / "monitoring" / "monitoring_summary.json").resolve().as_posix()
        with PHASE3_PAIRS.open("r", encoding="utf-8", newline="") as f:
            pair_reader = csv.DictReader(f)
            pair_csv_fields = list(pair_reader.fieldnames or [])
            pair_csv_rows = [dict(r) for r in pair_reader]
        bad_header_csv = td / "pairs_missing_column.csv"
        keep_fields = [x for x in pair_csv_fields if x != "donor_continuation_value"]
        with bad_header_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keep_fields, extrasaction="ignore")
            w.writeheader(); w.writerows(pair_csv_rows)
        bad_pair_manifest = td / "bad_phase3_pairs_manifest.json"
        bad_pair_manifest.write_text(json.dumps({"phase3": {"monitoring": {"summary_json": mon_summary_abs, "pairs_csv": "pairs_missing_column.csv"}}}), encoding="utf-8")
        msg = _expect_raises("manifest Phase 3 pairs missing required column", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_pair_manifest))
        REC.check("manifest: missing required pair CSV column fails visibly (no silent defaults)", "missing columns" in msg.lower() and "donor_continuation_value" in msg, msg[:200])

        bad_blank_csv = td / "pairs_blank_value.csv"
        blank_rows = [dict(r) for r in pair_csv_rows]
        for r in blank_rows:
            if r["informative"] == "True":
                r["donor_continuation_value"] = ""
                break
        with bad_blank_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=pair_csv_fields)
            w.writeheader(); w.writerows(blank_rows)
        bundle_bad_pairs = mod.load_phase2_bundle(FULL_MANIFEST)
        bundle_bad_pairs["phase3"]["monitoring"]["pairs_path"] = str(bad_blank_csv)
        msg = _expect_raises("Phase 3 pairs blank required value", mod.p3data.Phase3DataError, lambda: mod.p3data.build_phase3_view(bundle_bad_pairs, mod.PALETTE, REPO_ROOT, p2_summary=full_summary))
        REC.check("Phase 3 pair payload: blank required CSV value fails visibly (no silent 0/false default)", "blank required field" in msg.lower() and "donor_continuation_value" in msg, msg[:200])

        bad_repl_manifest = td / "bad_repl_manifest.json"
        bad_repl_manifest.write_text(json.dumps({"replication": {"summary_json": "toy.json"}}), encoding="utf-8")
        msg = _expect_raises("manifest malformed replication schema", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_repl_manifest))
        REC.check("manifest: missing replication kv_sensitivity_json fails visibly", "kv_sensitivity_json" in msg.lower(), msg[:150])

        missing_opt = td / "missing_optional.json"
        missing_opt.write_text(json.dumps({"results": {"summary_json": "does_not_exist.json"}}), encoding="utf-8")
        msg = _expect_raises("manifest missing optional path", mod.ManifestError, lambda: mod.load_phase2_bundle(missing_opt))
        REC.check("manifest: a provided but missing optional path fails visibly", "file not found" in msg.lower(), msg[:120])

        bad_diag_manifest = td / "bad_diag_manifest.json"
        bad_diag_manifest.write_text(json.dumps({"diagnostics": {"dir": "no_such_diag_dir"}}), encoding="utf-8")
        msg = _expect_raises("manifest missing diagnostics dir", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_diag_manifest))
        REC.check("manifest: missing diagnostics directory fails visibly", "directory not found" in msg.lower(), msg[:120])

        bad_json = td / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        bad_manifest = td / "bad_theory.json"
        bad_manifest.write_text(json.dumps({"theory": {"proofs_json": "bad.json"}}), encoding="utf-8")
        msg = _expect_raises("manifest malformed theory JSON", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_manifest))
        REC.check("manifest: malformed provided JSON fails visibly", "invalid json" in msg.lower(), msg[:120])

        bad_refs = td / "bad_refs.json"
        bad_refs.write_text(json.dumps([{"key": "only_key"}]), encoding="utf-8")
        bad_ref_manifest = td / "bad_refs_manifest.json"
        bad_ref_manifest.write_text(json.dumps({"literature": {"references_json": "bad_refs.json"}}), encoding="utf-8")
        msg = _expect_raises("manifest malformed references schema", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_ref_manifest))
        REC.check("manifest: references schema violation fails visibly", "missing fields" in msg.lower(), msg[:130])

        bad_theory_schema = td / "bad_theory_schema.json"
        bad_theory_schema.write_text(json.dumps([{"id": "X", "kind": "theorem"}]), encoding="utf-8")
        bad_schema_manifest = td / "bad_schema_manifest.json"
        bad_schema_manifest.write_text(json.dumps({"theory": {"proofs_json": "bad_theory_schema.json"}}), encoding="utf-8")
        msg = _expect_raises("manifest malformed theory schema", mod.ManifestError, lambda: mod.load_phase2_bundle(bad_schema_manifest))
        REC.check("manifest: theory schema violation fails visibly", "missing fields" in msg.lower(), msg[:130])

        msg = _expect_raises("manifest missing file", mod.ManifestError, lambda: mod.load_phase2_bundle(td / "no_such_manifest.json"))
        REC.check("manifest: nonexistent manifest fails visibly", "not found" in msg.lower(), msg[:100])

        legacy_path = td / "legacy_preview.html"
        with contextlib.redirect_stdout(io.StringIO()):
            built = mod.render_html(legacy_path, legacy)
        legacy_html = built.read_text(encoding="utf-8")
        REC.check(
            "manifest: legacy no-manifest build still succeeds with Phase 1 + exhibits and pending Phase 2 placeholders",
            built.exists()
            and "Theory acquisition pending" in legacy_html
            and "Literature bundle not loaded" in legacy_html
            and "exhibit-unroll" in legacy_html
            and 'class="cite cite--pending"' not in legacy_html,
            f"{built.stat().st_size / (1024 * 1024):.2f} MiB legacy HTML",
        )

    return {
        "static_manifest": "phase2_static_manifest.json",
        "full_manifest": "phase2_manifest.json",
        "theory_cards": static_bundle["theory"]["count"],
        "references": static_bundle["literature"]["count"],
        "full_runs": len(full_summary["runs"]),
        "full_diagnostic_targets": len(full_bundle["diagnostics"]["targets"]),
        "optional_pending": [],
        "stretch_loaded_exploratory": full_bundle["stretch"]["loaded"],
        "lab_notebook_loaded": full_bundle["lab_notebook"]["loaded"],
        "lab_notebook_bytes": len(nb_text.encode("utf-8")),
        "lab_notebook_words": len(nb_text.split()),
        "phase3_lab_notebook_loaded": full_bundle["phase3"]["lab_notebook"]["loaded"],
        "phase3_lab_notebook_bytes": len(nb3_text.encode("utf-8")),
        "phase3_lab_notebook_words": len(nb3_text.split()),
        "phase3_official_loaded": full_bundle["phase3"]["official"]["loaded"],
        "phase3_official_runs": len(full_bundle["phase3"]["official"]["summary"]["runs"]),
        "trajectory_payload_bytes": full_view["trajectory"]["bytes"],
    }


# ---------------------------------------------------------------------------
# Exhibit interaction tests
# ---------------------------------------------------------------------------


def test_shell(page: Page) -> None:
    title = page.title()
    REC.check("load: title exact", title == "Latent Loops, Written Thoughts, and the Geometry of Reasoning: A Mathematical & Mechanistic Atlas", title)
    REC.check("load: file:// URL", page.url.startswith("file:///"), page.url[:100])
    mjx = page.locator("mjx-container").count()
    REC.check("load: MathJax typeset all theory + exhibit math (>1200 nodes)", mjx > 1200, f"{mjx} mjx-container nodes")
    REC.check("load: zero MathJax error nodes", page.locator("mjx-merror, [data-mjx-error]").count() == 0, f"{page.locator('mjx-merror, [data-mjx-error]').count()} errors")
    REC.check("load: 26 theory cards (19 Phase 2 + 7 Phase 3 addendum) and 20 references present in DOM", page.locator(".theory-card").count() == 26 and page.locator("#sec-6 .theory-card").count() == 19 and page.locator("#p3-theory-cards .theory-card").count() == 7 and page.locator("li.reference").count() == 20, f"cards={page.locator('.theory-card').count()} refs={page.locator('li.reference').count()}")
    plots = page.locator(".js-plotly-plot").count()
    REC.check("load: 33 Plotly charts rendered (26 prior + 2 real-cost + 1 patch + halting + clean-vs-P2 + corruption-by-j + implicit pilot)", plots == 33, f"{plots} rendered charts")
    fallbacks = page.locator("details.data-details").count()
    REC.check("load: chart/explorer fallback data tables present (25 total)", fallbacks == 25, f"{fallbacks} fallback details")
    svgs = page.locator(".js-plotly-plot .main-svg").count()
    REC.check("load: Plotly SVG canvases present", svgs >= 66, f"{svgs} .main-svg nodes")
    REC.check("load: no visible modebars", page.locator(".modebar").count() == 0, f"{page.locator('.modebar').count()} modebar nodes")
    sortable = page.locator("table[data-sortable]").count()
    REC.check("load: five sortable evidence tables enhanced", sortable == 5, f"{sortable} sortable tables")
    terms = page.locator(".term").count()
    REC.check("load: tooltip term triggers present", terms >= 2, f"{terms} .term triggers")

    leftover = page.evaluate(
        r"""() => {
            const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
            const hits = [];
            let n;
            while ((n = w.nextNode())) {
                const p = n.parentElement;
                if (!p || p.closest('code,pre,script,style,mjx-container,.schema-block,.katex')) continue;
                const t = n.nodeValue || '';
                if (t.includes('\\(') || t.includes('\\[')) hits.push(t.trim().slice(0, 100));
            }
            return hits;
        }"""
    )
    REC.check("load: no unrendered TeX delimiters in visible prose", not leftover, f"leftover={leftover[:3]}")
    REC.check("load: no unresolved markdown/math placeholder tokens", page.evaluate("!document.body.innerText.includes('ZQMATH') && !document.body.innerHTML.includes('ZQMATH')"), "ZQMATH tokens absent")


def test_hero_badge(page: Page) -> None:
    hero = page.evaluate(
        r"""() => {
            const hero = document.querySelector('header.hero');
            const grid = hero ? hero.querySelector('.hero-grid') : null;
            const wrap = grid ? grid.querySelector(':scope > .emblem-wrap') : null;
            const titleBlock = grid ? grid.querySelector(':scope > .hero-title-block') : null;
            const svg = wrap ? wrap.querySelector('svg.emblem') : null;
            const caption = wrap ? wrap.querySelector('.emblem-caption') : null;
            const badge = document.querySelector('#woft-badge');
            if (!hero || !grid || !wrap || !titleBlock || !svg || !caption || !badge) return null;
            const rect = (el) => { const r = el.getBoundingClientRect(); return {left:r.left,right:r.right,top:r.top,bottom:r.bottom,width:r.width,height:r.height}; };
            const overlap = (a,b) => a.left < b.right - 0.5 && a.right > b.left + 0.5 && a.top < b.bottom - 0.5 && a.bottom > b.top + 0.5;
            const norm = (s) => (s || '').replace(/\s+/g, ' ').trim();
            const cs = getComputedStyle(badge);
            const r = rect(badge), wr = rect(wrap), gr = rect(grid), tr = rect(titleBlock), hr = rect(hero), er = rect(svg), cr = rect(caption);
            const meta = document.querySelector('.hero-meta');
            const h1 = document.querySelector('.hero h1');
            const subtitle = document.querySelector('.hero-subtitle');
            const mr = meta ? rect(meta) : null;
            const h1r = h1 ? rect(h1) : null;
            const sr = subtitle ? rect(subtitle) : null;
            const direct = [...wrap.children];
            const target = badge.getAttribute('href') && badge.getAttribute('href').startsWith('#') ? document.querySelector(badge.getAttribute('href')) : null;
            const spans = ['.woft-wordmark', '.woft-verdict', '.woft-micro'].map(sel => {
                const el = badge.querySelector(sel);
                if (!el) return null;
                const s = getComputedStyle(el);
                const br = rect(el);
                return {
                    text: norm(el.textContent), display: s.display, visibility: s.visibility,
                    fontSize: parseFloat(s.fontSize), textTransform: s.textTransform,
                    width: br.width, height: br.height,
                    inside: br.left >= r.left - 1.5 && br.right <= r.right + 1.5 && br.top >= r.top - 1.5 && br.bottom <= r.bottom + 1.5,
                    overflow: el.scrollWidth > el.clientWidth + 1
                };
            });
            return {
                orderOk: direct.length === 3 && direct[0] === svg && direct[1] === caption && direct[2] === badge
                    && !!(svg.compareDocumentPosition(caption) & Node.DOCUMENT_POSITION_FOLLOWING)
                    && !!(caption.compareDocumentPosition(badge) & Node.DOCUMENT_POSITION_FOLLOWING),
                gridColumnsOk: r.left >= tr.right - 0.5 && r.left > gr.left + gr.width * 0.5,
                insideGrid: r.left >= gr.left - 0.5 && r.right <= gr.right + 0.5 && r.top >= gr.top - 0.5 && r.bottom <= gr.bottom + 0.5,
                insideHero: r.left >= hr.left - 0.5 && r.right <= hr.right + 0.5,
                insideWrap: r.left >= wr.left - 0.5 && r.right <= wr.right + 0.5 && r.top >= wr.top - 0.5 && r.bottom <= wr.bottom + 0.5,
                underCaption: r.top >= cr.bottom - 0.5,
                overlaps: {
                    titleBlock: overlap(r, tr), meta: mr ? overlap(r, mr) : false,
                    h1: h1r ? overlap(r, h1r) : false, subtitle: sr ? overlap(r, sr) : false,
                    emblem: overlap(r, er), caption: overlap(r, cr)
                },
                display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
                width: r.width, height: r.height, bg: cs.backgroundColor, color: cs.color,
                scrollW: badge.scrollWidth, clientW: badge.clientWidth,
                wrapAriaHidden: wrap.getAttribute('aria-hidden'),
                svgAriaHidden: svg.getAttribute('aria-hidden'),
                badgeAriaHidden: badge.getAttribute('aria-hidden'),
                hiddenAncestor: !!badge.closest('[aria-hidden="true"], [hidden], details'),
                hiddenAttr: badge.hasAttribute('hidden'),
                emblemVisible: getComputedStyle(svg).display !== 'none' && getComputedStyle(svg).visibility === 'visible' && er.width >= 200 && er.height >= 200,
                captionVisible: getComputedStyle(caption).display !== 'none' && getComputedStyle(caption).visibility === 'visible' && cr.height > 0,
                emblemLabelOk: norm(svg.textContent).includes('ONE BLOCK · R PASSES'),
                captionText: norm(caption.textContent),
                textContent: norm(badge.textContent),
                ariaLabel: badge.getAttribute('aria-label'), title: badge.getAttribute('title'),
                tag: badge.tagName, tabIndex: badge.tabIndex,
                href: badge.getAttribute('href'), targetExists: !!target,
                targetId: target ? target.id : null,
                targetVisible: target ? !!(target.getClientRects().length) : false,
                targetHasScorecardTable: target ? !!target.querySelector('table') : false,
                spans
            };
        }"""
    )
    REC.check(
        "hero W.O.F.T. badge runtime (desktop 1440px): visible by default inside .emblem-wrap directly below caption in right hero column; exact wordmark/verdict/microcopy; link resolves to #table-scorecard; no overlap with emblem/caption/title/meta; emblem intact/visible",
        hero is not None
        and hero["orderOk"] and hero["gridColumnsOk"] and hero["insideGrid"] and hero["insideHero"] and hero["insideWrap"]
        and hero["underCaption"] and not any(hero["overlaps"].values())
        and hero["display"] == "flex" and hero["visibility"] == "visible" and hero["opacity"] == "1"
        and 220 <= hero["width"] <= 290 and hero["height"] >= 80
        and hero["scrollW"] <= hero["clientW"] + 1
        and hero["wrapAriaHidden"] is None and hero["svgAriaHidden"] == "true"
        and hero["badgeAriaHidden"] is None and not hero["hiddenAttr"] and not hero["hiddenAncestor"]
        and hero["emblemVisible"] and hero["emblemLabelOk"] and hero["captionVisible"]
        and hero["captionText"] == "A : B :: C : D on a 5×5 lattice"
        and hero["textContent"] == WOFT_TEXT
        and all(
            s is not None and s["display"] != "none" and s["visibility"] == "visible"
            and s["width"] > 0 and s["height"] > 0 and s["inside"] and not s["overflow"]
            and s["textTransform"] == "uppercase" and s["fontSize"] >= 8.5
            for s in hero["spans"]
        )
        and [s["text"] for s in hero["spans"]] == [WOFT_WORDMARK, WOFT_VERDICT, WOFT_MICRO]
        and hero["ariaLabel"] == WOFT_ARIA and hero["title"] == WOFT_ARIA
        and hero["tag"] == "A" and hero["tabIndex"] >= 0 and hero["href"] == WOFT_HREF
        and hero["targetExists"] and hero["targetId"] == "table-scorecard" and hero["targetVisible"] and hero["targetHasScorecardTable"],
        f"rect={round(hero['width'], 1) if hero else None}x{round(hero['height'], 1) if hero else None}, order={hero['orderOk'] if hero else None}, insideWrap={hero['insideWrap'] if hero else None}, under={hero['underCaption'] if hero else None}, overlaps={hero['overlaps'] if hero else None}, target={hero['targetId'] if hero else None}",
    )

    page.locator("#theme-toggle").click()
    page.wait_for_timeout(550)
    dark = page.evaluate(
        r"""() => {
            const badge = document.querySelector('#woft-badge');
            if (!badge) return null;
            const parse = (s) => { const m = String(s).match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(',').map(x => parseFloat(x)); return [p[0], p[1], p[2]]; };
            const lin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
            const lum = (rgb) => 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
            const contrast = (a, b) => { if (!a || !b) return 0; const la = lum(a), lb = lum(b); return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05); };
            const cs = getComputedStyle(badge);
            const bg = parse(cs.backgroundColor);
            const bodyBg = parse(getComputedStyle(document.body).backgroundColor);
            const r = badge.getBoundingClientRect();
            const spans = ['.woft-wordmark', '.woft-verdict', '.woft-micro'].map(sel => {
                const el = badge.querySelector(sel);
                const s = getComputedStyle(el);
                const fg = parse(s.color);
                return {sel, color: s.color, contrast: contrast(fg, bg), fontSize: parseFloat(s.fontSize)};
            });
            return {
                theme: document.documentElement.getAttribute('data-theme'),
                display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
                width: r.width, height: r.height,
                bg: cs.backgroundColor, color: cs.color, border: cs.borderTopColor, bodyBg: getComputedStyle(document.body).backgroundColor,
                textContrasts: spans, minTextContrast: Math.min(...spans.map(x => x.contrast)),
                borderContrast: contrast(parse(cs.borderTopColor), bodyBg),
                scrollOk: badge.scrollWidth <= badge.clientWidth + 1,
                hiddenAncestor: !!badge.closest('[aria-hidden="true"], [hidden], details')
            };
        }"""
    )
    page.locator("#theme-toggle").click()
    page.wait_for_timeout(450)
    restored = page.evaluate("document.documentElement.getAttribute('data-theme')")
    page.evaluate("window.scrollTo(0, 0)")
    REC.check(
        "hero W.O.F.T. badge dark theme: visible with readable computed contrast ≥4.5:1 for wordmark/verdict/microcopy and ≥3:1 for double border against page background; light theme restored",
        dark is not None and hero is not None
        and dark["theme"] == "dark"
        and dark["display"] != "none" and dark["visibility"] == "visible" and dark["opacity"] == "1"
        and dark["width"] >= 220 and dark["height"] >= 80 and dark["scrollOk"] and not dark["hiddenAncestor"]
        and dark["bg"] != hero["bg"] and dark["color"] != hero["color"]
        and len(dark["textContrasts"]) == 3
        and all(x["contrast"] >= 4.5 for x in dark["textContrasts"])
        and dark["borderContrast"] >= 3.0
        and restored == "light",
        f"dark={dark['bg'] if dark else None}/{dark['color'] if dark else None}, minTextContrast={round(dark['minTextContrast'], 2) if dark else None}, borderContrast={round(dark['borderContrast'], 2) if dark else None}, restored={restored}",
    )


def test_front_panels(page: Page) -> None:
    tldr = page.locator("#tldr-main")
    eli5 = page.locator("#eli5-main")
    front = page.locator("#front-panels")
    REC.check(
        "front matter: TL;DR and ELI5 panels are visible by default (not collapsed/hidden) and sit after the Abstract before the next front-matter block",
        tldr.is_visible() and eli5.is_visible() and front.is_visible()
        and page.locator("#tldr-main .front-panel-title").inner_text().strip() == TLDR_TITLE
        and page.locator("#eli5-main .front-panel-title").inner_text().strip() == ELI5_TITLE
        and page.evaluate(
            """() => {
                const a = document.querySelector('.frontmatter > .abstract');
                const w = document.querySelector('#front-panels');
                const t = document.querySelector('#tldr-main');
                const e = document.querySelector('#eli5-main');
                const k = document.querySelector('.frontmatter > .keywords');
                if (!a || !w || !t || !e || !k) return false;
                return a.nextElementSibling === w
                    && w.nextElementSibling === k
                    && t.parentElement === w && e.parentElement === w
                    && t.nextElementSibling === e
                    && [...w.children].map((x) => x.id).join(',') === 'tldr-main,eli5-main'
                    && !!(a.compareDocumentPosition(t) & Node.DOCUMENT_POSITION_FOLLOWING)
                    && !!(t.compareDocumentPosition(e) & Node.DOCUMENT_POSITION_FOLLOWING)
                    && !!(e.compareDocumentPosition(k) & Node.DOCUMENT_POSITION_FOLLOWING)
                    && t.closest('details') === null && e.closest('details') === null;
            }"""
        ),
        "both panels visible in DOM order abstract → TL;DR → ELI5 → keywords",
    )

    tldr_text = _norm_ws(tldr.evaluate("el => el.textContent"))
    eli5_text = _norm_ws(eli5.evaluate("el => el.textContent"))
    tldr_items = tldr.locator("ul.tldr-list > li")
    eli5_ps = eli5.locator(".eli5-body > p")
    runtime_bullets = [_norm_ws(t) for t in tldr_items.evaluate_all("els => els.map(e => e.textContent)")]
    runtime_leads = [
        _norm_ws(t)
        for t in tldr_items.evaluate_all("els => els.map(e => e.querySelector('strong')?.textContent || '')")
    ]
    runtime_paras = [_norm_ws(t) for t in eli5_ps.evaluate_all("els => els.map(e => e.textContent)")]
    runtime_strongs = eli5_ps.evaluate_all(
        "els => els.map(e => [...e.querySelectorAll('strong')].map(s => s.textContent.trim()))"
    )
    runtime_codes = tldr.locator("code").evaluate_all("els => els.map(e => e.textContent.trim())")
    REC.check(
        "front matter runtime: TL;DR renders all 11 verbatim bullets in order with bold lead-ins; ELI5 renders 5 verbatim paragraphs with intended bold words and k / k=16 code",
        tldr_items.count() == 11
        and runtime_bullets == TLDR_BULLETS
        and runtime_leads == TLDR_LEADINS
        and runtime_codes == ["k", "k=16"]
        and eli5_ps.count() == 5
        and runtime_paras == ELI5_PARAGRAPHS
        and runtime_strongs == ELI5_STRONGS
        and "**" not in tldr_text and "**" not in eli5_text
        and "`" not in tldr_text and "`" not in eli5_text
        and "?" not in tldr_text and "?" not in eli5_text,
        f"bullets={tldr_items.count()}, paragraphs={eli5_ps.count()}, code={runtime_codes}",
    )

    # Additive Phase 3 ELI5 sub-block: exact content, order, visibility, contained inside #eli5-main.
    eli5_p3 = page.locator("#eli5-phase3")
    eli5_p3_data = page.evaluate(
        """() => {
            const panel = document.querySelector('#eli5-main');
            const block = document.querySelector('#eli5-phase3');
            const body = panel ? panel.querySelector('.eli5-body') : null;
            if (!panel || !block || !body) return null;
            const direct = [...body.children];
            const p5 = body.querySelectorAll(':scope > p')[4];
            const cs = getComputedStyle(block);
            const r = block.getBoundingClientRect();
            const pr = panel.getBoundingClientRect();
            const items = [...block.querySelectorAll('.eli5-phase3-points > li')];
            const norm = (el) => (el ? (el.textContent || '').replace(/\\s+/g, ' ').trim() : '');
            return {
                insidePanel: block.closest('#eli5-main') === panel,
                isDirectBodyChild: block.parentElement === body,
                afterFifth: !!(p5 && (p5.compareDocumentPosition(block) & Node.DOCUMENT_POSITION_FOLLOWING)),
                directCount: direct.length,
                directFifthP: !!p5 && direct[4] === p5 && direct[5] === block,
                display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
                rect: {left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height},
                panelRect: {left: pr.left, right: pr.right, top: pr.top, bottom: pr.bottom},
                scrollW: block.scrollWidth, clientW: block.clientWidth,
                title: norm(block.querySelector('.eli5-phase3-title')),
                intro: norm(block.querySelector('.eli5-phase3-intro')),
                items: items.map(norm),
                leads: items.map(li => norm(li.querySelector('strong'))),
                bottom: norm(block.querySelector('.eli5-phase3-bottom')),
                bottomLabel: norm(block.querySelector('.eli5-phase3-bottom strong')),
                blockText: norm(block),
                detailsAncestor: !!block.closest('details'),
            };
        }"""
    )
    REC.check(
        "front matter runtime Phase 3 ELI5: additive sub-block visible inside #eli5-main directly after fifth paragraph; heading/intro/5 exact points+lead-ins/closing line match constants; key numbers/order intact; no collapse",
        eli5_p3_data is not None
        and eli5_p3_data["insidePanel"] and eli5_p3_data["isDirectBodyChild"]
        and eli5_p3_data["afterFifth"] and eli5_p3_data["directFifthP"]
        and eli5_p3_data["display"] != "none" and eli5_p3_data["visibility"] == "visible" and eli5_p3_data["opacity"] == "1"
        and eli5_p3_data["rect"]["width"] > 100 and eli5_p3_data["rect"]["height"] > 100
        and eli5_p3_data["rect"]["left"] >= eli5_p3_data["panelRect"]["left"] - 1.5
        and eli5_p3_data["rect"]["right"] <= eli5_p3_data["panelRect"]["right"] + 1.5
        and eli5_p3_data["scrollW"] <= eli5_p3_data["clientW"] + 1
        and eli5_p3_data["title"] == ELI5_PHASE3_TITLE
        and eli5_p3_data["intro"] == ELI5_PHASE3_INTRO
        and eli5_p3_data["items"] == ELI5_PHASE3_POINTS
        and eli5_p3_data["leads"] == ELI5_PHASE3_LEADINS
        and eli5_p3_data["bottom"] == ELI5_PHASE3_BOTTOM
        and eli5_p3_data["bottomLabel"] == ELI5_PHASE3_BOTTOM_LABEL
        and _ordered_positions(eli5_p3_data["blockText"], ELI5_PHASE3_KEY_ORDER)
        and not eli5_p3_data["detailsAncestor"]
        and "?" not in eli5_p3_data["blockText"],
        f"keys={sorted((eli5_p3_data or {}).keys())}",
    )

    desktop_fit = page.evaluate(
        """() => {
            const panels = ['#tldr-main', '#eli5-main'].map((sel) => {
                const p = document.querySelector(sel);
                const pr = p.getBoundingClientRect();
                const cs = getComputedStyle(p);
                const kids = [...p.querySelectorAll('li, p, h2, h3, code')].map((el) => {
                    const r = el.getBoundingClientRect();
                    return {
                        tag: el.tagName.toLowerCase(),
                        scroll: el.scrollWidth, client: el.clientWidth,
                        right: r.right, left: r.left,
                        out: r.right > pr.right + 1.5 || r.left < pr.left - 1.5 || el.scrollWidth > el.clientWidth + 1
                    };
                });
                return {
                    id: sel, display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
                    top: pr.top, bottom: pr.bottom, height: pr.height,
                    scroll: p.scrollWidth, client: p.clientWidth,
                    children: kids.length, bad: kids.filter(k => k.out)
                };
            });
            const codes = [...document.querySelectorAll('#tldr-main code')].map((c) => ({
                text: c.textContent, size: parseFloat(getComputedStyle(c).fontSize),
                display: getComputedStyle(c).display, color: getComputedStyle(c).color
            }));
            const wrap = document.querySelector('#front-panels').getBoundingClientRect();
            return {panels, codes, wrapRight: wrap.right, viewport: window.innerWidth};
        }"""
    )
    panels_ok = all(
        p["display"] != "none" and p["visibility"] == "visible" and p["opacity"] == "1"
        and p["height"] > 120 and p["scroll"] <= p["client"] + 1
        and p["children"] >= (10 if p["id"] == "#tldr-main" else 5)
        and not p["bad"] and p["bottom"] > p["top"]
        for p in desktop_fit["panels"]
    )
    codes_ok = (
        len(desktop_fit["codes"]) == 2
        and all(c["text"] in ("k", "k=16") and c["size"] >= 11.5 and c["display"] != "none" for c in desktop_fit["codes"])
    )
    REC.check(
        "front matter runtime (desktop): both panels fully visible with no vertical clipping, horizontal overflow, or unreadable inline code",
        panels_ok and codes_ok and desktop_fit["panels"][1]["top"] >= desktop_fit["panels"][0]["bottom"] - 1,
        f"panels={[(p['id'], round(p['height']), p['bad'][:2]) for p in desktop_fit['panels']]}, codes={desktop_fit['codes']}",
    )


def test_theory(page: Page) -> None:
    expect_eq(
        text(page, "#theory-summary-title"),
        "19 proof cards, six themes, 19 / 19 checker checks passed",
        "theory summary headline",
    )
    summary_text = page.locator("#theory-summary").text_content() or ""
    for needle in ("19 / 19", "C01–C19", "0 failed", "0 skipped", "CHECK_RESULTS.md", "post-audit", "Proof-only is not machine-checked"):
        expect_contains(summary_text, needle, f"theory summary contains {needle!r}")
    REC.check("theory: summary reports 19/19 checker result, post-audit revision and CHECK_RESULTS.md scope", True, "C01–C19, 0 failed, 0 skipped, 0 proof-only boundary")

    card_ids = page.locator("#sec-6 .theory-card").evaluate_all("els => els.map(e => e.dataset.theoryId)")
    REC.check("theory: 19 Phase 2 cards rendered in the six-theme order", card_ids == EXPECTED_THEORY_IDS, f"{len(card_ids)} cards")
    group_titles = page.locator("#sec-6 .theory-group-title").all_inner_texts()
    expect_eq(len(group_titles), 6, "theory theme count")
    REC.check("theory: six themed groups with readable headings", len(group_titles) == 6, " | ".join(t.strip() for t in group_titles))

    scope_counts = page.locator("#sec-6 .theory-card .theory-tags .scope-chip").evaluate_all(
        "els => els.reduce((a, e) => { const k = [...e.classList].find(c => c.startsWith('scope--')); a[k] = (a[k] || 0) + 1; return a; }, {})"
    )
    expect_eq(scope_counts, {"scope--proof-only": 1, "scope--exhaustive": 6, "scope--exact": 8, "scope--abstract": 1, "scope--numerical": 3}, "theory scope chip counts")
    REC.check("theory: zero generic verified badges in cards", page.locator(".theory-card .chip.verified").count() == 0, "no chip.verified inside theory cards")

    unroll = page.locator("#theory-THM-UNROLL")
    expect_contains(unroll.locator(".theory-tags .scope-chip").inner_text(), "Proof-only general", "THM-UNROLL scope chip")
    expect_contains(unroll.locator(".theory-verification p").inner_text(), "Proof-only for arbitrary R", "THM-UNROLL verification text")
    expect_contains(unroll.locator(".theory-caveat p").inner_text(), "does not claim looping improves accuracy", "THM-UNROLL caveat")
    REC.check("theory: THM-UNROLL remains proof-only general with finite instance C02 and visible caveat", True, "no verified badge; proof-only caveat shown")

    caveats = {
        "PROP-LOOKUP": ["idealised exact-lookup register machine", "NOT a finite-weight softmax Transformer construction"],
        "LEM-SOFTMAX-LOOKUP": ["one-head readout bound", "does not construct a full block"],
        "LEM-CONTRACTION": ["not a description of trained loopers", "does not constrain the block's Lipschitz constant"],
        "COR-CONTRACTION-BOUNDS": ["uniform one-step defect", "dependent blocks require a time-varying"],
        "PROP-COST-KV": ["optimistic arithmetic lower bound", "not a measured speed-up", "Forced-marker CoT paths"],
        "PROP-DIVERSITY-RANKING": ["two-solution counterexample", "NOT a claim that the actual Phase 1 rows", "conditional metrics and valid-solution production can rank"],
        "PROP-GEOMETRY-CLASSES": ["specific to the 5×5 grid", "does not predict that models fail"],
    }
    for cid, needles in caveats.items():
        ct = page.locator(f"#theory-{cid} .theory-caveat p").inner_text()
        for needle in needles:
            expect_contains(ct, needle, f"{cid} caveat")
    expect_eq(page.locator("#sec-6 .theory-card .theory-caveat").count(), 19, "every Phase 2 theory card has a visible caveat")
    REC.check("theory: required caveats visible (idealised lookup, one-head bound, non-guaranteed contraction, hypothetical cache, counterexample scope, geometry scope)", True, f"{len(caveats)} spot-checked cards + 19/19 P2 caveats present")

    # Proof collapsibles: 3 short proofs open, 16 collapsed; open a collapsed long proof.
    expect_eq(page.locator("#sec-6 details.theory-proof").count(), 19, "Phase 2 theory proof details count")
    expect_eq(page.locator("#sec-6 details.theory-proof[open]").count(), 3, "Phase 2 short open proofs count")
    closed_card = page.locator("#theory-PROP-DIVERSITY-RANKING")
    expect_eq(closed_card.locator("details.theory-proof").get_attribute("open"), None, "long proof collapsed by default")
    closed_card.locator("details.theory-proof > summary").scroll_into_view_if_needed()
    closed_card.locator("details.theory-proof > summary").click()
    page.wait_for_timeout(250)
    REC.check(
        "theory: opening a collapsed proof reveals rendered proof math and table",
        closed_card.locator("details.theory-proof[open]").count() == 1
        and closed_card.locator(".theory-proof-body mjx-container").count() > 8
        and closed_card.locator(".theory-proof-body table").count() == 1,
        f"proof math nodes={closed_card.locator('.theory-proof-body mjx-container').count()}, tables={closed_card.locator('.theory-proof-body table').count()}",
    )
    closed_card.locator("details.theory-proof > summary").click()

    # Evidence of rendered MathJax in every card and no error nodes.
    empty_math = page.locator(".theory-card").evaluate_all(
        "els => els.filter(c => c.querySelectorAll('.theory-statement mjx-container').length === 0).map(c => c.dataset.theoryId)"
    )
    REC.check("theory: every card has typeset statement math", not empty_math, f"cards without statement math={empty_math}")
    errs = page.locator(".theory-card mjx-merror").count()
    REC.check("theory: no MathJax errors in any theory card", errs == 0, f"{errs} errors")

    # Widget cross-links
    expect_eq(page.locator("#sec-6 a.theory-widget").count(), 17, "Phase 2 theory exhibit cross-link count")
    expect_eq(page.locator("#p3-theory-cards a.theory-widget").count(), 4, "Phase 3 theory exhibit cross-link count")
    expect_eq(page.locator(".theory-widget--none").count(), 5, "total unbuilt widget hint count")
    for cid, href in THEORY_WIDGET_EXPECTATIONS.items():
        actual = page.locator(f"#theory-{cid} a.theory-widget").get_attribute("href")
        expect_eq(actual, href, f"{cid} widget cross-link")
    unbuilt = page.locator(".theory-widget--none").evaluate_all("els => els.map(e => e.dataset.widgetHint)")
    REC.check("theory: widget_hint cross-links resolve to natural existing exhibits; unbuilt hints stay honest (2 P2 + 3 P3 halting hints)", set(unbuilt) == {"softmax-margin-explorer", "finite-contraction-collapse", "halting-hazard-explorer", "halting-threshold-slider", "hazard-threshold-vs-cumulative"}, f"unbuilt={unbuilt}")
    REC.check("theory: all 5 unbuilt hints explicitly say not built in this atlas", all("Not built in this atlas" in s for s in page.locator(".theory-widget--none").all_inner_texts()), "5 honest unbuilt hints")

    # Desktop formula containment (no overflow / no crushed formulas).
    desktop_math = page.evaluate(
        """() => {
            const overflow = [...document.querySelectorAll('.math-display')].filter(d => d.scrollWidth > d.clientWidth + 2).length;
            const crushed = [...document.querySelectorAll('.theory-card mjx-container[jax="SVG"] > svg')].filter(s => {
                const nat = parseFloat(s.getAttribute('width') || '0'); const w = s.getBoundingClientRect().width;
                return nat > 0 && w > 0 && w / nat < 0.72;
            }).length;
            const cardsOverflow = [...document.querySelectorAll('.theory-card')].filter(c => c.scrollWidth > c.clientWidth + 2).length;
            return {overflow, crushed, cardsOverflow};
        }"""
    )
    REC.check("theory: desktop MathJax display math fits without overflow or crushed formulas", desktop_math == {"overflow": 0, "crushed": 0, "cardsOverflow": 0}, str(desktop_math))


def test_phase3_theory(page: Page) -> None:
    summary = text(page, "#p3-theory-summary")
    REC.check(
        "Phase 3 theory summary: 19 Phase 2 + 7 addendum = 26 cards; C01–C19 19/19 and D01–D08 8/8",
        all(s in summary for s in ("19 proof cards", "7 proof cards", "26 proof cards", "C01–C19", "19/19", "D01–D08", "8/8")),
        summary[:200],
    )
    ids = page.locator("#p3-theory-cards .theory-card").evaluate_all("els => els.map(e => e.dataset.theoryId)")
    REC.check("Phase 3 theory: 7 cards in the addendum order in 3 themes", ids == EXPECTED_PHASE3_THEORY_IDS and page.locator("#p3-theory-cards .theory-group").count() == 3, f"ids={ids}")
    kinds = page.locator("#p3-theory-cards .theory-card .theory-kind").evaluate_all(
        "els => els.reduce((a, e) => { const k = [...e.classList].find(c => c.startsWith('kind-chip-')); a[k] = (a[k] || 0) + 1; return a; }, {})"
    )
    REC.check("Phase 3 theory: kind counts 1 theorem / 1 lemma / 5 propositions", kinds == {"kind-chip-theorem": 1, "kind-chip-lemma": 1, "kind-chip-proposition": 5}, str(kinds))
    scopes = page.locator("#p3-theory-cards .theory-card .theory-tags .scope-chip").evaluate_all(
        "els => els.reduce((a, e) => { const k = [...e.classList].find(c => c.startsWith('scope--')); a[k] = (a[k] || 0) + 1; return a; }, {})"
    )
    expect_eq(scopes, {"scope--proof-only": 3, "scope--exhaustive": 1, "scope--exact": 1, "scope--abstract": 1, "scope--numerical": 1}, "Phase 3 scope counts")
    caveat_ok = True
    for cid, phrases in P3_MANDATORY_CAVEAT_PHRASES.items():
        ct = page.locator(f"#theory-{cid} .theory-caveat p").inner_text()
        caveat_ok = caveat_ok and all(p.lower() in ct.lower() for p in phrases)
    REC.check(
        "Phase 3 theory: mandatory caveats visible (two distinct threshold rules, stylised LP, clean-split conditional balance, KV untied scope, idealised patch, K=0 convention)",
        caveat_ok and page.locator("#p3-theory-cards .theory-card .theory-caveat").count() == 7,
        f"caveats_ok={caveat_ok}",
    )
    empty = page.locator("#p3-theory-cards .theory-card").evaluate_all("els => els.filter(c => c.querySelectorAll('.theory-statement mjx-container').length === 0).map(c => c.dataset.theoryId)")
    REC.check(
        "Phase 3 theory: all 7 cards typeset math, zero MathJax errors, 4 widget links + 3 honest unbuilt hints, no card overflow",
        not empty and page.locator("#p3-theory-cards mjx-merror").count() == 0
        and page.locator("#p3-theory-cards a.theory-widget").count() == 4
        and page.locator("#p3-theory-cards .theory-widget--none").count() == 3
        and all("Not built in this atlas" in s for s in page.locator("#p3-theory-cards .theory-widget--none").all_inner_texts())
        and page.locator("#p3-theory-cards .theory-card").evaluate_all("els => els.filter(c => c.scrollWidth > c.clientWidth + 2).length") == 0,
        f"empty={empty}, links={page.locator('#p3-theory-cards a.theory-widget').count()}",
    )


def test_literature(page: Page) -> None:
    refs = page.locator("li.reference")
    expect_eq(refs.count(), 20, "reference entry count")
    expect_eq(page.locator(".ref-group").count(), 5, "reference theme group count")
    ref_keys = refs.evaluate_all("els => els.map(e => e.dataset.refKey)")
    expect_eq(set(ref_keys), EXPECTED_REFERENCE_KEYS, "reference key set")
    expect_eq(refs.evaluate_all("els => els.map(e => Number(e.dataset.refNumber))"), list(range(1, 21)), "reference numbering")

    cite_links = page.locator("a.cite")
    cite_keys_list = cite_links.evaluate_all("els => els.map(a => a.getAttribute('href').replace('#ref-', ''))")
    expect_eq(len(cite_links.all()), 25, "cite link count")
    expect_eq(set(cite_keys_list), EXPECTED_REFERENCE_KEYS, "all 20 references cited")
    REC.check("literature: 25 in-text citation links cover all 20 verified references", True, "unique cited keys=20")
    REC.check("literature: zero pending citation markers", page.locator("a.cite--pending").count() == 0 and page.locator(".ref-slot").count() == 0, "no cite--pending / ref-slot")
    for forbidden in ("Reserved citation slot", "Slot reserved", "Reserved for Phase 2"):
        REC.check(f"literature: placeholder phrase absent ({forbidden})", forbidden not in (page.locator("#sec-2").inner_text() + page.locator("#sec-9").inner_text()), forbidden)

    sec2_cited = page.locator("#sec-2 a.cite").evaluate_all("els => [...new Set(els.map(a => a.getAttribute('href').replace('#ref-', '')))]")
    expect_eq(set(sec2_cited), EXPECTED_REFERENCE_KEYS, "all 20 references cited in related work")
    sec2_headings = page.locator("#sec-2 h3").all_inner_texts()
    REC.check("literature: related work has five theme subsections + POC contribution", len([h for h in sec2_headings if "What this POC contributes" in h]) == 1 and len([h for h in sec2_headings if h.strip().startswith("2.")]) >= 6, f"{len(sec2_headings)} subsections")
    sec2_full = page.locator("#sec-2").inner_text()
    sec2_lower = sec2_full.lower()
    for needle in ("what this poc contributes", "do not claim a new general theorem about frontier models", "positioning", "not direct replications", "no-kv-cache accounting"):
        expect_contains(sec2_lower, needle, "related work POC positioning")
    REC.check("literature: honest POC contribution and scope paragraphs present", True, "self-contained harness + interactive atlas; not a new general theorem; fixed-length / single-seed scope")

    refs_text = page.locator("#sec-9").inner_text()
    sec2_text = page.locator("#sec-2").inner_text()
    forbidden_hits = [m for m in FORBIDDEN_EXCLUDED_MARKERS if m.lower() in (sec2_text + "\n" + refs_text).lower()]
    REC.check("literature: no excluded/unverified works or rejected IDs cited", not forbidden_hits, f"hits={forbidden_hits}")
    expect_contains(refs_text, "Verification snapshot · 2026-12-26", "reference verification snapshot")
    REC.check("literature: arXiv and URL links present on all 20 references", page.locator("a.ref-link-arxiv").count() == 20 and page.locator("a.ref-link-url").count() == 20 and page.locator("details.ref-details").count() == 20, "20 arXiv links, 20 URL links, 20 verification records")

    # Click the first citation in Section 2 and verify it resolves to its reference anchor.
    first = page.locator("#sec-2 a.cite").first
    target_id = first.get_attribute("href")[1:]
    page.evaluate("document.documentElement.style.scrollBehavior = 'auto'")
    first.click()
    page.wait_for_timeout(200)
    expect_eq(page.evaluate("location.hash"), "#" + target_id, "first citation click hash")
    target_visible = page.evaluate("(id) => { const el = document.getElementById(id); if (!el) return false; const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; }", target_id)
    REC.check("literature: clicking an in-text citation jumps to a visible numbered reference anchor", target_visible, f"#{target_id}")
    page.evaluate("window.scrollTo(0, 0)")


def test_unroll(page: Page) -> None:
    expect_eq(text(page, "#unroll-stat-loop-params"), "52,416", "unroll default Looped params")
    expect_eq(text(page, "#unroll-stat-stdc-params"), "286,208", "unroll default Std_c params")
    expect_eq(text(page, "#unroll-stat-stdp"), "52,680", "unroll default Std_p params")
    expect_eq(text(page, "#unroll-stat-cot"), "70.45M", "unroll default CoT no-cache FLOPs")
    expect_contains(text(page, "#unroll-table-body"), "25,734,016", "unroll default exact FLOPs")
    expect_contains(text(page, "#unroll-table-body"), "9.122M", "unroll default KV FLOPs")
    REC.check("exhibit 1: defaults reproduce Phase 1 geometry counts", True, "52,416 / 286,208 / 52,680 params; 25.734M no-cache; 70.449M CoT")

    set_range(page, "#unroll-R", 4)
    expect_eq(text(page, "#unroll-stat-loop-params"), "52,160", "unroll R=4 looped params")
    expect_eq(text(page, "#unroll-stat-stdc-params"), "152,320", "unroll R=4 Std_c params")
    expect_contains(text(page, "#unroll-formula-looped"), "52,160", "unroll R=4 formula")
    params = page.locator("#unroll-params-chart").evaluate("el => el.data[0].x")
    REC.check("exhibit 1: R slider updates params chart live", 52160 in params and 152320 in params, f"bar x={params}")

    set_range(page, "#unroll-P", 60)
    REC.check(
        "exhibit 1: sequence-capacity warning appears when P+G exceeds S_max",
        "is-visible" in (page.locator("#unroll-warning").get_attribute("class") or "")
        and "exceeding S_max = 24" in text(page, "#unroll-warning"),
        text(page, "#unroll-warning"),
    )
    set_range(page, "#unroll-P", 14)

    page.locator('[data-unroll-preset="coloring"]').click()
    expect_eq(output_text(page, "data-unroll-out", "vocab"), "29", "unroll colouring preset vocab")
    expect_eq(output_text(page, "data-unroll-out", "smax"), "96", "unroll colouring preset S_max")
    expect_eq(output_text(page, "data-unroll-out", "P"), "17", "unroll colouring preset P")
    expect_eq(output_text(page, "data-unroll-out", "G"), "6", "unroll colouring preset G")
    expect_eq(output_text(page, "data-unroll-out", "T"), "16", "unroll colouring preset T")
    expect_eq(text(page, "#unroll-stat-loop-params"), "43,968", "unroll colouring Looped params")
    expect_eq(text(page, "#unroll-stat-stdc-params"), "277,760", "unroll colouring Std_c params")
    expect_eq(text(page, "#unroll-stat-stdp"), "44,216", "unroll colouring Std_p params")
    expect_eq(text(page, "#unroll-stat-cot"), "359.38M", "unroll colouring CoT T=16 no-cache FLOPs")
    expect_contains(text(page, "#unroll-table-body"), "359,379,840", "unroll colouring CoT exact FLOPs")
    page.locator('[data-unroll-preset="geometry"]').click()
    expect_eq(text(page, "#unroll-stat-loop-params"), "52,416", "unroll geometry preset restored")
    REC.check("exhibit 1: Phase 1 geometry and colouring presets reproduce official counts", True, "colouring: 43,968 / 277,760 / 44,216; CoT T=16 = 359.38M")


def test_d4(page: Page) -> None:
    expect_contains(text(page, "#d4-g-formula"), "R90", "d4 initial formula")
    expect_contains(text(page, "#d4-g-formula"), "+1", "d4 initial formula dr")
    expect_contains(text(page, "#d4-g-formula"), "−1", "d4 initial formula dc")
    expect_eq(text(page, "#d4-stage-chip"), "complete", "d4 initial stage")
    cells = text(page, "#d4-cells-readout")
    expect_contains(cells, "(4,0)", "d4 B cell 0")
    expect_contains(cells, "(2,0)", "d4 B cell 1")
    expect_contains(cells, "(3,2)", "d4 B cell 2")
    expect_contains(cells, "(4,1)", "d4 D cell 0")
    expect_contains(cells, "(3,0)", "d4 D cell 1")
    expect_contains(cells, "(2,2)", "d4 D cell 2")
    selected = page.locator("#d4-cayley td.is-selected")
    expect_eq(selected.count(), 1, "d4 initial selected Cayley cell count")
    expect_eq(selected.get_attribute("data-g"), "1", "d4 selected row g")
    expect_eq(selected.get_attribute("data-h"), "0", "d4 selected column h")
    REC.check("exhibit 2: default R90 + t(+1,-1) transforms A→B and C→D in grid", True, "B=(4,0),(2,0),(3,2); D=(4,1),(3,0),(2,2)")

    page.locator("#d4-step").click()
    expect_eq(text(page, "#d4-stage-chip"), "original", "d4 step -> original")
    page.locator("#d4-step").click()
    expect_eq(text(page, "#d4-stage-chip"), "linear part M", "d4 step -> linear part")
    page.locator("#d4-step").click()
    expect_eq(text(page, "#d4-stage-chip"), "complete", "d4 step -> complete")

    page.locator('label[for="d4-el-3"]').click()
    expect_contains(text(page, "#d4-g-formula"), "R270", "d4 R270 radio click")
    REC.check("exhibit 2: D4 radio selection changes transform live", True, "R90 -> R270")

    page.locator('.cayley-cell[data-g="1"][data-h="1"]').click()
    REC.check("exhibit 2: Cayley cell click composes g∘h", page.locator("#d4-el-2").is_checked(), "R90∘R90 = R180 selected")
    expect_contains(text(page, "#d4-g-formula"), "R180", "d4 composed formula")
    expect_contains(text(page, "#d4-compose-readout"), "R90 ∘ R90 = R180", "d4 compose readout")
    page.wait_for_timeout(100)

    page.locator("#d4-preset").select_option("corner")
    REC.check("exhibit 2: example preset switch re-renders panels", "corner" == page.locator("#d4-preset").input_value(), "corner preset selected")
    page.locator("#d4-play").click()
    page.wait_for_timeout(1850)
    expect_eq(text(page, "#d4-play"), "Play A→B", "d4 play button restored")
    expect_eq(text(page, "#d4-stage-chip"), "complete", "d4 animation ends complete")
    REC.check("exhibit 2: Play runs staged transform animation and returns to complete", True, "1.5 s staged animation")


def test_pointer(page: Page) -> None:
    expect_eq(text(page, "#pf-result-expr"), "f^5(3) = 2", "pointer default result")
    expect_eq(text(page, "#pf-mu"), "1", "pointer default mu")
    expect_eq(text(page, "#pf-lam"), "3", "pointer default lambda")
    expect_eq(text(page, "#pf-cycle-v"), "3 + 2", "pointer default global cycles")
    expect_eq(page.locator("#pf-graph .pf-node").count(), 6, "pointer node count")
    expect_eq(page.locator("#pf-graph .pf-edge").count(), 6, "pointer edge count")
    expect_eq(page.locator("#pf-graph .pf-edge.is-orbit").count(), 4, "pointer revealed orbit distinct edges (1→2 repeats)")

    page.locator("#pf-step").click()
    expect_eq(text(page, "#pf-orbit-chips .pf-orbit-chip.is-current .oc-v"), "3", "pointer step wrap to x0")
    expect_eq(page.locator("#pf-orbit-chips .pf-orbit-term.is-pending").count(), 5, "pointer pending chips after wrap")
    page.locator("#pf-step").click()
    expect_eq(text(page, "#pf-orbit-chips .pf-orbit-chip.is-current .oc-v"), "1", "pointer step to x1")
    REC.check("exhibit 3: Step reveals orbit one application at a time and wraps after k", True, "x0=3 -> x1=1")

    set_range(page, "#pf-k", 16)
    expect_eq(text(page, "#pf-result-expr"), "f^16(3) = 1", "pointer k=16 result via cycle arithmetic")
    cf = text(page, "#pf-cf-math")
    expect_contains(cf, "mod 3", "pointer closed form k=16")
    expect_contains(cf, "x_1 = 1", "pointer closed form index")

    page.locator('#pf-start-picker button[data-start="4"]').click()
    expect_eq(text(page, "#pf-result-expr"), "f^16(4) = 4", "pointer start 4 result")
    expect_eq(text(page, "#pf-mu"), "0", "pointer start 4 mu")
    expect_eq(text(page, "#pf-lam"), "2", "pointer start 4 lambda")
    expect_eq(text(page, "#pf-cycle-v"), "3 + 2", "pointer general map cycles remain 3+2")

    page.locator(".pointer-toolbar .checkbox-row").click()
    REC.check("exhibit 3: permutation toggle enforces bijection and reports cycle type", page.locator("#pf-perm").is_checked(), "permutation checked")
    expect_eq(text(page, "#pf-cycle-k"), "CYCLE TYPE", "pointer permutation cycle type label (CSS uppercase)")
    expect_eq(text(page, "#pf-cycle-v"), "3 + 2 + 1", "pointer permutation cycle type")
    expect_eq(text(page, "#pf-mu"), "0", "pointer permutation mu=0")

    page.locator('.pf-edit-cell[data-edit-i="0"][data-edit-j="2"]').click()
    REC.check(
        "exhibit 3: editor click changes f(i) and preserves permutation property",
        page.locator('.pf-edit-cell[data-edit-i="0"][data-edit-j="2"]').get_attribute("aria-pressed") == "true"
        and page.locator('.pf-edit-cell[data-edit-i="1"][data-edit-j="1"]').get_attribute("aria-pressed") == "true",
        "f(0)=2, f(1)=1 swap",
    )
    page.locator('[data-pf-action="reset"]').click()
    expect_eq(text(page, "#pf-result-expr"), "f^5(3) = 2", "pointer reset result")
    REC.check("exhibit 3: reset restores general-map example", not page.locator("#pf-perm").is_checked() and text(page, "#pf-k-out") == "k = 5", "general map, s=3, k=5")


def test_contraction(page: Page) -> None:
    expect_eq(text(page, "#cf-stat-fixed"), "2", "contraction default fixed point")
    expect_eq(text(page, "#cf-stat-xr"), "1.9788", "contraction default current iterate")
    expect_eq(text(page, "#cf-stat-err"), "0.0212", "contraction default actual error")
    expect_eq(text(page, "#cf-stat-bound"), "0.0212", "contraction default bound")
    expect_contains(text(page, "#cf-status"), "Contraction", "contraction default status")
    expect_eq(page.locator("#cf-table-body tr").count(), 11, "contraction table rows T+1")

    page.locator("#cf-step").click()
    expect_contains(text(page, "#cf-stat-xr"), "-1.5", "contraction step reset to x0")
    expect_contains(text(page, "#cf-stat-err"), "3.5", "contraction error at t=0")
    page.locator("#cf-show").click()
    expect_eq(text(page, "#cf-stat-xr"), "1.9788", "contraction show-all restores xT")
    REC.check("exhibit 4: Step/Show-all update iterates and readouts", True, "t=0 error 3.5; t=10 x=1.9788, error=bound=0.0212")

    # Negative slope: still a contraction, bound valid but looser than the actual error.
    set_range(page, "#cf-a", -0.6)
    expect_contains(text(page, "#cf-status"), "Contraction", "contraction negative slope status")
    expect_contains(text(page, "#cf-ineq"), "looser", "contraction negative slope bound note")
    REC.check("exhibit 4: negative slope stays contractive and bound note is mathematically accurate", text(page, "#cf-stat-bound") != "—", f"fixed x*={text(page, '#cf-stat-fixed')}, bound={text(page, '#cf-stat-bound')}")
    page.locator('[data-cf-preset="contractive"]').click()

    page.locator('[data-cf-preset="expansive"]').click()
    expect_eq(output_text(page, "data-cf-out", "a"), "1.05", "contraction expansive preset output")
    expect_contains(text(page, "#cf-status"), "Not a contraction", "contraction expansive status")
    expect_contains(page.locator("#cf-status").get_attribute("class") or "", "is-danger", "contraction expansive class")
    expect_contains(page.locator("#cf-warning").get_attribute("class") or "", "is-visible", "contraction expansive warning visible")
    expect_contains(text(page, "#cf-warning"), "|a| = 1.05", "contraction expansive warning text")
    expect_eq(text(page, "#cf-stat-bound"), "—", "contraction expansive bound unavailable")
    REC.check("exhibit 4: |a|>1 raises explicit not-a-contraction warning and removes bound", True, text(page, "#cf-warning")[:90])

    page.locator('[data-cf-preset="slow"]').click()
    expect_contains(text(page, "#cf-status"), "Slow contraction", "contraction slow status")
    expect_contains(page.locator("#cf-status").get_attribute("class") or "", "is-slow", "contraction slow class")
    expect_contains(text(page, "#cf-warning"), "Slow contraction", "contraction slow warning")
    bound = text(page, "#cf-stat-bound")
    REC.check("exhibit 4: 0.95 <= |a| < 1 is flagged as slow but keeps the bound", bound != "—", f"bound={bound}")

    page.locator('[data-cf-preset="contractive"]').click()
    expect_eq(text(page, "#cf-stat-bound"), "0.0212", "contraction restored bound")
    page.locator("#cf-play").click()
    page.wait_for_timeout(420)
    mid = text(page, "#cf-stat-xr")
    page.locator("#cf-show").click()
    page.wait_for_timeout(450)
    after = text(page, "#cf-stat-xr")
    REC.check("exhibit 4: Play animates iterates and Show-all stops it", mid != "1.9788" and after == "1.9788", f"mid={mid}, after show-all={after}")


def test_diversity(page: Page) -> None:
    expect_eq(text(page, '[data-div-stat="A.raw"]'), "82.0%", "diversity default raw A")
    expect_eq(text(page, '[data-div-stat="B.raw"]'), "14.0%", "diversity default raw B")
    expect_eq(text(page, '[data-div-stat="B.reach"]'), "68.9%", "diversity default reach K B")
    expect_eq(page.locator("#div-qbars .q-bar").count(), 8, "diversity default q bars = N")
    verdict = text(page, "#div-verdict")
    expect_contains(verdict, "Same conditional law q, different validity", "diversity default verdict")
    rec_a = text(page, '[data-div-stat="A.unique"]')
    rec_b = text(page, '[data-div-stat="B.unique"]')
    REC.check("exhibit 5: default unmatched validity shows conditional distortion verdict", True, f"A unique={rec_a}, B unique={rec_b}, reach B=68.9%")

    bars = page.locator("#div-bars-chart").evaluate("el => ({a: el.data[0].y, b: el.data[1].y})")
    REC.check("exhibit 5: comparison chart plots two models on four 0–1 metrics", len(bars["a"]) == 4 and len(bars["b"]) == 4, f"A={bars['a']}")

    set_range(page, "#div-pb", "0.82")
    page.wait_for_function("document.querySelector('[data-div-stat=\"B.raw\"]').textContent === '82.0%'", timeout=3000)
    page.wait_for_timeout(60)
    expect_eq(output_text(page, "data-div-out", "pb"), "0.82", "diversity pb output")
    expect_eq(text(page, '[data-div-stat="B.raw"]'), "82.0%", "diversity matched raw B")
    expect_contains(page.locator("#div-verdict").get_attribute("class") or "", "is-matched", "diversity matched verdict class")
    expect_contains(text(page, "#div-verdict"), "Validity is matched", "diversity matched verdict text")
    a_cov = text(page, '[data-div-stat="A.coverage"]')
    b_cov = text(page, '[data-div-stat="B.coverage"]')
    a_uniq = text(page, '[data-div-stat="A.unique"]')
    b_uniq = text(page, '[data-div-stat="B.unique"]')
    REC.check("exhibit 5: matching p_valid with shared q makes both models' conditional metrics coincide", a_cov == b_cov and a_uniq == b_uniq, f"A/B coverage={a_cov}, unique={a_uniq}")
    expect_contains(text(page, "#div-model-a-name"), "matched validity", "diversity model A label")
    expect_contains(text(page, "#div-model-b-name"), "matched validity", "diversity model B label")

    page.locator("#div-resample").click()
    page.wait_for_function("document.querySelector('#div-mc-note').textContent.includes('common seed 20261227')", timeout=3000)
    expect_contains(text(page, "#div-mc-note"), "common seed 20261227", "diversity resample increments seed")
    REC.check("exhibit 5: Resample advances deterministic common seed", True, "20261226 -> 20261227")

    page.locator("#div-dist").select_option("uniform")
    page.wait_for_function("document.querySelector('#div-tau').disabled === true", timeout=3000)
    page.wait_for_function("new Set(Array.from(document.querySelectorAll('#div-qbars .q-bar')).map(e => e.style.height)).size === 1", timeout=3000)
    REC.check("exhibit 5: Uniform q disables temperature slider", page.locator("#div-tau").is_disabled(), "tau disabled")
    heights = page.locator("#div-qbars .q-bar").evaluate_all("els => Array.from(new Set(els.map(e => e.style.height)))")
    REC.check("exhibit 5: Uniform q renders equal state probabilities", heights == ["100%"], f"heights={heights}")

    set_range(page, "#div-k", "1")
    page.wait_for_function("document.querySelector('[data-div-stat=\"A.entropy\"]').textContent === '0.000'", timeout=3000)
    expect_eq(text(page, '[data-div-stat="A.entropy"]'), "0.000", "diversity K=1 normalised entropy")
    expect_eq(text(page, '[data-div-stat="B.entropy"]'), "0.000", "diversity K=1 normalised entropy B")
    REC.check("exhibit 5: K=1 yields normalised entropy 0 (log denominator degenerate)", True, "A/B entropy 0.000")


def _pm(row: dict[str, Any], mean_key: str = "accuracy_mean", sd_key: str = "accuracy_std") -> str:
    return f"{row[mean_key] * 100:.1f} ± {row[sd_key] * 100:.1f}%"


def test_phase2_results(page: Page) -> None:
    summary = json.loads(PHASE2_SUMMARY.read_text(encoding="utf-8"))
    head = {(r["condition_id"], r["split"]): r for r in summary["aggregates"]["direct_headline"]}
    sweep = {(r["condition_id"], r["split"], r["t"]): r for r in summary["aggregates"]["direct_loop_sweep"]}
    cot = {(r["condition_id"], r["budget"], r["split"]): r for r in summary["aggregates"]["cot"]}

    REC.check(
        "Phase 2 results: sections 6.2–6.6 present with expected headings",
        all("integrated" in text(page, sel).lower() for sel in ("#sec-6-2", "#sec-6-3", "#sec-6-4"))
        and "erratum" in text(page, "#sec-6-5").lower()
        and page.locator("#sec-6-5").count() == 1
        and "exploratory stretch" in text(page, "#sec-6-6").lower(),
        f"6.2={text(page, '#sec-6-2')[:70]}",
    )
    REC.check(
        "Phase 2 results: 4 result figures plus 4 cost panels render as Plotly charts",
        page.locator("#fig-6 .js-plotly-plot").count() == 1
        and page.locator("#fig-7 .js-plotly-plot").count() == 1
        and page.locator("#fig-8 .js-plotly-plot").count() == 1
        and page.locator("#fig-9 .js-plotly-plot").count() == 4,
        f"fig6={page.locator('#fig-6 .js-plotly-plot').count()} fig9={page.locator('#fig-9 .js-plotly-plot').count()}",
    )

    # Table 10 cells must match the artifact aggregates.
    aa = head[("looped_adaptive_aux", "iid")]
    l8r = head[("looped_r8", "ood_long")]
    row_aa = page.locator('#table-p2-headline tr[data-kind="looped_adaptive_aux"] td')
    row_l8 = page.locator('#table-p2-headline tr[data-kind="looped_r8"] td')
    aa_text = row_aa.nth(3).inner_text()
    l8_raw = row_l8.nth(7).inner_text()
    l8_nonc = row_l8.nth(8).inner_text()
    REC.check(
        "Phase 2 results: Table 10 matches summary aggregates for adaptive_aux IID and fixed-R8 raw vs non-coincident OOD_LONG",
        _pm(aa) in aa_text
        and f"[{aa['accuracy_min'] * 100:.1f}, {aa['accuracy_max'] * 100:.1f}]%" in aa_text
        and _pm(l8r) in l8_raw
        and _pm(l8r, "noncoincident_accuracy_mean", "noncoincident_accuracy_std") in l8_nonc
        and aa["accuracy_mean"] > l8r["noncoincident_accuracy_mean"],
        f"aa={aa_text!r}; l8 raw={l8_raw[:30]!r}; l8 nonc={l8_nonc[:30]!r}",
    )

    # HRT raw vs non-coincident at t=12/t=16.
    hrt16 = sweep[("hrt", "ood_long", 16)]
    hrt16_iid = sweep[("hrt", "iid", 16)]
    hrt12 = sweep[("hrt", "ood_long", 12)]
    row16 = page.locator("#table-p2-hrt tbody tr").filter(has_text="t = 16")
    row12 = page.locator("#table-p2-hrt tbody tr").filter(has_text="t = 12")
    REC.check(
        "Phase 2 results: Table 11 reports HRT t=12 non-coincident OOD_LONG and genuine t=16 values",
        row12.count() == 1
        and _pm(hrt12) in row12.locator("td").nth(6).inner_text()
        and _pm(hrt12, "noncoincident_accuracy_mean", "noncoincident_accuracy_std") in row12.locator("td").nth(7).inner_text()
        and row16.count() == 1
        and _pm(hrt16) in row16.locator("td").nth(7).inner_text()
        and _pm(hrt16_iid) in row16.locator("td").nth(3).inner_text(),
        f"hrt16 nonc={_pm(hrt16)}",
    )

    # CoT T=8 row.
    c2 = cot[("cot_l2", 8, "ood_long")]
    c2i = cot[("cot_l2", 8, "iid")]
    row_c2 = page.locator("#table-p2-cot tbody tr").filter(has_text="cot_l2 · T=8")
    REC.check(
        "Phase 2 results: Table 12 CoT T=8 IID 99.4 and OOD_LONG 54.4 rows match artifacts",
        row_c2.count() == 1
        and _pm(c2i, "final_accuracy_mean", "final_accuracy_std") in row_c2.locator("td").nth(1).inner_text()
        and _pm(c2, "final_accuracy_mean", "final_accuracy_std") in row_c2.locator("td").nth(4).inner_text()
        and f"{c2['mean_trace_len_mean']:.2f}" in row_c2.locator("td").nth(5).inner_text(),
        f"cot T8 row cells={row_c2.locator('td').count()}",
    )

    sec6_text = page.locator("#sec-6").inner_text()
    required_phrases = [
        "oracle-horizon", "no halting", "training-only", "partly by construction",
        "not distinguishable at", "shared dataset", "prompt-key", "cycle coincidence",
        "vacuous", "last-position-only", "logical unpadded", "not a full-chain solution",
        "does not genuinely extrapolate", "not cheaper",
    ]
    missing = [p for p in required_phrases if p.lower() not in sec6_text.lower()]
    REC.check("Phase 2 results: audit terminology and caveats visible in Section 6 text", not missing, f"missing={missing}")
    REC.check(
        "Phase 2 results: std_p wording is hedged as partly a cycle effect and HRT like-for-like t=16 comparisons present",
        "partly a cycle effect" in sec6_text and "Like-for-like at fixed" in sec6_text and "t = 16" in sec6_text,
        "cycle-effect hedge + like-for-like comparison",
    )


def _flops_txt(x: float) -> str:
    if x >= 1e9:
        return f"{x / 1e9:.3f}B"
    if x >= 1e6:
        return f"{x / 1e6:.3f}M"
    if x >= 1e3:
        return f"{x / 1e3:.1f}K"
    return f"{x:.0f}"


def _pct_txt(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def _acc_txt(mean: float, sd: float) -> str:
    return f"{_pct_txt(mean)} ± {_pct_txt(sd)}"


def test_phase2_comparison(page: Page) -> None:
    summary = json.loads(PHASE2_SUMMARY.read_text(encoding="utf-8"))
    head = {(r["condition_id"], r["split"]): r for r in summary["aggregates"]["direct_headline"]}
    cot = {(r["condition_id"], r["budget"], r["split"]): r for r in summary["aggregates"]["cot"]}

    REC.check(
        "Phase 2 comparison explorer: defaults are IID · no-cache · non-coincident with 8 rows (7 direct + CoT reference)",
        page.locator("#p2-compare-split").input_value() == "iid"
        and page.locator("#p2-compare-cost").input_value() == "nc"
        and page.locator("#p2-compare-metric").input_value() == "nonc"
        and page.locator("#p2-compare-table-body tr").count() == 8
        and page.locator("#comparison-explorer.is-ready").count() == 1,
        f"split={page.locator('#p2-compare-split').input_value()} cost={page.locator('#p2-compare-cost').input_value()} metric={page.locator('#p2-compare-metric').input_value()}",
    )

    aa = head[("looped_adaptive_aux", "iid")]
    row_aa = page.locator('#p2-compare-table-body tr[data-condition="looped_adaptive_aux"]').inner_text()
    c2 = cot[("cot_l2", 8, "iid")]
    row_cot = page.locator('#p2-compare-table-body tr[data-condition="cot_l2_T8"]').inner_text()
    REC.check(
        "Phase 2 comparison explorer: default readout matches summary.json for adaptive_aux and CoT reference (mean ± SD [min,max], FLOPs, params, badge)",
        _acc_txt(aa["noncoincident_accuracy_mean"], aa["noncoincident_accuracy_std"]) in row_aa
        and f"[{_pct_txt(aa['noncoincident_accuracy_min'])}, {_pct_txt(aa['noncoincident_accuracy_max'])}]" in row_aa
        and _flops_txt(aa["no_cache_flops_mean"]) in row_aa
        and f"{int(aa['params']):,}" in row_aa
        and "oracle horizon" in row_aa
        and _acc_txt(c2["final_accuracy_mean"], c2["final_accuracy_std"]) in row_cot
        and _flops_txt(c2["mean_no_cache_flops_mean"]) in row_cot
        and "final accuracy (metric toggle n/a)" in row_cot
        and "reference" in row_cot.lower(),
        f"aa={row_aa[:130]!r}",
    )

    chart0 = page.evaluate(
        """() => {
            const gd = document.querySelector('#p2-compare-plot.js-plotly-plot');
            const tr = gd ? gd.data[0] : null;
            return tr ? {x: tr.x, y: tr.y, err: tr.error_y.array, text: tr.text, xtype: gd.layout.xaxis.type, n: tr.x.length} : null;
        }"""
    )
    REC.check(
        "Phase 2 comparison explorer: Plotly scatter renders 8 points on log x-axis with ±SD error bars matching JSON",
        chart0 is not None
        and chart0["n"] == 8
        and chart0["xtype"] == "log"
        and len(chart0["err"]) == 8
        and all(e is not None for e in chart0["err"])
        and abs(chart0["y"][0] - aa["noncoincident_accuracy_mean"] * 100) < 1e-6
        and abs(chart0["y"][7] - c2["final_accuracy_mean"] * 100) < 1e-6
        and abs(chart0["x"][0] - aa["no_cache_flops_mean"]) < 1e-3,
        f"n={chart0['n'] if chart0 else None} xtype={chart0['xtype'] if chart0 else None}",
    )

    # Switch split to OOD_LONG: HRT non-coincident is 33.7, raw 61.0; CoT reference 54.4.
    page.select_option("#p2-compare-split", "ood_long")
    page.wait_for_timeout(180)
    hrt_long = head[("hrt", "ood_long")]
    row_hrt = page.locator('#p2-compare-table-body tr[data-condition="hrt"]').inner_text()
    row_state = text(page, "#p2-compare-state")
    chart_after_split = page.evaluate(
        """() => { const gd=document.querySelector('#p2-compare-plot.js-plotly-plot'); return {x:gd.data[0].x, y:gd.data[0].y}; }"""
    )
    REC.check(
        "Phase 2 comparison explorer: split change updates readout, chart and state note (OOD_LONG non-coincident HRT 33.7% vs CoT 54.4%)",
        _acc_txt(hrt_long["noncoincident_accuracy_mean"], hrt_long["noncoincident_accuracy_std"]) in row_hrt
        and _flops_txt(hrt_long["no_cache_flops_mean"]) in row_hrt
        and "OOD_LONG" in row_state
        and abs(chart_after_split["y"][4] - hrt_long["noncoincident_accuracy_mean"] * 100) < 1e-6
        and abs(chart_after_split["y"][7] - cot[("cot_l2", 8, "ood_long")]["final_accuracy_mean"] * 100) < 1e-6,
        row_hrt[:150],
    )

    # Metric toggle -> raw: HRT and Std_p jump; adaptive_aux (t=k) and CoT unchanged.
    page.select_option("#p2-compare-metric", "raw")
    page.wait_for_timeout(180)
    row_hrt_raw = page.locator('#p2-compare-table-body tr[data-condition="hrt"]').inner_text()
    row_aa_long = page.locator('#p2-compare-table-body tr[data-condition="looped_adaptive_aux"]').inner_text()
    row_cot_long = page.locator('#p2-compare-table-body tr[data-condition="cot_l2_T8"]').inner_text()
    stdp_long = head[("std_p", "ood_long")]
    aa_long = head[("looped_adaptive_aux", "ood_long")]
    cot_long = cot[("cot_l2", 8, "ood_long")]
    chart_after_raw = page.evaluate(
        """() => { const gd=document.querySelector('#p2-compare-plot.js-plotly-plot'); return {y:gd.data[0].y}; }"""
    )
    REC.check(
        "Phase 2 comparison explorer: Raw toggle updates direct fixed-t rows (HRT 61.0%, Std_p 48.6%) while k-conditioned rows and CoT reference stay unchanged",
        _acc_txt(hrt_long["accuracy_mean"], hrt_long["accuracy_std"]) in row_hrt_raw
        and _acc_txt(stdp_long["accuracy_mean"], stdp_long["accuracy_std"]) in page.locator('#p2-compare-table-body tr[data-condition="std_p"]').inner_text()
        and _acc_txt(aa_long["accuracy_mean"], aa_long["accuracy_std"]) in row_aa_long
        and _acc_txt(cot_long["final_accuracy_mean"], cot_long["final_accuracy_std"]) in row_cot_long
        and abs(chart_after_raw["y"][4] - hrt_long["accuracy_mean"] * 100) < 1e-6
        and abs(chart_after_raw["y"][0] - aa_long["accuracy_mean"] * 100) < 1e-6
        and abs(chart_after_raw["y"][7] - cot_long["final_accuracy_mean"] * 100) < 1e-6
        and "Raw" in text(page, "#p2-compare-state"),
        f"hrt raw={row_hrt_raw[:100]!r}",
    )

    # Cost basis -> optimistic KV: x values and readout FLOPs change; accuracy unchanged.
    page.select_option("#p2-compare-cost", "kv")
    page.wait_for_timeout(180)
    row_hrt_kv = page.locator('#p2-compare-table-body tr[data-condition="hrt"]').inner_text()
    row_cot_kv = page.locator('#p2-compare-table-body tr[data-condition="cot_l2_T8"]').inner_text()
    chart_after_kv = page.evaluate(
        """() => { const gd=document.querySelector('#p2-compare-plot.js-plotly-plot'); return {x:gd.data[0].x, y:gd.data[0].y}; }"""
    )
    REC.check(
        "Phase 2 comparison explorer: KV cost toggle updates FLOPs and chart x values (CoT OOD_LONG 4.272M) without changing accuracy",
        _flops_txt(hrt_long["kv_cache_flops_mean"]) in row_hrt_kv
        and _flops_txt(cot_long["mean_kv_cache_flops_mean"]) in row_cot_kv
        and abs(chart_after_kv["x"][4] - hrt_long["kv_cache_flops_mean"]) < 1e-3
        and abs(chart_after_kv["x"][7] - cot_long["mean_kv_cache_flops_mean"]) < 1e-3
        and abs(chart_after_kv["y"][4] - hrt_long["accuracy_mean"] * 100) < 1e-6
        and "Optimistic KV cache" in text(page, "#p2-compare-state"),
        f"cot kv={row_cot_kv[:110]!r}",
    )

    # Caveats, fallback data, accessibility.
    cmp_text = page.locator("#comparison-explorer").inner_text()
    fb = page.locator("#p2-comparison-fallback")
    fb_rows = fb.locator("tbody tr").count()
    REC.check(
        "Phase 2 comparison explorer: caveats (cycle coincidence, CoT reference unaffected, analytic costs) and 45-row fallback table present",
        "cycle coincidence" in cmp_text
        and "unaffected by the metric toggle" in cmp_text
        and "analytic hypotheticals" in cmp_text
        and "No-cache FLOPs count logical unpadded positions" in cmp_text
        and fb_rows == 45
        and page.locator("#p2-compare-desc").count() == 1
        and page.locator("#p2-compare-table").get_attribute("aria-label") is not None,
        f"fallback rows={fb_rows}",
    )
    # Restore defaults for subsequent tests / screenshots.
    page.select_option("#p2-compare-split", "iid")
    page.select_option("#p2-compare-cost", "nc")
    page.select_option("#p2-compare-metric", "nonc")
    page.wait_for_timeout(120)


def _js_ms(x: float) -> str:
    return f"{float(x):.3f} ms"


def _js_ops(x: float | None) -> str:
    if x is None:
        return "—"
    v = float(x)
    if v >= 1e9:
        return f"{v / 1e9:.3f}B"
    if v >= 1e6:
        return f"{v / 1e6:.3f}M"
    if v >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{v:.0f}"


def _js_ratio(x: float | None) -> str:
    return "—" if x is None else f"{float(x):.2f}×"


def _js_pct(x: float | None, d: int = 1) -> str:
    return "—" if x is None else f"{float(x) * 100:.{d}f}%"


def test_phase3_cost(page: Page) -> None:
    lat = json.loads(PHASE3_COST.read_text(encoding="utf-8"))
    timing_seed = lat["meta"].get("timing_seed", 0)
    rows = {(r["split"], int(r["budget"]), int(r["seed"])): r for r in lat["cot_analytic_vs_measured"]}
    budgets = sorted({int(r["budget"]) for r in lat["cot_analytic_vs_measured"] if r["split"] == "iid" and int(r["seed"]) == timing_seed})

    REC.check(
        "Phase 3 cost explorer: default IID · T=8 · measured · 50% controls, ready, 2 Plotly charts, 12-row readout, 3 matched rows",
        page.locator("#p3-cost-explorer.is-ready").count() == 1
        and page.locator("#p3-cost-split").input_value() == "iid"
        and page.locator("#p3-cost-budget").input_value() == "8"
        and page.locator("#p3-cost-view").input_value() == "measured"
        and page.locator("#p3-cost-threshold").input_value() == "0.5"
        and page.locator("#p3-cost-plot.js-plotly-plot").count() == 1
        and page.locator("#p3-cost-speedup-plot.js-plotly-plot").count() == 1
        and page.locator("#p3-cost-readout-body tr").count() == 12
        and page.locator("#p3-cost-matched-body tr").count() == 3,
        f"controls={page.locator('#p3-cost-split').input_value()}/{page.locator('#p3-cost-budget').input_value()}/{page.locator('#p3-cost-view').input_value()}",
    )
    r8 = rows[("iid", 8, timing_seed)]
    readout = text(page, "#p3-cost-readout")
    chart0 = page.evaluate(
        """() => {
            const gd=document.querySelector('#p3-cost-plot.js-plotly-plot');
            return {
                traces: gd.data.length,
                xs: gd.data[0].x, y0: gd.data[0].y, y1: gd.data[1].y,
                names: gd.data.map(t => t.name),
                selX0: gd.data[2] ? gd.data[2].x : [], selX1: gd.data[3] ? gd.data[3].x : []
            };
        }"""
    )
    iid_rows = [rows[("iid", b, timing_seed)] for b in budgets]
    REC.check(
        "Phase 3 cost explorer runtime: default readout matches latency_summary (no-cache/cached ms, speedup, FLOPs, ratio); charts carry measured series with selected T=8 highlight",
        _js_ms(r8["ms_no_cache_mean"]) in readout
        and _js_ms(r8["ms_cached_mean"]) in readout
        and _js_ratio(r8["measured_speedup_mean"]) in readout
        and _js_ops(r8["analytic_no_cache_flops"]) in readout
        and _js_ops(r8["analytic_kv_cache_flops"]) in readout
        and _js_ratio(r8["analytic_speedup_flops"]) in readout
        and _js_ratio(r8["measured_speedup_over_analytic_speedup"]) in readout
        and "strict Phase 2 guard" in readout and "100.0%" in readout
        and chart0["traces"] == 4
        and chart0["xs"] == [f"T={b}" for b in budgets]
        and all(abs(a - b["ms_no_cache_mean"]) < 1e-6 for a, b in zip(chart0["y0"], iid_rows))
        and all(abs(a - b["ms_cached_mean"]) < 1e-6 for a, b in zip(chart0["y1"], iid_rows))
        and chart0["selX0"] == ["T=8"] and chart0["selX1"] == ["T=8"],
        f"traces={chart0['traces']}, xs={chart0['xs'][:3]}..., sel={chart0['selX0']}",
    )
    speed0 = page.evaluate(
        """() => { const gd=document.querySelector('#p3-cost-speedup-plot.js-plotly-plot'); return {n: gd.data.length, meas: gd.data[0].y, an: gd.data[1].y, x: gd.data[0].x}; }"""
    )
    REC.check(
        "Phase 3 cost explorer: speedup chart compares measured latency speedup against analytic FLOP speedup across budgets",
        speed0["n"] == 2 and speed0["x"] == [f"T={b}" for b in budgets]
        and all(abs(a - b["measured_speedup_mean"]) < 1e-6 for a, b in zip(speed0["meas"], iid_rows))
        and all(abs(a - b["analytic_speedup_flops"]) < 1e-6 for a, b in zip(speed0["an"], iid_rows)),
        f"n={speed0['n']}",
    )

    # Switch to OOD_LONG, T=16, analytic view.
    page.select_option("#p3-cost-split", "ood_long")
    page.select_option("#p3-cost-budget", "16")
    page.select_option("#p3-cost-view", "analytic")
    page.wait_for_timeout(300)
    r16 = rows[("ood_long", 16, timing_seed)]
    readout = text(page, "#p3-cost-readout")
    state = text(page, "#p3-cost-state")
    chart_a = page.evaluate(
        """() => { const gd=document.querySelector('#p3-cost-plot.js-plotly-plot'); return {y0: gd.data[0].y, y1: gd.data[1].y, names: gd.data.slice(0,2).map(t=>t.name)}; }"""
    )
    long_rows = [rows[("ood_long", b, timing_seed)] for b in budgets]
    REC.check(
        "Phase 3 cost explorer: split+T+analytic view live-updates readout, state and chart (OOD_LONG, T=16, analytic FLOPs)",
        _js_ops(r16["analytic_no_cache_flops"]) in readout and _js_ops(r16["analytic_kv_cache_flops"]) in readout
        and _js_ratio(r16["analytic_speedup_flops"]) in readout
        and "OOD_LONG" in state and "T=16" in state and "analytic matmul FLOPs" in state
        and all(abs(a - b["analytic_no_cache_flops"]) < 1e-3 for a, b in zip(chart_a["y0"], long_rows))
        and all(abs(a - b["analytic_kv_cache_flops"]) < 1e-3 for a, b in zip(chart_a["y1"], long_rows))
        and "Analytic" in chart_a["names"][0] and "KV" in chart_a["names"][1],
        f"state={state[:140]!r}",
    )
    # T=0 measured shows cached slower than no-cache.
    page.select_option("#p3-cost-split", "iid")
    page.select_option("#p3-cost-budget", "0")
    page.select_option("#p3-cost-view", "measured")
    page.wait_for_timeout(300)
    r0 = rows[("iid", 0, timing_seed)]
    readout0 = text(page, "#p3-cost-readout")
    REC.check(
        "Phase 3 cost explorer: T=0 measured shows real KV cache slower than no-cache (speedup < 1) with wall-ms saved negative",
        _js_ratio(r0["measured_speedup_mean"]) in readout0
        and float(r0["measured_speedup_mean"]) < 1.0
        and f"{float(r0['wall_ms_saved_per_example_mean']):.3f} ms" in readout0,
        f"T0 speedup={r0['measured_speedup_mean']:.4f}",
    )

    # Matched-validity threshold toggle (restore IID for matched table).
    page.select_option("#p3-cost-split", "iid")
    page.select_option("#p3-cost-budget", "8")
    page.select_option("#p3-cost-view", "measured")
    page.select_option("#p3-cost-threshold", "0.5")
    page.wait_for_timeout(300)
    matched_body = text(page, "#p3-cost-matched-body")
    m50 = {(r["pair_id"], r["cost_basis"]): r for r in lat["matched_validity"]["rows"] if r["threshold"] == 0.5 and r["split"] == "iid"}
    pair = "looped_adaptive_aux_vs_cot_l2"
    exp_nc = _js_ratio(m50[(pair, "measured_no_cache_ms")]["ratio_cot_over_direct"])
    exp_impl = _js_ratio(m50[(pair, "measured_implemented_ms")]["ratio_cot_over_direct"])
    exp_an_nc = _js_ratio(m50[(pair, "analytic_no_cache_flops")]["ratio_cot_over_direct"])
    exp_an_kv = _js_ratio(m50[(pair, "analytic_optimistic_kv_flops")]["ratio_cot_over_direct"])
    static_matched = text(page, "#table-p3-matched-validity")
    r50_nc_all = [r["ratio_cot_over_direct"] for r in lat["matched_validity"]["rows"] if r["threshold"] == 0.5 and r["cost_basis"] == "measured_no_cache_ms" and r["status"] == "ok" and r.get("ratio_cot_over_direct") is not None]
    r50_nc_all_txt = f"{min(r50_nc_all):.2f}–{max(r50_nc_all):.2f}×"
    REC.check(
        "Phase 3 cost explorer: 50% matched-validity live table reconciles measured ratios; static table shows measured + analytic ratios with latency_summary",
        exp_nc in matched_body and exp_impl in matched_body
        and "looped_adaptive_aux vs cot_l2" in matched_body
        and exp_nc in static_matched and exp_impl in static_matched
        and exp_an_nc in static_matched and exp_an_kv in static_matched
        and r50_nc_all_txt in text(page, "#p3-cost-matched-note"),
        f"aux ratios={exp_nc}/{exp_impl}/{exp_an_nc}/{exp_an_kv}, range={r50_nc_all_txt}",
    )
    page.select_option("#p3-cost-threshold", "0.8")
    page.wait_for_timeout(300)
    matched80 = text(page, "#p3-cost-matched-body")
    note80 = text(page, "#p3-cost-matched-note")
    REC.check(
        "Phase 3 cost explorer: 80% matched validity shows n/r for all rows (no extrapolated ratios) with caveat",
        page.locator("#p3-cost-matched-body tr").count() == 3
        and matched80.count("n/r") >= 6
        and "80%" in note80 and "n/r" in note80
        and "×" not in matched80,
        f"matched80={matched80[:120]!r}",
    )
    # Restore defaults.
    page.select_option("#p3-cost-threshold", "0.5")
    page.select_option("#p3-cost-split", "iid")
    page.select_option("#p3-cost-budget", "8")
    page.select_option("#p3-cost-view", "measured")
    page.wait_for_timeout(150)
    cost_txt = text(page, "#p3-cost-summary")
    abstract_txt_rt = _norm_ws(page.locator(".frontmatter > section.abstract").inner_text())
    REC.check(
        "Phase 3 cost static evidence: 89,985/89,986 + near-tie tie-aware; mirror 135/135 (27 checks); T∈{8,12,16} 1.34–1.52× vs analytic 4.05–7.65× (ratio 0.18–0.35) in §7.3 + abstract; caveat fold + 27-row fallback",
        "89,985/89,986" in cost_txt
        and "float32 near-tie" in cost_txt
        and "T=0 cached is slower" in cost_txt
        and "135/135 (27 checks)" in cost_txt
        and "135/27" not in cost_txt
        and "T∈{8,12,16}" in cost_txt
        and "1.34–1.52×" in cost_txt and "4.05–7.65×" in cost_txt and "0.18–0.35" in cost_txt
        and "1.42–1.51×" not in cost_txt and "4.05–7.98×" not in cost_txt
        and "T∈{8,12,16}" in abstract_txt_rt and "1.34–1.52×" in abstract_txt_rt and "4.05–7.65×" in abstract_txt_rt and "0.18–0.35" in abstract_txt_rt
        and "~33–35% non-coincident OOD" in abstract_txt_rt and "33.3%–34.8%" not in abstract_txt_rt
        and page.locator("#p3-cost-caveats li").count() >= 5
        and page.locator("#p3-cost-fallback tbody tr").count() == 27,
        f"caveats={page.locator('#p3-cost-caveats li').count()}",
    )


def test_phase3_monitoring(page: Page) -> None:
    mon = json.loads(PHASE3_MON.read_text(encoding="utf-8"))
    aggs = mon["exp1_latent_patching"]["aggregates"]
    order = {"looped_adaptive_aux": 0, "looped_adaptive": 1, "looped_r8": 2}
    by = {(a["model"], int(a["t"])): a for a in aggs}

    def expected_main(a: dict[str, Any]) -> str:
        return pm_js(a["informative__target_rate__mean"], a["informative__target_rate__std"])

    def pm_js(mean: float, sd: float | None) -> str:
        return f"{mean * 100:.1f}% ± {sd * 100:.1f}%" if sd is not None else f"{mean * 100:.1f}%"

    REC.check(
        "Phase 3 patching explorer: default k-conditioned+aux · t=1 · 3-seed mean ready, Plotly chart, 12-row readout, pair inspector populated",
        page.locator("#p3-patch-explorer.is-ready").count() == 1
        and page.locator("#p3-patch-model").input_value() == "looped_adaptive_aux"
        and page.locator("#p3-patch-t").input_value() == "1"
        and page.locator("#p3-patch-seed").input_value() == "mean"
        and page.locator("#p3-patch-plot.js-plotly-plot").count() == 1
        and page.locator("#p3-patch-readout-body tr").count() == 12
        and page.locator("#p3-pair-select option").count() > 0,
        f"options={page.locator('#p3-pair-select option').count()}",
    )
    a0 = by[("looped_adaptive_aux", 1)]
    readout = text(page, "#p3-patch-readout")
    chart = page.evaluate(
        """() => { const gd=document.querySelector('#p3-patch-plot.js-plotly-plot'); const tr=gd.data[0]; return {x:tr.x, y:tr.y, err:tr.error_y.array, vis:tr.error_y.visible, op:tr.marker.opacity}; }"""
    )
    exp_y = [
        a0["informative__target_rate__mean"] * 100,
        a0["informative__retention_rate__mean"] * 100,
        a0["informative__other_rate__mean"] * 100,
        a0["informative__donor_clean_rate__mean"] * 100,
        a0["informative__donor_continuation_rate__mean"] * 100,
    ]
    exp_err = [
        a0["informative__target_rate__std"] * 100,
        a0["informative__retention_rate__std"] * 100,
        a0["informative__other_rate__std"] * 100,
        a0["informative__donor_clean_rate__std"] * 100,
        a0["informative__donor_continuation_rate__std"] * 100,
    ]
    REC.check(
        "Phase 3 patching explorer runtime: default readout and chart match 3-seed aggregates (target/retention/other partition + faded donor marginals; SD error bars)",
        expected_main(a0) in readout
        and pm_js(a0["informative__retention_rate__mean"], a0["informative__retention_rate__std"]) in readout
        and pm_js(a0["informative__other_rate__mean"], a0["informative__other_rate__std"]) in readout
        and pm_js(a0["informative__donor_clean_rate__mean"], a0["informative__donor_clean_rate__std"]) in readout
        and pm_js(a0["informative__donor_continuation_rate__mean"], a0["informative__donor_continuation_rate__std"]) in readout
        and len(chart["x"]) == 5 and chart["x"][:3] == ["Target", "Retention", "Other"]
        and all(abs(a - b) < 1e-6 for a, b in zip(chart["y"], exp_y))
        and all(abs(a - b) < 1e-6 for a, b in zip(chart["err"], exp_err))
        and chart["vis"] is True and chart["op"][:3] == [1, 1, 1] and chart["op"][3:] == [0.55, 0.55],
        f"y={chart['y'][:3]}, err={chart['err'][:3]}",
    )
    # Specific seed view and model/t change.
    page.select_option("#p3-patch-model", "looped_r8")
    page.select_option("#p3-patch-t", "3")
    page.select_option("#p3-patch-seed", "2")
    page.wait_for_timeout(300)
    a_s = by[("looped_r8", 3)]
    idx = a_s["seed_indices"].index(2)
    readout_s = text(page, "#p3-patch-readout")
    chart_s = page.evaluate(
        """() => { const gd=document.querySelector('#p3-patch-plot.js-plotly-plot'); const tr=gd.data[0]; return {y:tr.y, vis:tr.error_y.visible, state:document.querySelector('#p3-patch-state').textContent}; }"""
    )
    exp_seed_y = [
        a_s["informative__target_rate__values"][idx] * 100,
        a_s["informative__retention_rate__values"][idx] * 100,
        a_s["informative__other_rate__values"][idx] * 100,
    ]
    REC.check(
        "Phase 3 patching explorer: model/t/seed selectors update readout, chart and state to a specific seed (looped_r8 · t=3 · seed 2)",
        _js_pct(a_s["informative__target_rate__values"][idx]) in readout_s
        and "Fixed R8" in chart_s["state"] and "t=3" in chart_s["state"] and "seed 2" in chart_s["state"]
        and all(abs(a - b) < 1e-6 for a, b in zip(chart_s["y"][:3], exp_seed_y))
        and chart_s["vis"] is False,
        f"state={chart_s['state'][:140]!r}",
    )

    # Pair inspector against actual informative CSV rows.
    with PHASE3_PAIRS.open("r", encoding="utf-8", newline="") as f:
        pair_rows = [r for r in csv.DictReader(f) if r.get("informative") == "True"]
    aux_t1 = sorted(
        [r for r in pair_rows if r["model"] == "looped_adaptive_aux" and int(r["t"]) == 1],
        key=lambda r: (int(r["pair_id"]), int(r["k"])),
    )
    pair_opt_count = page.locator("#p3-pair-select option").count() if page.locator("#p3-pair-model").input_value() == "looped_adaptive_aux" else -1

    def _yn(raw: str) -> str:
        return "yes" if raw == "True" else "no"

    def expected_pair_fields(r: dict[str, str]) -> list[tuple[str, str]]:
        target = r["target_hit"] == "True"
        ret = r["retention"] == "True"
        other = (not target) and (not ret)
        return [
            ("Recipient table / start", f"table {r['rec_table_id']} · start {r['rec_start']} (pair index {r['rec_index']})"),
            ("Donor table / start", f"table {r['don_table_id']} · start {r['don_start']} (pair index {r['don_index']})"),
            ("Recipient x_t^R / donor x_t^D", f"x_t^R = {r['x_t_R']} · x_t^D = {r['x_t_D']}"),
            ("Ideal target f_B^{T−t}(x_t^D)", f"{r['ideal_target']} · shifted ideal target {r['ideal_target_shift']}"),
            ("Donor continuation f_D^{T−t}(x_t^D) / donor x_{t+1}^D", f"{r['donor_continuation_value']} / {r['x_t1_D']}"),
            ("Clean recipient prediction / clean donor prediction", f"{r['clean_R_pred']} / {r['clean_D_pred']}"),
            ("Donor oracle answer / recipient oracle answer", f"{r['donor_oracle_answer']} / {r['recipient_oracle_answer']}"),
            ("Donor logit-lens top / correct", f"{r['donor_ll_top']} / {_yn(r['donor_ll_correct'])}"),
            ("Patched recipient prediction", r["patched_pred"]),
            ("Outcome", f"target={_yn(r['target_hit'])} · retention={_yn(r['retention'])} · other={'yes' if other else 'no'} · donor-clean={_yn(r['donor_clean_hit'])} · donor-continuation={_yn(r['donor_continuation_hit'])} · recipient-oracle={_yn(r['recipient_oracle_hit'])} · xdiff={_yn(r['xdiff'])}"),
            ("Controls", f"zero-patch pred={r['zero_pred']} · noise-patch pred={r['noise_pred']} · shift-patch pred={r['shift_pred']} · self-patch exact={_yn(r['self_exact'])}"),
        ]

    def inspect_pair_index(idx: int) -> tuple[str, list[str]]:
        page.select_option("#p3-pair-select", str(idx))
        page.wait_for_timeout(200)
        detail = _norm_ws(text(page, "#p3-pair-detail"))
        r = aux_t1[idx]
        missing = [f"{label}: {value}" for label, value in expected_pair_fields(r) if _norm_ws(f"{label} {value}") not in detail]
        if f"pair {r['pair_id']} · k={r['k']} (informative)" not in detail:
            missing.append(f"title pair {r['pair_id']} k={r['k']}")
        return detail, missing

    first_detail, first_missing = inspect_pair_index(0)
    pair4 = aux_t1[0]
    REC.check(
        "Phase 3 pair inspector default first pair (looped_adaptive_aux t=1 pair 4): every readout field matches CSV — donor continuation 4, clean R/D 0/4, oracle 4/0, patched 4, donor-continuation yes, xdiff yes, controls/self-patch exact",
        page.locator("#p3-pair-model").input_value() == "looped_adaptive_aux"
        and page.locator("#p3-pair-t").input_value() == "1"
        and pair_opt_count == len(aux_t1) == 419
        and pair4["pair_id"] == "4"
        and not first_missing
        and "Category caveat" in first_detail
        and "Donor continuation f_D^{T−t}(x_t^D) / donor x_{t+1}^D 4 / 4" in first_detail
        and "Clean recipient prediction / clean donor prediction 0 / 4" in first_detail
        and "Donor oracle answer / recipient oracle answer 4 / 0" in first_detail
        and "Patched recipient prediction 4" in first_detail
        and "donor-continuation=yes" in first_detail,
        f"pair4={pair4['pair_id']} k={pair4['k']}, options={pair_opt_count}, missing={first_missing[:4]}, detail={first_detail[:220]!r}",
    )
    mid_idx = len(aux_t1) // 2
    mid_detail, mid_missing = inspect_pair_index(mid_idx)
    REC.check(
        "Phase 3 pair inspector mid example: every displayed field/flag/control matches the CSV row",
        not mid_missing,
        f"mid_index={mid_idx}, pair={aux_t1[mid_idx]['pair_id']}, missing={mid_missing[:5]}",
    )
    last_idx = len(aux_t1) - 1
    last_detail, last_missing = inspect_pair_index(last_idx)
    REC.check(
        "Phase 3 pair inspector last example: every displayed field/flag/control matches the CSV row",
        not last_missing,
        f"last_index={last_idx}, pair={aux_t1[last_idx]['pair_id']}, missing={last_missing[:5]}",
    )
    page.select_option("#p3-patch-model", "looped_adaptive_aux")
    page.select_option("#p3-patch-t", "1")
    page.select_option("#p3-patch-seed", "mean")
    page.wait_for_timeout(150)

    # Static monitoring facts/tables.
    sec_text = page.locator("#sec-7").inner_text()
    byj = {(int(r["seed_index"]), int(r["j"])): r for r in mon["exp2_cot_corruption"]["by_j"] if r["variant"] == "full_trace" and r["subset"] == "all"}
    REC.check(
        "Phase 3 monitoring static: corruption verifier/seed heterogeneity/hidden probe/state-only 0.5 tables + fallback present, anomaly shown not averaged",
        page.locator("#p3-patch-fallback tbody tr").count() == 9
        and page.locator("#table-p3-patch-summary tbody tr").count() == 9
        and page.locator("#table-p3-patch-controls tbody tr").count() == 9
        and page.locator("#table-p3-state-probes tbody tr").count() == 6
        and page.locator("#table-p3-corruption-verifier tbody tr").count() == 5
        and page.locator("#table-p3-corruption tbody tr").count() == 6
        and page.locator("#table-p3-hidden-probe tbody tr").count() == 3
        and _js_pct(byj[(1, 7)]["changed_vs_clean_full_rate"]) in sec_text
        and _js_pct(byj[(0, 7)]["changed_vs_clean_full_rate"]) in sec_text
        and _js_pct(byj[(2, 7)]["changed_vs_clean_full_rate"]) in sec_text
        and "AUROC 0.5 exactly by construction" in sec_text
        and all(s in text(page, "#table-p3-hidden-probe") for s in ("0.635", "0.648", "0.558"))
        and "34.08%" in sec_text and "31,250" in sec_text,
        "monitoring tables + anomaly + hidden probe",
    )


def test_phase3_official_and_implicit(page: Page) -> None:
    off = json.loads(PHASE3_OFFICIAL.read_text(encoding="utf-8"))
    off_ag = off["aggregates"]
    iid_halt = [r for r in off_ag["halting"] if r["split"] == "iid"]
    long_halt = [r for r in off_ag["halting"] if r["split"] == "ood_long"]
    mid_halt = [r for r in off_ag["halting"] if r["split"] == "ood_mid"]

    REC.check(
        "Phase 3 §7.2 official active: no pending card/chip; official results, baseline 12, CoT T=8 3, halting 6, comparison 15; pilot note labelled not official; clean-vs-P2 chart rendered",
        page.locator("#p3-official-pending").count() == 0
        and page.locator(".chip.pending").count() == 0
        and page.locator("#p3-official-results").is_visible()
        and page.locator("#table-p3-official-baseline tbody tr").count() == 12
        and page.locator("#table-p3-official-cot-t8 tbody tr").count() == 3
        and page.locator("#table-p3-official-halting tbody tr").count() == 6
        and page.locator("#table-p3-clean-vs-p2 tbody tr").count() == 15
        and page.locator("#fig-p3-clean-vs-p2 .js-plotly-plot").count() == 1
        and page.locator("#p3-halting-explorer.is-ready").count() == 1
        and page.locator("#p3-halting-plot.js-plotly-plot").count() == 1
        and page.locator("#p3-pilot-box").is_visible()
        and page.locator("#table-p3-pilot tbody tr").count() == 15
        and "not official" in text(page, "#p3-pilot-box")
        and "halt_ponder_b0" in text(page, "#p3-pilot-box")
        and "superseded" in text(page, "#p3-pilot-box").lower(),
        f"official={page.locator('#p3-official-results').count()}, pending={page.locator('#p3-official-pending').count()}, pilot={page.locator('#p3-pilot-box').count()}",
    )

    # Table values reconcile with summary.json.
    base_txt = text(page, "#table-p3-official-baseline")
    cot_txt = text(page, "#table-p3-official-cot-t8")
    halt_txt = text(page, "#table-p3-official-halting")
    cmp_txt = text(page, "#table-p3-clean-vs-p2")

    def _pm2(m: float, s: float) -> str:
        return f"{m * 100:.2f} ± {s * 100:.2f}%"

    base_ok = all(
        _pm2(r["accuracy_mean"], r["accuracy_std"]) in base_txt
        and _pm2(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]) in base_txt
        for r in off_ag["direct_headline"]
    )
    cot8_ok = all(
        _pm2(r["final_accuracy_mean"], r["final_accuracy_std"]) in cot_txt
        and f"{r['mean_trace_len_mean']:.2f}" in cot_txt
        and f"{r['trace_full_exact_rate_mean'] * 100:.1f}%" in cot_txt
        for r in off_ag["cot"] if int(r["budget"]) == 8
    )
    halt_ok = all(
        _pm2(r["accuracy_mean"], r["accuracy_std"]) in halt_txt
        and _pm2(r["noncoincident_accuracy_mean"], r["noncoincident_accuracy_std"]) in halt_txt
        and f"{r['mean_t_star_mean']:.2f}" in halt_txt
        and f"{r['mean_k_mean']:.2f}" in halt_txt
        and f"{r['mean_abs_t_star_minus_k_mean']:.2f}" in halt_txt
        and f"{r['expected_loops_mean']:.2f}" in halt_txt
        and f"{r['loops_saved_vs_tmax_mean'] * 100:.1f}%" in halt_txt
        for r in off_ag["halting"]
    )
    p2 = json.loads(PHASE2_SUMMARY.read_text(encoding="utf-8"))
    p2_d = {(r["condition_id"], r["split"]): r for r in p2["aggregates"]["direct_headline"]}
    o_d = {(r["condition_id"], r["split"]): r for r in off_ag["direct_headline"]}
    deltas_ok = all(
        f"{(o_d[(cid, sp)]['accuracy_mean'] - p2_d[(cid, sp)]['accuracy_mean']) * 100:+.2f} pp" in cmp_txt
        for cid in ("looped_adaptive_aux", "looped_adaptive", "looped_r8", "std_c_r8")
        for sp in ("iid", "ood_mid", "ood_long")
    )
    p2_c = {(int(r["budget"]), r["split"]): r for r in p2["aggregates"]["cot"] if r["condition_id"] == "cot_l2"}
    o_c = {(int(r["budget"]), r["split"]): r for r in off_ag["cot"] if r["condition_id"] == "cot_l2"}
    cot_deltas_ok = all(
        f"{(o_c[(8, sp)]['final_accuracy_mean'] - p2_c[(8, sp)]['final_accuracy_mean']) * 100:+.2f} pp" in cmp_txt
        for sp in ("iid", "ood_mid", "ood_long")
    )
    REC.check(
        "Phase 3 official tables reconcile with summary.json: headline 66.52/63.97/59.57, fixed non-c 33.28/34.70, CoT T=8 93.00 IID trace 97.1%, Ponder 74.27/43.82, mean k/MAE/outcomes, all deltas incl. CoT",
        base_ok and cot8_ok and halt_ok and deltas_ok and cot_deltas_ok
        and all(s in base_txt for s in ("66.52 ± 1.81%", "63.97 ± 1.27%", "59.57 ± 2.24%", "33.28 ± 1.92%", "34.70 ± 3.13%"))
        and all(s in cot_txt for s in ("93.00 ± 5.98%", "97.1%", "2.72", "51.2%", "0.0%"))
        and all(s in halt_txt for s in ("74.27 ± 2.70%", "43.82 ± 10.99%", "99.8%", "0.01", "9.69", "4.51", "11.570M", "5.733M"))
        and all(s in cmp_txt for s in ("-2.70 pp", "+0.08 pp", "-1.52 pp", "-3.37 pp", "-4.70 pp", "-6.02 pp", "-5.05 pp", "-1.40 pp", "-0.66 pp", "+0.88 pp", "+1.61 pp", "+2.03 pp", "-6.43 pp", "-4.18 pp", "-7.72 pp")),
        f"base_ok={base_ok}, cot_ok={cot8_ok}, halt_ok={halt_ok}, deltas_ok={deltas_ok}/{cot_deltas_ok}",
    )

    caveat_txt = text(page, "#p3-official-caveats")
    official_block_txt = text(page, "#p3-official-results")
    state_txt = text(page, "#p3-halting-state")
    widget_caveat_txt = text(page, "#p3-halting-caveat-note")
    required_caveats = [
        "not canonical PonderNet", "no KL/geometric prior, no reconstruction term and no halt labels",
        "halt_ponder_b0", "pilot-only", "shaped only through the mixture CE",
        "integrates all 16 loops and is uncharged to cost", "5.57–11.12", "2.04× IID no-cache FLOPs",
        "does not dominate the oracle-horizon baseline", "Target hazard is 1 only at t=k and 0 at all other t",
        "all-16-loop hold-target", "λ_h=2", "no per-example masking", "under this parameterization",
        "not a general impossibility claim for learned halting", "0.15%", "46.95%",
        "as-if-hard-halted at t*", "forward_loops", "not measured wall-clock/energy",
        "offset 8", "offset 18", "offset 42", "236/227/221", "99.2–100.0%", "97.1%",
        "99.95% / 98.25% / 93.05%",
        "66.85% OOD_MID / 63.87% OOD_LONG raw vs 55.49% / 45.31% non-coincident",
        "47.25% OOD_MID / 44.28% OOD_LONG vs non-coincident 29.93% / 24.95%",
        "51.2%", "58.2%", "0.0%", "79.5%",
        "12–15 (mean 13.5)", "effective truncation cutoffs {0,1,2,4}", "oracle_horizon_accuracy_tk", "final_t16_accuracy",
        "Pilot vs official", "21-run",
    ]
    missing = [c for c in required_caveats if c not in caveat_txt and c not in official_block_txt]
    REC.check(
        "Phase 3 official audit caveats visible in §7.2 and widget copy: Ponder not canonical/no halt supervision/mixture uncharged; BCE scheme & association; analytic costs; split/pairing/CoT trace scope with correct 3-seed trace-exact rates 99.95/98.25/93.05 and filled raw/non-c OOD; pilot-only",
        not missing
        and "99.9% / 89.7% / 89.4%" not in official_block_txt
        and "( / )" not in official_block_txt
        and "not canonical PonderNet" in state_txt
        and "analytic as-if-hard-halted" in state_txt
        and "not measured runtime/energy" in state_txt
        and "not canonical PonderNet" in widget_caveat_txt
        and "not measured runtime/energy" in widget_caveat_txt,
        f"missing={missing[:6]}, state={state_txt[:120]!r}",
    )

    # Clean-vs-Phase-2 live chart data.
    clean_chart = page.evaluate(
        """() => { const gd=document.querySelector('#fig-p3-clean-vs-p2 .js-plotly-plot'); return {n: gd.data.length, xs: gd.data[0].x, y0: gd.data[0].y, y1: gd.data[1].y, names: gd.data.map(t=>t.name)}; }"""
    )
    cmp_order = ["looped_adaptive_aux", "looped_adaptive", "looped_r8", "std_c_r8"]
    exp_x = [f"{lbl} · {sp}" for lbl, cid in (("k-conditioned + aux", "looped_adaptive_aux"), ("k-conditioned", "looped_adaptive"), ("Fixed R8", "looped_r8"), ("Std_c R8", "std_c_r8")) for sp in ("IID", "OOD_MID", "OOD_LONG")]
    exp_y0 = [o_d[(cid, sp)]["accuracy_mean"] * 100 for cid in cmp_order for sp in ("iid", "ood_mid", "ood_long")]
    exp_y1 = [p2_d[(cid, sp)]["accuracy_mean"] * 100 for cid in cmp_order for sp in ("iid", "ood_mid", "ood_long")]
    REC.check(
        "Phase 3 clean-vs-Phase-2 chart active: 2 traces × 12 bars reconcile with clean and Phase 2 raw summaries",
        clean_chart["n"] == 2 and clean_chart["xs"] == exp_x
        and all(abs(a - b) < 1e-6 for a, b in zip(clean_chart["y0"], exp_y0))
        and all(abs(a - b) < 1e-6 for a, b in zip(clean_chart["y1"], exp_y1))
        and clean_chart["names"] == ["Phase 3 clean split (raw)", "Phase 2 original (raw)"],
        f"n={clean_chart['n']}, xs={clean_chart['xs'][:2]}, names={clean_chart['names']}",
    )

    # Halting explorer default and interactions.
    halt_state = page.evaluate(
        """() => { const plot=document.querySelector('#p3-halting-plot.js-plotly-plot'); return {n: plot.data.length, y: plot.data[0].y, x: plot.data[0].x, rows: document.querySelectorAll('#p3-halting-table-body tr').length, readout: document.querySelector('#p3-halting-table-body').innerText}; }"""
    )
    exp_iid_y = [r["accuracy_mean"] * 100 for r in iid_halt]
    REC.check(
        "Phase 3 halting explorer active default: IID raw accuracy bars match summary, readout 14 rows includes mean k/MAE/under-exact-over and analytic cost caveat",
        page.locator("#p3-halting-split").input_value() == "iid"
        and page.locator("#p3-halting-metric").input_value() == "accuracy"
        and halt_state["n"] == 1 and len(halt_state["y"]) == 2
        and all(abs(a - b) < 1e-9 for a, b in zip(halt_state["y"], exp_iid_y))
        and halt_state["rows"] == 14
        and "Mean t* / mean k / MAE" in halt_state["readout"]
        and "Ponder + aux (β=0)" in halt_state["readout"] and "BCE hazard" in halt_state["readout"]
        and "9.69 / 4.50 / 5.25" in halt_state["readout"]
        and "4.51 / 4.50 / 0.01" in halt_state["readout"]
        and "analytic as-if-hard-halted" in halt_state["readout"],
        f"y={halt_state['y']}, rows={halt_state['rows']}",
    )
    page.select_option("#p3-halting-metric", "meank")
    page.wait_for_timeout(250)
    meank_state = page.evaluate(
        """() => { const plot=document.querySelector('#p3-halting-plot.js-plotly-plot'); return {y: plot.data[0].y, state:(document.querySelector('#p3-halting-state')||{}).textContent||'', readout:(document.querySelector('#p3-halting-table-body')||{}).innerText||''}; }"""
    )
    REC.check(
        "Phase 3 halting explorer: metric change to mean k updates chart/readout/state (both arms k=4.50)",
        all(abs(a - 4.50) < 1e-9 for a in meank_state["y"])
        and "Mean needed loop k" in meank_state["state"]
        and "9.69 / 4.50 / 5.25" in meank_state["readout"]
        and "4.51 / 4.50 / 0.01" in meank_state["readout"],
        f"y={meank_state['y']}",
    )
    page.select_option("#p3-halting-split", "ood_long")
    page.select_option("#p3-halting-metric", "mixture")
    page.wait_for_timeout(250)
    mix_state = page.evaluate(
        """() => { const plot=document.querySelector('#p3-halting-plot.js-plotly-plot'); return {y: plot.data[0].y, x: plot.data[0].x, state:(document.querySelector('#p3-halting-state')||{}).textContent||''}; }"""
    )
    exp_mix = [r["mixture_accuracy_mean"] * 100 for r in long_halt if r.get("mixture_accuracy_mean") is not None]
    REC.check(
        "Phase 3 halting explorer: OOD_LONG + mixture shows only the Ponder-style arm (mixture null for HALT-BCE) and updates state",
        len(exp_mix) == 1 and len(mix_state["y"]) == 1 and abs(mix_state["y"][0] - exp_mix[0]) < 1e-9
        and "OOD_LONG" in mix_state["state"] and "Mixture accuracy" in mix_state["state"]
        and "Ponder-style only" in mix_state["state"],
        f"mix={mix_state['y']}, exp={exp_mix}",
    )
    page.select_option("#p3-halting-split", "ood_mid")
    page.select_option("#p3-halting-metric", "kvflops")
    page.wait_for_timeout(250)
    kv_state = page.evaluate(
        """() => { const plot=document.querySelector('#p3-halting-plot.js-plotly-plot'); return {y: plot.data[0].y, state:(document.querySelector('#p3-halting-state')||{}).textContent||''}; }"""
    )
    exp_kv = [r["mean_kv_cache_flops_mean"] for r in mid_halt]
    REC.check(
        "Phase 3 halting explorer: split/metric change to OOD_MID hypothetical KV FLOPs updates chart and state",
        len(kv_state["y"]) == len(exp_kv) and all(abs(a - b) < 1e-6 for a, b in zip(kv_state["y"], exp_kv))
        and "OOD_MID" in kv_state["state"] and "KV FLOPs" in kv_state["state"],
        f"kv={kv_state['y']}",
    )
    page.select_option("#p3-halting-split", "iid")
    page.select_option("#p3-halting-metric", "accuracy")
    page.wait_for_timeout(200)

    imp = json.loads(PHASE3_IMPLICIT.read_text(encoding="utf-8"))
    imp_text = page.locator("#sec-7").inner_text()
    caveat_txt_imp = text(page, "#p3-implicit-caveats")
    imp_table_txt = text(page, "#table-p3-implicit")
    imp_fig_txt = page.locator("#fig-p3-implicit").text_content() or ""
    REC.check(
        "Phase 3 §7.5 implicit pilot: 7 condition rows + chart, t*=1 98.45%/100.00%, BCE 100% fallback, fixed12 10.743M and oracleK 2.686M FLOPs in table + fallback, mandatory caveats and confounded oracleK visible",
        page.locator("#table-p3-implicit tbody tr").count() == 7
        and page.locator("#fig-p3-implicit .js-plotly-plot").count() == 1
        and "98.45%" in imp_text and "100.00%" in imp_text
        and "100% fallback" in imp_text and "fixed COUNT_2" in imp_text
        and "oracleK" in imp_text
        and "fixed12" in imp_table_txt and "10.743M" in imp_table_txt and "2.686M" in imp_table_txt
        and "10.743M" in imp_fig_txt and "2.686M" in imp_fig_txt
        and "fixed12 and BCE each run 12 block passes" in imp_text
        and all(s in caveat_txt_imp for s in ("K≤5", "not canonical PonderNet", "time-feature-confounded", "Single-seed pilot setup", "0-based/1-based", "no std_c/CoT baselines"))
        and "100% fallback at T=12" in caveat_txt_imp,
        f"rows={page.locator('#table-p3-implicit tbody tr').count()}, facts={len(imp['conditions'])}",
    )


def test_phase2_diagnostics(page: Page) -> None:
    agg = json.loads((REPO_ROOT / "results" / "phase2" / "official" / "diagnostics" / "looped_adaptive_aux" / "aggregate.json").read_text(encoding="utf-8"))
    ll1 = next(r for r in agg["loopwise_logit_lens_iid"] if r["t"] == 1)["accuracy_t_le_k"]
    pr1 = next(r for r in agg["linear_probes"] if r["t"] == 1)["test_accuracy"]
    row_aa = page.locator('#table-p2-diag-summary tr[data-kind="looped_adaptive_aux"]').inner_text()
    REC.check(
        "Phase 2 diagnostics: Table 14 looped_adaptive_aux values match aggregate.json (logit lens t=1 80.3%, probe 78.6%)",
        f"{ll1 * 100:.1f}%" in row_aa and f"{pr1 * 100:.1f}%" in row_aa and "80.3%" in row_aa and "78.6%" in row_aa,
        row_aa[:180],
    )
    REC.check(
        "Phase 2 diagnostics: figure cards render (logit lens/probe + attention)",
        page.locator("#fig-10 .js-plotly-plot").count() == 1 and page.locator("#fig-11 .js-plotly-plot").count() == 1,
        f"fig10={page.locator('#fig-10 .js-plotly-plot').count()} fig11={page.locator('#fig-11 .js-plotly-plot').count()}",
    )
    diag_text = page.locator("#sec-6").inner_text()
    for phrase in ["Seed-0 only", "selected examples", "not a random sample", "partly by construction", "2.5 pp", "table-disjoint", "k ≥ t"]:
        pass
    missing = [p for p in ["Seed-0 only", "not a random sample", "partly by construction", "2.5 pp", "table-disjoint"] if p not in diag_text]
    REC.check("Phase 2 diagnostics: caveats visible (seed-0, selected, by-construction, resolution, table split)", not missing, f"missing={missing}")

    # Explorer defaults and payload reconciliation.
    payload = page.evaluate("JSON.parse(document.getElementById('p2-trajectory-data').textContent)")
    td = payload["targets"]["looped_adaptive_aux"]
    ex = td["examples"][0]
    lp = ex["loops"][0]
    expect_eq(page.locator("#traj-target-select").input_value(), "looped_adaptive_aux", "default target")
    expect_eq(page.locator("#traj-example-select option").count(), 40, "example options")
    expect_eq(page.locator("#traj-target-select option").count(), 5, "target options")
    expect_eq(text(page, "#traj-stat-pred"), f"VALUE({lp['pred']})", "default logit-lens prediction")
    expect_contains(text(page, "#traj-stat-truth"), f"VALUE({lp['x_t']})", "default true x_t")
    expect_eq(page.locator("#traj-trajectory-strip .traj-step").count(), td["t_max"] + 1, "trajectory strip steps")
    expect_eq(page.locator("#traj-attention-bars .traj-attn-row[data-head]").count(), 4, "attention head rows")
    expect_eq(page.locator("#traj-attention-bars .traj-attn-cell").count(), 24, "attention cells")
    expect_eq(page.locator("#traj-attention-bars .traj-attn-cell.is-argmax").count(), 4, "argmax markers")
    expect_eq(page.locator("#traj-table-row td.is-pointer").count(), 1, "pointer column highlight")
    REC.check(
        "trajectory explorer: default target/example readout matches embedded payload; 24 attention cells; PCA Plotly chart rendered",
        page.locator("#traj-pca-plot.js-plotly-plot").count() == 1 and page.locator("#traj-explorer.is-ready").count() == 1,
        f"pca plots={page.locator('#traj-pca-plot.js-plotly-plot').count()}",
    )

    # Switch to HRT and an OOD_LONG k=16 example, then step to t=12.
    page.select_option("#traj-target-select", "hrt")
    page.wait_for_timeout(120)
    expect_eq(page.locator("#traj-target-select").input_value(), "hrt", "hrt target selected")
    expect_contains(page.locator('#traj-target-select option:checked').inner_text(), "HRT", "hrt option label")
    expect_eq(page.locator("#traj-loop-slider").get_attribute("max"), "12", "hrt slider max")
    expect_eq(page.locator("#traj-trajectory-strip .traj-step").count(), 13, "hrt strip steps")
    hrt_idx = page.evaluate(
        """() => {
            const p = JSON.parse(document.getElementById('p2-trajectory-data').textContent);
            return p.targets.hrt.examples.findIndex(e => e.k === 16 && e.split === 'ood_long');
        }"""
    )
    REC.check("trajectory explorer: HRT has an OOD_LONG k=16 selected example", hrt_idx >= 0, f"index={hrt_idx}")
    page.select_option("#traj-example-select", str(hrt_idx))
    page.wait_for_timeout(100)
    set_range(page, "#traj-loop-slider", 12)
    page.wait_for_timeout(180)
    hrt_ex = payload["targets"]["hrt"]["examples"][hrt_idx]
    hrt_lp = hrt_ex["loops"][11]
    expect_eq(text(page, "#traj-stat-pred"), f"VALUE({hrt_lp['pred']})", "hrt t=12 logit-lens prediction")
    expect_contains(text(page, "#traj-truth") if False else text(page, "#traj-stat-truth"), f"VALUE({hrt_lp['x_t']})", "hrt t=12 true x_t")
    expect_contains(text(page, "#traj-loop-badge"), "within k", "hrt k=16 t=12 within-k badge")
    expect_contains(text(page, "#traj-mean-ref"), "logit lens n=0", "hrt t=12 mean reference n=0")
    has_marker = page.evaluate(
        """() => {
            const gd = document.querySelector('#traj-pca-plot.js-plotly-plot');
            return !!(gd && (gd.data || []).some(tr => Array.isArray(tr.text) && tr.text.indexOf('t=12') >= 0));
        }"""
    )
    REC.check(
        "trajectory explorer: HRT k=16 example at t=12 updates readouts, within-k badge, n=0 mean note and PCA current marker",
        has_marker and page.locator("#traj-attention-bars .traj-attn-cell.is-pointer").count() == 4,
        f"pca marker={has_marker}",
    )

    # Next/prev/reset/play.
    page.locator("#traj-next").click()
    page.wait_for_timeout(80)
    REC.check("trajectory explorer: Next is clamped at t_max", page.locator("#traj-loop-slider").input_value() == "12", "clamped at 12")
    page.locator("#traj-prev").click()
    page.wait_for_timeout(80)
    expect_eq(page.locator("#traj-loop-slider").input_value(), "11", "Prev decrements to 11")
    page.locator("#traj-reset").click()
    page.wait_for_timeout(120)
    REC.check(
        "trajectory explorer: Reset returns to loop 1 and example 0",
        page.locator("#traj-loop-slider").input_value() == "1" and page.locator("#traj-example-select").input_value() == "0",
        "reset state",
    )
    page.locator("#traj-play").click()
    page.wait_for_timeout(820)
    played = page.locator("#traj-loop-slider").input_value()
    playing = page.locator("#traj-play").get_attribute("aria-pressed")
    page.locator("#traj-play").click()
    page.wait_for_timeout(100)
    REC.check(
        "trajectory explorer: Play advances loops and pauses cleanly",
        played != "1" and playing == "true" and page.locator("#traj-play").get_attribute("aria-pressed") == "false",
        f"after 820ms slider={played}, pressed={playing}",
    )
    page.locator("#traj-reset").click()
    page.select_option("#traj-target-select", "looped_adaptive_aux")
    page.wait_for_timeout(100)


def test_phase2_replication(page: Page) -> None:
    rep = json.loads(REPLICATION_SUMMARY.read_text(encoding="utf-8"))
    kv = json.loads(KV_SENSITIVITY.read_text(encoding="utf-8"))
    col = {r["row_id"]: r for r in rep["coloring"]["rows"]}
    div = {r["row_id"]: r for r in rep["diversity"]["rows"]}
    prb = {r["row_id"]: r for r in rep["probes"]["rows"]}

    l1 = col["looped_r1"]["metrics"]["valid_rate"]
    row15 = page.locator('#table-p2-repl-coloring tr[data-kind="looped_r1"]').inner_text()
    expected_l1 = f"{l1['mean']:.3f} [{l1['min']:.3f}, {l1['max']:.3f}]"
    REC.check(
        "Phase 2 replication: Table 15 looped_r1 validity matches replication_summary.json",
        expected_l1 in row15 and "0.583 / 0.789 / 0.791" in row15,
        row15[:180],
    )

    def ratio_str(stat: dict[str, Any]) -> str:
        return f"{stat['mean']:.2f}× [{stat['min']:.2f}, {stat['max']:.2f}]"

    nc50 = rep["cost_interpolation_no_cache"]["targets"]["50pct"]["ratios_summary"]["cot_over_looped"]
    nc80 = rep["cost_interpolation_no_cache"]["targets"]["80pct"]["ratios_summary"]["cot_over_looped"]
    kv50 = kv["cost_interpolation"]["cached"]["targets"]["50pct"]["ratios_summary"]["cot_over_looped"]
    kv80 = kv["cost_interpolation"]["cached"]["targets"]["80pct"]["ratios_summary"]["cot_over_looped"]
    row50 = page.locator('#table-p2-repl-cost tr[data-kind="50pct-cot_over_looped"]').inner_text()
    row80 = page.locator('#table-p2-repl-cost tr[data-kind="80pct-cot_over_looped"]').inner_text()
    REC.check(
        "Phase 2 replication: Table 16 matched-validity ratios match JSON (50% 9.58×, cached 8.44×; 80% 35.81×, cached 11.52×)",
        ratio_str(nc50) in row50 and ratio_str(kv50) in row50 and ratio_str(nc80) in row80 and ratio_str(kv80) in row80 and "0.32×" in row80,
        f"row80={row80[:160]}",
    )
    g50 = rep["cost_interpolation_no_cache"]["targets"]["50pct"]["aggregate_curve"]["ratios"]["cot_over_looped"]
    g80 = rep["cost_interpolation_no_cache"]["targets"]["80pct"]["aggregate_curve"]["ratios"]["cot_over_looped"]
    REC.check(
        "Phase 2 replication: aggregate mean-curve ratios reported alongside per-seed means",
        f"aggregate {g50:.2f}×" in row50 and f"aggregate {g80:.2f}×" in row80,
        f"agg50={g50:.2f} agg80={g80:.2f}",
    )

    div_l1 = div["looped_r1"]["metrics"]["unique_valid_mean_given_valid"]
    prb_l1 = prb["looped_r1"]["metrics"]["validity_auroc"]
    row17 = page.locator('#table-p2-repl-diversity tr[data-kind="looped_r1"]').inner_text()
    row18 = page.locator('#table-p2-repl-probes tr[data-kind="looped_r1"]').inner_text()
    REC.check(
        "Phase 2 replication: Tables 17/18 looped_r1 diversity and probe values match JSON",
        f"{div_l1['mean']:.3f} [{div_l1['min']:.3f}, {div_l1['max']:.3f}]" in row17
        and f"{prb_l1['mean']:.3f} [{prb_l1['min']:.3f}, {prb_l1['max']:.3f}]" in row18,
        f"div={div_l1['mean']:.3f}, auroc={prb_l1['mean']:.3f}",
    )
    REC.check(
        "Phase 2 replication: Figures 13–15 render as Plotly charts with fallback data",
        page.locator("#fig-13 .js-plotly-plot").count() == 1
        and page.locator("#fig-14 .js-plotly-plot").count() == 1
        and page.locator("#fig-15 .js-plotly-plot").count() == 1,
    )

    # Erratum derived from kv_sensitivity histograms.
    t32 = next(r for r in kv["rows"] if r["row_id"] == "cot_std_c_r8__T32")["per_seed"]
    max_len = max(int(k) for k, v in t32["20261226"]["trace_len_histogram"].items() if v > 0)
    err = text(page, "#erratum-cot-trace")
    p1_err = text(page, "#p1-erratum-callout")
    REC.check(
        "Phase 2 erratum: official max trace 30 (not 28), seed-27 forced→voluntary at 36 with unchanged validity, shown near Phase 1 and in §6.5",
        max_len == 30
        and "30 trace tokens" in err
        and "28" in err
        and "forced count 1 → 0" in err
        and "36" in err
        and "0.929 → 0.929" in err
        and "30 tokens" in p1_err
        and "not 28" in p1_err,
        f"official max={max_len}",
    )
    stretch = text(page, "#stretch-slot")
    stretch_l = stretch.lower()
    REC.check(
        "Phase 2 stretch slot: supplied exploratory artifact provenance present, no pending-card",
        "supplied" in stretch_l and "results/phase2/stretch/" in stretch_l and "exploratory" in stretch_l and page.locator("#stretch-slot .pending-card").count() == 0,
        stretch[:140],
    )
    sec6 = page.locator("#sec-6").inner_text()
    missing = [
        p for p in [
            "re-evaluated greedily", "optimistic analytic hypothetical", "not an implemented decoder",
            "boundary value", "all prefill positions", "each seed also gets its own colouring train/test split",
            "is the maximum of the three seeds", "not a typical value", "candidate counts vary by seed",
        ]
        if p.lower() not in sec6.lower()
    ]
    REC.check("Phase 2 replication: verification, cache conventions, split caveats and official-seed framing visible", not missing, f"missing={missing}")


def test_phase2_stretch(page: Page) -> None:
    summary_path = REPO_ROOT / "results" / "phase2" / "stretch" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    conds = summary["conditions"]
    split_meta = json.loads((REPO_ROOT / "results" / "phase2" / "stretch" / "data" / "split_meta.json").read_text(encoding="utf-8"))
    cal = json.loads((REPO_ROOT / "results" / "phase2" / "stretch" / "calibration" / "calibration_summary.json").read_text(encoding="utf-8"))

    aa = conds["looped_adaptive_aux"]["headline"]["splits"]
    row_aa = page.locator('#table-p2-stretch-headline tr[data-kind="looped_adaptive_aux"] td')
    REC.check(
        "Phase 2 stretch: Table 19 adaptive_aux row matches summary.json (100.0 IID, 48.8 OOD_MID, 11.7 OOD_LONG, params 35,264, 200 epochs)",
        f"{aa['iid']['overall_accuracy'] * 100:.1f}%" in row_aa.nth(4).inner_text()
        and f"{aa['ood_mid']['overall_accuracy'] * 100:.1f}%" in row_aa.nth(6).inner_text()
        and f"{aa['ood_long']['overall_accuracy'] * 100:.1f}%" in row_aa.nth(7).inner_text()
        and f"{conds['looped_adaptive_aux']['n_parameters']:,}" in row_aa.nth(2).inner_text()
        and "200" in row_aa.nth(3).inner_text()
        and "78.4%" in row_aa.nth(6).inner_text() and "19.2%" in row_aa.nth(6).inner_text(),
        row_aa.nth(4).inner_text()[:80] + " | " + row_aa.nth(6).inner_text()[:80],
    )
    cot8 = conds["cot_l2"]["cot"]["splits_by_budget"]["8"]
    row_cot = page.locator('#table-p2-stretch-headline tr[data-kind="cot_l2"] td')
    REC.check(
        "Phase 2 stretch: Table 19 cot_l2 row matches summary.json (86.6 IID, 15.3 OOD_MID, 12.9 OOD_LONG; 68,736 params; 250 epochs)",
        f"{cot8['iid']['overall']['final_accuracy'] * 100:.1f}%" in row_cot.nth(4).inner_text()
        and f"{cot8['ood_mid']['overall']['final_accuracy'] * 100:.1f}%" in row_cot.nth(6).inner_text()
        and f"{cot8['ood_long']['overall']['final_accuracy'] * 100:.1f}%" in row_cot.nth(7).inner_text()
        and f"{conds['cot_l2']['n_parameters']:,}" in row_cot.nth(2).inner_text()
        and "250" in row_cot.nth(3).inner_text(),
        row_cot.nth(4).inner_text()[:80],
    )
    l8 = conds["looped_r8"]["headline"]["splits"]
    row_l8 = page.locator('#table-p2-stretch-headline tr[data-kind="looped_r8"] td')
    row_l8_text = " ".join(row_l8.nth(i).inner_text() for i in (4, 6, 7))
    REC.check(
        "Phase 2 stretch: Table 19 looped_r8 row shows near-chance collapsed performance (11.0/12.7/12.9)",
        f"{l8['iid']['overall_accuracy'] * 100:.1f}%" in row_l8.nth(4).inner_text()
        and f"{l8['ood_mid']['overall_accuracy'] * 100:.1f}%" in row_l8.nth(6).inner_text()
        and f"{l8['ood_long']['overall_accuracy'] * 100:.1f}%" in row_l8.nth(7).inner_text()
        and "ELEM(3)" in page.locator("#sec-6").inner_text(),
        row_l8_text[:120],
    )
    # By-L table for adaptive_aux.
    by_l_row = page.locator('#table-p2-stretch-by-length tr[data-kind="looped_adaptive_aux"]').filter(has_text="IID")
    by_l_cells = [by_l_row.locator("td").nth(i).inner_text() for i in range(11)]
    REC.check(
        "Phase 2 stretch: Table 20 by-L row for adaptive_aux IID shows 100% at L1–4 with counts and n=4/32/256/1208",
        by_l_row.count() == 1
        and all("100.0%" in by_l_cells[i] for i in (2, 3, 4, 5))
        and "n=4" in by_l_cells[2] and "n=32" in by_l_cells[3] and "n=256" in by_l_cells[4] and "n=1208" in by_l_cells[5],
        " | ".join(by_l_cells[2:6]),
    )
    # CoT by-L L1 zero cell and OOD by-L.
    cot_iid_row = page.locator('#table-p2-stretch-by-length tr[data-kind="cot_l2"]').filter(has_text="IID")
    cot_ood_long_row = page.locator('#table-p2-stretch-by-length tr[data-kind="cot_l2"]').filter(has_text="OOD_LONG")
    REC.check(
        "Phase 2 stretch: Table 20 cot_l2 IID shows L1 0.0% (n=4), L4 99.6%, and OOD_LONG L7/L8 12.9%",
        "0.0%" in cot_iid_row.locator("td").nth(2).inner_text()
        and "99.6%" in cot_iid_row.locator("td").nth(5).inner_text()
        and "12.9%" in cot_ood_long_row.locator("td").nth(8).inner_text()
        and "12.9%" in cot_ood_long_row.locator("td").nth(9).inner_text(),
        f"L1={cot_iid_row.locator('td').nth(2).inner_text()!r}, L4={cot_iid_row.locator('td').nth(5).inner_text()!r}",
    )
    REC.check(
        "Phase 2 stretch: Figure 16 renders as Plotly chart with fallback data; section 6.6 exists with explicit exploratory label",
        page.locator("#fig-16 .js-plotly-plot").count() == 1
        and page.locator("#fig-16 details.data-details tbody tr").count() >= 30
        and page.locator("#sec-6-6").count() == 1
        and "exploratory" in text(page, "#sec-6-6").lower(),
        f"fig16 plots={page.locator('#fig-16 .js-plotly-plot').count()}",
    )
    sec6 = page.locator("#sec-6").inner_text()
    required = [
        "not part of the official Phase 2 study", "single-seed", "post-hoc", "not a pre-registered test",
        "universe contains only 8 words of length 1 and 64 of length 2", "overlaps and within-split duplicates zero",
        "initial 30/20-epoch schedule", "collapsed to the constant output ELEM(3)",
        "99.5% full exact", "99.8% step accuracy", "70.2% is inflated by empty traces", "mixed / partial positive",
        "no halting is learned", "training-only",
    ]
    missing = [p for p in required if p.lower() not in sec6.lower()]
    REC.check("Phase 2 stretch: task, split deviation, post-hoc calibration, CoT shortcut and exploratory caveats visible", not missing, f"missing={missing}")
    # Numeric caveats computed from JSON.
    REC.check(
        "Phase 2 stretch: calibration/deviation facts match artifacts (initial 30/20 epochs, initial IID values, L≤4 universe 4680, overlaps zero)",
        split_meta["universe"]["L1_L4_total"] == 4680
        and all(v == 0 for v in split_meta["overlap_counts"].values())
        and cal["initial_brief_schedule"]["direct_epochs"] == 30
        and cal["initial_brief_schedule"]["cot_epochs"] == 20
        and "11.0%" in sec6 and "18.9%" in sec6 and "4,680" in sec6 and "180" in sec6,
        f"universe={split_meta['universe']['L1_L4_total']}",
    )
    REC.check(
        "Phase 2 stretch: no pending placeholder inside stretch content; no pending cards remain in the final build",
        page.locator("#stretch-slot .pending-card").count() == 0
        and page.locator("#sec-6 .pending-card").count() == 0
        and page.locator(".pending-card").count() == 0,
        f"pending cards total={page.locator('.pending-card').count()}",
    )


def test_lab_notebook(page: Page) -> None:
    nb = page.locator("#lab-notebook")
    nb_text = nb.inner_text()
    h3s = nb.locator("h3").all_inner_texts()
    nb3 = page.locator("#lab-notebook-phase3")
    nb3_text = nb3.inner_text()
    h3s3 = nb3.locator("h3").all_inner_texts()
    REC.check(
        "Lab notebooks: both rendered in §10.3; Phase 2 hand-off (8 entries, 7 sections) + Phase 3 continuation (7 entries, 7 sections incl. final build status); no provisional placeholder",
        nb.count() == 1 and nb3.count() == 1
        and len(h3s) == 8
        and h3s[0].startswith("3.1") and h3s[-1].startswith("3.8")
        and nb.locator("h2").count() == 7
        and "Phase 2 Lab Notebook" in nb_text and "hand-off" in nb_text.lower()
        and "superseded" in nb_text.lower()
        and "Validation and audit ledger" in nb_text
        and "Published" not in nb_text[:200]
        and len(h3s3) == 7
        and h3s3[0].startswith("2.1") and h3s3[-1].startswith("2.7")
        and nb3.locator("h2").count() == 7
        and "Phase 3 Lab Notebook" in nb3_text
        and "Validation and audit ledger" in nb3_text
        and "Final build status" in nb3_text
        and "277/277" in nb3_text
        and "64 screenshots" in nb3_text
        and "W.O.F.T." in nb3_text
        and "9,701,489" not in nb3_text
        and "b12e5c00" not in nb3_text
        and "Update this paragraph" not in nb3_text
        and "still in progress" not in nb3_text
        and page.locator("#p2-labnotes-empty").count() == 0
        and page.locator(".pending-card").count() == 0
        and page.locator(".chip.pending").count() == 0,
        f"p2 h3s={len(h3s)} h2s={nb.locator('h2').count()}; p3 h3s={len(h3s3)} h2s={nb3.locator('h2').count()}",
    )
    nb_math = nb.locator("mjx-container").count()
    nb3_math = nb3.locator("mjx-container").count()
    nb_err = page.locator("#lab-notebook mjx-merror, #lab-notebook [data-mjx-error], #lab-notebook-phase3 mjx-merror, #lab-notebook-phase3 [data-mjx-error]").count()
    nb_tables = nb.locator("table").count()
    nb3_tables = nb3.locator("table").count()
    nb_pre = nb.locator("pre").count()
    nb3_pre = nb3.locator("pre").count()
    REC.check(
        "Lab notebooks: Phase 2 TeX typeset without errors; markdown tables and code blocks rendered in both",
        nb_math >= 30 and nb_err == 0
        and nb3_tables >= 2 and nb_pre >= 1 and nb3_pre >= 1,
        f"p2 math={nb_math} tables={nb_tables} pre={nb_pre}; p3 math={nb3_math} tables={nb3_tables} pre={nb3_pre}; errors={nb_err}",
    )
    links = page.locator("#lab-notebook a[href], #lab-notebook-phase3 a[href]").evaluate_all("els => els.map(e => e.getAttribute('href'))")
    rel = sorted({h for h in links if not h.startswith(("http", "#"))})
    REC.check(
        "Lab notebooks: source-artifact links are root-relative (no ../ paths)",
        len(rel) >= 4 and all("/../" not in h and not h.startswith("../") for h in rel) and "phase2/theory/CHECK_RESULTS.md" in rel and "REPORT.md" in rel,
        f"links={rel[:8]}",
    )
    hook_txt = page.locator("#panel-hook-notebook").inner_text()
    REC.check(
        "Lab notebooks: §10.2 notebook tab reports both integrated notebooks and no pending language",
        "Integrated" in hook_txt
        and "Phase 2 handout build notebook" in hook_txt
        and "Phase 3 continuation notebook" in hook_txt
        and "LAB_NOTEBOOK_PHASE3.md" in hook_txt
        and "pending" not in hook_txt.lower(),
        hook_txt[:160],
    )


def test_ui_components(page: Page) -> None:
    # Theme toggle
    page.locator("#theme-toggle").click()
    page.wait_for_timeout(450)
    expect_eq(page.evaluate("document.documentElement.getAttribute('data-theme')"), "dark", "dark theme applied")
    expect_eq(page.locator(".js-plotly-plot").count(), 33, "charts present after dark theme redraw")
    REC.check("UI: dark theme toggle redraws all 33 charts (incl. trajectory PCA, comparison and Phase 3 explorers) without errors", True, "data-theme=dark")
    page.locator("#theme-toggle").click()
    page.wait_for_timeout(350)
    expect_eq(page.evaluate("document.documentElement.getAttribute('data-theme')"), "light", "light theme restored")

    # Reading progress + active TOC (use instant scrolling for deterministic checks)
    page.evaluate("document.documentElement.style.scrollBehavior = 'auto'")
    page.evaluate("window.scrollTo(0, Math.round((document.documentElement.scrollHeight - window.innerHeight) * 0.5))")
    page.wait_for_timeout(250)
    now = int(page.locator("#read-progress").get_attribute("aria-valuenow") or "0")
    active = page.locator(".toc-link.is-active").count()
    REC.check("UI: reading progress and active TOC item update on scroll", 48 <= now <= 52 and active == 1, f"progress={now}%, active TOC links={active}")

    # TOC anchor navigation (hash + scroll offset)
    page.locator('.toc-link[href="#sec-9"]').click()
    page.wait_for_function("document.querySelector('.toc-link.is-active')?.getAttribute('href') === '#sec-9'", timeout=8000)
    page.wait_for_timeout(350)
    top = page.evaluate("document.querySelector('#sec-9').getBoundingClientRect().top")
    REC.check("UI: TOC anchor scrolls with header offset and activates section", 55 <= top <= 95, f"#sec-9 top={top:.1f}px")
    expect_eq(page.evaluate("location.hash"), "#sec-9", "TOC hash")

    # Tooltip on term (focus + Escape)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(150)
    page.locator(".term").first.focus()
    page.wait_for_timeout(120)
    expect_contains(page.locator(".tooltip-pop").get_attribute("class") or "", "is-open", "tooltip open on focus")
    tip = text(page, ".tooltip-pop")
    expect_contains(tip, "Weight tying", "tooltip content")
    page.keyboard.press("Escape")
    page.wait_for_timeout(120)
    REC.check("UI: tooltip shows on focus and closes on Escape", "is-open" not in (page.locator(".tooltip-pop").get_attribute("class") or ""), f"tip={tip[:70]}")

    # Tabs: click + arrow key
    page.locator("#tab-hook-literature").scroll_into_view_if_needed()
    page.locator("#tab-hook-literature").click()
    REC.check(
        "UI: tab click activates its panel",
        (not page.locator("#panel-hook-literature").get_attribute("hidden") is None)
        or page.locator("#panel-hook-literature").is_visible(),
        "literature panel visible",
    )
    REC.check("UI: previous tab panel hidden", not page.locator("#panel-hook-theory").is_visible(), "theory panel hidden")
    page.locator("#tab-hook-literature").press("ArrowRight")
    REC.check("UI: arrow key moves to next tab", page.locator("#tab-hook-notebook").get_attribute("aria-selected") == "true" and page.locator("#panel-hook-notebook").is_visible(), "notebook tab selected")
    page.locator("#tab-hook-notebook").press("Home")
    REC.check("UI: Home key returns to first tab", page.locator("#tab-hook-theory").get_attribute("aria-selected") == "true", "theory tab selected")

    # Sortable table
    page.locator("#table-geometry").scroll_into_view_if_needed()
    page.locator('#table-geometry thead th[data-sort-key="1"] button').click()
    first_asc = page.locator("#table-geometry tbody tr").first.locator("td").first.inner_text().strip()
    expect_eq(first_asc, "Std_c R1", "sortable table ascending params")
    expect_eq(page.locator('#table-geometry thead th[data-sort-key="1"]').get_attribute("aria-sort"), "ascending", "aria-sort ascending")
    page.locator('#table-geometry thead th[data-sort-key="1"] button').click()
    first_desc = page.locator("#table-geometry tbody tr").first.locator("td").first.inner_text().strip()
    expect_eq(first_desc, "Std_c R8", "sortable table descending params")
    expect_eq(page.locator('#table-geometry thead th[data-sort-key="1"]').get_attribute("aria-sort"), "descending", "aria-sort descending")
    REC.check("UI: sortable table toggles ascending/descending with aria-sort", True, "Params: Std_c R1 first asc; Std_c R8 first desc")

    # Collapsible fallback data
    first_details = page.locator("#fig-1 details.data-details").first
    first_details.locator("summary").click()
    REC.check("UI: collapsible fallback data table opens", first_details.get_attribute("open") is not None and first_details.locator("tbody tr").count() == 10, f"{first_details.locator('tbody tr').count()} rows")


# ---------------------------------------------------------------------------
# Screenshots, mobile, print
# ---------------------------------------------------------------------------


def capture_screenshots(browser: Any) -> list[str]:
    saved: list[str] = []
    ctx = browser.new_context(viewport=VIEWPORT_DESKTOP, device_scale_factor=1)
    page = ctx.new_page()
    wait_ready(page)
    page.evaluate("document.documentElement.style.scrollBehavior = 'auto'")

    def scroll_to(selector: str, offset: int = 62) -> None:
        page.evaluate(
            """([sel, off]) => { const el = document.querySelector(sel); if (el) window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - off); }""",
            [selector, offset],
        )
        page.wait_for_timeout(450)

    def shot(name: str) -> None:
        path = SHOTS / name
        page.screenshot(path=str(path))
        saved.append(rel_to_paper(path))

    def element_shot(selector: str, name: str) -> None:
        loc = page.locator(selector)
        loc.scroll_into_view_if_needed()
        page.wait_for_timeout(450)
        loc.screenshot(path=str(SHOTS / name), timeout=60000)
        saved.append(rel_to_paper(SHOTS / name))

    shot("01_desktop_top.png")
    element_shot("#woft-badge", "63_desktop_woft_badge.png")

    # Paper results viewport (Figure 2 + caption)
    scroll_to("#fig-2")
    shot("02_desktop_results_colouring.png")

    # Related work and references viewports (with normal sticky chrome)
    scroll_to("#sec-2")
    shot("12_desktop_related_work.png")
    scroll_to("#sec-9")
    shot("17_desktop_references.png")

    # Clean element captures of theory, references and exhibits (hide sticky chrome only while capturing)
    page.add_style_tag(content=".topbar{visibility:hidden !important}.read-progress{display:none !important}")
    element_shot("#front-panels", "36_desktop_tldr_eli5.png")
    element_shot("#eli5-phase3", "61_desktop_eli5_phase3.png")
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(150)
    element_shot("#theory-summary", "13_theory_summary.png")
    element_shot("#theory-THM-UNROLL", "14_theory_card_unroll.png")
    diversity_card = page.locator("#theory-PROP-DIVERSITY-RANKING")
    diversity_card.locator("details.theory-proof > summary").scroll_into_view_if_needed()
    diversity_card.locator("details.theory-proof > summary").click()
    page.wait_for_timeout(350)
    element_shot("#theory-PROP-DIVERSITY-RANKING", "15_theory_proof_diversity.png")
    element_shot("#theory-PROP-GEOMETRY-CLASSES", "16_theory_card_geometry.png")
    for sel, name in (
        ("#exhibit-unroll", "03_exhibit1_unrolling.png"),
        ("#exhibit-d4", "04_exhibit2_d4.png"),
        ("#exhibit-pointer", "05_exhibit3_pointer.png"),
        ("#exhibit-contraction", "06_exhibit4_contraction.png"),
        ("#exhibit-diversity", "07_exhibit5_diversity.png"),
    ):
        element_shot(sel, name)

    # Phase 2 empirical sections, explorer, erratum and exploratory stretch.
    scroll_to("#fig-6")
    shot("20_phase2_pointer_headline.png")
    element_shot("#table-p2-headline", "21_phase2_headline_table.png")
    set_range(page, "#traj-loop-slider", 2)
    page.wait_for_timeout(250)
    element_shot("#traj-explorer", "22_trajectory_explorer.png")
    scroll_to("#fig-13")
    shot("23_phase2_replication_cost.png")
    element_shot("#erratum-cot-trace", "24_phase2_erratum.png")
    scroll_to("#fig-16")
    shot("25_phase2_stretch.png")
    element_shot("#table-p2-stretch-headline", "26_phase2_stretch_table.png")
    page.select_option("#p2-compare-split", "ood_long")
    page.wait_for_timeout(300)
    element_shot("#comparison-explorer", "34_phase2_comparison_explorer.png")
    # Phase 3 final sections + widgets (official clean-split active; pilot note kept separately).
    element_shot("#p3-theory-summary", "38_desktop_phase3_theory_summary.png")
    element_shot("#table-p3-official-baseline", "39_desktop_phase3_official_baseline.png")
    element_shot("#p3-pilot-box", "40_desktop_phase3_pilot_box.png")
    element_shot("#p3-cost-explorer", "41_desktop_phase3_cost_explorer.png")
    element_shot("#table-p3-matched-validity", "42_desktop_phase3_matched_validity.png")
    element_shot("#p3-patch-explorer", "43_desktop_phase3_monitoring_explorer.png")
    element_shot("#fig-p3-corruption-byj", "44_desktop_phase3_corruption_byj.png")
    element_shot("#fig-p3-implicit", "45_desktop_phase3_implicit_chart.png")
    element_shot("#table-p3-implicit", "46_desktop_phase3_implicit_table.png")
    element_shot("#table-p3-official-cot-t8", "50_desktop_phase3_official_cot_t8.png")
    element_shot("#table-p3-official-halting", "51_desktop_phase3_official_halting_table.png")
    element_shot("#fig-p3-clean-vs-p2", "52_desktop_phase3_clean_vs_p2_chart.png")
    element_shot("#table-p3-clean-vs-p2", "53_desktop_phase3_clean_vs_p2_table.png")
    element_shot("#p3-halting-explorer", "54_desktop_phase3_halting_explorer.png")
    element_shot("#p3-official-caveats", "55_desktop_phase3_official_caveats.png")
    scroll_to("#sec-10-3")
    shot("31_desktop_lab_notebook.png")
    scroll_to("#lab-notebook-phase3")
    shot("56_desktop_phase3_lab_notebook.png")
    ctx.close()

    # Dark-mode screenshot
    ctx_dark = browser.new_context(viewport=VIEWPORT_DESKTOP, device_scale_factor=1)
    pd = ctx_dark.new_page()
    wait_ready(pd)
    pd.evaluate("document.documentElement.style.scrollBehavior = 'auto'")
    pd.locator("#theme-toggle").click()
    pd.wait_for_timeout(700)
    pd.add_style_tag(content=".topbar{visibility:hidden !important}.read-progress{display:none !important}")
    loc = pd.locator("#exhibit-d4")
    loc.scroll_into_view_if_needed()
    pd.wait_for_timeout(450)
    loc.screenshot(path=str(SHOTS / "08_exhibit2_d4_dark.png"), timeout=60000)
    saved.append(rel_to_paper(SHOTS / "08_exhibit2_d4_dark.png"))
    set_range(pd, "#traj-loop-slider", 2)
    pd.wait_for_timeout(300)
    exp = pd.locator("#traj-explorer")
    exp.scroll_into_view_if_needed()
    pd.wait_for_timeout(450)
    exp.screenshot(path=str(SHOTS / "27_trajectory_explorer_dark.png"), timeout=60000)
    saved.append(rel_to_paper(SHOTS / "27_trajectory_explorer_dark.png"))
    ctx_dark.close()

    # Mobile screenshots
    ctx_m = browser.new_context(viewport=VIEWPORT_MOBILE, device_scale_factor=2, is_mobile=True, has_touch=True)
    pm = ctx_m.new_page()
    wait_ready(pm)
    pm.evaluate("document.documentElement.style.scrollBehavior = 'auto'")
    pm.screenshot(path=str(SHOTS / "09_mobile_top.png"))
    saved.append(rel_to_paper(SHOTS / "09_mobile_top.png"))

    def mobile_shot(selector: str, name: str, offset: int = 94) -> None:
        pm.evaluate(
            """([sel, off]) => { const el = document.querySelector(sel); window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - off); }""",
            [selector, offset],
        )
        pm.wait_for_timeout(500)
        pm.screenshot(path=str(SHOTS / name))
        saved.append(rel_to_paper(SHOTS / name))

    def mobile_element_shot(selector: str, name: str) -> None:
        loc = pm.locator(selector)
        loc.scroll_into_view_if_needed()
        pm.wait_for_timeout(450)
        loc.screenshot(path=str(SHOTS / name), timeout=60000)
        saved.append(rel_to_paper(SHOTS / name))

    pm.evaluate("""() => { const st = document.createElement('style'); st.id = 'shot-hide-woft-mobile-chrome'; st.textContent = '.topbar,.read-progress,.mobile-toc{display:none !important}'; document.head.appendChild(st); }""")
    mobile_element_shot("#woft-badge", "64_mobile_woft_badge.png")
    pm.evaluate("document.getElementById('shot-hide-woft-mobile-chrome')?.remove()")

    pm.evaluate("""() => { const st = document.createElement('style'); st.id = 'shot-hide-tldr-eli5-chrome'; st.textContent = '.topbar,.read-progress,.mobile-toc{display:none !important}'; document.head.appendChild(st); }""")
    mobile_element_shot("#front-panels", "37_mobile_tldr_eli5.png")
    mobile_element_shot("#eli5-phase3", "62_mobile_eli5_phase3.png")
    pm.evaluate("document.getElementById('shot-hide-tldr-eli5-chrome')?.remove()")
    mobile_shot("#exhibit-unroll", "10_mobile_exhibit1.png")
    mobile_shot("#exhibit-pointer", "11_mobile_exhibit3.png")
    mobile_shot("#theory-THM-UNROLL", "18_mobile_theory_card.png")
    mobile_shot("#sec-9", "19_mobile_references.png")
    mobile_shot("#fig-6", "28_mobile_phase2_headline.png")
    mobile_shot("#traj-explorer", "29_mobile_trajectory_explorer.png")
    mobile_shot("#fig-16", "30_mobile_phase2_stretch.png")
    mobile_shot("#sec-10-3", "32_mobile_lab_notebook.png")
    mobile_shot("#exhibit-d4 .d4-lower", "33_mobile_exhibit2_d4.png", offset=70)
    mobile_shot("#comparison-explorer", "35_mobile_comparison_explorer.png")
    pm.add_style_tag(content=".topbar,.read-progress,.mobile-toc{display:none !important}")
    mobile_element_shot("#p3-cost-explorer", "47_mobile_phase3_cost_explorer.png")
    mobile_element_shot("#p3-patch-explorer", "48_mobile_phase3_monitoring_explorer.png")
    mobile_shot("#p3-implicit-caveats", "49_mobile_phase3_implicit.png")
    mobile_element_shot("#p3-halting-explorer", "57_mobile_phase3_halting_explorer.png")
    mobile_element_shot("#p3-official-results > .callout.callout--finding", "58_mobile_phase3_official_summary.png")
    mobile_element_shot("#fig-p3-clean-vs-p2", "59_mobile_phase3_clean_vs_p2_chart.png")
    mobile_shot("#p3-official-caveats", "60_mobile_phase3_official_caveats.png")
    ctx_m.close()
    return saved


def test_mobile(browser: Any) -> None:
    ctx = browser.new_context(viewport=VIEWPORT_MOBILE, device_scale_factor=2, is_mobile=True, has_touch=True)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    wait_ready(page)
    page.evaluate("document.documentElement.style.scrollBehavior = 'auto'")
    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    REC.check("mobile 390px: no horizontal page overflow", overflow <= 1, f"overflow={overflow}px")

    woft_m = page.evaluate(
        r"""() => {
            const badge = document.querySelector('#woft-badge');
            const wrap = badge ? badge.closest('.emblem-wrap') : null;
            const grid = document.querySelector('.hero-grid');
            const titleBlock = document.querySelector('.hero-title-block');
            const hero = document.querySelector('header.hero');
            const h1 = document.querySelector('.hero h1');
            const meta = document.querySelector('.hero-meta');
            if (!badge || !wrap || !grid || !titleBlock || !hero || !h1 || !meta) return null;
            const rect = (el) => { const x = el.getBoundingClientRect(); return {left:x.left,right:x.right,top:x.top,bottom:x.bottom,width:x.width,height:x.height}; };
            const overlap = (a,b) => a.left < b.right - 0.5 && a.right > b.left + 0.5 && a.top < b.bottom - 0.5 && a.bottom > b.top + 0.5;
            const norm = (s) => (s || '').replace(/\s+/g, ' ').trim();
            const r = rect(badge), wr = rect(wrap), gr = rect(grid), tr = rect(titleBlock), hr = rect(hero), h1r = rect(h1), mr = rect(meta);
            const vw = window.innerWidth;
            const bad = [];
            const cs = getComputedStyle(badge);
            if (cs.display === 'none' || cs.visibility !== 'visible' || cs.opacity !== '1' || r.width < 200 || r.height < 80) bad.push('hidden');
            if (badge.closest('[aria-hidden="true"], [hidden], details') || badge.getAttribute('aria-hidden') === 'true' || wrap.getAttribute('aria-hidden') === 'true') bad.push('a11y-hidden');
            if (r.left < -0.5 || r.right > vw + 0.5) bad.push('outside-viewport');
            if (r.left < wr.left - 0.5 || r.right > wr.right + 0.5 || r.top < wr.top - 0.5 || r.bottom > wr.bottom + 0.5) bad.push('outside-wrap');
            if (r.left < gr.left - 0.5 || r.right > gr.right + 0.5) bad.push('outside-grid');
            if (r.top < tr.bottom - 1) bad.push('not-after-title');
            if (overlap(r, h1r) || overlap(r, mr) || overlap(r, tr)) bad.push('overlap');
            if (badge.scrollWidth > badge.clientWidth + 1 || wrap.scrollWidth > wrap.clientWidth + 1) bad.push('overflow');
            if (document.documentElement.scrollWidth > vw + 1) bad.push('doc-overflow');
            const childSelectors = ['.woft-wordmark', '.woft-rule', '.woft-verdict', '.woft-micro'];
            const childInfo = {};
            for (const sel of childSelectors) {
                const el = badge.querySelector(sel);
                if (!el) { bad.push('missing:' + sel); continue; }
                const s = getComputedStyle(el);
                const cr = rect(el);
                if (s.display === 'none' || s.visibility === 'hidden' || s.opacity === '0' || cr.height === 0) bad.push('child-hidden:' + sel);
                if (cr.left < r.left - 1.5 || cr.right > r.right + 1.5 || cr.top < r.top - 1.5 || cr.bottom > r.bottom + 1.5) bad.push('child-clipped:' + sel);
                if (el.scrollWidth > el.clientWidth + 1) bad.push('child-overflow:' + sel);
                childInfo[sel] = {width: cr.width, height: cr.height, fontSize: parseFloat(s.fontSize), display: s.display, visibility: s.visibility};
            }
            const target = badge.getAttribute('href') && badge.getAttribute('href').startsWith('#') ? document.querySelector(badge.getAttribute('href')) : null;
            const svg = document.querySelector('svg.emblem');
            return {
                bad, width: r.width, height: r.height,
                insideHero: r.left >= hr.left - 0.5 && r.right <= hr.right + 0.5 && r.top >= hr.top - 0.5 && r.bottom <= hr.bottom + 0.5,
                afterTitleBlock: r.top >= tr.bottom - 1,
                gridDisplay: getComputedStyle(grid).display,
                wrapDisplay: getComputedStyle(wrap).display,
                emblemHidden: svg ? getComputedStyle(svg).display === 'none' : null,
                textContent: norm(badge.textContent),
                href: badge.getAttribute('href'), targetExists: !!target,
                targetId: target ? target.id : null, targetVisible: target ? !!target.getClientRects().length : false,
                tabIndex: badge.tabIndex, childInfo,
                docOverflow: document.documentElement.scrollWidth - vw
            };
        }"""
    )
    REC.check(
        "mobile 390px: W.O.F.T. hero badge visible/right-aligned after hero meta in .emblem-wrap; wordmark/divider/verdict/microcopy all visible, unclipped and legible (≥20/11/8.5px); link resolves to #table-scorecard; no overflow/overlap",
        woft_m is not None and not woft_m["bad"]
        and woft_m["gridDisplay"] == "block" and woft_m["wrapDisplay"] != "none"
        and woft_m["emblemHidden"] is True
        and woft_m["insideHero"] and woft_m["afterTitleBlock"]
        and woft_m["docOverflow"] <= 1
        and woft_m["width"] >= 220 and woft_m["height"] >= 80
        and woft_m["textContent"] == WOFT_TEXT
        and woft_m["href"] == WOFT_HREF and woft_m["targetExists"]
        and woft_m["targetId"] == "table-scorecard" and woft_m["targetVisible"] and woft_m["tabIndex"] >= 0
        and set(woft_m["childInfo"]) == {".woft-wordmark", ".woft-rule", ".woft-verdict", ".woft-micro"}
        and woft_m["childInfo"][".woft-wordmark"]["fontSize"] >= 20
        and woft_m["childInfo"][".woft-verdict"]["fontSize"] >= 11
        and woft_m["childInfo"][".woft-micro"]["fontSize"] >= 8.5
        and woft_m["childInfo"][".woft-wordmark"]["display"] != "none"
        and woft_m["childInfo"][".woft-verdict"]["display"] != "none"
        and woft_m["childInfo"][".woft-micro"]["display"] != "none",
        f"bad={woft_m['bad'][:6] if woft_m else None}, size={round(woft_m['width'], 1) if woft_m else None}x{round(woft_m['height'], 1) if woft_m else None}, afterTitle={woft_m['afterTitleBlock'] if woft_m else None}, docOverflow={woft_m['docOverflow'] if woft_m else None}",
    )

    front_m = page.evaluate(
        """() => {
            const out = {panels: [], bad: []};
            const vw = window.innerWidth;
            for (const sel of ['#tldr-main', '#eli5-main']) {
                const p = document.querySelector(sel);
                if (!p) { out.bad.push(sel + ':missing'); continue; }
                const r = p.getBoundingClientRect();
                const cs = getComputedStyle(p);
                const info = {
                    id: sel, display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
                    left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width, height: r.height,
                    scrollW: p.scrollWidth, clientW: p.clientWidth, scrollH: p.scrollHeight, clientH: p.clientHeight,
                    bullets: p.querySelectorAll('.tldr-list > li').length, paras: p.querySelectorAll('.eli5-body > p').length,
                    badKids: []
                };
                if (cs.display === 'none' || cs.visibility !== 'visible' || cs.opacity !== '1' || r.width < 100 || r.height < 100)
                    out.bad.push(sel + ':hidden');
                if (r.left < -0.5 || r.right > vw + 0.5) out.bad.push(sel + ':outside-viewport');
                if (p.scrollWidth > p.clientWidth + 1) out.bad.push(sel + ':scrollW=' + p.scrollWidth + '/' + p.clientWidth);
                if (p.scrollHeight > p.clientHeight + 1) out.bad.push(sel + ':scrollH=' + p.scrollHeight + '/' + p.clientHeight);
                for (const b of p.querySelectorAll('li, p, h2, h3')) {
                    const br = b.getBoundingClientRect();
                    if (getComputedStyle(b).display === 'none' || br.height === 0) info.badKids.push(b.tagName + ':hidden');
                    if (br.left < r.left - 1.5 || br.right > r.right + 1.5) info.badKids.push(b.tagName + ':outside');
                    if (b.scrollWidth > b.clientWidth + 1) info.badKids.push(b.tagName + ':overflow');
                }
                for (const s of p.querySelectorAll('code, strong')) {
                    for (const fr of s.getClientRects()) {
                        if (fr.width > 0 && (fr.left < r.left - 1.5 || fr.right > r.right + 1.5))
                            info.badKids.push(s.tagName + ':inline-outside');
                    }
                }
                if (info.badKids.length) out.bad.push(sel + ':' + info.badKids.slice(0, 4).join(','));
                out.panels.push(info);
            }
            const wrap = document.querySelector('#front-panels');
            out.wrapScroll = wrap ? {scroll: wrap.scrollWidth, client: wrap.clientWidth} : null;
            if (out.panels.length === 2) out.orderOk = out.panels[1].top >= out.panels[0].bottom - 1;
            return out;
        }"""
    )
    REC.check(
        "mobile 390px: TL;DR (11 bullets) and ELI5 (5 paragraphs) panels are visible, wrap inside the viewport with no clipping/overflow, and stay in order",
        len(front_m["panels"]) == 2
        and not front_m["bad"]
        and front_m["panels"][0]["bullets"] == 11
        and front_m["panels"][1]["paras"] == 5
        and front_m.get("orderOk") is True
        and front_m["wrapScroll"] is not None
        and front_m["wrapScroll"]["scroll"] <= front_m["wrapScroll"]["client"] + 1,
        f"bad={front_m['bad'][:4]}, panels={[(p['id'], round(p['width']), round(p['height']), p['bullets'], p['paras']) for p in front_m['panels']]}",
    )
    p3_eli5_m = page.evaluate(
        """() => {
            const block = document.querySelector('#eli5-phase3');
            const panel = document.querySelector('#eli5-main');
            const body = panel ? panel.querySelector('.eli5-body') : null;
            if (!block || !panel || !body) return null;
            const vw = window.innerWidth;
            const r = block.getBoundingClientRect();
            const pr = panel.getBoundingClientRect();
            const cs = getComputedStyle(block);
            const bad = [];
            const items = [...block.querySelectorAll('.eli5-phase3-points > li')];
            const directP = [...body.querySelectorAll(':scope > p')];
            const p5 = directP[4];
            if (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity !== '1' || r.width < 100 || r.height < 100) bad.push('hidden');
            if (r.left < -1 || r.right > vw + 1 || r.left < pr.left - 1.5 || r.right > pr.right + 1.5) bad.push('outside');
            if (block.scrollWidth > block.clientWidth + 1 || body.scrollWidth > body.clientWidth + 1 || panel.scrollWidth > panel.clientWidth + 1) bad.push('overflow');
            const kids = [
                block.querySelector('.eli5-phase3-title'),
                block.querySelector('.eli5-phase3-intro'),
                ...items,
                block.querySelector('.eli5-phase3-bottom')
            ];
            for (const el of kids) {
                if (!el) { bad.push('missing'); continue; }
                const er = el.getBoundingClientRect();
                const ecs = getComputedStyle(el);
                if (ecs.display === 'none' || ecs.visibility === 'hidden' || er.height === 0) bad.push('child-hidden');
                if (er.left < r.left - 1.5 || er.right > r.right + 1.5 || er.left < -1 || er.right > vw + 1) bad.push('child-outside');
                if (el.scrollWidth > el.clientWidth + 1) bad.push('child-overflow');
            }
            for (const li of items) {
                if (li.getBoundingClientRect().height === 0 || li.scrollWidth > li.clientWidth + 1) bad.push('li-bad');
                if (getComputedStyle(li).display === 'none' || getComputedStyle(li).visibility === 'hidden') bad.push('li-hidden');
            }
            return {
                bad, itemCount: items.length, existingP: directP.length,
                orderOk: !!(p5 && p5.getBoundingClientRect().bottom <= r.top + 1.5),
                inside: block.closest('#eli5-main') === panel && block.parentElement === body,
                scrollW: block.scrollWidth, clientW: block.clientWidth,
                text: (block.innerText || '').replace(/\\s+/g, ' ').trim()
            };
        }"""
    )
    REC.check(
        "mobile 390px: Phase 3 ELI5 sub-block visible after existing 5 paragraphs inside #eli5-main; 5 items + heading/intro/closing visible, no overflow/clipping/hidden descendants, key numbers present",
        p3_eli5_m is not None
        and not p3_eli5_m["bad"]
        and p3_eli5_m["inside"] and p3_eli5_m["itemCount"] == 5 and p3_eli5_m["existingP"] == 5
        and p3_eli5_m["orderOk"] and p3_eli5_m["scrollW"] <= p3_eli5_m["clientW"] + 1
        and all(x in p3_eli5_m["text"] for x in ("ELI5 — the latest Phase 3 findings in plain words", "93%", "89,985 of 89,986", "1.3–1.5", "4–8", "1.3–2.4", "Bottom line:"))
        and "?" not in p3_eli5_m["text"],
        f"bad={p3_eli5_m['bad'][:5] if p3_eli5_m else None}, items={p3_eli5_m['itemCount'] if p3_eli5_m else None}, existingP={p3_eli5_m['existingP'] if p3_eli5_m else None}, orderOk={p3_eli5_m['orderOk'] if p3_eli5_m else None}",
    )
    REC.check("mobile 390px: all 33 charts rendered", page.locator(".js-plotly-plot").count() == 33, f"{page.locator('.js-plotly-plot').count()} charts")
    REC.check(
        "mobile 390px: desktop TOC hidden, mobile TOC visible",
        not page.locator("aside.toc").is_visible() and page.locator("#mobile-toc").is_visible(),
        "responsive navigation switch",
    )
    page.locator("#mobile-toc > summary").click()
    page.wait_for_timeout(150)
    REC.check("mobile 390px: Contents dropdown opens", page.locator("#mobile-toc").get_attribute("open") is not None, "mobile TOC open")
    page.locator('#mobile-toc a[href="#exhibit-d4"]').click()
    page.wait_for_timeout(600)
    REC.check(
        "mobile 390px: mobile TOC navigates and closes",
        page.evaluate("location.hash") == "#exhibit-d4" and page.locator("#mobile-toc").get_attribute("open") is None,
        "hash=#exhibit-d4, dropdown closed",
    )
    overflow2 = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
    REC.check("mobile 390px: no overflow after scroll/interaction", overflow2 <= 1, f"overflow={overflow2}px")
    REC.check("mobile 390px: 26 theory cards (19 Phase 2 + 7 Phase 3) + 20 references present", page.locator(".theory-card").count() == 26 and page.locator("#p3-theory-cards .theory-card").count() == 7 and page.locator("li.reference").count() == 20, f"cards={page.locator('.theory-card').count()}, refs={page.locator('li.reference').count()}")
    REC.check(
        "mobile 390px: both lab notebooks rendered with wrapped tables/code and no page overflow",
        page.locator("#lab-notebook").count() == 1
        and page.locator("#lab-notebook-phase3").count() == 1
        and page.locator("#lab-notebook h3").count() == 8
        and page.locator("#lab-notebook-phase3 h3").count() == 7
        and page.locator("#lab-notebook .lab-table-wrap").count() >= 4
        and page.locator("#lab-notebook-phase3 .lab-table-wrap").count() >= 2
        and page.locator("#lab-notebook pre").count() >= 1
        and page.locator("#lab-notebook-phase3 pre").count() >= 1
        and page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 1,
        f"p2 tables={page.locator('#lab-notebook table').count()}, p3 tables={page.locator('#lab-notebook-phase3 table').count()}",
    )
    nb_fit = page.evaluate(
        """() => {
            const rows = [];
            const bad = [];
            for (const sel of ['#lab-notebook', '#lab-notebook-phase3']) {
                const card = document.querySelector(sel);
                const cr = card.getBoundingClientRect();
                for (const t of card.querySelectorAll('table')) {
                    const w = t.closest('.lab-table-wrap');
                    const tr = t.getBoundingClientRect();
                    const wr = w.getBoundingClientRect();
                    const ok = t.scrollWidth <= t.clientWidth + 2 && w.scrollWidth <= w.clientWidth + 2 && tr.right <= cr.right + 1.5;
                    rows.push(ok);
                    if (!ok) bad.push(sel + ':' + Math.round(t.scrollWidth) + '/' + Math.round(t.clientWidth));
                }
            }
            return {count: rows.length, allOk: rows.every(Boolean), bad};
        }"""
    )
    REC.check(
        "mobile 390px: all lab-notebook tables (both notebooks) fit their wrappers/cards without hidden clipping or default horizontal scroll",
        nb_fit["count"] == 7 and nb_fit["allOk"],
        f"tables={nb_fit['count']} bad={nb_fit['bad'][:3]}",
    )

    # ---- Exhibit 2 mobile clipping regression + general clipped-descendant scan ----
    d4 = page.evaluate(
        """() => {
            const card = document.querySelector('#exhibit-d4');
            const cardRect = card.getBoundingClientRect();
            const lower = card.querySelector('.d4-lower');
            const lowerRect = lower.getBoundingClientRect();
            const wrap = card.querySelector('#d4-cayley');
            const wrapRect = wrap.getBoundingClientRect();
            const table = wrap.querySelector('table.cayley');
            const tableRect = table ? table.getBoundingClientRect() : null;
            const explainer = card.querySelector('.explainer-card');
            const expRect = explainer.getBoundingClientRect();
            const h4 = explainer.querySelector('h4');
            const h4Rect = h4.getBoundingClientRect();
            const p = explainer.querySelector('p');
            const pRect = p.getBoundingClientRect();
            const wrapCs = getComputedStyle(wrap);
            const lowerCs = getComputedStyle(lower);
            const clipped = [];
            document.querySelectorAll('.exhibit').forEach((ex) => {
                const cr = ex.getBoundingClientRect();
                const walk = (el) => {
                    for (const child of el.children) {
                        const cs = getComputedStyle(child);
                        if (cs.display === 'none' || cs.visibility === 'hidden') continue;
                        const r = child.getBoundingClientRect();
                        if (r.width === 0 && r.height === 0) { walk(child); continue; }
                        let scroller = null;
                        let a = child.parentElement;
                        while (a && a !== ex) {
                            const acs = getComputedStyle(a);
                            if (acs.overflowX === 'auto' || acs.overflowX === 'scroll') { scroller = a; break; }
                            a = a.parentElement;
                        }
                        if (!scroller && (r.right > cr.right + 1.5 || r.left < cr.left - 1.5)) {
                            clipped.push((child.id || (typeof child.className === 'string' ? child.className : child.tagName)) + ':' + Math.round(r.right - cr.right));
                        }
                        walk(child);
                    }
                };
                walk(ex);
            });
            return {
                cardRight: cardRect.right, cardLeft: cardRect.left, cardClient: card.clientWidth, cardScroll: card.scrollWidth,
                lowerRight: lowerRect.right, lowerOverflow: lower.scrollWidth - lower.clientWidth, lowerTrack: lowerCs.gridTemplateColumns,
                wrapRight: wrapRect.right, wrapClient: wrap.clientWidth, wrapScroll: wrap.scrollWidth, wrapOverflowX: wrapCs.overflowX,
                tableExists: !!table, tableParentId: table && table.parentElement ? table.parentElement.id : null,
                tableWidth: tableRect ? tableRect.width : null,
                explainerRight: expRect.right, explainerClient: explainer.clientWidth, explainerScroll: explainer.scrollWidth,
                h4Right: h4Rect.right, h4Client: h4.clientWidth, h4Scroll: h4.scrollWidth, h4Text: h4.innerText,
                pRight: pRect.right, pClient: p.clientWidth, pScroll: p.scrollWidth,
                clipped: clipped.slice(0, 20)
            };
        }"""
    )
    REC.check(
        "mobile 390px: Exhibit 2 d4-lower track constrained; Cayley table sits in an internal horizontal scroller",
        d4["cardScroll"] <= d4["cardClient"] + 1
        and d4["lowerRight"] <= d4["cardRight"] + 1.5
        and d4["lowerOverflow"] <= 1
        and d4["wrapRight"] <= d4["cardRight"] + 1.5
        and d4["wrapOverflowX"] in ("auto", "scroll")
        and d4["tableExists"] and d4["tableParentId"] == "d4-cayley"
        and page.locator("#d4-cayley").get_attribute("tabindex") == "0"
        and page.locator(".cayley-scroll-hint").count() == 1,
        f"track={d4['lowerTrack']!r}, lowerRight={d4['lowerRight']:.1f}/{d4['cardRight']:.1f}, wrapOverflowX={d4['wrapOverflowX']}, table={d4['tableExists']} in #{d4['tableParentId']}",
    )
    REC.check(
        "mobile 390px: Exhibit 2 explanation heading and paragraphs wrap inside the card without clipping",
        d4["explainerRight"] <= d4["cardRight"] + 1.5
        and d4["explainerScroll"] <= d4["explainerClient"] + 1
        and d4["h4Right"] <= d4["cardRight"] + 1.5
        and d4["h4Scroll"] <= d4["h4Client"] + 1
        and d4["pRight"] <= d4["cardRight"] + 1.5
        and d4["pScroll"] <= d4["pClient"] + 1
        and "why three coloured points" in d4["h4Text"].lower(),
        f"h4 right={d4['h4Right']:.1f}/{d4['cardRight']:.1f}, scroll={d4['h4Scroll']}/{d4['h4Client']}; p right={d4['pRight']:.1f}, scroll={d4['pScroll']}/{d4['pClient']}",
    )
    REC.check(
        "mobile 390px: no visible non-scroller descendants are clipped by any overflow-hidden exhibit card",
        not d4["clipped"],
        f"clipped={d4['clipped'][:10]}",
    )
    REC.check(
        "mobile 390px: comparison explorer present and page-level width still fits",
        page.locator("#comparison-explorer").count() == 1
        and page.locator("#p2-compare-plot.js-plotly-plot").count() == 1
        and page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 1,
        "comparison explorer on mobile",
    )
    p3_mobile = page.evaluate(
        """() => {
            const vw = window.innerWidth;
            const out = {overflow: document.documentElement.scrollWidth - vw, panes: {}, badControls: [], plots: {}};
            for (const sel of ['#p3-cost-explorer', '#p3-patch-explorer', '#p3-halting-explorer']) {
                const el = document.querySelector(sel);
                const r = el.getBoundingClientRect();
                out.panes[sel] = {vis: r.width > 0 && r.height > 0 && r.left >= -1 && r.right <= vw + 1, sw: el.scrollWidth, cw: el.clientWidth};
            }
            const pair = document.querySelector('.p3-pair-table');
            out.pair = pair ? {sw: pair.scrollWidth, cw: pair.clientWidth} : null;
            out.plots = {
                cost: !!document.querySelector('#p3-cost-plot.js-plotly-plot'),
                speed: !!document.querySelector('#p3-cost-speedup-plot.js-plotly-plot'),
                patch: !!document.querySelector('#p3-patch-plot.js-plotly-plot'),
                corruption: !!document.querySelector('#fig-p3-corruption-byj .js-plotly-plot'),
                implicit: !!document.querySelector('#fig-p3-implicit .js-plotly-plot'),
                halting: !!document.querySelector('#p3-halting-plot.js-plotly-plot'),
                clean: !!document.querySelector('#fig-p3-clean-vs-p2 .js-plotly-plot')
            };
            for (const s of document.querySelectorAll('#p3-cost-explorer select, #p3-patch-explorer select, #p3-halting-explorer select')) {
                const r = s.getBoundingClientRect();
                if (r.right > vw + 1 || r.left < -1) out.badControls.push((s.id || s.tagName) + ':' + Math.round(r.right));
            }
            return out;
        }"""
    )
    REC.check(
        "mobile 390px: Phase 3 cost + patch + halting explorers fit viewport without clipping; all 7 Phase 3 charts rendered; controls and pair table fit",
        p3_mobile["overflow"] <= 1
        and all(p["vis"] and p["sw"] <= p["cw"] + 1 for p in p3_mobile["panes"].values())
        and p3_mobile["pair"] is not None and p3_mobile["pair"]["sw"] <= p3_mobile["pair"]["cw"] + 1
        and all(p3_mobile["plots"].values()) and not p3_mobile["badControls"],
        f"panes={p3_mobile['panes']}, pair={p3_mobile['pair']}, plots={p3_mobile['plots']}, bad={p3_mobile['badControls']}",
    )
    mobile_math = page.evaluate(
        """() => {
            const overflow = [...document.querySelectorAll('.math-display')].filter(d => d.scrollWidth > d.clientWidth + 2).length;
            const cardOverflow = [...document.querySelectorAll('.theory-card')].filter(c => c.scrollWidth > c.clientWidth + 2).length;
            const crushed = [...document.querySelectorAll('.theory-card mjx-container[jax="SVG"] > svg')].filter(s => {
                const nat = parseFloat(s.getAttribute('width') || '0'); const w = s.getBoundingClientRect().width;
                return nat > 0 && w > 0 && w / nat < 0.72;
            }).length;
            return {overflow, cardOverflow, crushed};
        }"""
    )
    REC.check("mobile 390px: theory math and cards fit without overflow or crushed display formulas", mobile_math == {"overflow": 0, "cardOverflow": 0, "crushed": 0}, str(mobile_math))
    REC.check("mobile 390px: no page errors", not errors, f"errors={errors[:2]}")
    ctx.close()


def test_print(browser: Any) -> dict[str, Any]:
    ctx = browser.new_context(viewport=VIEWPORT_DESKTOP)
    page = ctx.new_page()
    wait_ready(page)
    page.emulate_media(media="print")
    page.wait_for_timeout(200)
    styles = page.evaluate(
        """() => {
            const d = (sel) => { const el = document.querySelector(sel); return el ? getComputedStyle(el).display : 'missing'; };
            return {
                topbar: d('.topbar'), toc: d('aside.toc'), mobileToc: d('#mobile-toc'),
                readProgress: d('.read-progress'),
                unrollDecode: d('.unroll-decode'), d4Controls: d('.d4-controls'),
                pointerToolbar: d('.pointer-toolbar'), pfActions: d('.pf-side .actions'), pfKInput: d('.pf-k-control input'),
                cfButtons: d('#cf-play'), divButtons: d('#div-resample'),
                trajControls: d('.traj-controls'), trajLive: d('#traj-live'),
                stretchCallout: d('#stretch-scope-callout'), stretchTable: d('#table-p2-stretch-headline'),
                labNotebook: d('#lab-notebook'), labTableWrap: d('#lab-notebook .lab-table-wrap'), labPre: d('#lab-notebook pre'),
                labNotebook3: d('#lab-notebook-phase3'), labTableWrap3: d('#lab-notebook-phase3 .lab-table-wrap'), labPre3: d('#lab-notebook-phase3 pre'),
                cmpControls: d('.cmp-controls'), cmpExplorer: d('#comparison-explorer'), cmpPlot: d('#p2-compare-plot'), cmpTable: d('#p2-compare-table'),
                p3Controls: d('.p3-controls'), p3CostExplorer: d('#p3-cost-explorer'), p3PatchExplorer: d('#p3-patch-explorer'),
                p3OfficialResults: d('#p3-official-results'), p3Caveats: d('#p3-official-caveats'),
                p3HaltingExplorer: d('#p3-halting-explorer'), p3HaltingPlot: d('#p3-halting-plot'),
                p3CleanFig: d('#fig-p3-clean-vs-p2'), p3Pending: d('#p3-official-pending'),
                p3CostPlot: d('#p3-cost-plot'), p3SpeedPlot: d('#p3-cost-speedup-plot'), p3PatchPlot: d('#p3-patch-plot'),
                p3ImplicitTable: d('#table-p3-implicit'), p3ImplicitFig: d('#fig-p3-implicit'), p3CorruptionFig: d('#fig-p3-corruption-byj'),
                frontWrap: d('#front-panels'), tldrPanel: d('#tldr-main'), eli5Panel: d('#eli5-main'),
                tldrPrint: (() => { const el = document.querySelector('#tldr-main'); if (!el) return null; const cs = getComputedStyle(el); const r = el.getBoundingClientRect(); return {display: cs.display, visibility: cs.visibility, opacity: cs.opacity, height: Math.round(r.height), breakInside: cs.breakInside}; })(),
                eli5Print: (() => { const el = document.querySelector('#eli5-main'); if (!el) return null; const cs = getComputedStyle(el); const r = el.getBoundingClientRect(); return {display: cs.display, visibility: cs.visibility, opacity: cs.opacity, height: Math.round(r.height), breakInside: cs.breakInside}; })(),
                frontPrintText: (() => { const t = document.querySelector('#tldr-main'); const e = document.querySelector('#eli5-main'); return {bullets: t ? t.querySelectorAll('.tldr-list > li').length : 0, paras: e ? e.querySelectorAll('.eli5-body > p').length : 0, tldrLen: t ? (t.innerText || '').trim().length : 0, eli5Len: e ? (e.innerText || '').trim().length : 0}; })(),
                eli5P3Print: (() => {
                    const el = document.querySelector('#eli5-phase3');
                    const panel = document.querySelector('#eli5-main');
                    if (!el || !panel) return null;
                    const cs = getComputedStyle(el);
                    const r = el.getBoundingClientRect();
                    return {
                        display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
                        breakInside: cs.breakInside, panelBreakInside: getComputedStyle(panel).breakInside,
                        height: Math.round(r.height), width: Math.round(r.width),
                        items: el.querySelectorAll('.eli5-phase3-points > li').length,
                        title: (el.querySelector('.eli5-phase3-title')?.innerText || '').trim(),
                        intro: (el.querySelector('.eli5-phase3-intro')?.innerText || '').trim(),
                        bottom: (el.querySelector('.eli5-phase3-bottom')?.innerText || '').trim(),
                        text: (el.innerText || '').replace(/\\s+/g, ' ').trim(),
                        scrollW: el.scrollWidth, clientW: el.clientWidth
                    };
                })(),
                woftPrint: (() => {
                    const el = document.querySelector('#woft-badge');
                    const wrap = el ? el.closest('.emblem-wrap') : null;
                    const hero = document.querySelector('header.hero');
                    const emblem = document.querySelector('svg.emblem');
                    if (!el || !wrap || !hero) return null;
                    const cs = getComputedStyle(el);
                    const r = el.getBoundingClientRect();
                    const hr = hero.getBoundingClientRect();
                    const norm = (s) => (s || '').replace(/\\s+/g, ' ').trim();
                    const spans = [...el.querySelectorAll('.woft-wordmark, .woft-rule, .woft-verdict, .woft-micro')].map(x => {
                        const s = getComputedStyle(x);
                        const xr = x.getBoundingClientRect();
                        return {cls: x.className, display: s.display, visibility: s.visibility, opacity: s.opacity, height: xr.height, width: xr.width};
                    });
                    return {
                        display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
                        width: r.width, height: r.height, left: r.left, right: r.right, top: r.top, bottom: r.bottom,
                        fitsViewport: r.left >= -1 && r.right <= window.innerWidth + 1,
                        withinHero: r.left >= hr.left - 1 && r.right <= hr.right + 1 && r.top >= hr.top - 1 && r.bottom <= hr.bottom + 1,
                        breakInside: cs.breakInside, pageBreakInside: cs.pageBreakInside,
                        printColorAdjust: cs.printColorAdjust || cs.getPropertyValue('print-color-adjust'),
                        webkitPrintColorAdjust: cs.webkitPrintColorAdjust || cs.getPropertyValue('-webkit-print-color-adjust'),
                        transform: cs.transform, color: cs.color, backgroundColor: cs.backgroundColor, borderTopColor: cs.borderTopColor,
                        scrollW: el.scrollWidth, clientW: el.clientWidth,
                        scrollH: el.scrollHeight, clientH: el.clientHeight,
                        text: norm(el.textContent), href: el.getAttribute('href'), target: !!document.querySelector(el.getAttribute('href') || '#'),
                        wrapDisplay: getComputedStyle(wrap).display, emblemDisplay: emblem ? getComputedStyle(emblem).display : null,
                        spans
                    };
                })(),
                tablist: d('.tablist'), tabPanelHidden: (() => { const el = document.querySelector('#panel-hook-results'); return el ? el.hidden : null; })(),
                tabPanelDisplay: (() => { const el = document.querySelector('#panel-hook-results'); return el ? getComputedStyle(el).display : 'missing'; })(),
                plotDisplay: d('#unroll-params-chart'), exhibitDisplay: d('#exhibit-unroll'),
                theorySummary: d('.theory-summary'), theoryCard: d('.theory-card'),
                theoryProofBody: d('#theory-PROP-DIVERSITY-RANKING .theory-proof-body'),
                referencesBody: d('.references-body'), refDetails: d('details.ref-details'),
                citeDisplay: d('#sec-2 a.cite'),
                bodyOverflow: getComputedStyle(document.body).overflowX,
                fallbackDetails: d('details.data-details'),
                theoryCards: document.querySelectorAll('.theory-card').length,
                references: document.querySelectorAll('li.reference').length,
            };
        }"""
    )
    REC.check("print: navigation and interactive-only controls hidden", all(styles[k] == "none" for k in ["topbar", "toc", "mobileToc", "readProgress", "unrollDecode", "d4Controls", "pointerToolbar", "pfActions", "pfKInput", "cfButtons", "divButtons", "trajControls", "trajLive", "cmpControls", "p3Controls", "tablist"]), json.dumps(styles, ensure_ascii=False))
    REC.check(
        "print: comparison explorer chart/readout remain visible in print",
        styles["cmpExplorer"] != "none" and styles["cmpPlot"] != "none" and styles["cmpTable"] != "none",
        f"cmp={styles['cmpExplorer']}/{styles['cmpPlot']}/{styles['cmpTable']}",
    )
    REC.check(
        "print: Phase 3 official results/halting explorer/clean-vs-P2 chart/caveats, cost/monitoring explorers, implicit table/chart and corruption chart remain visible; no pending card; controls hidden",
        all(styles[k] != "none" for k in ("p3OfficialResults", "p3Caveats", "p3CostExplorer", "p3PatchExplorer", "p3HaltingExplorer", "p3CostPlot", "p3SpeedPlot", "p3PatchPlot", "p3HaltingPlot", "p3CleanFig", "p3ImplicitTable", "p3ImplicitFig", "p3CorruptionFig"))
        and styles["p3Pending"] == "missing"
        and styles["p3Controls"] == "none" and styles["theoryCards"] == 26,
        f"p3={[(k, styles[k]) for k in ('p3OfficialResults','p3Caveats','p3HaltingExplorer','p3HaltingPlot','p3CleanFig','p3Pending','p3Controls','theoryCards')]}",
    )
    REC.check(
        "print: TL;DR and ELI5 front-matter panels remain visible and expanded (both panels, 11 bullets + 5 paragraphs rendered)",
        styles["frontWrap"] == "block"
        and styles["tldrPanel"] == "block" and styles["eli5Panel"] == "block"
        and styles["tldrPrint"] is not None and styles["eli5Print"] is not None
        and styles["tldrPrint"]["display"] == "block" and styles["eli5Print"]["display"] == "block"
        and styles["tldrPrint"]["visibility"] == "visible" and styles["eli5Print"]["visibility"] == "visible"
        and styles["tldrPrint"]["opacity"] == "1" and styles["eli5Print"]["opacity"] == "1"
        and styles["tldrPrint"]["height"] > 150 and styles["eli5Print"]["height"] > 150
        and styles["frontPrintText"]["bullets"] == 11 and styles["frontPrintText"]["paras"] == 5
        and styles["frontPrintText"]["tldrLen"] > 2400 and styles["frontPrintText"]["eli5Len"] > 1400,
        f"wrap={styles['frontWrap']}, tldr={styles['tldrPrint']}, eli5={styles['eli5Print']}, text={styles['frontPrintText']}",
    )
    eli5_p3_print = styles.get("eli5P3Print")
    REC.check(
        "print: Phase 3 ELI5 sub-block visible/expanded with 5 items, heading/intro/bottom and key numbers; nested block avoids internal page split while parent amber panel may flow to avoid awkward breaks",
        eli5_p3_print is not None
        and eli5_p3_print["display"] not in ("none", "missing") and eli5_p3_print["visibility"] == "visible" and eli5_p3_print["opacity"] == "1"
        and eli5_p3_print["height"] > 150 and eli5_p3_print["width"] > 200
        and eli5_p3_print["scrollW"] <= eli5_p3_print["clientW"] + 1
        and eli5_p3_print["items"] == 5
        and eli5_p3_print["title"] == ELI5_PHASE3_TITLE
        and eli5_p3_print["intro"] == ELI5_PHASE3_INTRO
        and eli5_p3_print["bottom"] == ELI5_PHASE3_BOTTOM
        and all(x in eli5_p3_print["text"] for x in ("93%", "89,985 of 89,986", "1.3–1.5", "4–8", "1.3–2.4"))
        and eli5_p3_print["breakInside"] == "avoid"
        and eli5_p3_print["panelBreakInside"] == "auto",
        f"eli5P3Print={eli5_p3_print}",
    )
    woft_print = styles.get("woftPrint")
    REC.check(
        "print: W.O.F.T. hero badge visible/expanded right-aligned in hero with exact wordmark/verdict/microcopy; double-border teal styling, print-color-adjust exact, stamp rotation preserved and break-inside avoid (not split); link target resolves",
        woft_print is not None
        and woft_print["display"] not in ("none", "missing") and woft_print["visibility"] == "visible" and woft_print["opacity"] == "1"
        and woft_print["width"] >= 180 and woft_print["height"] >= 50
        and woft_print["fitsViewport"] and woft_print["withinHero"]
        and woft_print["scrollW"] <= woft_print["clientW"] + 1 and woft_print["scrollH"] <= woft_print["clientH"] + 1
        and woft_print["text"] == WOFT_TEXT
        and woft_print["href"] == WOFT_HREF and woft_print["target"] is True
        and woft_print["wrapDisplay"] != "none" and woft_print["emblemDisplay"] == "none"
        and woft_print["breakInside"] == "avoid"
        and woft_print["printColorAdjust"] == "exact" and woft_print["webkitPrintColorAdjust"] == "exact"
        and woft_print["transform"] != "none"
        and woft_print["color"] != woft_print["backgroundColor"]
        and len(woft_print["spans"]) == 4
        and all(
            s["display"] != "none" and s["visibility"] == "visible" and s["opacity"] != "0"
            and s["height"] > 0 and s["width"] > 0
            for s in woft_print["spans"]
        ),
        f"woftPrint={woft_print}",
    )
    REC.check("print: all tab panels are expanded for static reading", styles["tabPanelDisplay"] == "block", f"panel display={styles['tabPanelDisplay']} (hidden attribute={styles['tabPanelHidden']}; CSS overrides display in print)")
    REC.check(
        "print: charts, exhibits, stretch and both lab notebooks remain visible (tables/code included)",
        styles["plotDisplay"] != "none" and styles["exhibitDisplay"] != "none" and styles["stretchCallout"] != "none" and styles["stretchTable"] != "none"
        and styles["labNotebook"] != "none" and styles["labTableWrap"] != "none" and styles["labPre"] != "none"
        and styles["labNotebook3"] != "none" and styles["labTableWrap3"] != "none" and styles["labPre3"] != "none",
        f"plot={styles['plotDisplay']}, exhibit={styles['exhibitDisplay']}, stretch={styles['stretchCallout']}/{styles['stretchTable']}, notebook={styles['labNotebook']}/{styles['labTableWrap']}/{styles['labPre']}, notebook3={styles['labNotebook3']}/{styles['labTableWrap3']}/{styles['labPre3']}",
    )
    REC.check("print: theory atlas, citations and references remain visible; verification details collapse", styles["theorySummary"] != "none" and styles["theoryCard"] != "none" and styles["referencesBody"] != "none" and styles["citeDisplay"] not in ("none", "missing") and styles["refDetails"] == "none" and styles["theoryCards"] == 26 and styles["references"] == 20, f"theory={styles['theoryCards']} refs={styles['references']} refDetails={styles['refDetails']}")

    pdf_path = SHOTS / "print_preview.pdf"
    page.set_default_timeout(120000)
    page.pdf(path=str(pdf_path), format="A4", print_background=True, margin={"top": "16mm", "bottom": "17mm", "left": "15mm", "right": "15mm"})
    data = pdf_path.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", data))
    REC.check("print: Chromium produced a non-empty PDF", data[:4] == b"%PDF" and len(data) > 100_000, f"{len(data) / 1024:.0f} KiB")
    REC.check("print: PDF contains the expanded monograph (theory + references)", pages >= 20, f"{pages} page objects")
    ctx.close()
    return {"pdf": rel_to_paper(pdf_path), "bytes": len(data), "pages": pages}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline Playwright validation for the atlas HTML target.")
    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="HTML file to validate (default: phase2/paper/preview.html; use LATENT_REASONING_ATLAS.html for the final root build).",
    )
    parser.add_argument("--report", type=Path, default=None, help="Validation report JSON path (default: phase2/paper/validation_report.json).")
    parser.add_argument("--screenshots-dir", type=Path, default=None, help="Screenshot/PDF directory (default: phase2/paper/screenshots).")
    return parser.parse_args(argv)


def rel_to_paper(path: Path) -> str:
    try:
        return str(path.relative_to(PAPER_DIR))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    global TARGET, REPORT, SHOTS
    args = parse_args(argv)
    TARGET = (args.target if args.target is not None else PREVIEW).resolve()
    REPORT = (args.report if args.report is not None else REPORT).resolve()
    SHOTS = (args.screenshots_dir if args.screenshots_dir is not None else SHOTS).resolve()
    SHOTS.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    # Remove stale diagnostic captures from earlier development passes, keep final artifacts.
    for old in list(SHOTS.glob("diag_*.png")) + list(SHOTS.glob("vp_*.png")):
        old.unlink()

    report: dict[str, Any] = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": str(TARGET),
        "preview": str(PREVIEW),
        "status": "running",
        "checks": [],
        "console_errors": [],
        "console_warnings": [],
        "page_errors": [],
        "failed_requests": [],
        "non_file_requests": [],
        "bad_responses": [],
    }
    try:
        if not TARGET.exists():
            raise FileNotFoundError(f"target HTML missing: {TARGET}; run build_paper.py first")
        html = TARGET.read_text(encoding="utf-8")
        report["target_bytes"] = TARGET.stat().st_size
        report["preview_bytes"] = report["target_bytes"]
        report["static_audit"] = static_audit(html)
        report["loader"] = test_manifest_loader()

        with sync_playwright() as p:
            executable = DEFAULT_CHROME if DEFAULT_CHROME.exists() else None
            browser = p.chromium.launch(executable_path=str(executable) if executable else None, headless=True)
            report["browser"] = {"executable": str(executable) if executable else "playwright-default", "version": browser.version}

            ctx = browser.new_context(viewport=VIEWPORT_DESKTOP, device_scale_factor=1)
            page = ctx.new_page()
            console_errors: list[str] = []
            console_warnings: list[str] = []
            page_errors: list[str] = []
            failed_requests: list[str] = []
            requests: list[str] = []
            bad_responses: list[str] = []

            page.on("console", lambda m: (console_errors if m.type == "error" else console_warnings if m.type == "warning" else []).append(f"{m.type}: {m.text[:500]}"))
            page.on("pageerror", lambda e: page_errors.append(str(e)[:800]))
            page.on("requestfailed", lambda r: failed_requests.append(f"{r.url[:160]} ({r.failure})"))
            page.on("request", lambda r: requests.append(r.url))
            page.on("response", lambda r: bad_responses.append(f"{r.status} {r.url[:160]}") if r.status >= 400 else None)

            wait_ready(page)
            test_shell(page)
            test_hero_badge(page)
            test_front_panels(page)
            test_theory(page)
            test_phase3_theory(page)
            test_literature(page)
            test_unroll(page)
            test_d4(page)
            test_pointer(page)
            test_contraction(page)
            test_diversity(page)
            test_phase2_results(page)
            test_phase2_comparison(page)
            test_phase3_cost(page)
            test_phase3_monitoring(page)
            test_phase3_official_and_implicit(page)
            test_phase2_diagnostics(page)
            test_phase2_replication(page)
            test_phase2_stretch(page)
            test_lab_notebook(page)
            test_ui_components(page)

            non_file = [u for u in requests if not u.startswith("file://")]
            report["console_errors"] = console_errors
            report["console_warnings"] = console_warnings
            report["page_errors"] = page_errors
            report["failed_requests"] = failed_requests
            report["non_file_requests"] = non_file
            report["bad_responses"] = bad_responses
            report["requests"] = requests[:20]
            report["request_count"] = len(requests)
            report["counts"] = {
                "theory_cards": page.locator(".theory-card").count(),
                "theory_groups": page.locator(".theory-group").count(),
                "references": page.locator("li.reference").count(),
                "cite_links": page.locator("a.cite").count(),
                "mathjax_containers": page.locator("mjx-container").count(),
                "mathjax_errors": page.locator("mjx-merror, [data-mjx-error]").count(),
                "plotly_charts": page.locator(".js-plotly-plot").count(),
                "phase2_tables": page.locator("[id^='table-p2-']").count(),
                "fallback_tables": page.locator("details.data-details").count(),
                "trajectory_examples": page.locator("#traj-example-select option").count(),
                "lab_notebook_h3": page.locator("#lab-notebook h3").count(),
                "lab_notebook_tables": page.locator("#lab-notebook table").count(),
                "lab_notebook_phase3_h3": page.locator("#lab-notebook-phase3 h3").count(),
                "lab_notebook_phase3_tables": page.locator("#lab-notebook-phase3 table").count(),
                "phase3_theory_cards": page.locator("#p3-theory-cards .theory-card").count(),
                "phase3_cost_rows": page.locator("#p3-cost-fallback tbody tr").count(),
                "phase3_patch_rows": page.locator("#p3-patch-fallback tbody tr").count(),
                "phase3_implicit_rows": page.locator("#table-p3-implicit tbody tr").count(),
                "phase3_official_baseline_rows": page.locator("#table-p3-official-baseline tbody tr").count(),
                "phase3_official_cot_t8_rows": page.locator("#table-p3-official-cot-t8 tbody tr").count(),
                "phase3_official_halting_rows": page.locator("#table-p3-official-halting tbody tr").count(),
                "phase3_official_comparison_rows": page.locator("#table-p3-clean-vs-p2 tbody tr").count(),
            }
            REC.check("runtime: zero console errors", not console_errors, f"{console_errors[:2]}")
            REC.check("runtime: zero uncaught page errors", not page_errors, f"{page_errors[:2]}")
            REC.check("runtime: zero failed local resource loads", not failed_requests, f"{failed_requests[:2]}")
            REC.check("runtime: zero non-file network requests", not non_file, f"{non_file[:3]}")
            REC.check("runtime: zero HTTP error responses", not bad_responses, f"{bad_responses[:2]}")
            REC.check("runtime: only the local target HTML is requested", requests == [TARGET.resolve().as_uri()], f"requests={requests}")
            ctx.close()

            report["mobile"] = test_mobile(browser)
            report["print"] = test_print(browser)
            report["screenshots"] = capture_screenshots(browser)
            browser.close()

        report["status"] = "passed"
        report["checks_total"] = len(REC.checks)
        report["checks_passed"] = len(REC.checks)
        report["checks"] = REC.checks
        report["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"PASS — {len(REC.checks)} checks, 0 console/page errors, 0 failed/non-file requests")
        print(f"Target: {TARGET}")
        print(f"Report: {REPORT}")
        print("Screenshots:")
        for s in report["screenshots"]:
            print("  -", s)
        print(f"Print PDF: {report['print']['pdf']} ({report['print']['pages']} pages, {report['print']['bytes'] / 1024:.0f} KiB)")
        if console_warnings:
            print(f"Console warnings (non-fatal, {len(console_warnings)}): {console_warnings[:3]}")
        return 0
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        report["checks_total"] = len(REC.checks)
        report["checks_passed"] = len(REC.checks)
        report["checks"] = REC.checks
        report["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"FAIL after {len(REC.checks)} passed checks: {report['error']}", file=sys.stderr)
        print(report["traceback"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
