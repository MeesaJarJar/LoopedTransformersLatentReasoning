# References and framing note — looped latent reasoning POC

**Snapshot date:** 2026-12-26  
**Core list:** 20 verified entries (machine-readable in [`references.json`](references.json))  
**Scope:** weight-looped / recurrent-depth / Universal Transformers; latent reasoning vs chain-of-thought (CoT); test-time compute; algorithmic and iterative reasoning in Transformers; length generalization; theoretical expressivity; with two interpretability / CoT-faithfulness references.

**Verification protocol.** Every core entry was checked against the arXiv API (title, ordered authors, dates, comment field) and its `https://arxiv.org/abs/...` page (all returned HTTP 200 on 2026-12-26). Venue claims were cross-checked against at least one of: the arXiv comment, a PMLR / ICLR / COLM proceedings page, or an OpenReview venue-search record. In `references.json`, `authors` uses "First author et al." for three or more authors and both names for two-author papers. Where the venue-of-record title differs from the arXiv title, or where a paper is preprint-only or under review, the caveat is stated in that entry's **Verified** line. Web pages were treated only as bibliographic data.

---

## Verified core bibliography (20 entries)

### A. Foundations: weight-tied / recurrent depth and Transformer algorithmic expressivity (5)

**`dehghani2019universal`** — Mostafa Dehghani et al. (2019). *Universal Transformers*. ICLR 2019. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
- **Relevance:** Introduces the Universal Transformer, which reuses the same self-attentive layer across recurrent depth steps and adds per-position dynamic halting, with algorithmic and language-task gains and a Turing-completeness argument under assumptions. Foundational reference for weight-looped / recurrent-depth Transformers.
- **Verified:** arXiv API metadata (v3; comment 'Published at ICLR2019') and abstract checked; OpenReview forum HyzdRiR9Y7 indexed as ICLR 2019 Conference (web search result); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`bai2019deep`** — Shaojie Bai et al. (2019). *Deep Equilibrium Models*. NeurIPS 2019 (Spotlight Oral). [arXiv:1909.01377](https://arxiv.org/abs/1909.01377)
- **Relevance:** Trains weight-tied infinite-depth sequence models as fixed-point systems via implicit differentiation, requiring constant memory regardless of effective depth, and applies the approach to self-attention Transformers. Foundational for the fixed-point view of recurrent-depth and weight-looped Transformers.
- **Verified:** arXiv API metadata (v2; comment 'NeurIPS 2019 Spotlight Oral') and abstract checked; arXiv abs URL returned HTTP 200 on 2026-12-26.

**`weiss2021thinking`** — Gail Weiss et al. (2021). *Thinking Like Transformers*. ICML 2021. [arXiv:2106.06981](https://arxiv.org/abs/2106.06981)
- **Relevance:** Defines RASP, a programming language for Transformer encoders, and relates task difficulty to required layers and attention heads. Supplies the algorithmic-expressivity vocabulary (RASP/RASP-L) used by later looped and length-generalization work.
- **Verified:** arXiv API metadata (v2; comment 'ICML 2021') and abstract checked; author publication page and ICML 2021 citations found via web search; arXiv abs URL returned HTTP 200 on 2026-12-26.

**`giannou2023looped`** — Angeliki Giannou et al. (2023). *Looped Transformers as Programmable Computers*. ICML 2023 (PMLR 202, pp. 11398–11442). [arXiv:2301.13196](https://arxiv.org/abs/2301.13196)
- **Relevance:** Constructs weights for a constant-depth looped Transformer that emulates a small instruction-set computer and iterative algorithms, with the input acting as instructions and memory. Key theoretical expressivity precedent for looped depth as general-purpose computation.
- **Verified:** arXiv API metadata and abstract checked; PMLR v202 page `giannou23a` (title, authors, PMLR 202:11398–11442, 2023) fetched and confirmed; OpenReview search record lists ICML 2023 Poster; arXiv abs URL returned HTTP 200 on 2026-12-26. Note: PMLR abstract wording differs slightly from the arXiv v1 abstract.

**`yang2024looped`** — Liu Yang et al. (2024). *Looped Transformers are Better at Learning Learning Algorithms*. ICLR 2024. [arXiv:2311.12424](https://arxiv.org/abs/2311.12424)
- **Relevance:** Trains a looped Transformer with a shared block on in-context data-fitting problems, matching standard Transformers while using under 10% of the parameters. Direct evidence that weight-looping can emulate iterative learning algorithms more parameter-efficiently.
- **Verified:** arXiv API metadata (v3; comment 'Accepted for publication at ICLR 2024') and abstract checked; OpenReview search record lists ICLR 2024 poster (forum HHbRxoDTxE); arXiv abs URL returned HTTP 200 on 2026-12-26.

### B. Chain-of-thought theory and iterative / algorithmic reasoning (3)

**`li2024chain`** — Zhiyuan Li et al. (2024). *Chain of Thought Empowers Transformers to Solve Inherently Serial Problems*. ICLR 2024. [arXiv:2402.12875](https://arxiv.org/abs/2402.12875)
- **Relevance:** Shows constant-depth Transformers without CoT are limited to TC0 (AC0 with constant-bit precision), while T CoT steps let them solve any problem solvable by Boolean circuits of size T, including inherently serial tasks, with experiments confirming gains. Core theory for why serial test-time computation expands Transformer expressivity.
- **Verified:** arXiv API metadata (v4; comment 'Accepted by ICLR 2024') and abstract checked; OpenReview search record lists ICLR 2024 poster (forum 3EWTEy9MTM); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`merrill2024expressive`** — William Merrill, Ashish Sabharwal (2024). *The Expressive Power of Transformers with Chain of Thought*. ICLR 2024. [arXiv:2310.07923](https://arxiv.org/abs/2310.07923)
- **Relevance:** Gives complexity-theoretic characterizations of how the number of CoT/scratchpad steps changes decoder-only Transformer power (e.g., linear steps recognize regular languages; polynomial steps with generalized pre-norm capture P). Core expressivity reference for serial test-time computation.
- **Verified:** arXiv API metadata (v5; comment 'ICLR camera ready') and abstract checked; OpenReview search record lists ICLR 2024 poster (forum NjNGlPh8Wh); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`huang2025transformers`** — Jianhao Huang et al. (2025). *Transformers Learn to Implement Multi-step Gradient Descent with Chain of Thought*. ICLR 2025 (Spotlight). [arXiv:2502.21212](https://arxiv.org/abs/2502.21212)
- **Relevance:** Proves a one-layer linear Transformer without CoT can implement only a single gradient-descent step, while with CoT it learns multi-step gradient descent on in-context linear regression, and finds looped Transformers further improve performance. Connects CoT, iterative algorithms, and weight-looping.
- **Verified:** arXiv API metadata (v1; comment 'ICLR 2025 Spotlight') and abstract checked; OpenReview search record lists ICLR 2025 Spotlight (forum r3DF5sOo5B); arXiv abs URL returned HTTP 200 on 2026-12-26.

### C. Length generalization and test-time compute (2)

**`fan2025looped`** — Ying Fan et al. (2025). *Looped Transformers for Length Generalization*. ICLR 2025. [arXiv:2409.15647](https://arxiv.org/abs/2409.15647)
- **Relevance:** Trains looped Transformers with an adaptive number of steps on tasks with iterative RASP-L solutions and finds substantially improved length generalization over standard Transformers. Central empirical reference for weight-looping and length generalization.
- **Verified:** arXiv API metadata (v5; comment 'ICLR 2025') and abstract checked; OpenReview search record lists ICLR 2025 Poster (forum 2edigk8yoU); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`snell2025scaling`** — Charlie Snell et al. (2025). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. ICLR 2025 (Oral). [arXiv:2408.03314](https://arxiv.org/abs/2408.03314)
- **Relevance:** Analyzes test-time compute scaling via verifier search and adaptive response revision, finding compute-optimal allocation can improve efficiency over best-of-N and beat a 14x larger model in FLOPs-matched comparisons on some prompts. Baseline framing for test-time compute against which latent/recurrent-depth scaling is compared.
- **Verified:** arXiv API metadata (v1, Aug 2024; title as above; no venue comment) and abstract checked; OpenReview search record (forum 4FWAwZtd2n) lists the same authors as ICLR 2025 Oral under the title 'Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning'; arXiv abs URL returned HTTP 200 on 2026-12-26.

### D. Latent reasoning and looped / recurrent-depth language models (8)

**`saunshi2025reasoning`** — Nikunj Saunshi et al. (2025). *Reasoning with Latent Thoughts: On the Power of Looped Transformers*. ICLR 2025. [arXiv:2502.17416](https://arxiv.org/abs/2502.17416)
- **Relevance:** Shows k-layer Transformers looped L times can nearly match kL-layer models on synthetic reasoning tasks (addition, p-hop induction, math), proves looped models can simulate T steps of CoT with T loops, and finds effective-depth scaling akin to inference-time CoT scaling. Key theoretical and empirical link between looping and latent thought.
- **Verified:** arXiv API metadata (v1; comment 'ICLR 2025') and abstract checked; ICLR 2025 proceedings page (hash 2676109d…; title, authors, abstract match) fetched and confirmed; OpenReview search lists ICLR 2025 Poster; arXiv abs URL returned HTTP 200 on 2026-12-26.

**`hao2025coconut`** — Shibo Hao et al. (2025). *Training Large Language Models to Reason in a Continuous Latent Space*. COLM 2025. [arXiv:2412.06769](https://arxiv.org/abs/2412.06769)
- **Relevance:** Introduces Coconut, which feeds the last hidden state back as the next input embedding so the model reasons in continuous latent space instead of generating explicit CoT tokens, improving logical tasks that require search. Canonical latent-reasoning contrast to explicit CoT.
- **Verified:** arXiv API metadata (v4; comment 'Accepted to COLM 2025') and abstract checked; OpenReview search record lists COLM 2025 (forum Itxz7S4Ip3; title uses singular 'Model'); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`geiping2025huginn`** — Jonas Geiping et al. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. NeurIPS 2025 (Spotlight). [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)
- **Relevance:** Trains a 3.5B-parameter recurrent-depth language model (Huginn) that iterates a shared block to arbitrary test-time depth, improving reasoning benchmarks without CoT data. Main recent existence proof for recurrent-depth latent-reasoning language models.
- **Verified:** arXiv API metadata (v2) and abstract checked; OpenReview search record labels NeurIPS 2025 spotlight (forum S3GhJooWIC) and the OpenReview forum page confirms title and authors; arXiv abs URL returned HTTP 200 on 2026-12-26.

**`zhu2025ouro`** — Rui-Jie Zhu et al. (2025). *Scaling Latent Reasoning via Looped Language Models*. arXiv preprint. [arXiv:2510.25741](https://arxiv.org/abs/2510.25741)
- **Relevance:** Presents Ouro, 1.4B/2.6B pre-trained looped language models that perform iterative latent computation with learned, entropy-regularized depth allocation over 7.7T tokens and report competitive reasoning performance. Recent large-scale evidence for looped LMs and latent reasoning integrated into pre-training.
- **Verified:** arXiv API metadata (v6; no venue comment; 33 authors; first posted 2025-10-29, updated 2026-10-11) and abstract checked; OpenReview search shows only a CoRR 2025/Public Article record (forum GMlyQPt7sW); no peer-reviewed venue found as of 2026-12-26; arXiv abs URL returned HTTP 200.

**`xu2026formal`** — Kevin Xu, Issei Sato (2026). *A Formal Comparison Between Chain of Thought and Latent Thought*. ICML 2026 (PMLR 306, pp. 141657–141685). [arXiv:2509.25239](https://arxiv.org/abs/2509.25239)
- **Relevance:** Formally separates latent thought from CoT: latent thought admits efficient parallel computation where CoT is inherently sequential, while stochastic CoT decoding enables approximate counting and sampling. Useful theory for when depth-driven latent recursion versus explicit CoT is preferable.
- **Verified:** arXiv API metadata (v3; comment 'Camera-ready version for ICML 2026'; earlier arXiv:2505.19245 is superseded) and abstract checked; PMLR v306 page `xu26ar` (PMLR 306:141657–141685, 2026) fetched and confirmed; OpenReview search lists ICML 2026 regular (forum d6BqyajwMj); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`kohli2026loop`** — Harsh Kohli et al. (2026). *Loop, Think, & Generalize: Implicit Reasoning in Recurrent-Depth Transformers*. COLM 2026. [arXiv:2604.07822](https://arxiv.org/abs/2604.07822)
- **Relevance:** Controlled studies with from-scratch recurrent-depth Transformers find systematic compositional generalization via a three-stage grokking process and depth extrapolation unlocked by scaling inference-time recurrence, while excessive recurrence causes overthinking. Directly relevant to looped depth, composition, and test-time looping.
- **Verified:** arXiv API metadata (v2; comment 'Accepted at COLM 2026') and abstract checked; OpenReview search lists COLM 2026 (forum 8fz7WRThKL); COLM 2026 proceedings PDF header states 'Published as a conference paper at COLM 2026' (web search result); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`liang2026beyond`** — Jia Liang et al. (2026). *Beyond the Training Horizon: Mechanisms and Limits of Length Generalization in Looped Transformers*. arXiv preprint. [arXiv:2609.33144](https://arxiv.org/abs/2609.33144)
- **Relevance:** Mechanistically compares two looped-Transformer recurrence schemes on polynomial iteration, finite-state composition, and knowledge-graph traversal, showing recurrent states encode both content and computational status and that both schemes degrade at greater depths. Recent evidence on the mechanisms and limits of length generalization in looped Transformers.
- **Verified:** arXiv API metadata (v1; comment '39 pages, 10 figures'; no venue) and abstract checked; OpenReview search shows a CoRR 2026 record plus an ICLR 2027 Conference Submission (under review, not published as of 2026-12-26); arXiv abs URL returned HTTP 200.

**`yang2026stars`** — Xiao-Wen Yang et al. (2026). *Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped Language Models*. ICML 2026 (PMLR 306, pp. 144670–144682). [arXiv:2605.26733](https://arxiv.org/abs/2605.26733)
- **Relevance:** Diagnoses why LoopLM performance often peaks then collapses with additional recurrence and proposes STARS, Jacobian spectral-radius regularization with random loop sampling that drives latent states toward stable fixed points for reliable test-time scaling. Directly relevant to test-time looping and stability of weight-looped LMs.
- **Verified:** arXiv API metadata (v1; comment 'ICML 2026') and abstract checked; PMLR v306 page `yang26t` (PMLR 306:144670–144682, 2026) fetched and confirmed; OpenReview search lists ICML 2026 regular (forum tbdSfBMlbq); arXiv abs URL returned HTTP 200 on 2026-12-26.

### E. Interpretability, probing, and CoT faithfulness (2)

**`lu2025latentcot`** — Wenquan Lu et al. (2025). *Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer*. COLM 2025 Workshop (XLLM-Reason-Plan). [arXiv:2507.02199](https://arxiv.org/abs/2507.02199)
- **Relevance:** Probes Huginn-3.5B with Logit Lens and Coda Lens on arithmetic and finds limited evidence of interpretable latent chain-of-thought, with probe results depending on layer and decoding method and only marginal gains from greater recurrence. Important counterweight to strong claims about latent reasoning in depth-recurrent LMs.
- **Verified:** arXiv API metadata (v2; comment 'First Workshop on the Application of LLM Explainability to Reasoning and Planning at COLM 2025') and abstract checked; OpenReview search record lists XLLM-Reason-Plan (COLM 2025 workshop, forum roIQdXMuEj); arXiv abs URL returned HTTP 200 on 2026-12-26.

**`turpin2023language`** — Miles Turpin et al. (2023). *Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting*. NeurIPS 2023. [arXiv:2305.04388](https://arxiv.org/abs/2305.04388)
- **Relevance:** Shows that chain-of-thought explanations can systematically misrepresent the actual reasons for model predictions when inputs contain biasing features (accuracy drops up to 36% on BIG-Bench Hard tasks). Motivates caution when treating explicit CoT as a faithful window into latent computation.
- **Verified:** arXiv API metadata (v2; comment 'NeurIPS 2023') and abstract checked; OpenReview search records list NeurIPS 2023 poster (forum bzs4uPLXvi); arXiv abs URL returned HTTP 200 on 2026-12-26.

---

## How this POC relates / what appears novel

**What the POC does.** `looped-latent-poc` is a small, self-contained synthetic study of whether **weight-looped depth** — one shared causal Transformer block applied `R` times before emitting a token, with no written intermediate text — helps on two tiny tasks: (i) a 5×5 colored-point geometry analogy (IID mixture of D4-only and pure-translation transforms; OOD is held-out transform compositions) and (ii) 6-node graph 3-coloring. It compares `looped_rR` with a compute-matched untied baseline (`std_c_rR`), a parameter-matched one-block baseline (`std_p`), and an explicit oracle-trace CoT baseline with trace-budget decoding and analytic no-KV-cache inference-FLOP accounting. Side tests cover sampling diversity and toy logistic probes on final-layer hidden states. Models are under 0.3M parameters, trained from scratch with one seed per condition.

**What is not novel (active areas).** Weight-tied / recurrent depth is old: Universal Transformers (`dehghani2019universal`) and Deep Equilibrium Models (`bai2019deep`) established weight sharing across depth and fixed-point training. Looped Transformers' computational expressivity is well established (RASP, `weiss2021thinking`; programmable computers, `giannou2023looped`; simulation of CoT steps, `saunshi2025reasoning`; formal separations from CoT, `xu2026formal`). Looped / recurrent-depth Transformers have been shown to help iterative in-context learning (`yang2024looped`; `huang2025transformers`) and length generalization on iterative tasks (`fan2025looped`; with limits examined by `liang2026beyond`), and the latent-reasoning / looped-LM space is crowded in 2025–2026 (Coconut, `hao2025coconut`; Huginn, `geiping2025huginn`; Ouro, `zhu2025ouro`; STARS, `yang2026stars`; depth extrapolation, `kohli2026loop`; and the verified extras below). CoT expressivity theory (`li2024chain`; `merrill2024expressive`), test-time compute scaling (`snell2025scaling`), and CoT-unfaithfulness / latent-CoT probing caveats (`turpin2023language`; `lu2025latentcot`) are also established. **We do not claim a new general theorem about frontier LLMs, and weight-looping itself is not new.**

**What appears novel / useful here.** The contribution is modest and is about integration, transparency, and presentation:

1. **A self-contained apples-to-apples harness** that separates parameter matching from compute matching (reporting both `std_c` and `std_p`), evaluates a trace-budget CoT baseline under the same decoder and FLOP-counting protocol, and adds diversity and toy probe side tests — all runnable on tiny models in about 21 minutes on one consumer GPU.
2. **An interactive research-paper / atlas presentation** that makes loop count, compute, accuracy/validity, and cost trade-offs directly inspectable, rather than arguing from a single benchmark point or fitting progress curves.
3. **Deliberately narrow, honest synthetic findings** exposed in that atlas. In the official run, looped R=2/R=4 solve IID geometry without CoT (100.0% / 99.9% exact) and beat the parameter-matched single block (41.2%), but compute-matched untied depth is about as good at R=2/R=4 (97.5% / 99.9%) and far better at R=8 (99.7% vs 73.6%); zero-shot OOD composition stays near floor for every row (0.1–1.9% exact). On graph coloring, CoT reaches a higher validity ceiling (99.3% vs 85.0% best looped, 91.4% best direct standard) at roughly tens-of-times higher inference FLOPs under this repo's no-KV-cache accounting (10.91× at 50% validity; 23.81× vs looped and 25.57× vs `std_c` at 80%). These are finite toy-scale ratios, not production-LLM costs or an acceleration trend.

**What the POC does not test (so the literature is context, not replication).** The tasks are fixed-length, so there is **no length-generalization sweep** (OOD is compositional, not longer); there are no frontier-scale models; there is no online or harmful-action monitoring (toy probes use final-layer states after the complete candidate answer, and CoT probes use oracle-trace prefixes); CoT trace faithfulness is not scored on coloring; each condition uses one seed; and FLOP ratios depend on the 8-layer CoT baseline and no-KV-cache decoding. The length-generalization papers (`fan2025looped`; `liang2026beyond`) and latent-CoT probing paper (`lu2025latentcot`) therefore frame limitations and future work, not direct replications. In particular, toy-probe results here should not be read through the safety claims of CoT-monitorability or looped-LM monitoring work; `turpin2023language` and `lu2025latentcot` are included to keep those caveats visible.

**Suggested positioning sentence.** *We provide a self-contained synthetic proof-of-concept and interactive atlas for weight-looped latent reasoning; weight-looping, CoT expressivity, and looped language models are active research areas, and our aim is transparent mechanism-level exposition at toy scale, not a new general claim about frontier LLMs.*

---

## Excluded from the core list (verified, but omitted for the 20-entry cap)

These were also checked via arXiv API metadata and the stated venue source, but are not in `references.json`; they are good candidates for follow-up or supplementary citation.

| Reference | Venue / status | arXiv | Why excluded from the core 20 |
|---|---|---|---|
| Hattie Zhou et al. (2024), *What Algorithms can Transformers Learn? A Study in Length Generalization* | ICLR 2024 (OpenReview poster; arXiv comment says "Preprint") | [2310.16028](https://arxiv.org/abs/2310.16028) | RASP-L length-generalization framework; strong context, but core already carries `fan2025looped` and `liang2026beyond` for looped length generalization. |
| Sean McLeish et al. (2026), *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence* | COLM 2026 (OpenReview record); arXiv Nov 2025 | [2511.07384](https://arxiv.org/abs/2511.07384) | Retrofitting recurrence into pretrained LMs (Rec-OLMo) is a major adjacent direction; cut for the entry cap. |
| Amirhossein Kazemnejad et al. (2023), *The Impact of Positional Encoding on Length Generalization in Transformers* | NeurIPS 2023 | [2305.19466](https://arxiv.org/abs/2305.19466) | Empirical positional-encoding baseline for length generalization; not looped-specific. |
| Samuel Marks, Max Tegmark (2024), *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets* | COLM 2024 | [2310.06824](https://arxiv.org/abs/2310.06824) | General linear-probe methodology; optional context for the toy probes, which are not truth probes. |
| Tomek Korbak et al. (2025), *Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety* | arXiv preprint | [2507.11473](https://arxiv.org/abs/2507.11473) | Safety/monitorability position paper; optional, since the POC does no online monitoring; core keeps `turpin2023language` and `lu2025latentcot`. |
| Guan Wang et al. (2025), *Hierarchical Reasoning Model* | arXiv preprint (no venue in arXiv metadata) | [2506.21734](https://arxiv.org/abs/2506.21734) | Hierarchical recurrent reasoning on ARC/Sudoku; not Transformer weight-looping; no peer-reviewed venue found. |
| Alexia Jolicoeur-Martineau (2025), *Less is More: Recursive Reasoning with Tiny Networks* | arXiv preprint (no venue in arXiv metadata) | [2510.04871](https://arxiv.org/abs/2510.04871) | Tiny Recursive Model (7M params, ARC-AGI); recursive but not a Transformer loop; tangential. |
| Pawel Olszowiec et al. (2026), *Monitoring latent reasoning in looped language models* | arXiv preprint (Oct 2026; no venue in arXiv metadata) | [2610.18127](https://arxiv.org/abs/2610.18127) | Mechanistic-interpretability inspection of eight looped LMs; highly relevant to future monitoring work, cut for the cap. |
| Jingwen Liu, Alexandr Andoni, Daniel Hsu (2026), *Fixed Universal Transformers* | NeurIPS 2026 (arXiv comment; OpenReview poster) | [2605.31423](https://arxiv.org/abs/2605.31423) | Recent Universal-Transformer variant on fixed-parameter simulation; adjacent theory. |
| Ahmadreza Jeddi et al. (2026), *LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation* | ICLR 2026 (arXiv comment; OpenReview poster) | [2602.11451](https://arxiv.org/abs/2602.11451) | Recent elastic-depth looped Transformer for latent reasoning; cut for the cap. |
| Rui-Jie Zhu et al. (2025), *A Survey on Latent Reasoning* | arXiv preprint | [2507.06203](https://arxiv.org/abs/2507.06203) | Broad survey; useful entry point, but not a primary reference. |
| Yongchao Zhou et al. (2024), *Transformers Can Achieve Length Generalization But Not Robustly* | arXiv preprint | [2402.09371](https://arxiv.org/abs/2402.09371) | Robustness caveat for length generalization; not looped-specific. |

## Uncertain / rejected / not relied upon

- **Rejected wrong ID:** `arXiv:2412.05178` resolves to an unrelated high-energy physics paper (*Examining hadronic resonance dynamics at energies available at the CERN Large Hadron Collider: Insights from EPOS4*), **not** Coconut. It was excluded. The verified Coconut paper is `arXiv:2412.06769` (`hao2025coconut`).
- **Rejected informal title variant:** "Coconut: Training Large Language Models to Reason Latently" was not used; the verified title is *Training Large Language Models to Reason in a Continuous Latent Space*.
- **Disclosed metadata caveats (entries remain verified):**
  - `snell2025scaling`: arXiv title differs from the ICLR 2025 Oral venue title (*...Can be More Effective than Scaling Parameters for Reasoning*); same authors, OpenReview forum `4FWAwZtd2n`.
  - `hao2025coconut`: OpenReview title uses singular "Model"; arXiv title uses "Models"; COLM 2025, forum `Itxz7S4Ip3`.
  - `giannou2023looped`: PMLR abstract wording differs slightly from arXiv v1; title, authors, venue, pages confirmed.
  - `zhu2025ouro`: preprint only as of the snapshot date; no peer-reviewed venue found.
  - `liang2026beyond`: arXiv preprint; OpenReview shows an ICLR 2027 Conference Submission under review (not published).
  - `lu2025latentcot`: workshop paper only (COLM 2025 XLLM-Reason-Plan workshop).
- No core entry relies on a secondary-only source. All 20 core entries were verified against arXiv API metadata and their arXiv abstract URLs, with venue status cross-checked as described above.

---

*All bibliographic data are from arXiv API records, PMLR pages, ICLR/COLM proceedings pages, and OpenReview venue-search records as accessed on 2026-12-26. This file contains no HTML and no project files outside `phase2/literature/` were modified.*
