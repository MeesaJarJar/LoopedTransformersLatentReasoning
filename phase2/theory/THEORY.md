# Theory for the Looped-Latent Reasoning Extension

This directory is the theory component of the Phase 2 research extension at `looped-latent-poc`. It gives a self-contained mathematical foundation for the interactive paper: definitions, theorem/lemma/proposition/corollary statements, proofs, explicit assumptions, and notes on what each result does and does not imply.

- `THEORY.md` (this file): human-readable notes. It is generated from the same source data as `proofs.json`, so the statements, assumptions and proofs match exactly.
- `proofs.json`: a JSON list of the 19 theorem-like items. Each item has fields `id`, `kind` (`theorem`, `lemma`, `proposition` or `corollary`), `title`, `statement_latex`, `plain_summary`, `assumptions` (list of strings), `proof_markdown`, `verification` (string naming the machine check or proof-only scope) and `widget_hint` (short tag). Text fields use Markdown with `$...$` / `$$...$$` math delimiters, directly renderable by MathJax/KaTeX.
- `check_theory.py`: standalone Python verifier for finite claims and numerical spot checks. Run `python check_theory.py` from any directory; it prints a concise pass/fail report and exits nonzero on failure.
- `CHECK_RESULTS.md`: command, date, pass/fail summary, an inventory of exhaustive versus numerically spot-checked claims, and the honest list of proof-only claims.

## Scope and status

The document separates three kinds of claims:

1. **Mathematical results** (theorems, lemmas, propositions and corollaries below), each with explicit assumptions and a proof. Some are universally quantified (for every $m$, every $R$, every complete metric space); `check_theory.py` verifies finite instances or numerical samples, not the universal quantifier itself.
2. **Machine-checked finite claims**: exhaustive enumerations (all functions on $m=3,4$; all permutations up to $m=7$; all grid transforms on the $5\times5$ grid) and numerical spot checks (random contractions, random softmax configurations, toy cost parameters). Exact coverage is recorded in `CHECK_RESULTS.md`.
3. **Architecture-level targets and empirical hypotheses**, which are *not* proved here. In particular, this document does not prove that the trained PyTorch Transformer in `src/models.py` implements pointer chasing or lookup; Section 3 gives an idealised lookup-register model, a one-head softmax readout lemma, and the additional ingredients a real finite-width block construction would need. It also does not prove that weight looping improves reasoning, generalisation, composition or diversity on the Phase 1 tasks; those are empirical questions, with Phase 1 results reported in `REPORT.md`.

Notation: $[m]=\{0,\dots,m-1\}$; $f^k$ is the $k$-fold composition of $f$ with itself ($f^0=\mathrm{id}$); $R$ is the loop count of a looped model; $L$ is the number of block applications per forward call (loops for looped models, layers for standard models); $d$ is model width, $h$ FFN width, $V$ vocabulary size, $P$ prompt length, $G$ number of generated tokens. $D_4$ is the dihedral group of order 8 (Section 7). Entropies use natural logarithms (nats).

## Contents

1. Exact unrolling equivalence — `THM-UNROLL`, `COR-UNROLL-PARAMS`, `PROP-UNROLL-FLOPS`
2. Finite dynamical systems — `THM-FINITE-ORBIT`, `COR-FINITE-PERM`
3. Pointer chasing and lookup simulation — `PROP-LOOKUP`, `LEM-SOFTMAX-LOOKUP`
4. Contraction and fixed points — `LEM-CONTRACTION`, `COR-CONTRACTION-BOUNDS`, `COR-CONTRACTION-FINITE`
5. Cost accounting — `PROP-COST-FORWARD`, `PROP-COST-KV`, `PROP-COST-BLOCKPASS`
6. Diversity and entropy — `PROP-OCCUPANCY`, `PROP-ENTROPY-NORM`, `PROP-DIVERSITY-RANKING`
7. Geometry and the D4 group — `THM-D4-GROUP`, `LEM-ISO-UNIQUE`, `PROP-GEOMETRY-CLASSES`
8. Proved, checked, assumed and empirical

## 1. Exact unrolling equivalence

The Phase 1 looped model (`LoopedTransformer` in `src/models.py`) embeds a token sequence $X$, applies one shared pre-LN Transformer block $R$ times, adding a learned per-step vector before each application, and then applies the final LayerNorm and LM head. The comparison unrolled model class has $R$ untied blocks with the same embedding and head but a separate parameter set $\theta_t$ and shift $U_t$ at each layer. The first theorem records the exact relationship; the corollary counts parameters and finite-precision descriptions; the proposition accounts for block-pass FLOPs.

### THM-UNROLL · Theorem — Exact unrolling equivalence

**Statement.**

Let $X=(x_1,\dots,x_S)$ be a token sequence, $E_\theta$ the token-plus-position embedding, $F_\theta:\mathbb{R}^{S\times d}\to\mathbb{R}^{S\times d}$ a causal Transformer block (or any parameterised block map), $U_t\in\mathbb{R}^{S\times d}$ a per-step input shift, and $H_\theta$ the final LayerNorm-plus-head. The weight-tied looped network
$$z_0=E_\theta(X),\qquad z_{t+1}=F_\theta(z_t+U_t)\quad (t=0,\dots,R-1),\qquad y_{\mathrm{loop}}=H_\theta(z_R)$$
computes exactly the same function as the untied step-conditioned $R$-layer network with blocks $G_t(x)=F_{\theta_t}(x+U_t)$ evaluated at $\theta_0=\dots=\theta_{R-1}=\theta$:
$$y_{\mathrm{untied}}=H_\theta\big(G_{R-1}\circ\cdots\circ G_0\circ E_\theta(X)\big).$$
In the repository, $U_t=\mathbf{1}_S u_t^\top$ with $u_t$ the $t$-th row of `loop_emb`; when $U_t=0$ for all $t$, the unrolled network is an $R$-layer Transformer of the standard architecture whose layer weights are tied (a special case of the untied family with $\theta_0=\dots=\theta_{R-1}$). With dropout disabled (or with the same realised dropout masks in both executions), the equality is exact in real arithmetic and term-by-term identical in floating-point arithmetic.

**Plain summary.** Looping one shared block R times is not a new computation graph: it is an R-layer network in which the same block weights are reused at every layer, while the per-step shifts U_t remain layer-specific and are shared with the step-conditioned untied comparison. Every looped model at horizon R is an untied step-conditioned R-layer model with equal block weights in every layer.

**Assumptions.**

- The looped model uses one shared block map F_theta, a shared embedding E_theta, a shared head H_theta and per-step input shifts U_t (in src/models.py, U_t broadcasts loop_emb.weight[t] across batch and sequence positions).
- The untied comparison network has R separate blocks G_t(x)=F_{theta_t}(x+U_t) with the same per-step shifts and the same embedding, head and causal mask.
- Dropout is disabled at evaluation (the repository default is dropout=0.0), or the two executions use the same realised dropout masks.
- Exact real-arithmetic equality requires only the definitions above. Bitwise floating-point equality additionally requires identical operation order and no cross-layer fusion or reassociation in the implementation.

**Proof.**

Write $G_t(x)=F_{\theta_t}(x+U_t)$. When $\theta_t=\theta$ for every $t$, $G_t(x)=F_\theta(x+U_t)$ for every $t$. We prove
$$G_{t-1}\circ\cdots\circ G_0\circ E_\theta(X)=z_t$$
by induction on $t$. For $t=0$ this is $z_0=E_\theta(X)$. If it holds for $t<R$, then
$$G_t\big(G_{t-1}\circ\cdots\circ G_0\circ E_\theta(X)\big)=G_t(z_t)=F_\theta(z_t+U_t)=z_{t+1}.$$
At $t=R$, applying the common head $H_\theta$ gives $y_{\mathrm{untied}}=H_\theta(z_R)=y_{\mathrm{loop}}$. This is an identity of functions in real arithmetic, not an approximation.

In finite precision, the looped computation executes, for $t=0,\dots,R-1$, the addition $z+U_t$, the same block code on arrays of the same shape, and the same head; the untied network executes identical operations in the identical order once the ties $\theta_t=\theta$ are imposed. If dropout is off (or the realised masks coincide), every intermediate array, and hence the output, is bitwise identical. If an implementation fuses layers or reassociates floating-point sums differently across depth, the two outputs can differ by rounding, but the real-arithmetic identity is unaffected.

**What this does.** It licenses depth-$R$ reasoning about looped models: a weight-tied looped Transformer is literally an $R$-layer network with tied layers. It also explains why the untied baseline in the paper must include the same per-step shifts $U_t$ to be an exact unrolling, and why zero loop embeddings make the unrolling a plain standard Transformer with tied weights.

**What this does not imply.** It does not say looping has no empirical benefit: tying changes the optimisation problem, parameter count and inductive bias. It does not equate the looped model with the repository's `std_c` baseline at arbitrary trained weights when loop embeddings are nonzero, because `std_c` has no $x+U_t$ input injection. It says nothing about training dynamics, gradient noise or adaptive halting (the base model has no halting).

**Machine verification.** Proof-only for arbitrary R and real weights. Machine-checked finite instance: check C02 builds the repository's LoopedTransformer and compares it bitwise with a manually unrolled network of deep-copied untied blocks for R=1,2,3,5, with zero and random loop embeddings; max |difference| is exactly 0.

**Widget hint.** `unroll-toggle`

### COR-UNROLL-PARAMS · Corollary — Parameter budget and finite-precision counting

**Statement.**

Under the architecture of `src/models.py` with width $d$, FFN width $h$, vocabulary size $V$, maximum sequence length $S_{\max}$ and $R\ge1$ steps, one pre-LN block has
$$P_{\mathrm{blk}}=4d^2+2dh+9d+h$$
parameters and the embedding, final normalisation and head part has
$$P_{\mathrm{base}}=2Vd+S_{\max}d+2d.$$
Hence
$$P_{\mathrm{loop}}(R)=P_{\mathrm{base}}+P_{\mathrm{blk}}+Rd,\qquad P_{\mathrm{std}}(R)=P_{\mathrm{base}}+R\,P_{\mathrm{blk}},\qquad P_{\mathrm{untied\text{-}shift}}(R)=P_{\mathrm{base}}+R\,P_{\mathrm{blk}}+Rd.$$
Looping therefore saves $(R-1)P_{\mathrm{blk}}$ parameters relative to the untied step-conditioned unrolling of Theorem THM-UNROLL, and saves $(R-1)P_{\mathrm{blk}}-Rd$ parameters relative to the repository's standard untied baseline. At $R=1$, $P_{\mathrm{loop}}(1)=P_{\mathrm{std}}(1)+d$, and because `loop_emb` is zero-initialised, the initialised $R=1$ looped model computes the same function as the one-block standard model with identical block, embedding and head weights. Finally, suppose each scalar parameter takes one of at most $2^b$ values for an integer $b\ge1$ (a $b$-bit finite-precision grid). Then the looped parameter space has cardinality at most $2^{b(P_{\mathrm{base}}+P_{\mathrm{blk}}+Rd)}$, while the untied step-conditioned parameter space has cardinality at most $2^{b(P_{\mathrm{base}}+R P_{\mathrm{blk}}+Rd)}$. For $R\ge2$, $P_{\mathrm{blk}}>0$ and $b\ge1$ the first exponent is strictly smaller, and by Theorem THM-UNROLL every function realisable by the looped model at horizon $R$ is realisable by the untied step-conditioned family.

**Plain summary.** Relative to the untied step-conditioned unrolling of Theorem THM-UNROLL, looping saves (R-1)P_blk parameters (both models carry the R-by-d loop embeddings). Relative to the repository's standard untied baseline, which has no loop embeddings, the saving is (R-1)P_blk - R d. Looping also makes the parameter space exponentially smaller in bit-description terms than untied depth. In b-bit finite precision (integer b >= 1) the looped model cannot describe more functions than that smaller parameter budget allows, and all its functions belong to the untied step-conditioned family.

**Assumptions.**

- Repository parameterisation: pre-LN Transformer block with biased qkv and output projections, biased two-layer GELU MLP, untied LM head without bias, token and positional embeddings, final LayerNorm, and a learned loop_emb table of shape R by d.
- R >= 1 steps; P_blk > 0 holds for every nondegenerate width/FFN and in particular for all repository models.
- For the counting statement, each scalar parameter is restricted to a finite set of size at most 2^b with integer b >= 1; the input domain is finite (bounded token sequences) so the set of realisable functions is finite.

**Proof.**

Count the parameters of one block in `src/models.py`. Attention: the qkv linear map $d\times 3d$ with $3d$ biases has $3d^2+3d$ parameters; the output projection $d\times d$ with $d$ biases has $d^2+d$. MLP: the two linears with biases have $(dh+h)+(hd+d)=2dh+h+d$. Two LayerNorms contribute $2d$ each, i.e. $4d$. Summing,
$$P_{\mathrm{blk}}=(3d^2+3d)+(d^2+d)+(2dh+h+d)+4d=4d^2+2dh+9d+h.$$
The remaining parameters are token embeddings $Vd$, positional embeddings $S_{\max}d$, final LayerNorm $2d$, and the untied LM head $Vd$ with no bias, so $P_{\mathrm{base}}=2Vd+S_{\max}d+2d$.

A looped model stores one block, one embedding table, one head and `loop_emb` of shape $R\times d$: $P_{\mathrm{loop}}(R)=P_{\mathrm{base}}+P_{\mathrm{blk}}+Rd$. The repository standard model stores $R$ blocks and no loop embeddings: $P_{\mathrm{std}}(R)=P_{\mathrm{base}}+R P_{\mathrm{blk}}$. The untied step-conditioned unrolling of Theorem THM-UNROLL stores $R$ blocks and one shift vector per layer: $P_{\mathrm{untied\text{-}shift}}(R)=P_{\mathrm{base}}+R P_{\mathrm{blk}}+Rd$. Subtracting gives
$$P_{\mathrm{untied\text{-}shift}}(R)-P_{\mathrm{loop}}(R)=(R-1)P_{\mathrm{blk}},\qquad P_{\mathrm{std}}(R)-P_{\mathrm{loop}}(R)=(R-1)P_{\mathrm{blk}}-Rd.$$
For $R=1$, $P_{\mathrm{loop}}(1)=P_{\mathrm{std}}(1)+d$; with the zero-initialised loop embedding, $F_\theta(x+0)=F_\theta(x)$, so the initialised $R=1$ looped model and the one-block standard model with the same block, embedding and head weights compute the same function.

For the counting claim, a parameter vector in a set of size at most $M$ can realise at most $M$ distinct functions, since the map from parameter settings to realised functions is single-valued. The looped parameter space has size at most $2^{b(P_{\mathrm{base}}+P_{\mathrm{blk}}+Rd)}$ and the untied step-conditioned parameter space has size at most $2^{b(P_{\mathrm{base}}+R P_{\mathrm{blk}}+Rd)}$. Their exponent difference is $b(R-1)P_{\mathrm{blk}}>0$ for $R\ge2$, $P_{\mathrm{blk}}>0$ and integer $b\ge1$. The restriction $\theta_0=\dots=\theta_{R-1}$ maps the untied step-conditioned parameter space onto the looped parameter space, so by Theorem THM-UNROLL every looped-$R$ function lies in the untied step-conditioned $R$-layer family.

**What this does.** It gives the exact parameter accounting behind the paper's claim that looping mainly saves parameters, and a finite-precision size bound: with $b$ bits per scalar, the tied model's parameter space is exponentially smaller than the untied step-conditioned one.

**What this does not imply.** Counting gives an upper bound on the number of functions and containment in the untied family; it does **not** by itself prove strict inclusion of function classes (that would need an explicit separating witness and is not claimed here). A smaller parameter count does not imply better generalisation or sample efficiency: that is an empirical question. Nor is looping "free depth": relative to a parameter-matched shallower model it spends more block passes (Proposition PROP-UNROLL-FLOPS).

**Machine verification.** Machine-checked in check C03: exact integer agreement of the closed forms with torch parameter counts of the repository models for geometry and colouring at R=1,2,4,8 (and the std_p widths), plus the saving identities and the finite-precision exponent inequality on toy grids.

**Widget hint.** `parameter-budget-bars`

### PROP-UNROLL-FLOPS · Proposition — Block-pass FLOPs and what looping can and cannot buy

**Statement.**

Adopt the matmul FLOP convention of `src/flops.py`: one multiply-add is 2 FLOPs; embeddings, LayerNorm, softmax, GELU, bias additions, residual additions, loop-embedding additions, dropout and sampling are excluded. One application of a width-$d$, FFN-width-$h$ Transformer block to $S$ tokens costs
$$B(S)=8Sd^2+4S^2d+4Sdh=4Sd(2d+S+h)$$
FLOPs. A full forward pass over $S$ tokens with $L$ block applications (loops for a looped model, layers for a standard model) costs
$$F(S;L)=L\,B(S)+2SdV.$$
In particular, a looped-$R$ model and a standard-$R$ model of the same width $d$, FFN width $h$ and vocabulary $V$ have identical forward FLOPs $F(S;R)$, and the same number $R$ of block passes per forward call.

**Plain summary.** At equal width and equal number of block passes, a weight-looped model and an untied model cost exactly the same matmul FLOPs. Looping buys parameter sharing, not cheaper forward arithmetic; compared with a parameter-matched shallower block it spends more serial block passes.

**Assumptions.**

- Matmul FLOP convention and exclusions exactly as in src/flops.py (1 multiply-add = 2 FLOPs; LM head applied to all S positions once).
- Equal width d, FFN width h, vocabulary V and number of block applications R for the looped and standard comparison.
- Batch size one in the logical accounting (or per-example accounting excluding padding), causal attention over S positions.

**Proof.**

For $S$ tokens, the qkv projection multiplies an $S\times d$ activation matrix by a $d\times 3d$ weight matrix: $2\cdot S\cdot d\cdot 3d=6Sd^2$ FLOPs. The output projection $d\times d$ costs $2Sd^2$. The two FFN linears $d\times h$ and $h\times d$ cost $2Sdh$ each, i.e. $4Sdh$. Attention scores multiply $S$ queries by $S$ keys of dimension $d$: $2S^2d$; the weighted sum multiplies an $S\times S$ weight matrix by $S\times d$ values: $2S^2d$. Summing,
$$B(S)=6Sd^2+2S^2d+2S^2d+2Sd^2+4Sdh=8Sd^2+4S^2d+4Sdh=4Sd(2d+S+h).$$
Applying $L$ blocks costs $L\,B(S)$; the single LM head over all $S$ positions costs $2SdV$, giving $F(S;L)=L\,B(S)+2SdV$.

By Theorem THM-UNROLL, a looped-$R$ forward pass and a standard-$R$ forward pass perform the same sequence of $R$ block matrix multiplications on activations of the same shapes, with the same $d,h,V,S$, followed by the same head. Every matmul in $F(S;R)$ is therefore identical. Loop-embedding additions are vector additions and are excluded by the stated convention.

**What looping can buy.** (i) Parameter sharing: $R$ passes use one block's worth of weights, so unique **block** parameters are reduced by about a factor $R$. Total model parameters are not $R\times$ smaller because the embeddings, head and final LayerNorm are not repeated; relative to the repository's standard `std_c` baseline, the exact parameter saving is $(R-1)P_{\mathrm{blk}}-Rd$ (Corollary COR-UNROLL-PARAMS). (ii) A structural inductive bias: the same transition is applied repeatedly, which may help sample efficiency or length generalisation on some tasks -- an empirical hypothesis, not a consequence of this proposition, and not supported as a consistent gain over compute-matched untied depth in the Phase 1 runs. (iii) A natural substrate for iterating a learned transition or lookup operator (Section 3) or for adding adaptive halting (not part of this model). (iv) Weight memory savings; KV-cache memory is not reduced, because the cache stores keys and values for all $R$ block applications, shared weights or not.

**What looping cannot buy.** (i) At fixed horizon $R$, functions outside the untied step-conditioned $R$-layer family with the same width and FFN (Theorem THM-UNROLL). (ii) Lower matmul FLOPs than a compute-matched untied $R$-layer model with the same width and FFN (this proposition). (iii) Raw expressivity through weight tying at fixed horizon: the looped class is a restricted subfamily. Any accuracy advantage over compute-matched untied depth must come from optimisation, statistical strength or inductive bias, and must be demonstrated empirically.

**Machine verification.** Machine-checked in check C04 against src/flops.py block_forward_flops and forward_flops over a grid of S, d, h, L, V, and for repository looped/standard specs at R=1,2,4,8; also reused in the exact cost checks C11-C12.

**Widget hint.** `block-pass-flops`

### Connection to the Phase 1 baselines

Theorem THM-UNROLL and Proposition PROP-UNROLL-FLOPS explain structurally why the Phase 1 comparison needs two standard controls. At equal loop/layer count $R$, width $d$ and FFN width $h$, `looped_rR` and `std_c_rR` have identical forward FLOPs, while `std_c` has $(R-1)P_{\mathrm{blk}}-Rd$ more parameters. Matching the looped model's parameter count instead requires a single shallower or narrower block (`std_p`), which uses far fewer block passes per token. Looping's guaranteed accounting effects are parameter savings and a tied-weight inductive bias; neither theorem says the tied model will be more accurate per FLOP. In the Phase 1 runs, `std_c` was comparable to or better than looped models on geometry at matched FLOPs and better on colouring, while looping saved parameters (see `REPORT.md` §3).

## 2. Finite dynamical systems

A deterministic map on a finite set is the simplest model of a deterministic loop state. For a fixed input and fixed evaluation mode, a looped block with finitely many representable states updates its state by a deterministic rule on a finite set. This section records the complete orbit structure of any self-map of a finite set.

### THM-FINITE-ORBIT · Theorem — Tail-and-cycle decomposition of a finite dynamical system

**Statement.**

Let $m\ge1$, $[m]=\{0,1,\dots,m-1\}$, $f:[m]\to[m]$, and $x_t=f^t(x)$ with $f^0=\mathrm{id}$ and $f^{t+1}=f\circ f^t$. For every $x\in[m]$ there are unique integers $\mu(x)\ge0$ and $\lambda(x)\ge1$, with $\mu(x)+\lambda(x)\le m$, such that:
(i) $x_0,\dots,x_{\mu+\lambda-1}$ are pairwise distinct, $x_{\mu+\lambda}=x_\mu$, and $f$ maps $\{x_\mu,\dots,x_{\mu+\lambda-1}\}$ cyclically onto itself;
(ii) for every $k\ge0$,
$$f^k(x)=\begin{cases}x_k, & 0\le k<\mu,\\[2pt] x_{\mu+((k-\mu)\bmod\lambda)}, & k\ge\mu;\end{cases}$$
(iii) $f^{k+\lambda}(x)=f^k(x)$ for all $k\ge\mu$, and $\mu(x)=0$ if and only if $x$ is periodic, i.e. $f^k(x)=x$ for some $k\ge1$.
Globally, $\mu_*=\max_x\mu(x)\le m-1$, the distinct cycles partition the periodic points, the sum of all cycle lengths is at most $m$, and with $\Lambda=\mathrm{lcm}\{\lambda(x):x\in[m]\}$ one has $f^{k+\Lambda}(x)=f^k(x)$ for every $x\in[m]$ and every $k\ge\mu_*$.

**Plain summary.** Every deterministic map on m finite states is a collection of directed cycles with trees feeding into them. Each orbit has a tail of length at most m-1 and then repeats with period at most m; f^k(x) has an explicit closed form; after at most m-1 steps all orbits repeat with the common period given by the lcm of cycle lengths.

**Assumptions.**

- The state space [m] is finite with m >= 1 and f is a deterministic self-map of [m].
- f^0 is the identity map and f^k denotes k-fold composition.

**Proof.**

Consider the $m+1$ elements $x_0,x_1,\dots,x_m$ of the $m$-element set $[m]$. Two of them coincide. Let $j$ be the smallest index with $x_j\in\{x_0,\dots,x_{j-1}\}$, and let $\mu<j$ be the unique index with $x_\mu=x_j$; set $\lambda=j-\mu\ge1$. Minimality of $j$ says exactly that $x_0,\dots,x_{j-1}=x_0,\dots,x_{\mu+\lambda-1}$ are pairwise distinct, and $j=\mu+\lambda\le m$; hence $\mu+\lambda\le m$ and $\mu\le m-1$, $\lambda\le m$.

Because $x_{\mu+\lambda}=x_\mu$ and the recursion is deterministic, induction on $q\ge0$ gives
$$x_{\mu+q\lambda+r}=x_{\mu+r}\qquad(0\le r<\lambda).$$
For $q=0$ this is the definition, and if it holds for $q$ then
$$x_{\mu+(q+1)\lambda+r}=f^\lambda(x_{\mu+q\lambda+r})=f^\lambda(x_{\mu+r})=x_{\mu+r+\lambda}=x_{\mu+r}.$$
For $k\ge\mu$ write $k=\mu+q\lambda+r$ with $q\ge0$ and $0\le r<\lambda$; then $x_k=x_{\mu+r}=x_{\mu+((k-\mu)\bmod\lambda)}$, proving (ii). For $0\le k<\mu$, $x_k$ is $x_k$ by definition. Uniqueness of $\mu$ and $\lambda$ follows because they are determined by the first repeated value and the first repeat index. Restricting $f$ to $C(x)=\{x_\mu,\dots,x_{\mu+\lambda-1}\}$ sends $x_{\mu+r}$ to $x_{\mu+r+1}$ for $r<\lambda-1$ and $x_{\mu+\lambda-1}$ to $x_{\mu+\lambda}=x_\mu$, so $C(x)$ is a cycle of length $\lambda$.

For (iii): if $k\ge\mu$, adding $\lambda$ to $k$ leaves $(k-\mu)\bmod\lambda$ unchanged, so the closed form gives $x_{k+\lambda}=x_k$. If $\mu=0$, then $x_\lambda=x_0$ with $\lambda\ge1$, so $x$ is periodic. If $\mu>0$, pairwise distinctness separates $\{x_0,\dots,x_{\mu-1}\}$ from $\{x_\mu,\dots,x_{\mu+\lambda-1}\}$; by the closed form every $x_k$ with $k\ge\mu$ lies in the second set, so $x_k\ne x_0$ for all $k\ge1$ and $x$ is not periodic.

For the global statements: $\mu_*\le m-1$ was shown above. Every periodic point lies on one of the cycles $C(x)$; two cycles that meet are equal because $f$ is deterministic, so the distinct cycles are pairwise disjoint and their lengths sum to at most $m$. Let $\Lambda=\mathrm{lcm}\{\lambda(x):x\in[m]\}$; this is also the lcm of the lengths of all distinct cycles. For $k\ge\mu_*$, $x_k$ lies on its cycle and $\lambda(x)\mid\Lambda$, hence $f^\Lambda(x_k)=x_k$, i.e. $x_{k+\Lambda}=x_k$.

**What this does.** It is the complete structure theorem for deterministic finite-state dynamics: trajectories are eventually periodic, with explicit tail/cycle parameters and a closed form for every iterate. It is the mathematical basis for pointer-chasing simulation (Section 3) and for interpreting finite-precision hidden-state trajectories of a deterministic loop.

**What this does not imply.** A cycle in hidden-state space is not by itself a failure: the target function $f^t(s)$ itself has tail-and-cycle structure (tail at most $m-1$, period at most $m$). The theorem says nothing about which cycle a trained network uses or whether the cycle encodes the right answer. With per-step loop embeddings the update is non-autonomous (time-dependent), so the theorem applies only after augmenting the state with the step counter, and the global periodicity conclusion is then about the augmented state. With stochastic sampling the trajectory is a Markov chain on a finite state space, not a deterministic orbit.

**Machine verification.** Machine-checked exhaustively in check C05 for all 27 functions on m=3 and all 256 functions on m=4 (every start state, closed form up to k=3m+5, bounds, minimality, periodicity, global lcm period), and on 600 random functions for m=5,6,7.

**Widget hint.** `functional-graph-orbit`

### COR-FINITE-PERM · Corollary — Permutations are pure cycles; cycle type and order

**Statement.**

A map $f:[m]\to[m]$ is a bijection (a permutation) if and only if $\mu(x)=0$ for every $x\in[m]$, i.e. every orbit is a pure cycle. In that case $[m]$ is a disjoint union of cycles of lengths $\lambda_1,\dots,\lambda_r\ge1$ with $\sum_{i=1}^r\lambda_i=m$ (the cycle type, a partition of $m$),
$$\mathrm{ord}(f)=\min\{k\ge1:f^k=\mathrm{id}\}=\mathrm{lcm}(\lambda_1,\dots,\lambda_r),$$
and the maximum possible order over all permutations of $m$ elements is Landau's function
$$g(m)=\max\Big\{\mathrm{lcm}(\lambda_1,\dots,\lambda_r):\ \lambda_1+\dots+\lambda_r=m,\ \lambda_i\ge1\Big\}.$$

**Plain summary.** On a finite set, bijections are exactly the maps with no transient tails: every point lies on a pure cycle. A permutation's cycle type is a partition of m; the cycle type determines its conjugacy class (not the permutation itself), and its order is the lcm of its cycle lengths. The largest possible order is Landau's function g(m).

**Assumptions.**

- Finite set [m] with m >= 1 and deterministic self-map f.
- Cycle lengths are positive integers summing to m.

**Proof.**

Suppose first that $f$ is a bijection and some $x$ had $\mu(x)>0$. Then $\mu\ge1$ and by Theorem THM-FINITE-ORBIT the elements $x_{\mu-1}$ (in the tail) and $x_{\mu+\lambda-1}$ (on the cycle) are distinct, yet both map to $x_\mu$:
$$f(x_{\mu-1})=x_\mu,\qquad f(x_{\mu+\lambda-1})=x_{\mu+\lambda}=x_\mu.$$
This contradicts injectivity. Hence $\mu(x)=0$ for every $x$. Conversely, if $\mu(x)=0$ for every $x$, then each $x$ lies on its cycle and $f$ acts as a cyclic permutation on each cycle, so $f$ is a bijection. The cycles are pairwise disjoint and cover $[m]$, so their lengths form a partition of $m$.

For a permutation with cycle lengths $\lambda_1,\dots,\lambda_r$, the equality $f^k=\mathrm{id}$ holds if and only if every $x$ returns to itself after $k$ steps, i.e. if and only if $\lambda_i\mid k$ for every $i$. This is equivalent to $\mathrm{lcm}(\lambda_1,\dots,\lambda_r)\mid k$, so the least positive such $k$ is the lcm. Maximising this lcm over all partitions of $m$ gives $g(m)$.

**What this does.** It explains why permutation pointer tables (every node has one outgoing and one incoming pointer) yield pure cycles, and gives the exact period of the full state under repeated permutation: the order is the lcm of cycle lengths, which can be much larger than the longest cycle (Landau's function).

**What this does not imply.** General finite maps have tails, so a looped lookup for a non-injective table reaches a cycle only after at most $m-1$ steps. The corollary is about permutations as functions, not about whether a Transformer learns them or represents them in a particular basis.

**Machine verification.** Machine-checked in check C06 over all permutations for m=3,4,5,6,7 (5,910 permutations): mu=0 everywhere, order equals the lcm of cycle lengths and is minimal, counts equal m!, and the maximum order matches Landau g(m); g(m) is also computed from partitions for m=1..10 and matches 1,2,3,4,6,6,12,15,20,30.

**Widget hint.** `permutation-cycles`

### Connection to pointer chasing and finite loopers

The idealised pointer-chasing task is exactly iteration of a finite self-map $f:[m]\to[m]$: a table gives $f$, and the required output after $t$ steps is $f^t(s)$. Theorem THM-FINITE-ORBIT shows that the answer sequence has a transient of at most $m-1$ steps and then period $\lambda(s)\le m$, and Corollary COR-FINITE-PERM shows that when the table is a permutation there is no transient at all.

The same theorem constrains any deterministic autonomous looped computation with finitely many hidden states: for a fixed prompt, if the block has no step embedding and no stochasticity, an exact finite-precision state trajectory must eventually cycle. Three cautions prevent over-reading this:

- **Step embeddings break autonomy.** A looped model with per-step shifts $u_t$ applies $F_\theta(z+u_t)$, which depends on $t$. Appending the step index to the state restores an autonomous finite map, but then the state need not return without also returning to the same step; over a fixed horizon $R$ there is no requirement of periodicity.
- **Hidden-state cycles are not failure.** The target function $f^t(s)$ is itself eventually periodic (tail at most $m-1$, period at most $m$), so a correct lookup implementation must exhibit the same tail-and-cycle pattern in its register.
- **Sampling is not deterministic.** Temperature sampling makes the generated-token process a Markov chain on a finite state space, not a deterministic orbit; the deterministic theorem applies to fixed seeds / greedy / eval paths.

**What is not claimed:** that trained loopers converge to or cycle through semantically meaningful answers, or that every non-monotonicity in an $R$-sweep is explained by cycles. The theorem is a structural constraint on finite deterministic dynamics, not an empirical claim about learning.

## 3. Pointer chasing and lookup simulation

**Pointer-chasing task (idealised).** Input: a table of a function $f:[m]\to[m]$ (for example $m$ rows "node $i$ points to node $f(i)$"), a start node $s\in[m]$, and a horizon $t$. Output: $f^t(s)$. This is a canonical test of whether an architecture can implement repeated state-dependent lookup rather than a fixed-depth circuit. The Phase 1 tasks are geometry analogy and graph colouring, not pointer chasing; this section is an architecture-level target analysis for the interactive paper.

The abstraction has two levels: (i) an exact register-machine block that iterates the lookup map (Proposition PROP-LOOKUP), and (ii) a one-head softmax lemma showing how closely a single attention readout can approximate one lookup step when the matching key has margin $\Delta$ (Lemma LEM-SOFTMAX-LOOKUP). Neither level constructs a full finite-weight Transformer block that solves the task.

### PROP-LOOKUP · Proposition — Idealised lookup-register simulation

**Statement.**

Fix $m\ge1$ and a table $T$ encoding a function $f:[m]\to[m]$. Consider an idealised register machine whose state is a pair $(q,T)$, with $q\in[m]$ a register and $T$ a read-only table, and whose shared (weight-tied) block is the exact lookup map
$$B_f(q,T)=\big(f(q),\,T\big).$$
Then for every $s\in[m]$, every table $T$ encoding $f$, and every $t\ge0$,
$$B_f^{\circ t}(s,T)=\big(f^t(s),\,T\big).$$
In particular, starting from register $q_0=s$, after $t$ loops the register holds $f^t(s)$, and the register sequence $q_t=f^t(s)$ has the tail-and-cycle structure of Theorem THM-FINITE-ORBIT with tail $\mu(s)\le m-1$ and period $\lambda(s)\le m$.

**Plain summary.** An idealised shared lookup-register block that replaces the current node q by f(q) computes f^t(s) after t loops by a one-line induction. This is the abstract pointer-chasing algorithm a looped model would have to emulate; it is not a construction of softmax Transformer weights.

**Assumptions.**

- Let the table encode f:[m]->[m] and let the register hold an element of [m] exactly (no approximation).
- The shared block performs exact lookup B_f(q,T)=(f(q),T) and leaves the table read-only.
- One block application per loop, no noise, no step-dependent update.

**Proof.**

Induction on $t$. For $t=0$, $B_f^{\circ0}(s,T)=(s,T)=(f^0(s),T)$. If $B_f^{\circ t}(s,T)=(f^t(s),T)$, then
$$B_f^{\circ(t+1)}(s,T)=B_f\big(f^t(s),T\big)=\big(f(f^t(s)),T\big)=\big(f^{t+1}(s),T\big).$$
The orbit and tail/cycle claims are Theorem THM-FINITE-ORBIT applied to $f$. In the idealised machine, storing $T$ takes $m$ table entries and storing $q$ takes $\lceil\log_2 m\rceil$ bits; each loop does one table lookup and one state update.

**What this does.** It formalises the pointer-chasing / lookup target: a shared transition block iterated $t$ times computes the $t$-th iterate of a table function, and its trajectory inherits the tail-and-cycle decomposition. It shows what an architecture would need to do at the algorithmic level, and explains the finite horizon: the maximum transient is $\mu_*\le m-1$, so every starting orbit is already on its eventual cycle by $t\ge m-1$ (each orbit enters its own cycle, not every cycle), after which the required answer $f^t(s)$ varies periodically with period $\lambda(s)\le m$.

**What this does not imply.** It is a theorem about an idealised exact-lookup register machine, **not** about the finite-weight PyTorch Transformer in `src/models.py`, which has LayerNorm, GELU, residual streams, softmax attention and learned weights. It does not show that a softmax attention head or MLP can implement $B_f$ exactly, nor that a trained model learns to do so. Section 3 lists the precise additional ingredients a real-block construction would need and the one-head softmax lemma gives only a quantitative readout bound.

**Machine verification.** Machine-checked abstract simulation in check C07: for all 27 functions on m=3 and all 256 functions on m=4, every start s and every t=0..8, iterating the lookup table reproduces both the power formula and the closed form of Theorem THM-FINITE-ORBIT. This checks the abstract register model only, not any Transformer weights.

**Widget hint.** `pointer-chase-simulator`

### LEM-SOFTMAX-LOOKUP · Lemma — Softmax lookup margin bound (one-head attention compatibility)

**Statement.**

Consider one attention head at a query position attending to $S\ge2$ positions with logits $a_1,\dots,a_S\in\mathbb{R}$, weights $p_j=e^{a_j}/\sum_{\ell=1}^S e^{a_\ell}$, values $v_1,\dots,v_S\in\mathbb{R}^{d_h}$, and output $y=\sum_{j=1}^S p_j v_j$. Fix a target position $j^*$ and let
$$\Delta=a_{j^*}-\max_{j\ne j^*}a_j.$$
Then
$$p_{j^*}\ge\frac{1}{1+(S-1)e^{-\Delta}},\qquad \sum_{j\ne j^*}p_j\le\eta(\Delta,S):=\frac{(S-1)e^{-\Delta}}{1+(S-1)e^{-\Delta}},$$
and for every norm $\|\cdot\|$ on $\mathbb{R}^{d_h}$,
$$\|y-v_{j^*}\|\le\sum_{j\ne j^*}p_j\|v_j-v_{j^*}\|\le\eta(\Delta,S)\max_{j\ne j^*}\|v_j-v_{j^*}\|.$$
In particular, if values encode row targets $v_i=e_{f(i)}$ in an orthonormal family and the already-scaled logits have a matching margin $\Delta=\beta$ (for example, orthonormal one-hot keys with scores $a_j=\beta\langle e_{i^*},e_j\rangle$, so $a_{i^*}=\beta$ and all other scores are $0$), then the attention readout is within $\eta(\beta,S)\max_{j\ne i^*}\|e_{f(j)}-e_{f(i^*)}\|$ of the lookup value; for $\beta=20$ and $S\le32$, $\eta(\beta,S)<6.4\times10^{-8}$. Here $\beta$ is the **scaled logit margin**, not a raw inner-product gap: the repository computes logits $a_j=\langle q,k_j\rangle/\sqrt{d_h}$ (`scale = 1/sqrt(head_dim)`), so a raw inner-product gap $\beta$ gives logit margin $\Delta=\beta/\sqrt{d_h}$, and logit margin $\Delta=\beta$ requires raw gap $\beta\sqrt{d_h}$ (or an equivalent scaling in the key/query encoding).

**Plain summary.** Softmax attention cannot be exactly one-hot at finite logits, but if the matching key beats every other key by scaled-logit margin Delta, the total weight on all non-matching positions is at most (S-1)e^{-Delta}/(1+(S-1)e^{-Delta}), and the readout error is that fraction times the value diameter. A large scaled-logit margin makes a one-head lookup readout quantitatively close to exact. In the repository the logits carry a 1/sqrt(head_dim) scale, so the margin is measured after that scaling.

**Assumptions.**

- One softmax attention head at a designated query position over S >= 2 positions; j* is the matching position and Delta >= 0 is its scaled-logit margin over all other positions.
- Values lie in a normed vector space and the output is the convex weighted sum y = sum_j p_j v_j (before output projection, residual and subsequent layers).
- For the lookup interpretation: row positions carry keys and target values, and the scaled logits give a matching margin Delta = beta over the other rows. With the repository scaling a_j = <q,k_j>/sqrt(d_h), a raw inner-product gap beta gives logit margin beta/sqrt(d_h); the single-head readout error bound is conditional on those representations being supplied.

**Proof.**

If $S=1$ the claims are immediate ($p_{j^*}=1$, error $0$), so let $S\ge2$. For every $j\ne j^*$ we have $a_j\le a_{j^*}-\Delta$, hence
$$p_j=\frac{e^{a_j}}{\sum_{\ell=1}^S e^{a_\ell}}\le\frac{e^{a_{j^*}-\Delta}}{\sum_{\ell=1}^S e^{a_\ell}}=e^{-\Delta}p_{j^*}.$$
Summing over the $S-1$ indices $j\ne j^*$ gives
$$1-p_{j^*}=\sum_{j\ne j^*}p_j\le(S-1)e^{-\Delta}p_{j^*},$$
so $1\le p_{j^*}\big(1+(S-1)e^{-\Delta}\big)$, i.e. $p_{j^*}\ge\big(1+(S-1)e^{-\Delta}\big)^{-1}$, and therefore $\sum_{j\ne j^*}p_j=1-p_{j^*}\le\eta(\Delta,S)$.

Using $\sum_j p_j=1$,
$$y-v_{j^*}=\sum_{j=1}^S p_j(v_j-v_{j^*})=\sum_{j\ne j^*}p_j(v_j-v_{j^*}).$$
The triangle inequality gives $\|y-v_{j^*}\|\le\sum_{j\ne j^*}p_j\|v_j-v_{j^*}\|\le\big(\sum_{j\ne j^*}p_j\big)\max_{j\ne j^*}\|v_j-v_{j^*}\|\le\eta(\Delta,S)\max_{j\ne j^*}\|v_j-v_{j^*}\|$.

For the orthonormal/$\beta$ case, take already-scaled logits $a_j=\beta\langle \tilde q,\tilde k_j\rangle$ with orthonormal $\tilde k_j$ and $\tilde q=\tilde k_{i^*}$; these equal $\beta$ at the matching row and $0$ at all other rows, so $\Delta=\beta$. In the repository, attention logits are $\langle q,k_j\rangle/\sqrt{d_h}$ with `scale=1/sqrt(head_dim)`: a raw inner-product gap $\beta$ then gives logit margin $\Delta=\beta/\sqrt{d_h}$, and obtaining $\Delta=\beta$ requires raw gap $\beta\sqrt{d_h}$ or an equivalent rescaling in the query or key encoding. Substituting $S\le32$ and $\beta=20$ gives $\eta(20,32)=31e^{-20}/(1+31e^{-20})\approx6.39\times10^{-8}$ (since $e^{-20}\approx2.061\times10^{-9}$). The bound is sharp in general: if all non-target logits equal $a_{j^*}-\Delta$ and all non-target values are at distance $D$ from $v_{j^*}$ in the same normed direction, both the off-target mass and the readout norm equal $\eta(\Delta,S)$ and $\eta(\Delta,S)D$.

**What this does.** It is a clean attention-compatibility statement at the level of a single head: softmax can approximate an index-based lookup readout with error controlled exponentially by the scaled-logit margin and linearly by the number of positions. It makes precise why orthonormal one-hot keys with a large scaled-logit margin would make a lookup readout accurate. Note that the repository scales attention logits by $1/\sqrt{d_h}$, so the relevant margin is the post-scaling logit gap, not the raw inner product.

**What this does not imply.** It does **not** prove that a full pre-LN Transformer block with shared weights can implement the lookup register $B_f$ of Proposition PROP-LOOKUP, exactly or approximately, over multiple loops. In particular it does not construct or bound: (a) the embedding of the register state and of the table rows in the same $d$-dimensional hidden stream; (b) the survival of table rows and register state across loop iterations under the shared LayerNorm/GELU/residual block (the block acts on every position, not only the register); (c) a register-update mechanism that overwrites the old state despite the residual connection; (d) a content-dependent margin $\Delta$ that stays large at every step and for every table; (e) the effect of loop embeddings $U_t$, which make the update non-autonomous; or (f) error accumulation over $T$ iterations (a one-step readout bound alone does not guarantee the argmax remains correct after repeated application). Nor does it say anything about gradient-trained models finding such weights. For these reasons pointer-chasing by the actual finite-weight PyTorch Transformer is stated as an architecture-level target, not a theorem.

**Machine verification.** Machine-checked numerically in check C08: stable float64 softmax over 240 random synthetic scaled-logit/value trials at S in {2,3,5,8,16,32} (40 each) and norms L1, L2 and Linf verifies the probability bound, off-target mass bound and readout bound; 12 sharp-gap checks, an orthonormal beta=20 loop for every S=2..32 (31 cases), eta(20,32)<6.4e-8 and the S=1 trivial case are checked. C08 also checks from src.models that CausalSelfAttention.scale equals 1/sqrt(head_dim) for a test configuration. C08 tests synthetic scaled logits only, not the repository's end-to-end attention or any full block.

**Widget hint.** `softmax-margin-explorer`

### What would be needed in a real attention/MLP block (not proved)

Proposition PROP-LOOKUP assumes the lookup update $q\mapsto f(q)$ is available as a primitive; Lemma LEM-SOFTMAX-LOOKUP bounds one attention readout. To turn these into an exact finite-weight construction for a real pre-LN Transformer block like `src/models.py`, one would need at least:

1. **State capacity and encoding.** A register position whose hidden state encodes the current node $q_t\in[m]$ in a subspace of dimension at most $d$, with distinct nodes separated by some margin $\delta>0$. For orthonormal one-hot keys per table row in a single head, the head dimension must satisfy $d_h\ge m$ (or one needs an approximate/random-feature encoding).
2. **Table representation.** Prompt positions (rows) whose key vectors, after LayerNorm and the learned key projection, are matched by the register query with a score gap $\Delta$ large enough for the softmax leakage bound of Lemma LEM-SOFTMAX-LOOKUP; their value vectors must encode $f(i)$ in the register subspace (for example one-hot targets $e_{f(i)}$). A single query/key comparison can implement an equality-like lookup only if the key/query geometry is engineered (or learned) to align matching pairs and separate non-matching pairs.
3. **A shared block that acts as identity on table rows.** The same block is applied to every position on every loop. Table rows must keep their keys and values readable across loops while the register position is updated. This requires the shared layer to behave differently on row positions and the register position (via positional/role features, attention patterns or gating).
4. **Register update through the residual stream.** A pre-LN block computes $x\leftarrow x+\mathrm{Attn}(\mathrm{LN}(x))$ and then $x\leftarrow x+\mathrm{MLP}(\mathrm{LN}(x))$; it adds to the old state rather than overwriting it. One needs a mechanism (cancellation, gating, or an encoding where accumulation is harmless and the next query extracts the newest write) that keeps the register's decodable content equal to $f(q_t)$ after each loop without corrupting query-key matching.
5. **Control of step embeddings.** Loop embeddings $u_t$ make the update non-autonomous: the effective map at step $t$ is $F_\theta(x+u_t)$, so exact iteration of a single $f$ requires the shifts either to be zero, absorbed into an invariant update, or deliberately used as part of the algorithm (for example a phase or clock). In the repository the shifts are learned and generally nonzero after training.
6. **Robustness over the horizon.** Lemma LEM-SOFTMAX-LOOKUP bounds one readout in terms of the current margin and value diameter. Maintaining a per-step representation error below half the node separation $\delta/2$ for $T$ steps requires a margin/contraction argument across the whole block, not just one head; errors can compound, and softmax weights are never exactly one-hot at finite logits (unless keys are masked, which is positional, not content-dependent).
7. **Training.** Even if a finite-weight solution exists, gradient training would have to find it. That is an empirical optimisation question.

### What is not proved

- **No finite-weight construction for the actual PyTorch Transformer.** We do not prove that `LoopedTransformer` (or any specific finite $d,d_h,m$) can implement exact lookup for all tables $f:[m]\to[m]$ for $T$ loops, nor give a parameter count or depth threshold for doing so.
- **No theorem about learned models.** Pointer-chasing success or failure of trained looped Transformers is not established here. The Phase 1 model was not evaluated on pointer chasing.
- **No claim that attention necessarily learns lookup.** Lemma LEM-SOFTMAX-LOOKUP is conditional on a margin $\Delta$ supplied by the keys and queries; it does not show that training creates such a margin or that superposed encodings preserve it.
- **No claim that the idealised register does more than iterate a finite table.** It solves pointer chasing for tables $f:[m]\to[m]$; composition of arbitrary functions, conditional branching or multi-register algorithms would need additional machinery.

## 4. Contraction and fixed points

The opposite regime to finite-state cycling is a continuous contraction: a single step-independent map that shrinks distances. The lemma and corollaries give the standard fixed-point and error bounds; the notes explain why trained looped blocks generally do not satisfy their hypotheses.

### LEM-CONTRACTION · Lemma — Banach-style contraction lemma and geometric convergence

**Statement.**

Let $(M,d)$ be a complete metric space and let $F:M\to M$ satisfy
$$d(F(x),F(y))\le L\,d(x,y)\qquad\text{for all }x,y\in M$$
for some constant $0\le L<1$. Then $F$ has a unique fixed point $z^*\in M$, and for every starting point $z_0\in M$ the iteration $z_{t+1}=F(z_t)$ satisfies, for all $t\ge0$ (and $t\ge1$ for the last bound),
$$d(z_t,z^*)\le L^t\,d(z_0,z^*),\qquad d(z_t,z^*)\le\frac{L^t}{1-L}\,d(z_1,z_0),\qquad d(z_t,z^*)\le\frac{L}{1-L}\,d(z_t,z_{t-1}).$$
In particular $z_t\to z^*$ geometrically with rate $L$.

**Plain summary.** A step-independent map that shrinks all distances by a uniform factor L<1 has a unique fixed point, and iterating it converges geometrically. The three bounds give (i) distance to the fixed point from the start, (ii) an a priori bound from the first step size, and (iii) an a posteriori bound from the last observed step size.

**Assumptions.**

- M is a complete metric space (for example R^n with a norm, or a closed subset) and d is its metric.
- The same map F is applied at every step (step-independent / autonomous) and is globally L-Lipschitz with a constant L in [0,1).

**Proof.**

For any $x,y\in M$ and $n\ge0$, induction gives $d(F^n(x),F^n(y))\le L^n d(x,y)$: the case $n=0$ is equality and $d(F^{n+1}(x),F^{n+1}(y))\le L\,d(F^n(x),F^n(y))\le L^{n+1}d(x,y)$.

Fix $z_0$ and set $z_t=F^t(z_0)$. For $t>s\ge0$,
$$d(z_t,z_s)\le\sum_{j=s}^{t-1}d(z_{j+1},z_j)=\sum_{j=s}^{t-1}d(F^j(z_1),F^j(z_0))\le\sum_{j=s}^{t-1}L^j d(z_1,z_0)\le\frac{L^s}{1-L}d(z_1,z_0),$$
using $L<1$ for the geometric series. The right-hand side tends to $0$ as $s\to\infty$ and bounds every Cauchy tail, so $(z_t)$ is Cauchy. Completeness gives a limit $z^*\in M$. Since $F$ is Lipschitz, it is continuous, so
$$F(z^*)=F\Big(\lim_{t\to\infty}z_t\Big)=\lim_{t\to\infty}F(z_t)=\lim_{t\to\infty}z_{t+1}=z^*.$$
Thus $z^*$ is a fixed point. If $y^*$ is another fixed point, then $d(z^*,y^*)=d(F(z^*),F(y^*))\le L\,d(z^*,y^*)$, which for $L<1$ forces $d(z^*,y^*)=0$ and hence $y^*=z^*$.

The first error bound follows from
$$d(z_t,z^*)=d(F^t(z_0),F^t(z^*))\le L^t d(z_0,z^*).$$
For the second, let $t\to\infty$ in the Cauchy estimate with $s=0$: $d(z^*,z_0)\le d(z_1,z_0)/(1-L)$, so the first bound gives $d(z_t,z^*)\le L^t d(z_1,z_0)/(1-L)$. For the third, apply the same tail estimate starting at $t\ge1$:
$$d(z_t,z^*)\le\sum_{j=t}^{\infty}d(z_{j+1},z_j)\le\frac{d(z_{t+1},z_t)}{1-L}\le\frac{L}{1-L}d(z_t,z_{t-1}).$$

**What this does.** It gives a clean sufficient condition under which repeated application of a shared latent block converges to a unique fixed point (a stable answer) with a quantitative geometric error bound. It is the continuous-state counterpart of a finite map having a single globally attracting fixed point.

**What this does not imply.** Trained looped Transformer blocks with step embeddings and attention are **not** guaranteed to be contractions, and nothing here says they are. Loop embeddings $U_t$ make the update time-dependent ($F_t(x)=F_\theta(x+U_t)$), so no single map $F$ is being iterated; residual connections and softmax attention can expand distances (Lipschitz constant above 1); LayerNorm with positive $\varepsilon$ is smooth but its local Lipschitz constant can be large near low-variance inputs; GELU is not a contraction; and training does not constrain the block's Lipschitz constant. On finite state spaces (including finite-precision activations) a strict contraction is forced to be constant (Corollary COR-CONTRACTION-FINITE), so non-contraction is necessary for any non-constant finite-state update; it does not force cycles, since a non-contractive map may still converge to a fixed point. Lookup tables for pointer chasing are typically far from contractions. The lemma is a tool for analysing convergent regimes and perturbed iterations, not a description of all trained loopers.

**Machine verification.** Machine-checked numerically in check C09 on 200 random affine contractions in dimensions 1..6 (spectral-norm Lipschitz constant L in [0,0.99)): all three error bounds hold to floating tolerance for t=0..60 (the fixed point is obtained from the unique solution of (I-A)z=b, which exists because spectral radius <= L < 1); check C10 separately tests the finite-state corollary.

**Widget hint.** `contraction-cobweb`

### COR-CONTRACTION-BOUNDS · Corollary — Tolerance, perturbation and step-defect error bounds

**Statement.**

Under the assumptions of Lemma LEM-CONTRACTION, let $D=d(z_0,z^*)$. For any target tolerance $\varepsilon\in(0,D)$ and $L\in(0,1)$, $d(z_t,z^*)\le\varepsilon$ whenever
$$t\ge\left\lceil\frac{\ln(\varepsilon/D)}{\ln L}\right\rceil.$$
If $\tilde F:M\to M$ satisfies $\sup_{x\in M}d(\tilde F(x),F(x))\le\epsilon$ for some $\epsilon\ge0$, and $\tilde z_{t+1}=\tilde F(\tilde z_t)$ with $\tilde z_0=z_0$, then for all $t\ge0$
$$d(\tilde z_t,z_t)\le\frac{1-L^t}{1-L}\,\epsilon\le\frac{\epsilon}{1-L},\qquad d(\tilde z_t,z^*)\le L^t\,d(z_0,z^*)+\frac{1-L^t}{1-L}\,\epsilon\le L^t\,d(z_0,z^*)+\frac{\epsilon}{1-L}.$$

**Plain summary.** For a contraction, reaching tolerance epsilon takes O(log(1/epsilon)) iterations with an explicit count. If each step has an additive defect at most epsilon, the perturbed trajectory differs from the ideal orbit by at most (1-L^t) epsilon/(1-L) <= epsilon/(1-L); its distance to the fixed point is bounded by L^t d(z_0,z*) + (1-L^t) epsilon/(1-L), which tends to the asymptotic separation epsilon/(1-L) as t grows. A uniform one-step defect (e.g. roundoff, bounded approximate lookup, or a bounded step-embedding contribution) is amplified by 1/(1-L); step-dependent blocks in general require a time-varying or explicit defect formulation, not the step-independent lemma.

**Assumptions.**

- Same complete metric space, step-independent contraction F and 0 <= L < 1 as in Lemma LEM-CONTRACTION.
- For the iteration count, L > 0 and 0 < epsilon < D; the case L = 0 reaches the fixed point in one step.
- For the perturbation bound, F_tilde is any map with uniform one-step defect sup_x d(F_tilde(x),F(x)) <= epsilon and both iterations start from z_0.

**Proof.**

The iteration-count statement is immediate from $d(z_t,z^*)\le L^tD\le\varepsilon$. Taking natural logarithms (and using $\ln L<0$, which reverses the inequality) gives $t\ln L\le\ln(\varepsilon/D)$, i.e. $t\ge\ln(\varepsilon/D)/\ln L$.

For the perturbation bound we induct on $t$. At $t=0$ both $\tilde z_0=z_0$, so $d(\tilde z_0,z_0)=0=\frac{1-L^0}{1-L}\epsilon$. If $d(\tilde z_t,z_t)\le\frac{1-L^t}{1-L}\epsilon$, then
$$d(\tilde z_{t+1},z_{t+1})\le d(\tilde F(\tilde z_t),F(\tilde z_t))+d(F(\tilde z_t),F(z_t))\le\epsilon+L\,d(\tilde z_t,z_t),$$
by the uniform defect and the Lipschitz property of $F$. Substituting the induction hypothesis,
$$d(\tilde z_{t+1},z_{t+1})\le\epsilon+L\frac{1-L^t}{1-L}\epsilon=\frac{(1-L)+L-L^{t+1}}{1-L}\epsilon=\frac{1-L^{t+1}}{1-L}\epsilon.$$
Since $1-L^t\le1$ for $L\in[0,1)$, this is at most $\epsilon/(1-L)$. Finally, by the triangle inequality and Lemma LEM-CONTRACTION,
$$d(\tilde z_t,z^*)\le d(\tilde z_t,z_t)+d(z_t,z^*)\le\frac{1-L^t}{1-L}\epsilon+L^t d(z_0,z^*)\le\frac{\epsilon}{1-L}+L^t d(z_0,z^*).$$

**What this does.** It quantifies robustness: a uniform per-step defect of size $\epsilon$ (for example from floating-point rounding, bounded approximate lookup, or a step-embedding contribution that can be bounded as a uniform one-step defect) changes the orbit by at most $\epsilon/(1-L)$ and the fixed-point error by the stated $L^t d(z_0,z^*)+(1-L^t)\epsilon/(1-L)$ bound. It also gives the standard $O(\log(1/\varepsilon))$ iteration count.

**What this does not imply.** With step-dependent blocks $F_0,\dots,F_{t-1}$ the theorem does not apply directly; one would need a time-varying version (products of Lipschitz constants) or an augmented state. The bound is only as useful as the assumed $L<1$ and uniform $\epsilon$; for trained attention blocks neither is guaranteed. It also does not say that latent loops in Phase 1 operate in a contractive regime.

**Machine verification.** Machine-checked numerically in check C09: for 100 random affine contractions with random uniform perturbations of norm <= epsilon, both bounds hold to floating tolerance for t=0..30; the tolerance iteration count is checked on the same random contractions with eps_tol = D * L**20 (so the required t is about 20, within t<=60).

**Widget hint.** `contraction-perturbation`

### COR-CONTRACTION-FINITE · Corollary — Strict contractions on finite state spaces collapse to a point

**Statement.**

Let $(M,d)$ be a finite metric space and let $F:M\to M$ satisfy $d(F(x),F(y))\le L\,d(x,y)$ for all $x,y\in M$ with $L<1$. Then $F$ is constant: there is $z^*\in M$ such that $F(x)=z^*$ for all $x\in M$, and every orbit reaches $z^*$ in one step. In particular, no non-constant map on a finite metric space is a strict contraction, so a periodic orbit of length at least two (or more than one fixed point) forces the Lipschitz constant to be at least $1$.

**Plain summary.** On a finite state space, any map that shrinks every distance by a fixed factor below one must send every state to the same point. Hence any finite map with a nontrivial cycle (or more than one fixed point) is not a strict contraction; non-contraction permits nontrivial cycles but does not force them, since a nonconstant finite map may still converge to a fixed point.

**Assumptions.**

- M is a finite set with a metric d and F:M->M satisfies a global Lipschitz bound with constant L<1.

**Proof.**

Suppose there exist $x,y\in M$ with $F(x)\ne F(y)$. Put $x_k=F^k(x)$ and $y_k=F^k(y)$. Then $d(x_1,y_1)>0$, and for every $n\ge1$,
$$d(x_{1+n},y_{1+n})=d(F^n(x_1),F^n(y_1))\le L^n d(x_1,y_1)<d(x_1,y_1).$$
Because $M$ is finite, the sequence of pairs $(x_{1+n},y_{1+n})_{n\ge0}$ takes only finitely many values, so there exist integers $0\le n<m$ with $(x_{1+n},y_{1+n})=(x_{1+m},y_{1+m})$. Let $k=m-n\ge1$; applying the inequality $k$ times from index $1+n$ gives
$$d(x_{1+n},y_{1+n})=d(x_{1+m},y_{1+m})\le L^k d(x_{1+n},y_{1+n})<d(x_{1+n},y_{1+n}),$$
a contradiction. Hence $F(x)=F(y)$ for all $x,y\in M$: $F$ is constant with some value $z^*$. Then $F(z^*)=z^*$ and every orbit is $x,z^*,z^*,\dots$, reaching $z^*$ after one step. A non-constant map therefore has Lipschitz constant at least $1$; in particular any map with a cycle of length $\ge2$ or multiple fixed points is not a strict contraction.

**What this does.** It makes the tension between contraction and cycles precise: on a finite state space (or finite-precision hidden states) a strict contraction cannot have non-trivial attractors. Thus observing cycles or non-convergence in a looper is consistent with non-contractive dynamics, not a contradiction.

**What this does not imply.** PyTorch hidden states are finite-precision, but their state space is astronomically large; this corollary is a structural statement, not a claim that trained models literally collapse or that every cycle observed in a small experiment has a particular length. It also does not say contractions are the only way to converge, nor that non-constant finite maps must have nontrivial cycles: a non-contractive map can still have a unique attracting fixed point. For example, $F(x)=\tfrac12 x+\tfrac14 x^2$ on the interval $[0,3/2]$ has derivative $\tfrac12+\tfrac12 x\in[1/2,5/4]$, so its Lipschitz constant is $5/4>1$; yet its only fixed point in $[0,3/2]$ is $0$, and every orbit decreases to $0$ because $F(x)=x(\tfrac12+\tfrac14 x)$ with factor at most $7/8<1$.

**Machine verification.** Machine-checked exhaustively in check C10: for all 27 functions on m=3 and 256 functions on m=4 with the discrete metric, L<1 holds if and only if the map is constant; the same is verified for all 27 functions on a non-uniform 3-point finite metric.

**Widget hint.** `finite-contraction-collapse`

### Why trained looped blocks are not guaranteed contractions

- **Step embeddings:** $F_\theta(x+u_t)$ depends on the loop index, so there is no single map $F$ being iterated unless the state is augmented with $t$; fixed-point statements then apply to the augmented dynamics, not to the hidden state alone.
- **Residual and attention:** the scaling by $1/\sqrt{d_h}$, softmax, value/output projections and residual addition can expand differences. The Lipschitz constant of an attention block is not guaranteed to be below 1 and may exceed 1.
- **LayerNorm and GELU:** with $\varepsilon>0$ LayerNorm is smooth, but its local Lipschitz constant grows near constant feature vectors; GELU is not a contraction. Neither is constrained by training.
- **Finite state spaces:** in finite precision a strict contraction must collapse to a single point (Corollary COR-CONTRACTION-FINITE); any model that produces different outputs for different inputs is non-contractive in that metric.
- **Pointer chasing:** lookup tables on finite sets are non-injective in general and have cycles, so the lookup map is not a contraction.

Consequently Lemma LEM-CONTRACTION and Corollary COR-CONTRACTION-BOUNDS should be read as sufficient conditions and quantitative error benchmarks for a convergent regime (and as a language for perturbed or approximate iterations), not as claims that latent loops in Phase 1 or in trained models are contractive.

## 5. Cost accounting

All formulas follow the analytic counter in `src/flops.py`: one multiply-add costs 2 FLOPs and only matrix multiplications of the stated shapes are counted. Embeddings, LayerNorm, softmax, GELU, bias adds, residual and loop-embedding additions, dropout and sampling are excluded; batch padding is excluded; per-example counts use logical context lengths. The document distinguishes:

- **No-KV-cache decoding**, which is what Phase 1 actually runs and reports: every generated token triggers a full forward pass over the growing prefix.
- **Optimistic KV-cache decoding**, an arithmetic lower bound in which the prompt is prefilled once and each later token is processed by a single-token pass attending to cached keys and values.

The formulas are exact for the stated call paths, not wall-clock or energy measurements.

### PROP-COST-FORWARD · Proposition — No-KV-cache forward and generation FLOPs

**Statement.**

With the conventions of `src/flops.py` (one multiply-add is 2 FLOPs; only matrix multiplications of the stated architecture are counted; embeddings, LayerNorm, softmax, GELU, biases, residual and loop-embedding additions, dropout and sampling are omitted), let $d$ be model width, $h$ FFN width, $V$ vocabulary size and $L$ the number of block applications per forward pass. One block on $S$ tokens costs
$$b(S)=8Sd^2+4S^2d+4Sdh,$$
and one full forward pass with the LM head applied to all $S$ positions costs
$$F(S;L)=L\,b(S)+2SdV.$$
For no-KV-cache autoregressive generation along forward calls with logical context lengths $s_1,\dots,s_N$, total FLOPs are
$$C_{\mathrm{nc}}=\sum_{j=1}^N F(s_j;L).$$
For consecutive direct generation of $G\ge1$ tokens after a prompt of length $P\ge1$, with $L\ge1$ block applications (calls at $s=P,P+1,\dots,P+G-1$),
$$C_{\mathrm{nc}}(P,G;L)=L(8d^2+4dh)\,\Sigma_1+4Ld\,\Sigma_2+2dV\,\Sigma_1,$$
where
$$\Sigma_1=\sum_{j=0}^{G-1}(P+j)=GP+\frac{G(G-1)}{2},\qquad \Sigma_2=\sum_{j=0}^{G-1}(P+j)^2=Q(P+G-1)-Q(P-1),$$
and $Q(n)=n(n+1)(2n+1)/6$ (with $Q(0)=0$).

**Plain summary.** The exact analytic no-KV-cache cost: per block, projections and FFN scale with the number of tokens S, attention with S squared, and the LM head once over S positions. A generation run is simply the sum over the context lengths of its forward calls; for consecutive calls this collapses to a closed form in P, G, L, d, h, V.

**Assumptions.**

- FLOP conventions of src/flops.py: 1 multiply-add = 2 FLOPs; matmuls only; LM head applied to all S positions in each forward call (as the code actually executes).
- No KV cache: each generated token requires a fresh forward call over the full growing prefix.
- For the closed-form consecutive case, P >= 1, G >= 1 and L >= 1.
- Logical unbatched, unpadded context lengths; forced tokens that trigger no forward call are omitted from the call-length list.

**Proof.**

Each matrix multiplication with $p$ scalar outputs and $q$ multiply-adds per output costs $2pq$ FLOPs. For one block on $S$ tokens:
- qkv projection ($S\times d$ by $d\times 3d$): $2\cdot S\cdot d\cdot 3d=6Sd^2$;
- attention scores ($S\times d$ by $d\times S$): $2S^2d$;
- weighted sum ($S\times S$ by $S\times d$): $2S^2d$;
- output projection ($S\times d$ by $d\times d$): $2Sd^2$;
- FFN (two linears $S\times d$ by $d\times h$ and $S\times h$ by $h\times d$): $2Sdh+2Sdh=4Sdh$.

Adding gives $b(S)=6Sd^2+2S^2d+2S^2d+2Sd^2+4Sdh=8Sd^2+4S^2d+4Sdh$. Summing over $L$ block applications and adding the LM head $2SdV$ gives $F(S;L)=Lb(S)+2SdV$. Since generation without a cache runs one such forward call per generated token, summing $F(s_j;L)$ over the actual call lengths gives $C_{\mathrm{nc}}$.

For consecutive calls $s_j=P+j$, $j=0,\dots,G-1$,
$$C_{\mathrm{nc}}=\sum_{j=0}^{G-1}\Big[L(8d^2+4dh)(P+j)+4Ld(P+j)^2+2dV(P+j)\Big],$$
which is the displayed formula with $\Sigma_1=\sum_{j=0}^{G-1}(P+j)$ and $\Sigma_2=\sum_{j=0}^{G-1}(P+j)^2$. The closed forms follow from $\sum_{j=0}^{G-1}(P+j)=GP+G(G-1)/2$ and $\sum_{s=1}^{n}s^2=Q(n)$, so $\sum_{s=P}^{P+G-1}s^2=Q(P+G-1)-Q(P-1)$.

**What this does.** It reproduces the Phase 1 inference-FLOPs counter exactly and makes the context-length dependence transparent: a forward call on $S$ tokens has linear terms in $S$ (projections, FFN, head) and a quadratic attention term $4LdS^2$. The call-length-multiset form handles forced tokens and early answer markers without special cases, because only calls actually executed are summed.

**What this does not imply.** These are analytic matmul counts, not wall-clock time, energy or production-LLM cost. The convention applies the LM head to all $S$ positions as `src/flops.py` does; a last-position-only head would replace $2SdV$ by $2dV$ and slightly reduce costs, especially for long prompts with small generated length. Biases, LayerNorm, softmax, GELU, embeddings, sampling and padding are excluded. The formulas describe the repository's implemented no-cache decoding path, not every possible inference engine.

**Machine verification.** Machine-checked in check C11: closed form equals the call-by-call sum and src.flops.forward_flops over 200 random toy parameter settings; repository worked examples match exactly (geometry direct Looped-R2 at S=[14,15,16] is 6,999,424; geometry CoT R8 at S=[14,15,16,17,19,20,21] is 70,448,896; colouring direct Looped-R2 at S=17..22 is 16,946,816; colouring CoT T=0 R8 at S=18..23 is 70,143,872).

**Widget hint.** `flops-call-length-bars`

### PROP-COST-KV · Proposition — Optimistic KV-cache decoding and the cached-vs-no-cache relation

**Statement.**

Under the conventions of Proposition PROP-COST-FORWARD, add optimistic KV-cache assumptions: the prompt is prefilled once, the cache is exact, and each subsequent generated token requires one single-token forward call that computes projections and FFN only for that token, attends to all $S$ cached-plus-current keys and values, and applies the LM head only to that token. One such cached decode step at total context length $S$ costs
$$F_{\mathrm{dec}}(S;L)=L\,b_{\mathrm{dec}}(S)+2dV,\qquad b_{\mathrm{dec}}(S)=8d^2+4Sd+4dh.$$
For consecutive generation of $G\ge1$ tokens after a prompt of length $P$ (prefill produces token 1; $G-1$ decode steps run at total context lengths $P+1,\dots,P+G-1$),
$$C_{\mathrm{kv}}(P,G;L)=F(P;L)+\sum_{i=1}^{G-1}F_{\mathrm{dec}}(P+i;L)$$
$$=L\left[b(P)+(G-1)(8d^2+4dh)+4d\left((G-1)P+\frac{G(G-1)}{2}\right)\right]+2dV\,(P+G-1).$$
Then for all integers $P\ge1$, $G\ge1$, $L\ge1$ and nonnegative $d,h,V$,
$$C_{\mathrm{kv}}(P,G;L)\le C_{\mathrm{nc}}(P,G;L),$$
with equality if $G=1$ (or in degenerate zero-cost cases). The saving is
$$C_{\mathrm{nc}}-C_{\mathrm{kv}}=\sum_{i=1}^{G-1}(P+i-1)\Big[L\big(8d^2+4(P+i)d+4dh\big)+2dV\Big]\ge0.$$

**Plain summary.** Under optimistic caching, only the prompt pays prefill cost; each later generated token needs one one-token pass, paying O(S) attention against the cached context and one-token projections, FFN and LM head. The cached cost is always at most the no-cache cost for consecutive generation, with the exact saving written as a sum of nonnegative per-step terms.

**Assumptions.**

- Same matmul FLOP conventions as Proposition PROP-COST-FORWARD (1 multiply-add = 2 FLOPs; LM head over prompt positions in prefill, over the new position in decode).
- Optimistic cache: exact stored keys and values, no recomputation, one prefill on the P prompt tokens producing the first generated token, then G-1 single-token decode calls at total context lengths P+1,...,P+G-1.
- Consecutive generation with no forced tokens between calls; cache memory footprint and memory-bandwidth costs are ignored.

**Proof.**

For one decoded token at total context length $S$ (its own query plus $S-1$ cached positions), projections and FFN act on one token instead of $S$: qkv $6d^2$, output projection $2d^2$, FFN $4dh$, totalling $8d^2+4dh$. Attention computes scores of one query against $S$ keys ($2Sd$) and a weighted sum over $S$ values ($2Sd$), totalling $4Sd$. Hence
$$b_{\mathrm{dec}}(S)=8d^2+4Sd+4dh.$$
With the one-token LM head, $F_{\mathrm{dec}}(S;L)=Lb_{\mathrm{dec}}(S)+2dV$. Prefill costs $F(P;L)$; the $G-1$ decode steps occur at contexts $S=P+i$, $i=1,\dots,G-1$, giving the sum formula. Evaluating the sums,
$$\sum_{i=1}^{G-1}b_{\mathrm{dec}}(P+i)=(G-1)(8d^2+4dh)+4d\sum_{i=1}^{G-1}(P+i)$$
and $\sum_{i=1}^{G-1}(P+i)=(G-1)P+G(G-1)/2$; the head contributes $2PdV+(G-1)2dV=2dV(P+G-1)$.

For $G\ge2$, $C_{\mathrm{nc}}$ contains the same prefill term $F(P;L)$ plus $F(P+i;L)$ for $i=1,\dots,G-1$. At $S=P+i$,
$$b(S)-b_{\mathrm{dec}}(S)=(8Sd^2-8d^2)+(4S^2d-4Sd)+(4Sdh-4dh)=(S-1)(8d^2+4Sd+4dh),$$
and the head difference is $2SdV-2dV=2(S-1)dV$. Therefore
$$F(S;L)-F_{\mathrm{dec}}(S;L)=(S-1)\Big[L(8d^2+4Sd+4dh)+2dV\Big].$$
Every factor is nonnegative for $S\ge1$. For $S\ge2$, $L\ge1$ and $d>0$ the bracket is at least $L\cdot 8d^2>0$, so the step difference is strictly positive; if $d=0$ then every term vanishes and the cost is degenerate zero. Summing over $i=1,\dots,G-1$ gives the stated saving formula. For $G=1$ the sum is empty and $C_{\mathrm{kv}}=F(P;L)=C_{\mathrm{nc}}$.

**What this does.** It gives the exact arithmetic floor under an ideal KV cache and proves the cached-vs-no-cache relation: for consecutive generation, caching never costs more FLOPs, saves the $(S-1)$ factor on every projection/FFN/head pass and the $(S-1)$ factor on attention at every decode step. If $G=\Theta(P)$, the leading attention cost drops from $\Theta(LdP^3)$ (no cache) to $\Theta(LdP^2)$ (cached including prefill), and the projection/FFN and head token-visits drop from $\Theta(GP)$ to $\Theta(P+G)$. For the illustrative consecutive geometry comparison (Looped-R2 direct generating 3 answers vs R8 CoT-like generation of 7 tokens from $P=14$), the CoT/direct ratio is 9.80x under no-cache ($68{,}586{,}112/6{,}999{,}424$) and 4.61x under this optimistic cached formula ($11{,}437{,}568/2{,}481{,}664$). The actual geometry CoT call path skips one context after the forced marker and costs $70{,}448{,}896$ no-cache (10.07x); its cached cost is not tabulated. This is an illustration on those paths, not a universal ordering of cached CoT/direct ratios, and Phase 1's no-cache ratios are implementation-specific.

**What this does not imply.** This is an optimistic arithmetic count, not a measured speed-up: real KV caching adds cache memory ($O(LSd)$ per layer for keys and values), memory-bandwidth traffic and kernel overhead, so wall-clock gains are smaller than FLOP ratios. Forced/early-stopped CoT tokens do not fit the consecutive formula verbatim: the accounting principle is to replace each no-cache call by single-token passes at the token-feed contexts; a forced ANSWER_MARK may require one or a few extra token feeds or a small chunked prefill to populate its key/value, which is an $O(1)$ number of extra token feeds/calls, **not** an $O(1)$ FLOP overhead (a feed at long context still pays context-linear attention and token projections, though far less than a full no-cache prefix pass). No exact cached CoT FLOPs are reported here, and no universal theorem is claimed for arbitrary call paths. Finally, the Phase 1 official FLOPs remain no-cache implementation counts, as stated in REPORT.md.

**Machine verification.** Machine-checked in check C12: closed form equals the explicit prefill-plus-decode sum over 200 random toy settings; prefill and no-cache sums agree with src.flops.forward_flops on 100 toy settings; cached <= no-cache with equality iff G=1 (for positive parameters); the per-step saving identity holds exactly; repository direct examples: geometry P=14, G=3, L=2 -> cached 2,481,664 vs no-cache 6,999,424; colouring P=17, G=6, L=2 -> cached 3,164,416 vs no-cache 16,946,816; illustrative consecutive 7-token geometry path P=14, G=7, L=8 -> cached 11,437,568 and no-cache 68,586,112 (ratios 4.609x and 9.799x versus direct Looped-R2). Spot checks confirm the cubic-in-P attention term of no-cache versus quadratic-in-P cached cost when G=Theta(P).

**Widget hint.** `kv-cache-comparator`

### PROP-COST-BLOCKPASS · Proposition — Block-pass counts: latent loops versus CoT tokens

**Statement.**

Consider inference only. On direct and voluntary-marker CoT paths, call counts are unchanged by caching, though per-call costs are not; a forced marker can add an extra token feed under caching unless absorbed into a chunked prefill. Under no-KV-cache decoding, a direct model with $L$ blocks that generates $G_d$ tokens performs $G_d$ forward calls and therefore
$$N_{\mathrm{bp}}^{\mathrm{direct}}=L\,G_d$$
block passes. A CoT model with $L_C$ blocks and answer length $G_d$ that emits $m$ trace tokens before a voluntarily generated answer marker performs $m+1+G_d$ forward calls and
$$N_{\mathrm{bp}}^{\mathrm{CoT,vol}}=L_C\,(m+1+G_d)$$
block passes. If instead the marker is force-appended after a trace budget $T$ (so the marker triggers no forward call), it performs $T+G_d$ calls for $T>0$ and $G_d$ calls for $T=0$, hence
$$N_{\mathrm{bp}}^{\mathrm{CoT,forced}}=L_C\,(T+G_d)\quad(T>0),\qquad N_{\mathrm{bp}}^{\mathrm{CoT,forced}}=L_C\,G_d\quad(T=0).$$
The CoT-to-direct block-pass ratio is $L_C N_C/(L G_d)$, where $N_C$ is the CoT call count. The real-valued loop-equivalent for a direct looped model that still generates only $G_d$ answers is $R_{\mathrm{eq}}=L_C N_C/G_d$; since loops are integer, matching or exceeding the CoT block-pass count requires at least $\lceil R_{\mathrm{eq}}\rceil$ loops. Block-pass parity is not FLOP parity, because CoT calls also run on longer contexts.

**Plain summary.** A direct latent model pays L block passes per answer token. A CoT model pays L_C block passes per trace or answer forward call, and each trace token adds a call and lengthens later contexts. Block-pass counts give a first comparison, but exact cost differences come from the FLOP formulas because context lengths differ.

**Assumptions.**

- Inference only; one forward call per generated token, except a forced marker that is appended without a call.
- Direct model and CoT model use L and L_C block applications per forward call respectively and generate the same number G_d of answer tokens.
- Trace length m or budget T counts trace tokens before the answer marker; voluntary vs forced marker cases as stated.

**Proof.**

Under no-cache decoding every forward call runs all blocks. A direct model emits $G_d$ answer tokens; each needs one call, so there are $G_d$ calls and $LG_d$ block passes.

For CoT with a voluntarily generated marker and $m$ trace tokens: calls $1,\dots,m+1$ at contexts $P,\dots,P+m$ produce the $m$ trace tokens and the marker (the call at context $P+m$ produces the marker as its next token), and then $G_d$ answer calls produce the answer. Hence there are $(m+1)+G_d$ calls and $L_C(m+1+G_d)$ block passes. If the marker is forced at budget $T>0$, the model generated $T$ trace tokens in $T$ calls without emitting the marker; the forced marker adds no call, and $G_d$ answer calls follow, giving $T+G_d$ calls. If $T=0$, the marker is forced before any trace call, so only the $G_d$ answer calls occur. Dividing the block-pass counts gives the ratio, and solving $L R_{\mathrm{eq}}=L_C N_C$ for $R_{\mathrm{eq}}$ gives the real-valued loop-equivalent count; an integer loop count must be at least $\lceil R_{\mathrm{eq}}\rceil$ to match or exceed the CoT count.

**What this does.** It gives a clean, implementation-independent count of serial block applications, showing how latent loops and explicit CoT tokens both buy serial computation (loops within a call versus extra calls) and how many loops a direct model would need to match a CoT rollout's block passes. For geometry, Looped-R2 direct uses 6 block passes versus 56 for the 8-layer CoT (about 9.3x); matching 56 passes with 3 answer calls takes $\lceil 56/3\rceil=19$ integer loops (real loop-equivalent $56/3\approx18.67$). For colouring at T=0 it is 12 versus 48 (4x).

**What this does not imply.** Equal block-pass counts do not mean equal FLOPs: a block pass on a 30-token context costs more than one on a 17-token context, and under KV caching decode block passes are single-token while prefill is not. Block-pass counts ignore attention's quadratic context term and the LM head's linear context term; use Proposition PROP-COST-FORWARD and PROP-COST-KV for FLOPs. They also do not address training cost or wall-clock.

**Machine verification.** Machine-checked in check C13 against the repository call paths: geometry direct Looped-R2 = 3 calls / 6 block passes; geometry CoT R8 (forced marker after T=4) = 7 calls / 56 block passes, ratio 28/3, real loop-equivalent R_eq=56/3 with ceil 19; colouring direct Looped-R2 = 6 calls / 12 block passes; colouring CoT T=0 R8 = 6 calls / 48 block passes; colouring CoT voluntary m=23 R8 = 30 calls / 240 block passes; colouring CoT forced T=32 R8 = 38 calls / 304 block passes. Also verified that geometry FLOP ratio 10.065 exceeds block-pass ratio 9.333 because CoT contexts are longer.

**Widget hint.** `block-pass-vs-tokens`

### Worked checks against the Phase 1 counter (exact integers)

| Path | Settings | No-KV-cache FLOPs | Optimistic KV-cache FLOPs |
|---|---|---:|---:|
| Geometry direct Looped-R2 | $P=14$, calls 14–16, $L=2$, $d=64$, $h=128$, $V=131$ | 6,999,424 | 2,481,664 |
| Geometry CoT R8 (forced marker after 4 trace tokens) | calls 14,15,16,17,19,20,21, $L=8$ | 70,448,896 | not tabulated here |
| Colouring direct Looped-R2 | $P=17$, calls 17–22, $L=2$, $d=64$, $h=128$, $V=29$ | 16,946,816 | 3,164,416 |
| Colouring CoT T=0 R8 | calls 18–23, $L=8$ | 70,143,872 | not tabulated here |

The no-cache numbers match `REPORT.md` (6.999e6, 7.045e7, 1.695e7 and 70.14e6). For consecutive direct generation, the cached column follows Proposition PROP-COST-KV exactly. Cached CoT numbers are not tabulated because the geometry trace forces an `ANSWER_MARK` token and colouring CoT paths may stop early or force a marker; the general accounting principle is to sum single-token decode costs along the token-feed path, adding an $O(1)$ number of extra token feeds/calls for a forced marker (not an $O(1)$ FLOP overhead, since a feed at long context still pays context-linear attention and token projections). Caching removes repeated full-prefix passes. For the **illustrative consecutive 7-token path** from $P=14$ (a CoT-like path with no forced-token gap), the CoT/direct ratio falls from 9.80x no-cache ($68{,}586{,}112/6{,}999{,}424$) to 4.61x under the optimistic cached formula ($11{,}437{,}568/2{,}481{,}664$). The actual geometry forced-marker CoT path has no-cache cost $70{,}448{,}896$ (10.07x) and is not tabulated under caching; it would require its own token-feed accounting, as would colouring CoT paths. This is tied to the illustrative consecutive path, not a universal ordering of cached CoT/direct ratios.

**What this does / does not imply.** The no-cache formulas reproduce the official analytic FLOPs and the block-pass comparison gives serial-depth intuition. The cached formulas prove an arithmetic dominance relation ($C_{\mathrm{kv}}\le C_{\mathrm{nc}}$ for consecutive generation) and show which terms caching removes. Neither is a universal claim about arbitrary inference code, batching, hardware, memory bandwidth or wall-clock; Phase 1's reported cost ratios remain specific to its no-KV-cache implementation, as `REPORT.md` states.

## 6. Diversity and entropy

Phase 1's diversity side test (Experiment 3) fixes a valid-sample budget: for each colouring graph it draws $N=64$ i.i.d. temperature-1 samples, keeps the first $K=8$ valid samples (or all valid samples if fewer occur), canonicalises colourings under colour permutation, and reports raw validity, reach-$K$, unique valid canonical colourings, coverage and normalised entropy. Conditional metrics are averaged over graphs with at least one valid sample. This section formalises the finite-sample math and shows why conditional diversity and raw valid-solution production can rank models differently.

### PROP-OCCUPANCY · Proposition — Finite-sample occupancy and the fixed-valid collection protocol

**Statement.**

Fix a task instance with $C\ge1$ canonical valid solutions. Model draws are i.i.d.: each raw draw is valid with probability $v\in[0,1]$, and conditional on being valid it equals solution $i$ with probability $p_i$ ($\sum_{i=1}^C p_i=1$). Let $N$ raw draws be made, let $V_N\sim\mathrm{Binomial}(N,v)$ be the number of valid draws, and let $M=\min(V_N,K)$ for a valid-sample budget $K\ge1$.
(i) Among all $N$ raw draws, the probability that solution $i$ appears at least once is $1-(1-vp_i)^N$; the expected number of distinct valid solutions is
$$D_{\mathrm{all}}(N;v,p)=\sum_{i=1}^C\big[1-(1-vp_i)^N\big];$$
the expected number of valid draws is $Nv$, and the probability of at least one valid draw is $1-(1-v)^N$.
(ii) Given $m\ge1$ i.i.d. valid draws, the expected number of distinct solutions is
$$U(m;p)=\sum_{i=1}^C\big[1-(1-p_i)^m\big]=C-\sum_{i=1}^C(1-p_i)^m,$$
with coverage $U(m;p)/C$; for the uniform law $p_i=1/C$, $U(m;p)=C\big[1-(1-1/C)^m\big]$.
(iii) Assume $v>0$ (so $\Pr(V_N\ge1)>0$). Under the fixed-valid collection rule (keep the first $K$ valid draws, or all valid draws if fewer), conditional on $M=m\ge1$ the $m$ collected valid draws are i.i.d. $p$, and
$$\mathbb{E}[U(M;p)\mid M\ge1]=\frac{\sum_{j=1}^{K-1}\Pr(V_N=j)\,U(j;p)+\Pr(V_N\ge K)\,U(K;p)}{\Pr(V_N\ge1)},$$
where $\Pr(V_N=j)=\binom Nj v^j(1-v)^{N-j}$ and the probability of reaching the budget is $\Pr(V_N\ge K)$. For $v=0$ the conditioning event has probability $0$ and this conditional expectation is undefined.

**Plain summary.** Exact finite-sample occupancy formulas: the chance a solution is seen is one minus the per-draw miss probability to the N, so expected distinct counts are sums of these. Under the fixed-valid protocol with v>0, the collected valid draws are i.i.d. from the conditional law p with random count min(V_N,K); the conditional expectation is a binomial-weighted average over that count. For v=0 no valid sample is ever collected and the conditional expectation is undefined.

**Assumptions.**

- The instance has C canonical valid solutions and draws are i.i.d. across samples with a single validity probability v and conditional law p on valid solutions.
- The fixed-valid protocol keeps the first min(V_N,K) valid draws; K >= 1 and N >= 1.
- For part (iii), v > 0 so that Pr(V_N >= 1) = 1 - (1-v)^N > 0; when v = 0 the conditional expectation is undefined.
- Phase 1 aggregates per-graph conditional metrics by averaging over graphs with at least one valid sample (M >= 1), not by pooling all valid samples across graphs.

**Proof.**

For (i): a raw draw equals solution $i$ exactly when the draw is valid and its conditional value is $i$, which has probability $vp_i$. Draws are independent, so solution $i$ is missing from all $N$ raw draws with probability $(1-vp_i)^N$; its appearance indicator therefore has expectation $1-(1-vp_i)^N$. Summing over $i$ by linearity of expectation gives $D_{\mathrm{all}}$. The valid count is $V_N\sim\mathrm{Binomial}(N,v)$, so $\mathbb{E}[V_N]=Nv$ and $\Pr(V_N\ge1)=1-(1-v)^N$.

For (ii): given $m$ i.i.d. valid draws, solution $i$ is missing with probability $(1-p_i)^m$. Linearity gives $U(m;p)=\sum_i[1-(1-p_i)^m]=C-\sum_i(1-p_i)^m$. Substituting $p_i=1/C$ gives $C[1-(1-1/C)^m]$.

For (iii): assume $v>0$ and represent each raw draw $r$ by an independent Bernoulli($v$) validity indicator $I_r$ and, independently, a value $W_r\sim p$; draw $r$ is valid iff $I_r=1$, in which case its solution is $W_r$. Let $R_1<R_2<\dots<R_{V_N}$ be the success times $r$ with $I_r=1$. The count $V_N=\sum_{r=1}^N I_r$ and the success times depend only on the indicators, hence are independent of the i.i.d. sequence $W_1,W_2,\dots$; the collected valid solutions are $W_{R_1},\dots,W_{R_M}$ with $M=\min(V_N,K)$, not $W_1,\dots,W_M$. Conditional on $M=m\ge1$ (and on any success-time pattern consistent with it), the collected values are $m$ coordinates of the independent i.i.d. sequence $(W_r)$ at indices determined by the indicators, so they are i.i.d. draws from $p$ and independent of $M$. Hence the expected distinct count given $M=m$ is $U(m;p)$. Averaging over $M=\min(V_N,K)$ and using $\{M\ge1\}=\{V_N\ge1\}$ (which has probability $1-(1-v)^N>0$ because $v>0$) gives
$$\mathbb{E}[U(M;p)\mid M\ge1]=\frac{\sum_{m=1}^{K-1}\Pr(V_N=m)U(m;p)+\Pr(V_N\ge K)U(K;p)}{\Pr(V_N\ge1)},$$
because $M=m$ for $1\le m<K$ exactly when $V_N=m$, and $M=K$ whenever $V_N\ge K$. The probability of reaching the budget is $\Pr(V_N\ge K)$.

**What this does.** It provides the exact finite-sample math behind Phase 1's diversity metrics: expected distinct valid solutions among all draws, expected unique/coverage among collected valid draws, reach-K probability and the conditional expectation under the first-K-valid rule. It makes explicit that validity $v$ enters the conditional metrics through the random collected count $M$ and through the graph-selection event $M\ge1$.

**What this does not imply.** $U(m;p)$ is the diversity of the conditional law, not of the raw generator: invalid samples are discarded, so conditional diversity can look high even when raw validity is low. Averaging per-graph conditional metrics over graphs with $M\ge1$ weights graphs equally and conditions on success; it differs from pooling samples across graphs and from averaging over all graphs with $U(0)=0$. For phase-1 sizes (C <= 12, K=8, N=64), if fewer than K valid draws occur the collected count $m<K$ is smaller and occupancy is correspondingly lower. The formulas assume i.i.d. draws per graph; they do not assume the model's p is uniform or that $v$ is matched across rows.

**Machine verification.** Machine-checked in check C14 by brute-force enumeration of all raw outcome sequences in four exact protocol configurations: (C,N,K,v,p) = ((2,5,2,1/3,(3/4,1/4)), (2,6,3,1/2,(1/2,1/2)), (3,4,2,1/2,(1/2,1/3,1/6)), (2,3,1,1/4,(2/3,1/3))), giving 243+729+256+27 = 1,255 sequences (the second has uniform p; the fourth is the K=1 edge case). Exact Fraction values of D_all, E[valid], P(any), U(m;p), reach-K, E[M] and E[U(M)|M>=1] are compared with the formulas; occupancy is also checked by enumeration of 194 sequences for non-uniform and uniform laws.

**Widget hint.** `occupancy-coupon-grid`

### PROP-ENTROPY-NORM · Proposition — Entropy bounds and the Phase 1 normalisation formula

**Statement.**

Let $p=(p_1,\dots,p_C)$ be a probability distribution on $C$ categories. Its Shannon entropy $H(p)=-\sum_{i:p_i>0}p_i\ln p_i$ (in nats) satisfies $0\le H(p)\le\ln C$, with equality $H(p)=0$ if and only if $p$ is a point mass and $H(p)=\ln C$ if and only if $p$ is uniform. For $m\ge1$ draws with empirical counts $n_i$ ($\sum_{i=1}^C n_i=m$), empirical frequencies $\hat p_i=n_i/m$ and $U_m=|\{i:n_i>0\}|$, the plug-in entropy $\hat H_m=-\sum_{i:n_i>0}\hat p_i\ln\hat p_i$ satisfies
$$0\le\hat H_m\le\ln U_m\le\ln\min(m,C),$$
with $\hat H_m=\ln U_m$ if and only if the $U_m$ occupied categories have equal counts. The rightmost quantity $\ln\min(m,C)$ is a universal upper bound, not always an attained maximum: equality $\hat H_m=\ln\min(m,C)$ requires $U_m=\min(m,C)$ and equal counts on the $U_m$ occupied categories; in particular, for full support $U_m=C$ with $m\ge C$ it requires $C\mid m$. In the fixed-valid protocol with budget $K\ge1$, the reported normalised entropy for $m\in\{1,\dots,K\}$ collected valid draws is
$$\hat H_{\mathrm{norm}}=\begin{cases}\dfrac{\hat H_m}{\ln\min(K,C)}, & \min(K,C)>1,\\[6pt] 0, & \min(K,C)=1.\end{cases}$$
When $\min(K,C)>1$ it obeys
$$0\le\hat H_{\mathrm{norm}}\le\frac{\ln\min(m,C)}{\ln\min(K,C)}\le1.$$
When $\min(K,C)=1$ the convention gives $\hat H_{\mathrm{norm}}=0$; the quotient form is not used there because its denominator would be $0$.

**Plain summary.** Entropy of any distribution on C categories is at most ln C. Plug-in entropy of m samples is at most ln of the number of distinct categories seen and at most the universal upper bound ln min(m,C); equality with ln min(m,C) requires equal counts on min(m,C) occupied categories (for full support C this needs C to divide m). Phase 1 normalises by ln min(K,C) when min(K,C)>1 and sets normalised entropy to 0 when min(K,C)=1; the normalised value lies in [0,1] but depends on how many valid draws were actually collected.

**Assumptions.**

- p is a probability distribution on C >= 1 categories; logarithms are natural; 0 ln 0 = 0.
- m >= 1 collected valid draws; K >= 1 valid-sample budget; empirical frequencies use only the m collected draws.
- For the normalisation statement, min(K,C) > 1 uses the stated denominator; if min(K,C)=1 the convention is 0 (numerator and denominator would both be 0).

**Proof.**

Let $q$ be a distribution on a support of size $r\ge1$, and let $u_i=1/r$ be the uniform law on that support. By concavity of $\ln$ (Jensen's inequality),
$$\sum_i q_i\ln\frac{u_i}{q_i}\le\ln\left(\sum_i q_i\frac{u_i}{q_i}\right)=\ln\left(\sum_i u_i\right)=\ln 1=0,$$
with equality iff $u_i/q_i$ is constant on the support, i.e. iff $q$ is uniform. Since
$$\ln r-H(q)=\sum_i q_i\ln(rq_i)=-\sum_i q_i\ln\frac{u_i}{q_i}\ge0,$$
we obtain $H(q)\le\ln r$. Also $H(q)\ge0$ because each term $-q_i\ln q_i\ge0$ for $q_i\in(0,1]$. Applying this to $p$ (support size at most $C$) gives $0\le H(p)\le\ln C$, with equality cases as stated.

Applying the same inequality to the empirical distribution $\hat p$ (support size $U_m$) gives $0\le\hat H_m\le\ln U_m$; since $U_m\le m$ and $U_m\le C$, we get $\ln U_m\le\ln\min(m,C)$. Equality $\hat H_m=\ln U_m$ holds iff the frequencies on occupied categories are equal. Hence $\ln\min(m,C)$ is an upper bound; it is attained only if additionally $U_m=\min(m,C)$, and when $U_m=C$ that requires all $C$ counts to be equal, i.e. $C\mid m$. For $\min(K,C)>1$, dividing by $\ln\min(K,C)>0$ and using $m\le K$ gives
$$0\le\frac{\hat H_m}{\ln\min(K,C)}\le\frac{\ln\min(m,C)}{\ln\min(K,C)}\le1.$$
If $\min(K,C)=1$, then $C=1$ or $K=1$; for $C=1$ we have $\hat H_m=0$, and the case $K=1$ can only collect $m=1$ draw with $\hat H_1=0$; the convention $\hat H_{\mathrm{norm}}=0$ avoids the $0/0$ form, and no quotient inequality is asserted in this case.

**What this does.** It justifies the bound and the exact denominator used in Phase 1: `ln(min(K, canonical_total))`, with explicit zero when the denominator would vanish. It also records the universal finite-sample bound for $m\le K$ draws:
$$0\le\hat H_{\mathrm{norm}}\le\frac{\ln\min(m,C)}{\ln\min(K,C)}\le1\quad(\min(K,C)>1),$$
and $\hat H_{\mathrm{norm}}=0$ by convention when $\min(K,C)=1$. The numerator bound $\ln\min(m,C)$ is not always attained: equality requires the $U_m$ occupied counts to be equal and $\ln U_m=\ln\min(m,C)$, i.e. $U_m=\min(m,C)$; for full support $U_m=C$ this requires $C\mid m$, otherwise $\ln\min(m,C)$ is only an upper bound. The normalised bound $\ln\min(m,C)/\ln\min(K,C)$ is strictly below $1$ whenever $m<\min(K,C)$ (with $\min(K,C)>1$). It can equal $1$ even with $m<K$ when $\min(m,C)=\min(K,C)$ and the occupied counts are equal; for example $C=2$, $K=8$, $m=2$ with counts $(1,1)$ gives $\hat H_{\mathrm{norm}}=\ln2/\ln2=1$.

**What this does not imply.** A normalised entropy below 1 does not necessarily mean the model's true distribution is less diverse: plug-in entropy is biased downward in finite samples, and when $m<\min(K,C)$ (with $\min(K,C)>1$) the upper bound itself is below 1. Conversely, normalised entropy equal to 1 can occur even when $m<K$, for example $m=2$, $K=8$, $C=2$ with both solutions appearing (the denominator is $\ln2$, not $\ln8$). Normalised entropy is therefore not comparable across rows with different collected counts $m$ or different canonical totals $C$, and it measures only the conditional law among valid samples (Proposition PROP-DIVERSITY-RANKING).

**Machine verification.** Machine-checked in check C15: 170 count vectors for small (C,m) satisfy the chain of inequalities and equality conditions; 871 normalisation cases (including C=1 and K=1) and 240 random distributions satisfy the bounds; the normalisation formula, the convention Hhat_norm=0 for C=1 or K=1, the upper bound ln min(m,C)/ln min(K,C) for min(K,C)>1, and edge cases such as uniform C=2 with m=2<K=8 (normalised value 1) are checked.

**Widget hint.** `entropy-normalisation-grid`

### PROP-DIVERSITY-RANKING · Proposition — Conditional diversity and valid-solution production can rank models oppositely

**Statement.**

Take $N=64$, $K=8$ and $C=2$. Describe a model by its validity probability $v$ and its conditional law $p$ on the two canonical solutions. Let production measures be $Nv$, $1-(1-v)^N$, and $D_{\mathrm{all}}(N;v,p)=\sum_{i=1}^2[1-(1-vp_i)^N]$, and let conditional diversity measures be those of Propositions PROP-OCCUPANCY and PROP-ENTROPY-NORM. Define
$$A=\big(\tfrac12,(\tfrac12,\tfrac12)\big),\qquad A'=\big(\tfrac{1}{100},(\tfrac12,\tfrac12)\big),\qquad B=\big(\tfrac{19}{20},(1,0)\big).$$
(a) Under the fixed-valid collection protocol,
$$\mathbb{E}[U(M;p_A)\mid M\ge1]\approx1.99219>1=\mathbb{E}[U(M;p_B)\mid M\ge1],$$
the true conditional entropies are $H(p_A)=\ln2$ (normalised value $1$) and $H(p_B)=0$ (normalised value $0$), and the expected empirical conditional entropies are $\approx0.62553$ for $A$ and $0$ for $B$. Yet $B$ produces more valid samples in expectation ($60.8>32$) and has a higher probability of at least one valid draw ($1-20^{-64}>1-2^{-64}$); both models reach $K=8$ with probability at least $1-4\times10^{-11}$.
(b) Model $A'$ has conditional uniqueness $\mathbb{E}[U(M;p_{A'})\mid M\ge1]\approx1.15696>1$ and expected empirical conditional entropy $\approx0.10623>0$, while $B$ has $1$ and $0$. Yet $B$ has higher production on all three measures: expected valid draws $60.8>0.64$, probability of at least one valid draw $1-20^{-64}>1-0.99^{64}\approx0.47440$, and expected distinct valid solutions among all $64$ raw draws $1-20^{-64}\approx1>2(1-0.995^{64})\approx0.54887$. Here $A'$ reaches $K=8$ with probability $\approx2.69\times10^{-7}$, versus $1-3.03\times10^{-66}$ for $B$.
Thus conditional diversity and total valid-solution production can rank two models in opposite orders when validity rates differ.

**Plain summary.** Explicit two-solution counterexample at the Phase 1 settings N=64, K=8. Model A has validity 1/2 and splits valid samples equally across two solutions; model B has validity 19/20 but always outputs the same valid solution. A wins every conditional diversity metric, while B produces more valid draws in expectation and has higher probability of at least one valid draw (A has the larger expected number of distinct valid solutions over all raw draws, about 2 vs 1). A second, lower-validity model A' (validity 1/100) shows B can also win on that all-raw-draw distinct count, not just on valid-sample yield or probability of any valid draw.

**Assumptions.**

- i.i.d. draws per instance with a single validity probability v and conditional law p on C=2 canonical solutions (the per-instance abstraction of Propositions PROP-OCCUPANCY and PROP-ENTROPY-NORM).
- Protocol constants N=64, K=8 as in configs/default.json; conditional metrics use the first min(V_N,K) valid draws and are averaged over instances with at least one valid draw (here a single instance conditioned on M>=1).
- Expected empirical entropy uses natural logarithms and the plug-in estimator of Proposition PROP-ENTROPY-NORM.

**Proof.**

All probabilities are computed exactly as rational numbers from $V_{64}\sim\mathrm{Binomial}(64,v)$ and the occupancy formulas of Proposition PROP-OCCUPANCY; logarithms for entropy are natural. The computed values are:

| Quantity | $A=(\frac12,(\frac12,\frac12))$ | $A'=(\frac1{100},(\frac12,\frac12))$ | $B=(\frac{19}{20},(1,0))$ |
|---|---:|---:|---:|
| $\Pr(V_{64}\ge1)$ | $1-2^{-64}\approx1$ | $1-0.99^{64}\approx0.47440$ | $1-20^{-64}\approx1$ |
| $\Pr(V_{64}\ge8)$ (reach $K$) | $1-3.8191\times10^{-11}$ | $2.6889\times10^{-7}$ | $1-3.0294\times10^{-66}$ |
| expected valid draws $64v$ | $32$ | $0.64$ | $60.8$ |
| $D_{\mathrm{all}}(64;v,p)$ | $2(1-0.75^{64})\approx2.00000$ | $2(1-0.995^{64})\approx0.54887$ | $1-20^{-64}\approx1$ |
| $\mathbb{E}[U(M;p)\mid M\ge1]$ | $\approx1.99219$ | $\approx1.15696$ | $1$ |
| coverage $\mathbb{E}[U(M;p)\mid M\ge1]/2$ | $\approx0.99609$ | $\approx0.57848$ | $0.5$ |
| true $H(p)$ | $\ln2\approx0.69315$ | $\ln2\approx0.69315$ | $0$ |
| expected empirical $\hat H_M$ given $M\ge1$ | $\approx0.62553$ | $\approx0.10623$ | $0$ |

For (a), comparing columns $A$ and $B$: conditional uniqueness, coverage, true entropy and expected empirical entropy are all strictly larger for $A$, while $B$ has larger expected valid yield ($60.8>32$) and higher probability of at least one valid draw ($1-20^{-64}>1-2^{-64}$); both reach-$K$ probabilities are at least $1-4\times10^{-11}$ and the difference is far below that. For (b), comparing $A'$ and $B$: all four conditional diversity measures are larger for $A'$, while all three production measures (expected valid draws, probability of at least one valid, expected distinct valid solutions over all raw draws) are strictly larger for $B$.

For example, for $A$ we have $U(m;(1/2,1/2))=2(1-2^{-m})$ and thus
$$\mathbb{E}[U(M;p_A)\mid M\ge1]=\frac{\sum_{j=1}^{7}\binom{64}{j}2^{-64}\cdot2(1-2^{-j})+\Pr(V_{64}\ge8)\cdot2(1-2^{-8})}{1-2^{-64}},$$
which is the exact rational number
$$\frac{940783947759005038717}{472236648286964521344}\approx1.992187499999614.$$
For $B$, $U(m;(1,0))=1$ for every $m\ge1$, so its conditional uniqueness is exactly $1$. The expected empirical entropies are
$$\frac{\sum_{j=1}^{7}\Pr(V_{64}=j)\,\mathbb{E}[\hat H_j]+\Pr(V_{64}\ge8)\,\mathbb{E}[\hat H_8]}{\Pr(V_{64}\ge1)},$$
where for the fair binary law
$$\mathbb{E}[\hat H_m]=\sum_{k=0}^m\binom{m}{k}2^{-m}\left[-\frac{k}{m}\ln\frac{k}{m}-\frac{m-k}{m}\ln\frac{m-k}{m}\right]$$
with terms having zero count omitted; these are exact rational weights times logarithms. For $A'$, $0.99^{64}=(99/100)^{64}$ and $0.995^{64}=(199/200)^{64}$; $D_{\mathrm{all}}$ for $A'$ is $2[1-(1-0.005)^{64}]=2(1-0.995^{64})\approx0.54887$. The numerical values in the table are reproduced by check C16 using exact `Fraction` arithmetic for probabilities and rational expectations.

**What this does.** It proves by explicit exact counterexample that conditional-diversity metrics do not order models the same way as valid-solution production when raw validity differs. It justifies the Phase 1 reporting rule that raw validity, reach-K and conditional diversity must always be read together.

**What this does not imply.** The proposition is a mathematical counterexample, not a claim that the Phase 1 rows have these exact $(v,p)$. In Phase 1, raw validity ranges from 0.338 to 0.989, so the same mechanism is relevant, but actual conditional laws vary by model and graph, are not exactly uniform or point-mass, and per-graph averaging over graphs with at least one valid sample adds selection effects. The counterexample does not show that latent models are more or less diverse than CoT on the actual task; that is an empirical result in REPORT.md. It also does not address novelty or open-ended diversity.

**Machine verification.** Machine-checked in check C16 with exact rational arithmetic for all binomial weights, occupancy expectations and D_all; float logs for expected empirical entropies; all inequalities and quoted decimals in the statement are asserted, including the exact rational value of E[U(M)|M>=1] for A and the reach-K probabilities for A, A' and B.

**Widget hint.** `conditional-vs-raw-validity`

### Connection to the Phase 1 fixed-valid protocol

- **Raw validity versus conditional law.** A model row is described per graph by a raw validity probability $v$ and a conditional law $p$ on the $C\le12$ canonical valid colourings. Proposition PROP-DIVERSITY-RANKING proves by exact counterexample that conditioning on valid samples can reverse the ranking relative to expected valid-sample yield (and, for a low-validity model, relative to expected distinct valid solutions over all raw draws). This is why the Phase 1 report always prints raw validity and reach-$K$ next to conditional diversity.
- **Conditional means are over selected graphs.** Phase 1 averages each per-graph conditional metric over graphs with at least one valid sample ($M\ge1$), not over all graphs and not by pooling draws. Graphs that rarely yield valid samples have different collected counts $m\le K$, and when no valid sample occurs they are excluded from that conditional mean. The formulas in Proposition PROP-OCCUPANCY are per graph; across a heterogeneous graph pool, rows with different $v$ condition on different effective graph subsets.
- **Finite-sample ceilings.** Proposition PROP-ENTROPY-NORM shows that when $\min(K,C)>1$, $\hat H_{\mathrm{norm}}\le\ln\min(m,C)/\ln\min(K,C)\le1$, while when $\min(K,C)=1$ the convention is $\hat H_{\mathrm{norm}}=0$. Thus normalised entropy depends on the number of valid draws actually collected (and on $C$); it is not directly comparable across rows with different collected counts. The bound $\ln\min(m,C)$ is a universal upper bound, not always attained (equal counts on $\min(m,C)$ occupied categories are needed), and the normalised ceiling is strictly below $1$ exactly when $m<\min(K,C)$ (for $\min(K,C)>1$); it can equal $1$ even with $m<K$ when $\min(m,C)=\min(K,C)$ (for example $C=2$, $K=8$, $m=2$). The $K=8$ budget is a valid-sample budget, not a match of raw validity or temperature.
- **What this does not say.** These are per-instance occupancy and entropy facts; they do not establish open-ended novelty, creativity or training-data memorisation. The empirical diversity differences in Phase 1 are narrow, conditional and specific to the six-node three-colouring task; see `REPORT.md` §3.3 and its limitations.

## 7. Geometry and the D4 group

The geometry task places three colour-indexed points on a $5\times5$ grid. An admissible transform is an affine grid isometry $g_{M,t}(p)=M(p-c)+c+t$ with $M\in D_4$, $c=(2,2)$ and translation $t=(dr,dc)\in\{-4,\dots,4\}^2$. Panels are colour-indexed triples of cells; an instance gives A, B=g(A) and C as tokens and asks for D=g(C). Datasets use non-collinear A and C, exclude the identity transform and exclude transform classes with fewer than 9 feasible cells.

### THM-D4-GROUP · Theorem — Structure of D4 and the grid isometry group

**Statement.**

Let
$$R=\begin{pmatrix}0&-1\\1&0\end{pmatrix},\qquad F=\begin{pmatrix}1&0\\0&-1\end{pmatrix}.$$
The set $D_4=\{R^kF^f: k\in\{0,1,2,3\},\ f\in\{0,1\}\}$ has $8$ distinct matrices, satisfies $R^4=F^2=I$ and $FRF=R^{-1}$, and is a non-abelian group under matrix multiplication with
$$(R^{k_1}F^{f_1})(R^{k_2}F^{f_2})=R^{\,k_1+(-1)^{f_1}k_2\pmod 4}\,F^{\,(f_1+f_2)\pmod 2},$$
$$(R^kF^f)^{-1}=R^{-(-1)^fk\pmod 4}\,F^f.$$
It consists of four rotations $I,R,R^2,R^3$ (orders $1,4,2,4$) and four reflections $F,RF,R^2F,R^3F$ (all order $2$); it is non-abelian since $RF\ne FR$. The grid transforms $g_{M,t}(p)=M(p-c)+c+t$ used in the geometry task, with $c=(2,2)$, $M\in D_4$ and $t=(dr,dc)\in\mathbb{Z}^2$, form the semidirect-product group $D_4\ltimes\mathbb{Z}^2$ under composition:
$$g_{M_1,t_1}\circ g_{M_2,t_2}=g_{M_1M_2,\;t_1+M_1t_2},\qquad g_{M,t}^{-1}=g_{M^{-1},\,-M^{-1}t}.$$
The matrices and the index decomposition in `src/tasks_geometry.py` (`D4_MATS`, `D4_DECOMP`) coincide with $R^kF^f$ under this normal form.

**Plain summary.** D4 is the 8-element dihedral group of the square, generated by a quarter-turn R and a reflection F, with normal forms R^k F^f, a closed multiplication and inverse rule, four rotations and four reflections. Grid transforms add a translation t, composing as (M1,t1) after (M2,t2) = (M1 M2, t1 + M1 t2), so they form the semidirect product D4 with Z^2.

**Assumptions.**

- Coordinates and matrix conventions match src/tasks_geometry.py: grid centered at c=(2,2), matrices act on centered column vectors (r-2, c-2)^T, and g_{M,t}(p)=M(p-c)+c+t.
- D4 is represented as 2x2 integer matrices under ordinary matrix multiplication.

**Proof.**

Direct matrix multiplication gives
$$R^2=\begin{pmatrix}-1&0\\0&-1\end{pmatrix},\quad R^3=\begin{pmatrix}0&1\\-1&0\end{pmatrix},\quad R^4=I,\quad F^2=I,$$
and
$$FRF=\begin{pmatrix}1&0\\0&-1\end{pmatrix}\begin{pmatrix}0&-1\\1&0\end{pmatrix}\begin{pmatrix}1&0\\0&-1\end{pmatrix}=\begin{pmatrix}0&1\\-1&0\end{pmatrix}=R^{-1}.$$
Hence $FR^k=R^{-k}F$ for every $k$ (induction on $k$). The eight matrices $R^kF^f$ ($k=0,1,2,3$, $f=0,1$) are distinct: the four with $f=0$ are the four distinct rotations (determinant $+1$, and their images of $(1,0)^T$ are $(1,0),(0,1),(-1,0),(0,-1)$ in some order); the four with $f=1$ have determinant $-1$ (so none equals a rotation) and $(R^kF)(1,0)^T=R^k(1,0)^T$ takes four distinct values as $k$ varies, so they are mutually distinct.

Using $F^{f_1}R^{k_2}=R^{(-1)^{f_1}k_2}F^{f_1}$,
$$(R^{k_1}F^{f_1})(R^{k_2}F^{f_2})=R^{k_1}\big(F^{f_1}R^{k_2}\big)F^{f_2}=R^{k_1}R^{(-1)^{f_1}k_2}F^{f_1}F^{f_2}=R^{k_1+(-1)^{f_1}k_2}F^{f_1+f_2},$$
with exponents reduced modulo $4$ and $2$; this proves closure and the multiplication rule. Associativity is inherited from matrix multiplication and $I=R^0F^0$ is the identity. Taking $(k_2,f_2)=(-(-1)^fk\bmod 4,\,f)$ gives $(k,f)(k_2,f_2)=(0,0)$, and the same pair gives the product in the opposite order $(0,0)$, proving the inverse formula. The orders follow from $R^4=I$ with $R,R^2,R^3\ne I$, and from
$$(R^kF)^2=R^k(FR^kF)=R^kR^{-k}F^2=I$$
with $R^kF\ne I$. Finally $RF=R^1F$ while $FR=R^{-1}F=R^3F$, which are distinct normal forms, so the group is non-abelian.

For affine grid transforms, direct substitution gives
$$\begin{aligned}
g_{M_1,t_1}\big(g_{M_2,t_2}(p)\big)
&=M_1\big(M_2(p-c)+c+t_2-c\big)+c+t_1\\
&=M_1M_2(p-c)+c+(t_1+M_1t_2)=g_{M_1M_2,\,t_1+M_1t_2}(p).
\end{aligned}$$
Substituting $(M_2,t_2)=(M^{-1},-M^{-1}t)$ yields $g_{M,t}\circ g_{M^{-1},-M^{-1}t}=g_{I,0}=\mathrm{id}$, and the reverse order is checked similarly; this gives the inverse formula and the semidirect-product group law (a normal subgroup of translations $t$ acted on by $D_4$ through $M$). Comparing the eight matrices in `D4_MATS` with $R^kF^f$ reproduces the listed order and the pairs in `D4_DECOMP`: $(0,0),(1,0),(2,0),(3,0),(0,1),(2,1),(1,1),(3,1)$.

**What this does.** It fixes the group-theoretic conventions used by the geometry task: the eight linear symmetries of the square, their normal forms, multiplication and inverse rules, and how they combine with translations into the affine grid isometry group.

**What this does not imply.** Group structure is a property of the task's label space, not of what a model learns. The theorem does not say that a Transformer represents $D_4$ composition internally or that it will generalise to held-out compositions; in Phase 1, zero-shot OOD composition accuracy was near floor for every model.

**Machine verification.** Machine-checked in check C17: the 8 matrices are enumerated from R, F; distinctness, closure, identity, inverses, associativity for all 512 triples, the multiplication and inverse formulas for all 64 pairs, element orders, the non-abelian witness and comparison with src.tasks_geometry.D4_MATS and D4_DECOMP all pass; affine composition is checked on a grid of translation pairs.

**Widget hint.** `d4-cayley-table`

### LEM-ISO-UNIQUE · Lemma — Three coloured non-collinear points determine a grid isometry uniquely

**Statement.**

Let $g(p)=Mp+b$ and $h(p)=M'p+b'$ be affine maps of $\mathbb{R}^2$ with arbitrary linear parts (in particular $M,M'\in D_4$) and $b,b'\in\mathbb{R}^2$. If $p_1,p_2,p_3\in\mathbb{R}^2$ are non-collinear, i.e. $p_2-p_1$ and $p_3-p_1$ are linearly independent, and $g(p_i)=h(p_i)$ for $i=1,2,3$, then $g=h$. Consequently, in the geometry task, if the coloured points $a_0,a_1,a_2$ of panel A are non-collinear and panel B is obtained by applying an admissible transform $g$ colour-by-colour, then $g$ is the unique admissible transform mapping A to B, and the answer $D=g(C)$ is uniquely determined by $(A,B,C)$.

**Plain summary.** An affine map is determined by its values on three non-collinear points. Subtracting the formulas for two maps that agree on the points gives (M-M')(p_i-p_1)=0 for i=2,3; since p_2-p_1 and p_3-p_1 form a basis of R^2, M=M', and then agreement at p_1 gives b=b'. No invertibility is needed. Colour labels fix which point maps to which; non-collinearity rules out reflection ambiguity on a line.

**Assumptions.**

- Affine maps of R^2 with arbitrary linear parts M,M' (not necessarily invertible; in particular M,M' in D4) and translations b,b' in R^2.
- The three points are colour-indexed, so 'g maps A to B' means each coloured point a_i maps to the correspondingly coloured point b_i.
- Non-collinearity: p_2-p_1 and p_3-p_1 are linearly independent; in the task both panels A and C are sampled non-collinear.

**Proof.**

Write $g(p)=Mp+b$ and $h(p)=M'p+b'$ in the same coordinate origin. The assumption $g(p_i)=h(p_i)$ for $i=1,2,3$ gives
$$(M-M')p_i+(b-b')=0\qquad(i=1,2,3).$$
Subtracting the equation for $i=1$ from those for $i=2$ and $i=3$ eliminates $b-b'$:
$$(M-M')(p_2-p_1)=0,\qquad (M-M')(p_3-p_1)=0.$$
Because $p_2-p_1$ and $p_3-p_1$ are linearly independent, they form a basis of $\mathbb{R}^2$. A linear map that vanishes on a basis is the zero map, so $M-M'=0$, i.e. $M=M'$. Substituting $M=M'$ back into the equation for $i=1$ gives $b-b'=0$, hence $b=b'$ and $g=h$. This argument uses only affinity and linear independence; it does not require $M$ or $M'$ to be invertible.

In the geometry task, $B=g(A)$ colour-by-colour by construction. If $h$ is any other admissible transform mapping each coloured point $a_i$ to its corresponding point $b_i$, then $g$ and $h$ agree on the three non-collinear points $a_0,a_1,a_2$; the first part gives $h=g$. Therefore $D=g(C)$ is uniquely determined.

Colour labels matter because they fix the correspondence between the points of A and B; without them, permuting three points of a symmetric configuration could produce another transform mapping the uncoloured set to itself. Non-collinearity matters even inside the grid group: the matrix $F=\mathrm{diag}(1,-1)$ with zero translation gives
$$g_{F,0}(r,c)=(r,\,4-c),$$
which fixes every grid point on the vertical column $c=2$; thus the identity and the non-identity reflection $g_{F,0}$ agree on any collinear triple drawn from that column.

**What this does.** It guarantees that every non-collinear geometry instance has a well-defined unique hidden transform and answer, so exact-match scoring is unambiguous. It explains the two dataset filters: colour-indexed points and non-collinear A and C.

**What this does not imply.** Uniqueness is a property of the task definition, not evidence that a model can infer the transform from tokens. The lemma does not say that three points are necessary for every grid configuration (some collinear triples may still determine a unique transform within the restricted grid group), only that non-collinearity is a simple sufficient condition; the task excludes all collinear triples by construction.

**Machine verification.** Machine-checked in check C18: every non-identity relative transform g^{-1}h (8 matrices times translations in [-8,8]^2, hence every relative transform of the 648 maps) has a fixed set in the 5x5 grid containing only collinear triples (103 of 2311 non-identity relative transforms have nonempty fixed sets, maximum 5 fixed cells), which proves injectivity of g -> g(A) for every non-collinear triple A; injectivity is also checked directly on 100 random non-collinear triples times all 648 transforms; the collinear witness on column c=2 fixed by identity and g_{F,0} is checked explicitly.

**Widget hint.** `three-point-isometry`

### PROP-GEOMETRY-CLASSES · Proposition — Feasible geometry classes: 7 D4-only, 28 translations, 196 held-out compositions

**Statement.**

Let $G_5=\{0,1,2,3,4\}^2$, $c=(2,2)$, and for $M\in D_4$ and $t=(dr,dc)\in\mathbb{Z}^2$ let $g_{M,t}(p)=M(p-c)+c+t$ and let $F(M,t)=\{p\in G_5:g_{M,t}(p)\in G_5\}$ be the feasible cells. Then:
(i) for every $M\in D_4$ and every $t\in\mathbb{Z}^2$,
$$|F(M,t)|=\max(5-|dr|,0)\,\max(5-|dc|,0),$$
which equals $(5-|dr|)(5-|dc|)$ when $|dr|,|dc|\le4$ and is $0$ when $|dr|\ge5$ or $|dc|\ge5$, so the count is never negative;
(ii) there are $7$ non-identity D4-only classes $\{(M,0):M\ne I\}$, all with $|F|=25$;
(iii) among translations with $(dr,dc)\in\{-4,\dots,4\}^2$, there are $28$ admissible pure-translation classes $\{(I,t):t\ne0,\ |F(I,t)|\ge9\}$, namely the $24$ translations with $|dr|\le2$, $|dc|\le2$, $t\ne0$, together with $(dr,dc)\in\{(\pm3,0),(0,\pm3)\}$; the threshold $|F|\ge9$ excludes the remaining $52$ non-zero translations in that box (for example $|F(I,(3,1))|=2\cdot4=8$), and every translation outside the box has $|F|=0$ by (i) and is not admissible;
(iv) there are $196=7\cdot28$ admissible mixed composition classes $\{(M,t):M\ne I,\ t\ne0,\ |F(M,t)|\ge9\}$ (each such $t$ automatically has $|dr|,|dc|\le4$ by (i)), i.e. every pairing of a non-identity D4 element with an admissible pure translation;
(v) the IID geometry mixture consists of the $7$ D4-only and $28$ pure-translation classes, while the OOD split consists of the $196$ mixed classes. Each mixed class factors as a composition of a seen-family D4-only class and a seen-family pure-translation class in two ways:
$$g_{M,t}=g_{I,t}\circ g_{M,0}=g_{M,0}\circ g_{I,M^{-1}t},$$
with both $g_{I,t}$ and $g_{I,M^{-1}t}$ among the $28$ admissible translations. Conversely, in the translation group $t\in\mathbb{Z}^2$ (with $|F|$ given by (i)), the closure of the $35$ seen classes under composition, after discarding the identity and all transforms with fewer than $9$ feasible cells, is the disjoint union of the $7$ D4-only, $28$ pure-translation and $196$ mixed classes. In particular, no mixed net transform occurs in IID training or IID test, so the OOD split is zero-shot with respect to mixed net transforms.

**Plain summary.** On the 5x5 grid, the feasible-cell count for a transform with translation (dr,dc) in Z^2 is max(5-|dr|,0) max(5-|dc|,0), independent of the D4 linear part; it equals (5-|dr|)(5-|dc|) inside [-4,4]^2 and is 0 outside. That yields 7 non-identity D4-only classes, 28 admissible pure translations, and 7 times 28 = 196 mixed rotation/reflection-plus-translation classes. The mixed classes are exactly the compositions of a D4-only class and a pure translation, held out from IID as the zero-shot OOD split.

**Assumptions.**

- 5x5 grid G5, center c=(2,2), D4 linear parts as in Theorem THM-D4-GROUP; translations t in Z^2 with feasible-cell count max(5-|dr|,0) max(5-|dc|,0), matching src/tasks_geometry.py on [-4,4]^2 (transforms outside that box have 0 feasible cells and are never admissible).
- Class filters match src/tasks_geometry.py: identity and zero translation excluded; admissible classes require at least 9 feasible cells (MIN_FEASIBLE_CELLS=9).
- The IID split mixes 50% D4-only classes and 50% pure-translation classes (balanced by cycling within each family); the OOD split uses the 196 mixed classes (balanced by cycling).

**Proof.**

(i) As $p$ ranges over $G_5$, the point $q=M(p-c)+c$ ranges over $G_5$ because every $M\in D_4$ maps the centered square grid onto itself (Theorem THM-D4-GROUP). Then $g_{M,t}(p)=q+t\in G_5$ iff $q\in G_5\cap(G_5-t)$. The row coordinate $q_r$ must satisfy both $0\le q_r\le4$ and $0\le q_r+dr\le4$, i.e. $q_r\in[0,4]\cap[-dr,4-dr]$. For an integer $dr$, the number of integers in this intersection is $\max(5-|dr|,0)$: it is $5-|dr|$ when $|dr|\le4$ (for example $dr=0$ gives five values and $dr=4$ gives only $q_r=0$) and $0$ when $|dr|\ge5$ (the intervals are disjoint or touch at no integer). Independently, exactly $\max(5-|dc|,0)$ column coordinates satisfy the column condition. Hence $|F(M,t)|=\max(5-|dr|,0)\max(5-|dc|,0)$, which is independent of $M$, equals $(5-|dr|)(5-|dc|)$ for $|dr|,|dc|\le4$, and is $0$ outside that box; in particular it is never negative.

(ii) The non-identity D4-only classes are $(M,0)$ with $M\in D_4\setminus\{I\}$: there are $8-1=7$, and by (i) each has $5\cdot5=25$ feasible cells.

(iii) For $M=I$ and $t=(dr,dc)\ne0$ in the box $|dr|,|dc|\le4$, the condition $(5-|dr|)(5-|dc|)\ge9$ holds exactly in two cases: $|dr|\le2$ and $|dc|\le2$ with not both zero, which gives $5\cdot5-1=24$ signed pairs; or $(|dr|,|dc|)=(3,0)$ or $(0,3)$, which gives the four signed pairs $(\pm3,0),(0,\pm3)$. Indeed, any pair with $|dr|=4$ or $|dc|=4$ has product at most $1\cdot5=5$; pairs with $|dr|=3$ and $|dc|\ge1$ have product at most $2\cdot4=8$ (for example $(3,1)$ gives $2\cdot4=8<9$), while $(2,2)$ gives $3\cdot3=9$ and is included. There are $9\cdot9-1=80$ non-zero translations in the box, so $80-28=52$ are excluded; any translation outside the box has $|F|=0<9$ by (i) and is also inadmissible.

(iv) By (i), $|F(M,t)|$ depends only on $t$, and $|F(M,t)|\ge9$ forces $|dr|,|dc|\le4$ (indeed $\le3$). Hence for each of the $7$ non-identity $M$ the admissible non-zero translations are exactly the same $28$ classes of (iii), and there are $7\cdot28=196$ admissible mixed pairs.

(v) By the group law of Theorem THM-D4-GROUP, for $M\ne I$ and $t\ne0$,
$$g_{I,t}\circ g_{M,0}=g_{I\cdot M,\;t+I\cdot0}=g_{M,t},\qquad g_{M,0}\circ g_{I,M^{-1}t}=g_{M\cdot I,\;0+M(M^{-1}t)}=g_{M,t}.$$
Here $g_{M,0}$ is one of the $7$ seen D4-only classes. The translation $t$ is nonzero with $|F(I,t)|=|F(M,t)|\ge9$, so $g_{I,t}$ is among the $28$ seen translations; and $M^{-1}t$ is nonzero with $|F(I,M^{-1}t)|=|F(I,t)|\ge9$ (applying the signed-permutation matrix $M^{-1}$ to $t$ preserves $\max(5-|dr|,0)\max(5-|dc|,0)$), so $g_{I,M^{-1}t}$ is also among the $28$ seen translations. Thus every one of the $196$ mixed classes is a composition of two seen-family classes, in two ways.

Conversely, work in the translation group $t\in\mathbb{Z}^2$ with $|F|$ from (i) and consider compositions of seen classes. Two D4-only classes compose to $g_{M_1M_2,0}$, which is a seen D4-only class unless $M_1M_2=I$ (identity, discarded). Two pure translations compose to $g_{I,t_1+t_2}$. If $t_1+t_2=0$ this is the identity (discarded); if $|F(I,t_1+t_2)|<9$ (which includes every translation leaving the $[-4,4]^2$ box, where $|F|=0$) it is an excluded transform with fewer than $9$ feasible cells; otherwise $t_1+t_2\ne0$ with at least $9$ feasible cells and by (iii) it is one of the $28$ seen translations. A D4-only class and a pure translation compose to a mixed class (the linear part is non-identity and the translation is nonzero), and by (i) its feasible count equals that of the translation; since the translation is admissible, the result is one of the $196$ OOD classes. Therefore, after discarding the identity and all transforms with fewer than $9$ feasible cells, the closure of the seen classes under composition in $D_4\ltimes\mathbb{Z}^2$ is the disjoint union of the $7$, $28$ and $196$ classes.

Finally, by construction the IID split samples only the $7+28=35$ seen classes and the OOD split only the $196$ mixed classes, so no mixed net transform appears in IID training or IID test; the OOD evaluation is zero-shot with respect to net transforms containing both a non-identity $D_4$ part and a nonzero translation.

**What this does.** It verifies the paper's geometry split counts and makes the zero-shot OOD claim precise: OOD classes are mixed net transforms, and each is a composition of two seen-family transforms in two orders; none appears as a target transform during IID training or IID testing.

**What this does not imply.** The count does not say models will fail on OOD; near-floor OOD performance is the empirical finding reported in REPORT.md for all Phase 1 models. It also does not mean every token value is unseen: CoT traces tokenise rotation, reflection and translation components separately, and each component value occurs marginally in the IID families (zero translation in D4-only traces, zero rotation/reflection in translation traces), so OOD is zero-shot at the level of the mixed net transform, not necessarily at the level of every individual trace token. Finally, the split is finite and grid-specific: counts depend on the 5x5 grid, the >=9 feasible-cell filter and the dataset translation range [-4,4]^2; in the extended t in Z^2 formulation all translations outside that box have zero feasible cells and are automatically inactive.

**Machine verification.** Machine-checked in check C19: the extended feasible-cell formula max(5-|dr|,0)max(5-|dc|,0) is checked for all 8 D4 matrices and translations in [-8,8]^2 (including outside-box zero cases), and the original 8x9x9=648 grid transforms are enumerated; counts are 7 D4-only, 28 pure translations, 196 mixed; the explicit translation description and the 80/28/52 split are verified; every counted class has a non-collinear feasible triple; all 35x35=1225 compositions of seen classes in D4 x Z^2 are checked for closure after discarding the identity and transforms with <9 feasible cells, including compositions that leave the [-4,4]^2 box; all 196 mixed classes are verified to have both stated decompositions into seen classes; independent enumeration agrees with src.tasks_geometry.get_transform_classes (7/28/196 and identical class sets).

**Widget hint.** `geometry-class-grid`

### How compositions relate to the zero-shot OOD split

The IID mixture gives 50% weight to the 7 non-identity D4-only classes (zero translation) and 50% to the 28 admissible pure-translation classes (identity linear part, nonzero translation). The OOD split contains exactly the remaining 196 mixed classes: non-identity $M$ plus nonzero translation, with at least 9 feasible cells. Each mixed class is a composition of one seen D4-only class and one seen pure-translation class, in two orders,
$$g_{M,t}=g_{I,t}\circ g_{M,0}=g_{M,0}\circ g_{I,M^{-1}t},$$
and every composition of a seen D4-only class with a seen pure translation lands in the 196. Thus OOD is zero-shot at the level of net transforms (no mixed transform appears in IID training or IID test), while the individual trace components (rotation, reflection, $dr$, $dc$) are each seen marginally in the IID families. The theory guarantees the class counts and the uniqueness of $g$; it does **not** predict that models will compose or fail to compose them. In Phase 1, OOD exact match was 0.1–1.9% for every model (including CoT, with 0.0% OOD trace accuracy); that near-floor result is empirical, not a theorem of this section.

## 8. Proved, checked, assumed and empirical

### 8.1 What is proved

All 19 items in `proofs.json` are proved under their stated assumptions. They group as:

- **Structural and accounting:** `THM-UNROLL`, `COR-UNROLL-PARAMS`, `PROP-UNROLL-FLOPS`, `PROP-COST-FORWARD`, `PROP-COST-KV`, `PROP-COST-BLOCKPASS`.
- **Finite dynamics and lookup abstraction:** `THM-FINITE-ORBIT`, `COR-FINITE-PERM`, `PROP-LOOKUP`, `LEM-SOFTMAX-LOOKUP` (one-head readout bound).
- **Contraction:** `LEM-CONTRACTION`, `COR-CONTRACTION-BOUNDS`, `COR-CONTRACTION-FINITE`.
- **Finite-sample diversity:** `PROP-OCCUPANCY`, `PROP-ENTROPY-NORM`, `PROP-DIVERSITY-RANKING`.
- **Geometry:** `THM-D4-GROUP`, `LEM-ISO-UNIQUE`, `PROP-GEOMETRY-CLASSES`.

### 8.2 What is machine-checked, and where

`check_theory.py` runs 19 named checks (`C01`–`C19`). Exhaustive finite enumerations include: all functions on $m=3,4$ (finite-orbit theorem, lookup simulation, finite contraction collapse); all permutations on $m=3,\dots,7$ and Landau values to $m=10$; all 648 grid transforms on the $5\times5$ grid, the extended $\max(5-|dr|,0)\max(5-|dc|,0)$ formula on translations in $[-8,8]^2$, and their relative fixed sets (isometry uniqueness); all geometry classes and seen-class compositions (7/28/196 counts); exact rational arithmetic for the diversity counterexample and small occupancy brute force; exact parameter counts for the repository models; exact FLOPs for the repository call paths. Numerical spot checks (not proofs) include random contractions and perturbations, random softmax configurations, and random toy cost parameters. Details and counts are in `CHECK_RESULTS.md`.

### 8.3 What is not machine-checked (proof-only)

The universally quantified statements are proved on paper; the checker verifies finite instances or numerical samples only. In particular, the following are proof-only:

- `THM-UNROLL` for arbitrary $R$, widths and real weights, including the finite-precision operation-order caveat.
- `COR-UNROLL-PARAMS` for arbitrary architecture sizes and bit widths (repository specs and toy grids are checked).
- `PROP-UNROLL-FLOPS` and the general call-multiset cost identity for arbitrary parameters (checked exactly on repository paths and random toy grids).
- `THM-FINITE-ORBIT` and `COR-FINITE-PERM` for all $m$ and all self-maps/permutations (checked exhaustively only for small $m$ as listed).
- `PROP-LOOKUP`'s induction for general $m$ and all tables (checked as an abstract simulation on $m=3,4$).
- `LEM-SOFTMAX-LOOKUP` for all $S$, scaled logits, values and norms (checked numerically on synthetic random cases and the $\beta=20$ construction).
- `LEM-CONTRACTION` and `COR-CONTRACTION-BOUNDS` in arbitrary complete metric spaces (checked numerically on random Euclidean affine contractions and perturbations).
- `PROP-COST-KV`'s inequality for all parameters and arbitrary call paths beyond the consecutive case (checked algebraically and on toy grids and repository direct paths).
- `PROP-OCCUPANCY`, `PROP-ENTROPY-NORM` and `PROP-DIVERSITY-RANKING` for general $C,N,K,v,p$ (checked by exact enumeration/small cases and the exact counterexample).
- `THM-D4-GROUP`, `LEM-ISO-UNIQUE` and `PROP-GEOMETRY-CLASSES` for arbitrary points/affine maps and general arguments (checked exhaustively on the $5\times5$ grid and finite group).

### 8.4 Architecture-level targets and empirical hypotheses (not proved)

- **Pointer chasing by a finite-weight softmax Transformer** (Section 3): `PROP-LOOKUP` is an idealised register machine; `LEM-SOFTMAX-LOOKUP` is a one-head readout bound conditional on a scaled-logit margin. No full-block construction, approximation theorem or training guarantee is claimed.
- **Contraction of trained loopers** (Section 4): not assumed and not guaranteed; `COR-CONTRACTION-FINITE` shows strict contractions on finite state spaces collapse to a point, so non-contraction is necessary for a nonconstant finite-state update, but non-contraction permits nontrivial cycles without forcing them.
- **Weight looping improves reasoning, sample efficiency, length generalisation or composition:** not implied by any theorem here. Phase 1 results are as reported in `REPORT.md` (compute-matched untied depth comparable or better; OOD composition near floor).
- **Cached decoding ratios:** `PROP-COST-KV` is an optimistic arithmetic comparison, not measured speed-up; Phase 1 reports no-cache ratios.
- **Conditional diversity equals novelty or production:** contradicted in general by `PROP-DIVERSITY-RANKING`; Phase 1 diversity findings are narrow and conditional.

### 8.5 Verification map

| Item | Main checker check(s) | Proof-only part |
|---|---|---|
| `THM-UNROLL` | C02 | all $R$, widths, real weights |
| `COR-UNROLL-PARAMS` | C03 | general sizes / counting argument |
| `PROP-UNROLL-FLOPS` | C04, C11 | general parameters |
| `THM-FINITE-ORBIT` | C05 | all $m$ |
| `COR-FINITE-PERM` | C06 | all $m$ |
| `PROP-LOOKUP` | C07 | all $m$, idealised model |
| `LEM-SOFTMAX-LOOKUP` | C08 | all $S$, logits, values, norms |
| `LEM-CONTRACTION` | C09 | all complete metric spaces |
| `COR-CONTRACTION-BOUNDS` | C09 | all complete metric spaces |
| `COR-CONTRACTION-FINITE` | C10 | all finite metric spaces |
| `PROP-COST-FORWARD` | C11 | arbitrary parameters / call paths |
| `PROP-COST-KV` | C12 | arbitrary parameters; forced-token paths |
| `PROP-COST-BLOCKPASS` | C13 | arbitrary call paths |
| `PROP-OCCUPANCY` | C14, C16 | all $C,N,K,v,p$ |
| `PROP-ENTROPY-NORM` | C15 | all distributions / counts |
| `PROP-DIVERSITY-RANKING` | C16 | counterexample exact-checked; generality conceptual |
| `THM-D4-GROUP` | C17 | general matrix identities; finite tables checked |
| `LEM-ISO-UNIQUE` | C18 | arbitrary affine maps and points |
| `PROP-GEOMETRY-CLASSES` | C19 | $5\times5$ case enumerated; general grid not claimed |
