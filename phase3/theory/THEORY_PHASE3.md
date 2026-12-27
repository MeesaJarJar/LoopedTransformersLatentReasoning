# Theory Addendum for Phase 3

Compact addendum to `phase2/theory/` (seven items; same rigor and JSON schema).

- `THEORY_PHASE3.md`: notes, generated from the same source as `proofs_phase3.json`.
- `proofs_phase3.json`: seven items with the Phase 2 fields (`id`, `kind`, `title`, `statement_latex`, `plain_summary`, `assumptions`, `proof_markdown`, `verification`, `widget_hint`); `$...$` / `$$...$$` math.
- `check_phase3_theory.py`, `CHECK_RESULTS_PHASE3.md`, `README.md`: standalone verifier (`python check_phase3_theory.py`), its results, and navigation/cautions.

**Status.** Seven items proved under stated assumptions; finite claims are machine-checked. Practical looped-model KV caching, latent patching in real Transformers, learned-halting validity and clean-split algorithm learning are architecture-level or empirical, not proved.

Notation: $[m]=\{0,\dots,m-1\}$; $f^k$ is $k$-fold composition; $\Delta_T$ is the simplex on $\{1,\dots,T\}$; $S_t$ survival, $F_t$ cumulative halt mass, $\theta$ threshold. $K$ is a horizon cap in `P3-CLEAN-SPLIT` and a first hitting time in `P3-TARGET-STOP`.

**Contents.** (1) Halting: `P3-HALT-DIST`, `P3-HALT-THRESHOLD`, `P3-HAZARD-THRESHOLD`, `P3-TARGET-STOP`; (2) KV caching: `P3-KV-EQUIV`; (3) Latent patching: `P3-PATCH`; (4) Clean table-disjoint evaluation: `P3-CLEAN-SPLIT`; (5) verification and cautions.

## 1. Halting and stopping

`P3-HALT-DIST`: soft-halting identities; `P3-HALT-THRESHOLD`: cumulative-pmf (Ponder) thresholding vs the mixture; `P3-HAZARD-THRESHOLD`: per-step raw-hazard (BCE-style) thresholding and its non-equivalence to cumulative-pmf thresholding; `P3-TARGET-STOP`: idealised target-stop oracle (including $K=0$).

### P3-HALT-DIST · Proposition — PonderNet halting identities and hazard parametrisation

**Statement.**

Let $T\ge1$, hazards $0<\lambda_t<1$ for $t<T$, $\lambda_T=1$; define $S_t=\prod_{s<t}(1-\lambda_s)$ ($S_1=1$, $S_{T+1}=0$) and $p_t=\lambda_t S_t=\Pr(\tau=t)$ on $\{1,\dots,T\}$. Then:
(i) $p_t=S_t-S_{t+1}>0$, $\sum_t p_t=1$, and $\Pr(\tau\ge t)=S_t=\sum_{u\ge t}p_u$;
(ii) $\mathbb{E}[\tau]=\sum_t t\,p_t=\sum_t S_t$; for costs $c_t\ge0$, $\mathbb{E}\big[\sum_{u\le\tau}c_u\big]=\sum_t S_t c_t$;
(iii) $\lambda\mapsto p$ bijects $(0,1)^{T-1}\times\{1\}$ and strictly positive pmfs on $\{1,\dots,T\}$, with inverse $S_t=\sum_{u\ge t}p_u$, $\lambda_t=p_t/S_t$ ($t<T$), $\lambda_T=1$;
(iv) for laws $q_t(y\mid x)$: a single observation from drawing $\tau\sim p$ then $y\sim q_\tau$ has marginal $\sum_t p_t q_t(y\mid x)$; for $y_1,\dots,y_n$ sharing one $\tau\sim p$ the joint is $\sum_t p_t\prod_i q_t(y_i\mid x)$ (a mixture of products, not a product of mixtures); if each observation draws an independent $\tau_i\sim p$, the joint is $\prod_i\sum_t p_t q_t(y_i\mid x_i)$;
(v) **[stylised linear LP, NOT the empirical Ponder objective]** for fixed $\ell\in\mathbb{R}^T$, $\beta\ge0$, let $p(\beta)\in\Delta_T$ minimise $\sum_t p_t\ell_t+\beta\sum_t t\,p_t$. The optimal value is concave in $\beta$, and any minimisers at $0\le\beta_1<\beta_2$ satisfy $\sum_t t\,p_t(\beta_2)\le\sum_t t\,p_t(\beta_1)$.

**Plain summary.** Hazards are conditional halt probabilities; p_t=lambda_t prod_{s<t}(1-lambda_s) sums to 1, survival is prod_{s<t}(1-lambda_s), and E[tau]/loop cost are survival sums. Soft halting gives a mixture for one observation, a mixture of products if observations share a halt step, and a product of mixtures if independent. Part (v) is a stylised linear-penalty LP, not the empirical Ponder objective.

**Assumptions.**

- T >= 1; 0 < lambda_t < 1 for t < T, lambda_T = 1; tau in {1,...,T} has hazard lambda_t = Pr(tau=t | tau>=t).
- In (iv), q_t are laws on a common output space; shared tau gives a mixture of products, independent tau_i a product of mixtures; observations are conditionally independent given tau.
- (v) is a stylised LP over the full simplex with fixed losses and linear penalty beta >= 0 on expected loops. It is NOT the Phase 3 empirical Ponder objective mixture_CE + beta*E_p[t] + aux*loop_CE (mixture_CE is nonlinear in p), so no beta-monotonicity is guaranteed for empirical Ponder runs.

**Proof.**

Since $t-1<T$ factors of $S_t$ lie in $(0,1)$ and $\lambda_t>0$, $S_t>0$ and $p_t>0$; $S_{T+1}=0$. From $S_{t+1}=S_t(1-\lambda_t)$, $p_t=\lambda_tS_t=S_t-S_{t+1}$; telescoping gives $\sum p_t=1$ and $\sum_{u\ge t}p_u=S_t=\Pr(\tau\ge t)$ (survival through loops $1,\dots,t-1$); swapping sums gives $\mathbb{E}[\tau]=\sum S_u$ and $\sum_t p_t\sum_{u\le t}c_u=\sum c_uS_u$.

(iii): given $p_t>0$ set $S_t=\sum_{u\ge t}p_u$, $\lambda_t=p_t/S_t$; $S_1=1$, $S_t>p_t>0$ gives $0<\lambda_t<1$ ($t<T$), $\lambda_T=1$, and $S_t-S_{t+1}=p_t=\lambda_tS_t$, so induction uniquely recovers the hazards.

(iv): a single observation is total probability over disjoint $\{\tau=t\}$. For $n$ observations sharing one $\tau$, conditioning on $\tau=t$ (probability $p_t$) and conditional independence give $\sum_t p_t\prod_i q_t(y_i\mid x)$; independent $\tau_i$ per observation factor into single-observation marginals.

(v): with $L=\sum p_t\ell_t$, $A=\sum t p_t$, $\min_{p\in\Delta_T}(L+\beta A)$ is a pointwise minimum of affine functions of $\beta$, hence concave; adding the optimality inequalities for $p_1,p_2$ at $\beta_1<\beta_2$ gives $(\beta_2-\beta_1)(A(p_2)-A(p_1))\le0$.

**What this does.** Exact soft-halting algebra: hazard-to-pmf, survival sums, expected loop cost, hazard-pmf bijection, mixture laws, linear-penalty monotonicity. **Does not imply** threshold rules equal the mixture (P3-HALT-THRESHOLD, P3-HAZARD-THRESHOLD), strict hazards allow early stopping (P3-TARGET-STOP), or (v) is the empirical Ponder objective (no beta-monotonicity guarantee for empirical runs); calibration is empirical.

**Machine verification.** Machine-checked in D02 (40 rational hazard sequences, T=1..4; lambda_t in {1/4,1/2,3/4} for t<T, lambda_T=1: identities, 1<=E[tau]<=T, inverse, single/shared/independent mixture formulas on binary rational laws) and D03 (LP monotonicity/concavity on rational grids); general T, general laws and the nonlinear empirical objective are proof-only/not claimed.

**Widget hint.** `halting-hazard-explorer`

### P3-HALT-THRESHOLD · Proposition — Cumulative-pmf thresholding (Ponder) versus the halting mixture

**Statement.**

This item is the **cumulative-pmf threshold rule** (Ponder-style), not the per-step hazard rule of P3-HAZARD-THRESHOLD. Let $T\ge1$, let $p=(p_1,\dots,p_T)\in\Delta_T$ be a halting pmf on $\{1,\dots,T\}$ with $p_t>0$ for all $t$ (so $\sum_{t=1}^T p_t=1$), set $F_t=\sum_{s\le t}p_s$ ($F_0=0$), let $\theta\in(0,1]$, and define $\tau_\theta^{\mathrm{cum}}(p)=\min\{t\in\{1,\dots,T\}:F_t\ge\theta\}$. Then:
(i) $\tau_\theta^{\mathrm{cum}}\ge t\iff F_{t-1}<\theta$ for $t=1,\dots,T$; it runs $\tau_\theta^{\mathrm{cum}}=\sum_{t=1}^T\mathbf{1}\{F_{t-1}<\theta\}$ loops and saves $T-\tau_\theta^{\mathrm{cum}}$ loops;
(ii) $\tau_\theta^{\mathrm{cum}}$ is nondecreasing in $\theta\in(0,1]$;
(iii) $\tau_\theta^{\mathrm{cum}}$ and $\mathbb{E}_p[\tau]=\sum_t t p_t$ have no universal ordering: for $T=2$, $p=(0.49,0.51)$ gives $\tau_{1/2}^{\mathrm{cum}}=2>1.51$, while $p=(0.51,0.49)$ gives $\tau_{1/2}^{\mathrm{cum}}=1<1.49$;
(iv) for per-step laws $q_t$, $\bar q=\sum_t p_t q_t$ is the exact law of drawing $\tau\sim p$ then $y\sim q_\tau$, while cumulative-pmf hard halting uses $q_{\tau_\theta^{\mathrm{cum}}}$. Accuracy has no universal ordering: binary labels, true label $1$, $T=2$: (a) $p=(0.6,0.4)$, $\theta=0.5$, $q_1=(0.45,0.55)$, $q_2=(0.70,0.30)$ gives $\tau_\theta^{\mathrm{cum}}=1$ (wrong), $\bar q=(0.55,0.45)$ (correct); (b) $p=(0.35,0.65)$, $\theta=0.3$, $q_1=(0.90,0.10)$, $q_2=(0,1)$ gives $\tau_\theta^{\mathrm{cum}}=1$ (correct), $\bar q=(0.315,0.685)$ (wrong).

**Plain summary.** Cumulative-pmf thresholding (Ponder-style) halts at first t with F_t=sum_{s<=t}p_s >= theta. Loop count #{t:F_{t-1}<theta} is nondecreasing in theta and saves T-tau loops; hard-halt and mixture predictions can each be right while the other is wrong. It uses the implied pmf, not raw hazards (P3-HAZARD-THRESHOLD).

**Assumptions.**

- T >= 1; p is a pmf on {1,...,T} with p_t > 0 for all t (p in Delta_T, sum_{t=1}^T p_t = 1), so F_t rises strictly from 0 to 1 with F_T = 1; theta in (0,1]; ties use the smallest t.
- q_t are laws on a common output space; the binary examples are exact. This item is cumulative-pmf thresholding only, not per-step hazard thresholding.

**Proof.**

Since $F_T=1\ge\theta$, $\tau_\theta^{\mathrm{cum}}\in\{1,\dots,T\}$; monotone $F_t$ gives $\tau_\theta^{\mathrm{cum}}\ge t\iff F_{t-1}<\theta$, so summing indicators counts $\tau_\theta^{\mathrm{cum}}$ and saves $T-\tau_\theta^{\mathrm{cum}}$ loops. If $0<\theta\le\theta'\le1$, $F_t\ge\theta'\Rightarrow F_t\ge\theta$, so $\tau_\theta^{\mathrm{cum}}\le\tau_{\theta'}^{\mathrm{cum}}$. Part (iii) is arithmetic: $(0.49,0.51)$ has $F_1<0.5$, $\tau_{1/2}^{\mathrm{cum}}=2$, $\mathbb{E}_p[\tau]=1.51$; $(0.51,0.49)$ has $F_1\ge0.5$, $\tau_{1/2}^{\mathrm{cum}}=1$, $\mathbb{E}_p[\tau]=1.49$. For (iv), total probability gives $\bar q=\sum p_t q_t$ for randomized halting, while thresholding uses $q_{\tau_\theta^{\mathrm{cum}}}$: in (a) $F_1=0.6\ge0.5$, hard step $1$ gives argmax $2$ (wrong), $\bar q=(0.55,0.45)$ gives $1$ (correct); in (b) $F_1=0.35\ge0.3$, hard step $1$ gives $1$ (correct), $\bar q=(0.315,0.685)$ gives $2$ (wrong).

**What this does.** Separates the pmf from cumulative-pmf thresholding (Ponder-style): loop-count identities, theta-monotonicity, savings and non-comparability examples. **Does not imply** 0.5 is optimal or these identities apply to the per-step hazard rule (P3-HAZARD-THRESHOLD); mixture laws require sampling tau from p.

**Machine verification.** Machine-checked in D03 on rational grids (T=2..5): cumulative-pmf identities, theta-monotonicity, saved loops, and the two non-comparability examples (mixture marginals only in these binary examples; broad rational mixture checks are in D02); general/empirical cases proof-only.

**Widget hint.** `halting-threshold-slider`

### P3-HAZARD-THRESHOLD · Proposition — Per-step hazard threshold rule (BCE-style) versus the implied halting pmf

**Statement.**

Let $T\ge1$, raw per-step hazards $q_1,\dots,q_T\in[0,1]$ (e.g. sigmoid outputs; they need not define a pmf or satisfy $q_T=1$), and $\theta\in(0,1]$. Define the **per-step hazard-threshold time** (Phase 3 BCE-style inference)
$$\tau^{\mathrm{haz}}_\theta(q)=\min\{t\in\{1,\dots,T\}:q_t\ge\theta\},$$
with fallback $\tau^{\mathrm{haz}}_\theta(q)=T$ if $q_t<\theta$ for all $t$. Then: (i) $\tau^{\mathrm{haz}}_\theta(q)\in\{1,\dots,T\}$ and
$$\tau^{\mathrm{haz}}_\theta(q)=1+\sum_{t=1}^{T-1}\mathbf{1}\{q_s<\theta\ \text{for all }s\le t\};$$
so $\tau^{\mathrm{haz}}_\theta-1$ counts initial prefixes with all hazards below $\theta$, and $T-\tau^{\mathrm{haz}}_\theta$ loops are saved; (ii) $0<\theta\le\theta'\le1$ implies $\tau^{\mathrm{haz}}_\theta(q)\le\tau^{\mathrm{haz}}_{\theta'}(q)$; (iii) this rule is **not equivalent** to cumulative-pmf thresholding, even if raw hazards $t<T$ are plugged into the halting pmf with forced final halt: for $T=3$, $q=(0.3,0.3,0.3)$, $\theta=0.5$, all $q_t<0.5$ gives fallback $\tau^{\mathrm{haz}}_\theta=3$, whereas implied pmf $p=(0.3,0.7\cdot0.3,0.7\cdot0.7)=(0.3,0.21,0.49)$ has $F_1=0.3<0.5$, $F_2=0.51\ge0.5$, so cumulative-pmf thresholding hits at $t=2$.

**Plain summary.** Per-step hazard thresholding (Phase 3 BCE-style) halts at the first t with raw hazard q_t >= theta, falling back to T if none; its loop count is 1 plus the number of initial prefixes with all hazards below theta, nondecreasing in theta. It differs from cumulative-pmf thresholding: raw hazards need not define a pmf, and even plugged into one the rules can halt at different steps.

**Assumptions.**

- T >= 1; q_t in [0,1] are raw per-step hazards (e.g. sigmoid outputs), not required to form a pmf or satisfy q_T = 1; theta in (0,1]; fallback tau = T if max_t q_t < theta.
- Loop count counts loops 1..tau. This is the per-step hazard rule of the Phase 3 BCE arm, not Ponder cumulative-pmf thresholding.

**Proof.**

Let $k=\min\{t:q_t\ge\theta\}$ if nonempty, else $k=T$ (fallback); then $k=\tau^{\mathrm{haz}}_\theta(q)\in\{1,\dots,T\}$. For $t\le T-1$, "all $q_s<\theta$ for $s\le t$" holds iff no $s\le t$ reaches $\theta$, i.e. iff $k>t$ (in the fallback case $k=T$, it holds for all $t\le T-1$); the indicator sum is $k-1$, proving (i). If $0<\theta\le\theta'\le1$, any $q_t\ge\theta'$ also has $q_t\ge\theta$ (fallback only moves later), so $\tau^{\mathrm{haz}}_\theta\le\tau^{\mathrm{haz}}_{\theta'}$: (ii). For (iii), $\max_t q_t=0.3<0.5$ gives fallback $3$; with forced final halt $\lambda_3=1$, $p=(0.3,0.21,0.49)$, $F_1=0.3<0.5$, $F_2=0.51\ge0.5$, so $\tau_{1/2}^{\mathrm{cum}}=2\ne3$.

**What this does.** States the per-step hazard rule (Phase 3 BCE-style: first q_t>=theta, fallback T), its loop-count identity, theta-monotonicity, and non-equivalence with cumulative-pmf thresholding. **Does not imply** P3-HALT-THRESHOLD identities transfer to BCE hazards, or that raw sigmoid hazards are an implied pmf; calibration is empirical and implementation fallback/tie conventions must match.

**Machine verification.** Machine-checked in D08 on 780 rational raw-hazard vectors (T=1..4, entries in {1/10,3/10,1/2,7/10,9/10}) x 6 thresholds: loop-count identity with fallback T, theta-monotonicity, and the non-equivalence example (hazard fallback 3 vs cumulative-pmf 2). General/learned hazards are proof-only.

**Widget hint.** `hazard-threshold-vs-cumulative`

### P3-TARGET-STOP · Lemma — First hitting time and idealised target-stop halting

**Statement.**

Let $m\ge1$, $f:[m]\to[m]$, $s,y\in[m]$, $x_t=f^t(s)$. If $y$ is visited, let $K=\min\{t\ge0:x_t=y\}$. Then:
(i) $K$ is the unique first hitting time: $x_K=y$, $x_t\ne y$ for $t<K$, every visit time $\tau\ge K$, and any $\tau$ with $x_\tau=y$ and no earlier visit equals $K$;
(ii) $K\le\mu(s)+\lambda(s)-1\le m-1$ ($\mu,\lambda$ tail/cycle lengths of the orbit of $s$); equivalently a visited $y$ appears among $x_0,\dots,x_{m-1}$;
(iii) first-visit halting: (a) if $K=0$ ($s=y$) it terminates with **zero loops** (immediate termination; no positive-horizon halting law on $\{1,\dots,T\}$, $T\ge1$, describes this); (b) if $K\ge1$ it stops after exactly $K$ loops, uses the minimum number of loops among policies halting only when $x_\tau=y$, and outputs $y$. On horizon $K$ its boundary hazards are $\lambda_t=0$ for $1\le t<K$ and $\lambda_K=1$; for $K=1$ this is $(T=1,\lambda_1=1)$, allowed by P3-HALT-DIST (no $t<T$ entries), while only zero-hazard entries ($K>1$) lie outside P3-HALT-DIST's strict $0<\lambda_t<1$ assumption.

**Plain summary.** On a deterministic finite orbit, a visited target y has unique first hitting time K <= m-1; later visits are at or after K. K=0 (s=y) is immediate zero-loop termination, outside any positive-horizon halting law. For K>=1, first-visit halting outputs y with fewest target-visit loops; boundary hazards are 0 before K, 1 at K (K=1 is the allowed T=1,lambda_1=1 case; K>1 zeros lie outside strict positivity).

**Assumptions.**

- m >= 1; f is a deterministic self-map of [m]; s,y in [m]; f^0 = id; y is visited by the orbit of s.
- Target-stop observes x_t and halts at the first t with x_t = y. K=0 is separate zero-loop termination (no horizon-0 or lambda_0 in P3-HALT-DIST, T>=1). For K>=1, boundary hazards are 0 before K and 1 at K; K=1 is allowed by P3-HALT-DIST, K>1 has zeros outside strict 0<lambda_t<1.

**Proof.**

The nonempty set $H=\{t\ge0:x_t=y\}$ has least element $K$: $x_K=y$, no earlier $x_t=y$, every $\tau\in H$ has $\tau\ge K$, and $\tau\in H$ with no earlier visit equals $K$. By Phase 2 THM-FINITE-ORBIT, unique $\mu,\lambda\ge0$ ($\lambda\ge1$, $\mu+\lambda\le m$) give distinct $x_0,\dots,x_{\mu+\lambda-1}$ and $x_t=x_{\mu+((t-\mu)\bmod\lambda)}$ for $t\ge\mu$; every visited state is among this prefix (tail or cycle), so visited $y$ has $K\le\mu+\lambda-1\le m-1$.

If $K=0$, the start is the target, so first-visit halting stops before loop 1 (zero loops); P3-HALT-DIST has $T\ge1$ and support $\{1,\dots,T\}$, so cannot represent zero-loop termination. If $K\ge1$, any policy halting at $\tau\in H$ has $\tau\ge K$, with equality for first visit, and outputs $y$. Boundary hazards $0$ before $K$ and $1$ at $K$ give the point mass at $K$; $K=1$ is $T=1,\lambda_1=1$, permitted by P3-HALT-DIST, whereas $K>1$ has zeros violating its strict $0<\lambda_t<1$ for $t<T$.

**What this does.** Idealised target-stop benchmark: unique first hitting time K<=m-1 and minimum-loop first-visit halting; separates K=0 zero-loop termination from the K>=1 boundary-hazard law. **Does not imply** learned halting finds K; K=0 is outside P3-HALT-DIST's T>=1 domain, K>1 zeros are outside strict positivity, K=1 is the allowed edge case.

**Machine verification.** Machine-checked exhaustively in D07 (all 27 functions m=3, 256 m=4; every start/target): K<=mu+lambda-1<=m-1, x_K=y, no earlier hit, later visits>=K, uniqueness; K=0 (s=y) zero-loop convention; K=1 boundary hazard (T=1,lambda_1=1) satisfies P3-HALT-DIST; K>1 boundary zeros violate strict positivity. General m proof-only.

**Widget hint.** `target-stop-orbit`

`P3-HALT-DIST` supplies mixture/compute identities; the two threshold propositions are distinct rules and must not be conflated. `P3-TARGET-STOP` is the idealised oracle; calibration, validity and alignment of a learned halting head remain empirical.

## 2. KV caching

`P3-KV-EQUIV`: exact per-layer, per-head KV caching across autoregressive positions of an untied causal Transformer; it does not remove weight-shared loop passes.

### P3-KV-EQUIV · Theorem — Exact KV-cache equivalence for causal decoder-only Transformers

**Statement.**

Consider a causal decoder-only Transformer with $L\ge1$ layers, width $d$, $H$ heads of dimension $d_h=d/H$, deterministic absolute position encodings $\phi_i\in\mathbb{R}^d$ (e.g. sinusoidal) added to token embeddings, causal multi-head self-attention, and position-wise FFN/residual/LayerNorm, in evaluation mode (dropout off) with the same weights, causal mask and positions in both runs. For tokens $x_1,\dots,x_N$ ($N\le S_{\max}$), let $h_\ell^{(i)}$ be the position-$i$ hidden state after layer $\ell$ ($\ell=0$ embeddings, $\ell=L$ final). For head $r\in\{1,\dots,H\}$ let $q_{\ell,r}^{(i)},k_{\ell,r}^{(i)},v_{\ell,r}^{(i)}\in\mathbb{R}^{d_h}$ be its layer-$\ell$ query/key/value at position $i$. Causal head attention at position $i$ uses only $j\le i$:
$$o_{\ell,r}^{(i)}=\sum_{j=1}^{i}\operatorname{softmax}_{j}\!\Big(\big(\langle q_{\ell,r}^{(i)},k_{\ell,r}^{(j)}\rangle/\sqrt{d_h}\big)_{j=1}^{i}\Big)_{j}v_{\ell,r}^{(j)},$$
and heads are concatenated and projected, followed by the layer's residual/position-wise update:
$$o_\ell^{(i)}=W_\ell^{O}\operatorname{concat}_{r=1}^{H}\big(o_{\ell,r}^{(i)}\big),\qquad h_\ell^{(i)}=\operatorname{BlockUpdate}_\ell\big(h_{\ell-1}^{(i)},o_\ell^{(i)}\big).$$
Then: (i) (Causal locality) $h_\ell^{(i)}$ and every $q_{\ell,r}^{(i)},k_{\ell,r}^{(i)},v_{\ell,r}^{(i)},o_{\ell,r}^{(i)}$ depend only on $x_1,\dots,x_i$ and positions $\le i$, not later tokens; (ii) (Exact cache equivalence) for any $1\le P\le N$, prefill $x_1,\dots,x_P$ storing $(k_{\ell,r}^{(j)},v_{\ell,r}^{(j)})$ for all layers $\ell\le L$, heads $r\le H$, positions $j\le P$; for $n=P+1,\dots,N$ feed only token $x_n$ at absolute position $n$: at each layer $\ell$ and head $r$ compute $(q_{\ell,r}^{(n)},k_{\ell,r}^{(n)},v_{\ell,r}^{(n)})$, append $(k_{\ell,r}^{(n)},v_{\ell,r}^{(n)})$, and attend to cached entries $j\le n$. After each step $n$, logits at position $n$ and all cached keys/values equal a full no-cache forward over $x_1,\dots,x_n$ at position $n$ in real arithmetic, and up to floating-point rounding in finite precision (bitwise if operations and summation order coincide).

**Plain summary.** In an untied causal decoder-only Transformer with fixed absolute positions, hidden states and per-head queries/keys/values at position i depend only on tokens 1..i. Prefill plus per-layer, per-head K/V caching lets later tokens run at their absolute positions, matching full no-cache logits over the growing prefix (up to floating-point rounding). This concerns layers/heads and positions, not loop passes inside a weight-shared token.

**Assumptions.**

- Standard causal decoder-only Transformer with L distinct layers, H heads (d_h=d/H), fixed absolute position encodings phi_i (e.g. sinusoidal) added to token embeddings, same weights, mask and absolute positions in both runs, evaluation mode/no dropout.
- Exact softmax/attention and exact per-layer, per-head K/V cache (no quantisation, eviction, compression or approximate attention); unbatched sequence without padding/mask complications; head at the queried position.
- Caching is across autoregressive positions, layers and heads; weight-shared loop iterations within one token are not eliminated by this per-layer cache.

**Proof.**

Causal locality: induct on $\ell$. At $\ell=0$, $h_0^{(i)}=\mathrm{tok}(x_i)+\phi_i$ depends only on $x_i,i$. If $h_{\ell-1}^{(j)}$ ($j\le i$) depend only on $x_1,\dots,x_j$, all per-head projections $q_{\ell,r}^{(i)},k_{\ell,r}^{(i)},v_{\ell,r}^{(i)}$ do too; head attention at $i$ sums over $j\le i$, so each $o_{\ell,r}^{(i)}$ depends only on $x_1,\dots,x_i$; concatenation, output projection and position-wise update give $h_\ell^{(i)}$.

For (ii), induct on $n=P,\dots,N$ with the invariant: after prefix $n$, every cached $(k_{\ell,r}^{(j)},v_{\ell,r}^{(j)})$ equals the full-forward entry at that layer, head and position, and final hidden state/logits at position $n$ match. Base $n=P$: prefill is the same causal full forward and stores all per-head keys/values. Step $n-1\to n$: feed $x_n$ at position $n$. At $\ell=0$, $h_0^{(n)}=\mathrm{tok}(x_n)+\phi_n$ matches. If $h_{\ell-1}^{(n)}$ matches full-forward, then for every head $r$ the projections match; cached entries for $j<n$ match by the invariant, so appending position $n$ and attending per head over $j\le n$ with the same mask, scaling and softmax yields matching $o_{\ell,r}^{(n)}$, hence $o_\ell^{(n)}$ and $h_\ell^{(n)}$. Earlier entries are unchanged and, by causal locality, independent of $x_n$. Inducting over $\ell$ gives the invariant at step $n$; the head gives logits; induction over $n$ completes the proof.

**What this does.** Exact conditions for lossless per-layer, per-head KV caching in an untied causal Transformer with fixed absolute positions: prefill prompt, append tokens to caches; full and cached logits coincide up to rounding. **Does not imply** loop iterations are cached: weight-shared models still run R sequential block applications per token; cross-token loop caching needs per-loop K/V. Batched padding, compressed caches, approximate attention and non-fixed positions are out of scope.

**Machine verification.** Machine-checked numerically in D04 with a custom tiny untied NumPy causal Transformer (float64, L=3, d=8, 2 heads, d_ff=12, sinusoidal absolute positions, no biases/dropout, logits only, unbatched; not the repository PyTorch model): prefill+cached decoding matches full logits across 45 (seed,N,P) cases (max abs diff < 2e-15; tolerance 1e-10). General theorem proof-only.

**Widget hint.** `kv-cache-step-through`

## 3. Latent patching

`P3-PATCH`: idealised causal prediction for latent patching under Markov carry on all states in $Z$; deviations in a real Transformer are informative.

### P3-PATCH · Proposition — Idealised latent-patch prediction

**Statement.**

Let $\mathcal{Z}$ be the query hidden-state space, $\pi:\mathcal{Z}\to\mathcal{X}$ a decode map, and loops $u=t,\dots,T-1$ update the query state by $z_{u+1}=\Phi_u(z_u)$ with maps $\Phi_u:\mathcal{Z}\to\mathcal{Z}$. Suppose that for every loop $u\in\{t,\dots,T-1\}$ and **every** state $z\in\mathcal{Z}$ (including donor states and patched continuations, not only recipient-reachable states) a deterministic recipient transition $f_B:\mathcal{X}\to\mathcal{X}$ satisfies
$$\pi(\Phi_u(z))=f_B(\pi(z)).$$
If at loop $t$ the recipient query state is replaced by a donor state $z_t^D\in\mathcal{Z}$ with $\pi(z_t^D)=x_t^D$, and later loops run with the same environment/context and rule, then for $r=0,\dots,T-t$ the patched state $z_{t+r}^{\mathrm{patch}}\in\mathcal{Z}$ satisfies $\pi(z_{t+r}^{\mathrm{patch}})=f_B^{\,r}(x_t^D)$; in particular the final decoded state after $T-t$ further loops is $f_B^{\,T-t}(x_t^D)$.

**Plain summary.** If loop-t query hidden state is a sufficient statistic for the iterate, remaining loops on every state in domain Z implement a fixed transition f_B, and patching replaces that state by a donor state carrying x_t^D with no other donor memory needed, then T-t further loops produce f_B^{T-t}(x_t^D). A real Transformer recomputes prompt K/V and patches only the query vector, so empirical patching need not match.

**Assumptions.**

- Idealised carry: after loop t the query hidden state is a sufficient statistic for the iterate, and for all loops u>=t the remaining blocks implement the same deterministic f_B on the decoded iterate for EVERY state z in Z (donor and patched-reachable states included, not only recipient-reachable ones).
- No other hidden memory affects future loops: prompt/context K/V are recomputed identically after patching, loop embeddings/environment are shared, and history matters only through x_t^D; pi(z_t^D)=x_t^D with z_t^D in Z.
- Patching exactly replaces the query state at loop t; T >= t >= 0; f_B is deterministic.

**Proof.**

Induct on $r=0,\dots,T-t$. For $r=0$, patching sets $z_t^{\mathrm{patch}}=z_t^D\in\mathcal{Z}$, so $\pi(z_t^{\mathrm{patch}})=\pi(z_t^D)=x_t^D=f_B^0(x_t^D)$. If $\pi(z_{t+r}^{\mathrm{patch}})=f_B^r(x_t^D)$ with $r<T-t$, then $z_{t+r}^{\mathrm{patch}}\in\mathcal{Z}$ (reachable or not in the recipient run), and the transition assumption at loop $t+r\ge t$ gives
$$\pi(z_{t+r+1}^{\mathrm{patch}})=\pi\big(\Phi_{t+r}(z_{t+r}^{\mathrm{patch}})\big)=f_B\big(\pi(z_{t+r}^{\mathrm{patch}})\big)=f_B^{r+1}(x_t^D).$$
At $r=T-t$ this is the final decoded state.

**What this does.** Idealised causal prediction for latent patching: if loop-t query state carries the iterate and remaining loops act as a transition f_B on all states in Z, patching a donor state yields f_B^{T-t}(x_t^D). **Does not imply** real patching matches: real Transformers re-attend to prompt tokens, recompute K/V and patch only the query vector; extra hidden coordinates or context can affect the future.

**Machine verification.** Machine-checked in D05 on abstract maps: for every f_B on m=3, every donor state, and 0<=t<=T<=5, the patched carry equals f_B^(T-t)(x_t^D) (1620 cases); an extra-hidden-memory XOR counterexample shows the assumptions matter. D05 tests abstract iteration f^r(x_D) plus that counterexample, not actual hidden-state patch induction or empirical patching.

**Widget hint.** `latent-patch-orbit`

## 4. Clean table-disjoint evaluation

`P3-CLEAN-SPLIT`: universe counts and memorisation baseline for holding out whole pointer tables, with conditional-uniformity and $k=2$-only caveats.

### P3-CLEAN-SPLIT · Proposition — Clean table-disjoint evaluation and table-keyed memorisation

**Statement.**

Let $\mathcal{F}=\{f:[6]\to[6]\}$ with $|\mathcal{F}|=6^6=46{,}656$, and fix integer $K\ge1$. A query $(f,s,k)$ has $s\in\{0,\dots,5\}$, $k\in\{1,\dots,K\}$, target $f^k(s)$. Let $\mathcal{T}_{\mathrm{tr}},\mathcal{T}_{\mathrm{ev}}\subset\mathcal{F}$ be disjoint train/eval table pools of sizes $n_{\mathrm{tr}},n_{\mathrm{ev}}$. Then:
(i) the full universe has $6K$ query types per table and $6^7K=279{,}936\,K$ table-query pairs; ordered disjoint pool pairs number $\binom{46{,}656}{n_{\mathrm{tr}}}\binom{46{,}656-n_{\mathrm{tr}}}{n_{\mathrm{ev}}}=46{,}656!/(n_{\mathrm{tr}}!\,n_{\mathrm{ev}}!\,n_{\mathrm{rest}}!)$ with $n_{\mathrm{rest}}=46{,}656-n_{\mathrm{tr}}-n_{\mathrm{ev}}$, giving $6K\,n_{\mathrm{tr}}$ train and $6K\,n_{\mathrm{ev}}$ eval examples in the full grid; every eval table has $f\notin\mathcal{T}_{\mathrm{tr}}$. These are universe/product counts, not actual sampled dataset sizes (e.g. 12k train / 2k eval).
(ii) a **table-keyed memoriser** on $f\notin\mathcal{T}_{\mathrm{tr}}$ either abstains or outputs a guess $g(s,k)\in\{0,\dots,5\}$ depending only on $(s,k)$ and stored training data, not on $f$'s values. Its accuracy is $0$ on abstained queries and $\Pr(f^k(s)=g(s,k)\mid s,k)\le M(s,k):=\max_y\Pr(f^k(s)=y\mid s,k)$ on guessed queries. Since $0\le M(s,k)$, any policy that abstains on some queries and guesses on others has accuracy at most $M(s,k)$; always-abstaining has accuracy $0$, while an always-guess predictor has accuracy $\Pr(f^k(s)=g(s,k)\mid s,k)\le M(s,k)$, attaining $M(s,k)$ if it guesses an argmax label. If targets are uniform on $\{0,\dots,5\}$ conditional on $(s,k)$, then $M(s,k)=1/6$, so any such policy has accuracy at most $1/6$ (always-guess achieves $1/6$). This requires **conditional** label balance; overall balance does not imply it.
(iii) for uniform random tables and $k=2$ only, targets are not uniform: $\Pr(f^2(s)=s)=11/36$, $\Pr(f^2(s)=y)=5/36$ for each of the five $y\ne s$ (counts $14{,}256$ and $6{,}480$ of $46{,}656$). The actual Phase 3 clean split uses uniform tables and k-balanced horizons, NOT conditional label balance given $(s,k)$; hence $1/6$ must not be reported as exact chance for actual $k\ge2$ splits—use actual label marginals.

**Plain summary.** There are 46,656 tables, 6K query types per table and 279,936K universe pairs (product counts, not sampled 12k/2k dataset sizes). With disjoint train/eval tables, any table-keyed memoriser that abstains on some queries and guesses from start/horizon on others has accuracy at most the largest conditional label marginal M(s,k) (always-abstain scores 0; always-guess attains at most M(s,k), achieving 1/6 if targets are uniform conditional on (s,k), which overall balance does not imply). For k=2 only under uniform tables, self gets 11/36 and other 5/36; actual Phase 3 splits are uniform-table + k-balanced, not conditionally label-balanced, so 1/6 is not exact chance for actual k>=2 splits.

**Assumptions.**

- Table universe F=[6]^[6]; query (f,s,k), s in {0,...,5}, k in {1,...,K}, K>=1; target f^k(s). Train/eval pools are disjoint subsets of F; pool/query counts are universe formulas, independent of how many examples a run samples.
- For (ii), a table-keyed memoriser abstains or outputs g(s,k) independent of f on f not in T_tr; accuracy is 0 on abstained queries and <= M(s,k) = max_y Pr(f^k(s)=y|s,k) on guessed queries, so any abstain/guess mixture has accuracy <= M(s,k) (always-abstain 0; always-guess attains M(s,k) if guessing an argmax; equals 1/6 under conditional uniformity given (s,k)). No claim is made for k>=3 or actual Phase 3 splits beyond using actual label marginals.

**Proof.**

For (i), a table has six values in $\{0,\dots,5\}$, so $|\mathcal{F}|=6^6=46{,}656$; with $6$ starts and $K$ horizons there are $6K$ queries per table and $6^7K=279{,}936K$ pairs in the product universe. Choosing $n_{\mathrm{tr}}$ train then $n_{\mathrm{ev}}$ eval tables gives $\binom{46{,}656}{n_{\mathrm{tr}}}\binom{46{,}656-n_{\mathrm{tr}}}{n_{\mathrm{ev}}}=46{,}656!/(n_{\mathrm{tr}}!n_{\mathrm{ev}}!n_{\mathrm{rest}}!)$ ordered disjoint pool pairs; each table has $6K$ query types; disjointness gives $f\notin\mathcal{T}_{\mathrm{tr}}$ for $f\in\mathcal{T}_{\mathrm{ev}}$. Actual dataset sizes are sampled and may be much smaller.

For (ii), let $M(s,k)=\max_y\Pr(f^k(s)=y\mid s,k)$. An abstained query contributes accuracy $0\le M(s,k)$; a guessed query with guess $g(s,k)$ independent of $f$ is correct iff $f^k(s)=g(s,k)$, with probability $\Pr(f^k(s)=g(s,k)\mid s,k)\le M(s,k)$. Averaging over any pattern of abstentions and guesses gives accuracy at most $M(s,k)$: always-abstaining gives $0$, and an always-guess predictor gives $\Pr(f^k(s)=g(s,k)\mid s,k)$ (equal to $M(s,k)$ when $g(s,k)$ is an argmax label). Under conditional uniformity of targets given $(s,k)$, $M(s,k)=1/6$ for every guess, so any abstain/guess policy has accuracy at most $1/6$ and always-guess achieves $1/6$. For $k=1$ with uniform random $f$, $f(s)$ is uniform by symmetry. Marginal label balance over all $(s,k)$ need not make the conditional law uniform at each $(s,k)$.

For (iii), condition on $u=f(s)$ for $k=2$. For $f^2(s)=s$: $u=s$ gives $f(s)=s$ ($6^5$ tables); each of five $u\ne s$ gives $f(s)=u,f(u)=s$ ($6^4$ each); total $6^5+5\cdot6^4=11\cdot6^4=14{,}256$, probability $11/36$. For fixed $y\ne s$: $u=s$ is impossible; $u=y$ gives $f(s)=y,f(y)=y$, and each of four other $u\notin\{s,y\}$ gives $f(s)=u,f(u)=y$; five cases of $6^4$, total $5\cdot6^4=6{,}480$, probability $5/36$. No general-$k$ claim is made.

**What this does.** Universe counts and memorisation baseline: on unseen tables any table-keyed predictor that abstains on some queries and guesses from (s,k) on others has accuracy at most the largest conditional label marginal M(s,k) = max_y Pr(f^k(s)=y | s,k); always-abstain scores 0, always-guess attains at most M(s,k), and the bound is 1/6 only under conditional uniformity given (s,k). **Does not imply** disjointness prevents learning an algorithm, or that 1/6 is exact chance for actual Phase 3 splits: those are uniform-table + k-balanced, not conditionally label-balanced; only k=2 nonuniformity is proved, no k>=3 claim is made, structured pools can beat 1/6, and universe counts are not sampled dataset sizes.

**Machine verification.** Machine-checked in D06: exact 6^6=46,656, 6^7K=279,936K, binomial/trinomial pool counts for 6 toy splits (formula identities only, not subset enumeration), prompt counts; k=1 marginal 6^5 per label; k=2 counts 11*6^4=14,256 and 5*6^4=6,480 summing to 6^6; brute force for all functions on m=2,3 over all (s,y) (not m=6). No claim is checked for k>=3, actual sampled sizes or learned models.

**Widget hint.** `clean-split-counters`

## 5. Proved, checked and empirical

**Machine-checked** (`check_phase3_theory.py`, `D01`–`D08`): full normalized JSON/THEORY field consistency (plus basic even-count `$$` check); 40 rational halting sequences incl. shared/independent mixture formulas; cumulative-pmf threshold identities; per-step hazard-threshold identities and non-equivalence example; hard-vs-mixture examples, exact LP monotonicity/concavity; tiny custom NumPy untied Transformer cached-vs-full logits; finite-map patch iteration + XOR counterexample; clean-split arithmetic, $k=1,2$ marginals, small-$m$ brute force; exhaustive first-hitting and boundary checks on $m=3,4$. Details in `CHECK_RESULTS_PHASE3.md`.

**Proof-only:** general $T$, real hazards/losses/output spaces, empirical Ponder objective, LP monotonicity beyond finite grids; `P3-KV-EQUIV` for arbitrary untied architectures; `P3-PATCH` for real patching; `P3-CLEAN-SPLIT` for general pools, $k\ge3$, actual sampled sizes and learned models; `P3-TARGET-STOP` for general $m$ and non-exact targets.

**Word-carefully.** Ponder cumulative-pmf thresholding and BCE per-step hazard thresholding are different rules with different identities; neither accuracy nor loop counts are universally ordered, and the LP monotonicity is a stylised objective, not the empirical Ponder loss. KV caching is exact for untied layers/heads/positions but not loop passes. Latent patching is an idealised benchmark (real Transformers recompute prompt K/V and patch only the query vector). Clean table-disjointness removes table recall, not the need for a general algorithm; 1/6 requires conditional label uniformity (not overall balance), actual Phase 3 splits are uniform-table + k-balanced with only k=2 nonuniformity proved here, and universe product counts (279,936K) are not sampled dataset sizes (12k/2k). Target-stop $K=0$ is zero-loop termination; $K=1$ is the allowed $T=1,\lambda_1=1$ edge case.
