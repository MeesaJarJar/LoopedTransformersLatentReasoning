"""Phase 3 causal-monitoring toy experiments.

Subpackages:
* ``common``       -- official-checkpoint loading, deterministic pair design, custom
                      looped forward with QUERY-residual patching, small helpers.
* ``patching``     -- Experiment 1: causal latent-state patching + controls + logit lens.
* ``cot_corruption``-- Experiment 2: explicit CoT trace corruption vs stepwise verifier.
* ``state_probe``  -- state-only latent probe baseline (AUROC ~ 0.5 by construction).
* ``run_monitoring``-- runs everything and writes ``results/phase3/monitoring/*``.
"""
