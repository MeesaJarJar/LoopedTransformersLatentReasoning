# Phase 3 Implicit-Depth Pilot Summary — Target-Stop Pointer Chasing

- Seed: `20261226`; train `6000` examples, held-out IID eval `2000` examples.
- Data: m=6, table-disjoint pools (train 37325 / eval 9331 of 46,656); prompt len 13; no k/STEP in prompt; COUNT tokens 1..5.
- **Feasibility deviation:** Requested K in {1..8} with g not in {s, f(s), ..., f^{K-1}(s)} is impossible for m=6 when K >= 6: K+1 distinct orbit states are required but only 6 values exist. We use the maximal feasible balanced range K in {1..5} and COUNT_1..COUNT_5; no unseen count tokens are used.
- Device: `cpu` (CUDA free memory 4.78 GiB < threshold 8.00 GiB; using CPU)
- Model: d_model=64, 4 heads, d_ff=128, dropout=0, fixed sinusoidal positional + loop/readout encodings (`loop_enc_scale=0.1`), T_max=12, lr=0.002, batch=128, epochs=40.

## 1. Headline metrics (held-out IID eval)

| Condition | Kind | β | Params | Train s | Acc | Hard-halt acc | Mixture acc | Halt exact | Early (<K) | Late (>K) | MAE t*−K | Mean t* | Halt entropy (nats) | Expected t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_halt_b0 | looped_halt | 0 | 41,542 | 72.3 | 28.1% | 28.1% | 28.2% | 20.1% | 79.8% | 0.1% | 1.99 | 1.02 | 0.858 | 1.46 |
| looped_halt_b0.02 | looped_halt | 0.02 | 41,542 | 79.3 | 29.5% | 29.5% | 29.5% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 | 0.031 | 1.01 |
| looped_halt_b0.05 | looped_halt | 0.05 | 41,542 | 71.6 | 27.7% | 27.7% | 27.7% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 | 0.008 | 1.00 |
| looped_halt_b0.1 | looped_halt | 0.1 | 41,542 | 67.9 | 27.4% | 27.4% | 27.4% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 | 0.009 | 1.00 |
| looped_halt_bce | looped_halt_bce | — | 41,542 | 70.8 | 21.9% | 21.9% | — | 0.0% | 0.0% | 100.0% | 9.00 | 12.00 | — | — |
| oracleK | oracleK | — | 41,542 | 23.6 | 100.0% | — | — | — | — | — | — | — | — | — |
| fixed12 | fixed12 | — | 41,542 | 59.0 | 20.0% | — | — | — | — | — | — | — | — | — |

Chance accuracy = 20.0% (5 balanced count classes).

Halting objective is a **simplified PonderNet-style** mixture CE + β·E[t] scheme (λ_T=1, zero-bias hazard head, no per-loop reconstruction loss/KL prior; not canonical PonderNet). The listed Halt exact/Early/Late rates classify the hard halts (which are overwhelmingly at t*=1: 98.45% for β=0, 100% for β≥0.02; per-example arrays in `conditions/*_per_example.npz`). `oracleK` is time-feature confounded (harness/readout sanity check, not a pointer-chasing upper bound).

## 2. Accuracy by K (held-out IID eval)

| Condition | K=1 | K=2 | K=3 | K=4 | K=5 |
|---|---:|---:|---:|---:|---:|
| looped_halt_b0 | 52.5% | 0.0% | 18.2% | 0.0% | 69.5% |
| looped_halt_b0.02 | 46.8% | 5.8% | 2.0% | 0.8% | 92.5% |
| looped_halt_b0.05 | 54.0% | 0.0% | 0.0% | 3.0% | 81.5% |
| looped_halt_b0.1 | 44.8% | 0.0% | 6.5% | 4.2% | 81.5% |
| looped_halt_bce | 0.0% | 0.0% | 0.0% | 20.8% | 89.0% |
| oracleK | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| fixed12 | 0.0% | 100.0% | 0.0% | 0.0% | 0.0% |

## 3. Learned-halting diagnostics

### 3a. Simplified PonderNet-style hard-halt threshold sensitivity (t* = first t with cumulative halt mass ≥ threshold)

| Condition | β | Threshold | Acc | Halt exact | Early | Late | MAE | Mean t* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_halt_b0 | 0 | 0.3 | 28.1% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0 | 0 | 0.5 | 28.1% | 20.1% | 79.8% | 0.1% | 1.99 | 1.02 |
| looped_halt_b0 | 0 | 0.7 | 29.0% | 21.1% | 73.3% | 5.7% | 1.69 | 1.43 |
| looped_halt_b0.02 | 0.02 | 0.3 | 29.5% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.02 | 0.02 | 0.5 | 29.5% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.02 | 0.02 | 0.7 | 29.5% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.05 | 0.05 | 0.3 | 27.7% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.05 | 0.05 | 0.5 | 27.7% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.05 | 0.05 | 0.7 | 27.7% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.1 | 0.1 | 0.3 | 27.4% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.1 | 0.1 | 0.5 | 27.4% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |
| looped_halt_b0.1 | 0.1 | 0.7 | 27.4% | 20.0% | 80.0% | 0.0% | 2.00 | 1.00 |

### 3b. Simplified PonderNet-style halt timing by K (threshold 0.5): mean t* / exact / early / late / MAE

| Condition | β | K=1 | K=2 | K=3 | K=4 | K=5 |
|---|---:|---|---|---|---|---|
| looped_halt_b0 | 0 | t*=1.01; ex=99%; E=0%; L=1%; MAE=0.01 | t*=1.01; ex=1%; E=99%; L=0%; MAE=0.99 | t*=1.01; ex=0%; E=100%; L=0%; MAE=1.99 | t*=1.02; ex=0%; E=100%; L=0%; MAE=2.98 | t*=1.03; ex=0%; E=100%; L=0%; MAE=3.97 |
| looped_halt_b0.02 | 0.02 | t*=1.00; ex=100%; E=0%; L=0%; MAE=0.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=1.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=2.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=3.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=4.00 |
| looped_halt_b0.05 | 0.05 | t*=1.00; ex=100%; E=0%; L=0%; MAE=0.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=1.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=2.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=3.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=4.00 |
| looped_halt_b0.1 | 0.1 | t*=1.00; ex=100%; E=0%; L=0%; MAE=0.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=1.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=2.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=3.00 | t*=1.00; ex=0%; E=100%; L=0%; MAE=4.00 |

### 3c. Supervised-halting BCE variant (hazard fires at t=K; threshold 0.5)

| Condition | Acc | Halt exact | Early | Late | MAE | Mean t* | Mean λ at K | Mean λ non-K | Hazard entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_halt_bce | 21.9% | 0.0% | 0.0% | 100.0% | 9.00 | 12.00 | 0.228 | 0.072 | 0.202 |

## 4. Training and inference cost

| Condition | Train s | Eval s | Final train loss | Mean loops (realized) | Block FLOPs/loop | Mean hard block FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| looped_halt_b0 | 72.3 | 0.1 | 1.5222 | 1.02 | 895,232 | 9.091e+05 |
| looped_halt_b0.02 | 79.3 | 0.1 | 1.5277 | 1.00 | 895,232 | 8.952e+05 |
| looped_halt_b0.05 | 71.6 | 0.1 | 1.5838 | 1.00 | 895,232 | 8.952e+05 |
| looped_halt_b0.1 | 67.9 | 0.1 | 1.6237 | 1.00 | 895,232 | 8.952e+05 |
| looped_halt_bce | 70.8 | 0.1 | 0.1987 | 12.00 | 895,232 | 1.074e+07 |
| oracleK | 23.6 | 0.0 | 0.0000 | 3.00 | 895,232 | 2.686e+06 |
| fixed12 | 59.0 | 0.1 | 1.6094 | 12.00 | 895,232 | 1.074e+07 |

Total recorded wall time: 446.0 s = 7.43 min.

