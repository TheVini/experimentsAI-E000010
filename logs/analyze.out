| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| attn | 10 | 1.66 ± 0.04 | [1.64, 1.69] | 16 | 0 | 1.61 / 2.05 |
| hop1 | 10 | 1.65 ± 0.02 | [1.64, 1.67] | 24 | 0 | 1.63 / 2.05 |
| hop2 | 10 | 1.65 ± 0.02 | [1.63, 1.66] | 33 | 0 | 1.76 / 2.20 |
| hop3 | 10 | 1.71 ± 0.03 | [1.69, 1.73] | 42 | 0 | 1.85 / 2.30 |

Difference vs `attn` (nats per character; Welch; Holm over 3 comparisons; TOST margin ±0.02 nats)

| Arm | Δ loss (nats) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| hop1 | -0.01 | [-0.04, +0.02] | -0.35 | 0.4512 | 0.4889 | 0.2576 | no |
| hop2 | -0.02 | [-0.05, +0.01] | -0.54 | 0.2445 | 0.4889 | 0.4075 | no |
| hop3 | +0.05 | [+0.01, +0.08] | +1.38 | 0.0069 | 0.0207 | 0.9494 | no |
