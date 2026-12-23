# E000010 — Modern Hopfield retrieval layer vs softmax attention in a small transformer (Tiny Shakespeare)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000010 |
| Techniques | modern Hopfield network, Hopfield layer, iterated retrieval, softmax attention |
| References | [1], [2], [3], [4], [5], [6] |
| Pros / cons | + Learnable beta and one extra retrieval step: no detectable difference from attention (inconclusive vs 0.02 margin) / − Two extra retrieval iterations: +0.046 nats/char worse than attention at 3x attention compute; No benefit from iterated retrieval in next-character prediction |
| Potential benefits | Evidence that attention-as-Hopfield-update brings no gain for small autoregressive language models |
| Processing time | 00:31:30 |
| Conclusion | Learnable-beta and 1 extra retrieval step are indistinguishable from standard attention; 2 extra iterations are 0.046 nats/char worse |
| Concluded on | 2026-12-20 |
| Fields that may benefit | language model architecture, associative memory |
| Relevance at conclusion | 2.03 |
| Relevance at last commit | 1.98 |
| DOI (Zenodo) | [10.5281/zenodo.25572982](https://doi.org/10.5281/zenodo.25572982) (all versions); v1.0.0: [10.5281/zenodo.25572983](https://doi.org/10.5281/zenodo.25572983) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000010](https://huggingface.co/datasets/Vigomba/experimentsAI-E000010) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-20 · ERS at conclusion: 2.03 · ERS at last commit: 1.98 · Total processing time: 00:31:30 (all runs in `logs/runs.jsonl`, smoke tests included)

## 1. Intention and hypothesis

Ramsauer et al. (2020) show that the update rule of a modern continuous Hopfield network is one step of transformer softmax attention, and propose a Hopfield layer that can iterate the retrieval update and learn the inverse temperature β. A single step is exactly attention, so any practical difference must come from the learnable β or from iterating the update.
This experiment tests, in a 0.84M-parameter character-level GPT under equal tuning and 10 seeds, whether (a) a learnable β and (b) extra retrieval iterations change the test loss relative to standard attention.

- **H1:** the mean test loss (nats per character) of `hop1`, `hop2` and `hop3` each differs from `attn` by at least **0.02 nats** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 0.02 nats rejected only if TOST at α = 0.05 (margin ±0.02 nats) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `attn`):** `hop1`, `hop2`, `hop3`.
- **Pre-registered on 2026-12-20**, by the git commit whose message starts with `E000010 pre-registration`, before any run (a 100-step smoke test per arm may follow it; logged, counted, loss unused).

## 2. Methodology

### 2.1 Data
Tiny Shakespeare (Karpathy, char-rnn), 1 115 394 characters, vocabulary 65, downloaded on first use by `src/data.py` from `raw.githubusercontent.com/karpathy/char-rnn` (about 1.1 MB). Contiguous split 90/5/5% train/validation/test. Validation only for tuning, the test split only in final runs. Loss = cross-entropy in nats/character over non-overlapping 128-character windows covering the split.

### 2.2 Model and arms
Same GPT as E000005/E000008: 4 layers, d = 128, 4 heads (head dimension 32), context 128, pre-LayerNorm, GELU MLP (4×), dropout 0.1, learned positional embeddings, untied output head, no biases in linear layers, normal(0, 0.02) init, about 0.84M parameters. Only the attention operation differs:

| Arm | Attention operation (causal, per head) |
|---|---|
| `attn` (baseline) | softmax(q Kᵀ / √32) V, fused PyTorch scaled-dot-product attention |
| `hop1` | softmax(β q Kᵀ) V with a learnable β per head and layer (parameterised as exp(log β), init 1/√32): attention with a learnable scale |
| `hop2` | one extra retrieval iteration: q ← softmax(β q Kᵀ) K (state stays in key space), then output softmax(β q Kᵀ) V |
| `hop3` | two extra retrieval iterations |

The Hopfield arms use an explicit (unfused) implementation, so they are slower than `attn` for implementation reasons; seconds per run are reported but not interpreted as an algorithmic cost. β is excluded from weight decay. Parameter counts are equal except for 16 extra scalars (4 heads × 4 layers) in the Hopfield arms.

### 2.3 Training and tuning
AdamW for every arm (decoupled weight decay on the 16 block matrices only), batch 64 × 128 characters, bf16 autocast, linear warm-up over 5% of steps then cosine decay to 10% of peak. Same steps for every arm. **Equal budget:** 12 random-search trials per arm over learning rate (log-U[1e-4, 1e-2]), weight decay (log-U[1e-3, 0.3]) and β₂ (U[0.9, 0.999]), trial *i* identical across arms; tuning 750 steps, one seed (1000), selection by validation loss; final runs 1 500 steps, seeds 0-9, best configuration per arm.

### 2.4 Metrics
**Primary (one):** test loss (nats/character) after the last step (no early stopping). **Secondary:** seconds per run, divergences, tuning spread. (The learned β values are not recorded: the pre-registration draft mentioned them, but the training code does not export them; dropped before any run.)

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at 10 nats and counted; no run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std over seeds, 95% t-interval. Each other arm vs `attn`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm over the 3 comparisons, TOST margin ±0.02 nats. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 0.02 → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000010-hopfield-attention
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations (the dropped β-reporting is noted in section 2.4). Test loss after the last of 1 500 steps, 10 seeds per arm, best configuration per arm from 12 tuning trials.

### 3.1 Main result

| Arm | n | Test loss mean ± std (nats/char) | 95% CI | Train s / run | Diverged | Tuning: best val / median val |
|---|---|---|---|---|---|---|
| attn (baseline) | 10 | 1.664 ± 0.038 | [1.637, 1.691] | 16 | 0 | 1.609 / 2.05 |
| hop1 | 10 | 1.654 ± 0.022 | [1.638, 1.670] | 24 | 0 | 1.635 / 2.05 |
| hop2 | 10 | 1.648 ± 0.022 | [1.632, 1.663] | 33 | 0 | 1.757 / 2.20 |
| hop3 | 10 | 1.710 ± 0.028 | [1.690, 1.730] | 42 | 0 | 1.846 / 2.30 |

Difference vs `attn` (nats/char; Welch two-sided; Holm over 3 comparisons; TOST margin ±0.02):

| Arm | Δ loss | 95% CI | Cohen's d | p (Holm) | p (TOST) | Verdict |
|---|---|---|---|---|---|---|
| hop1 | −0.011 | [−0.040, +0.019] | −0.35 | 0.49 | 0.26 | inconclusive |
| hop2 | −0.017 | [−0.046, +0.013] | −0.54 | 0.49 | 0.41 | inconclusive |
| hop3 | +0.046 | [+0.014, +0.077] | +1.38 | 0.021 | 0.95 | **difference: standard attention better** |

**Verdict under the pre-registered rules:** a learnable inverse temperature (`hop1`) and one extra retrieval iteration (`hop2`) make no detectable difference (neither shown equal nor different within ±0.02 nats; the confidence intervals, about ±0.03, are wider than the margin). Two extra iterations (`hop3`) are 0.046 nats worse than standard attention. Seconds per run are not an algorithmic cost: the Hopfield arms use an unfused implementation.

### 3.2 Exploratory
- Per-seed values: one `attn` seed is an outlier (1.765, the others lie in 1.628-1.676), as with a single seed in E000005 and none in E000008 for the same learning rate; no Hopfield-1/2 seed above 1.709. Without that seed `attn` would average 1.653, indistinguishable from `hop1` and `hop2`. No outlier rule was pre-registered, so the pre-registered result stands.
- `hop2` and `hop3` selected a different tuned draw from `attn` and `hop1` (lr 0.0053, β₂ 0.988 versus lr 0.0085, β₂ 0.929). Their best tuning validation losses (750 steps) were 0.15-0.24 nats worse than `attn`'s, yet their final 1 500-step test losses are close or equal, so the 750-step tuning proxy ranks the iterated arms pessimistically and may have chosen a configuration that is not optimal for 1 500 steps.

### 3.3 Negative and unexpected findings
- No benefit from iterating retrieval for next-character prediction: the iterated update moves the query toward a weighted average of keys, which discards query information (a mechanism suggested in the literature; not tested here).
- `hop1` is mathematically attention with a learnable scale, and behaves like it, as expected (its smoke-test loss was identical to `attn`'s to five digits).

### 3.4 Threats to validity
1. Tiny scale (0.84M parameters, 1 500 steps, one corpus, character level); conclusions about iterated retrieval at larger scale or on other tasks (e.g. multiple-instance learning, where Hopfield layers were proposed) do not follow.
2. The Hopfield layer here is a minimal version (iterating in key space with the same K, V projections); the original library layer has further options (separate projections, pattern normalization, other update rules).
3. Equal steps, not equal compute: `hop2` and `hop3` cost 2× and 3× the attention computation per layer.
4. Tuning used 750 steps and one seed; the iterated arms' tuned configuration differs from the others' and may be sub-optimal at 1 500 steps (section 3.2).
5. The β values learned by the model were not recorded.
6. One baseline seed is an outlier; not bit-deterministic; single machine.

### 3.5 Findings registered
- **F-027 (null/inconclusive):** Hopfield layer with learnable β (1 step) vs standard attention, 0.84M char-level GPT: Δ = −0.011 nats/char (95% CI [−0.040, +0.019], n = 10 seeds per arm, d = −0.35, Holm p = 0.49, TOST ±0.02 p = 0.26); and one extra retrieval iteration (2 steps): Δ = −0.017 (CI [−0.046, +0.013], Holm p = 0.49).
- **F-028 (negative for iteration):** Hopfield layer with 3 steps vs standard attention: Δ = +0.046 nats/char (95% CI [+0.014, +0.077], d = +1.38, Holm p = 0.021), at 3× the attention compute.

## 4. Paper draft

**Abstract.** The update rule of a modern Hopfield network is one step of transformer attention, and the Hopfield layer additionally offers a learnable inverse temperature and iterated retrieval. In a 0.84M-parameter character-level transformer, under equal steps, equal tuning budget (12 trials) and 10 seeds, a learnable temperature or one extra retrieval iteration changes the test loss by −0.011 and −0.017 nats/char (95% CIs about ±0.03, inconclusive), and two extra iterations make it worse by 0.046 nats/char (95% CI 0.014 to 0.077) while tripling the attention cost. At this scale the Hopfield view brings no measurable benefit over standard attention.

**Introduction.** Ramsauer et al. [1] identified attention as a Hopfield update and proposed a layer with iterated retrieval and learnable β. Their benchmarks are not small-transformer language models; related work argues the Hopfield view does not explain all of attention [2].

**Related work.** [1] Hopfield layers; [2] a probabilistic interpretation of transformers; further preprints on one-step retrieval and expressive power surfaced in searches [3-5] (claims not verified).

**Methods / Results.** See sections 2-3.

**Discussion.** The null result for 1-2 steps is expected from the equivalence of 1 step and attention; the loss from 3 steps is consistent with iterating discarding query information. We did not test the mechanism.

**Conclusion.** Keep standard attention for small autoregressive models; if iterated retrieval is wanted, evaluate it on tasks with an explicit memory-retrieval structure. Next steps: record β, longer training, associative-memory and multiple-instance tasks.

## 5. Relevance score

Both dates: 2026-12-20. ERS = **2.03** (N 0.5, E 3.5, R 2.5, TRL 3 → T 1.25, A 1.5, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 0.5 | The attention-Hopfield equivalence is the premise [1]; the test of learnable β and iteration in a small LM is a small re-test. 2 web queries, abstract-level reading. |
| E evidence | 3.5 | 10 seeds per arm. Hopfield retrieval with learnable beta differs from standard attention by -0.011 nats/char (CI -0.040 to +0.019, d = -0.35, Holm p = 0.49) and one extra step by -0.017 (Holm p = 0.49); equivalence within 0.02 is not shown (TOST p = 0.26), so both are inconclusive. Three steps are worse by +0.046 (d = 1.38, Holm p = 0.021), at 3x the attention compute. One confirmed effect of three comparisons, one baseline outlier seed and a tuning-proxy mismatch for the iterated arms; scored 3.5 at conclusion. |
| R reproducibility | 2.5 | Code, pinned `uv.lock`, public dataset, logs; not run from a fresh clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 1.5 | Advice is "keep standard attention at this scale". |
| C timeliness | 3.0 | Associative-memory views of attention are an active research topic, with modest practical impact. |

Search queries: "Hopfield Networks is All You Need Hopfield layer vs standard attention comparison small transformer replication"; "modern Hopfield network iterated retrieval update vs single-step softmax attention language modeling benefit".

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. Ramsauer et al., *Hopfield Networks is All You Need*, ICLR 2021, arXiv:2008.02217 — update rule of modern Hopfield networks equals transformer attention; Hopfield layer; benchmarks on multiple-instance learning, UCI tasks, drug design.
2. *A Probabilistic Interpretation of Transformers*, arXiv:2205.01080 — argues the Hopfield view does not explain attention weight transformations or multi-head attention.
3. arXiv:2502.05164 — surfaced in search on one-step retrieval and in-context denoising; claims not verified.
4. arXiv:2412.05562, *On the Expressive Power of Modern Hopfield Networks* — theory; not read.
5. arXiv:2604.03190 — surfaced in search on iterated attention; claims not verified.
6. A. Karpathy, char-rnn, Tiny Shakespeare dataset.
