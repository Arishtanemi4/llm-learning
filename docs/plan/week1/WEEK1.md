# Week 1 Plan — From Zero to a Verified, Trained SLM (Local RTX 4050)

> **1-Month North Star:** Build a GPT-2-class (124M parameter) decoder-only LLM **from scratch** in PyTorch — tokenizer, architecture, training engine, data pipeline, evals, post-training (SFT/LoRA), and KV-cached inference — engineered to the standard of a frontier AI lab research engineer.

---

## 1. Where Week 1 Fits (4-Week Arc)

| Week | Focus | Compute | Key Deliverable |
|---|---|---|---|
| **Week 1 (This Doc)** | Foundations, BPE tokenizer from scratch, Causal Attention, Pre-LN GPT, training loop & ablations on TinyShakespeare | **Local RTX 4050 (6 GB)** | Tested `baby-gpt` (~10M params) + custom BPE + ablation table + profiler baseline |
| **Week 2** | Frontier Architecture & Systems Speed (RoPE, RMSNorm, SwiGLU, FlashAttention/SDPA, `torch.compile`, FLOPs & MFU math) | **Local RTX 4050 (6 GB)** | Modernized GPT + throughput/MFU benchmark table + architecture ablations |
| **Week 3** | Data Pipeline & Full GPT-2 (124M) Pretraining (FineWeb-Edu subset, `np.memmap`, resumable distributed-ready loop, evals: HellaSwag/LAMBADA/val PPL) | **Local dry-run → Google Colab (L4/A100)** | Pretrained 124M GPT-2 checkpoint with reproducible loss curve & eval report |
| **Week 4** | Post-training (SFT + LoRA, optional DPO), KV-cached inference engine, calibrated eval harness & engineering writeup | **Local RTX 4050 + Colab if needed** | Chat/instruction-tuned SLM + fast inference CLI + benchmarked GitHub portfolio repo |

### Resume & Frontier-Lab Gaps Closed by This Project
Based on `exp/GAPS.md`, this 4-week build directly targets:
- **A2 (Deep learning internals):** PyTorch training loops, gradients, loss math, attention, tokenization, autoregressive generation from scratch.
- **A3 (Training & data pipelines):** Clean dataset preparation, custom tokenization, binary sharding, repeatable config-driven training runs.
- **A12 (Performance engineering):** Mixed precision (`bf16`), gradient accumulation, peak VRAM math, CUDA timing/profiling, FLOPs & MFU analysis.
- **S1 (Evaluation rigour):** Deterministic baselines, unit-tested math invariants, controlled single-variable ablations, held-out perplexity.
- **A1 (Post-training, Weeks 3–4):** SFT / LoRA / comparison against base model.

---

## 2. Your Measured Hardware & Compute Budget

| Resource | Measured Value | Engineering Implication |
|---|---|---|
| **GPU** | **NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM, 60W, CUDA 12.3 driver 546.18)** | Ada Lovelace → **native `bfloat16`**, TF32, Tensor Cores, PyTorch SDPA/FlashAttention. Plenty for SLMs up to ~30M params locally and 124M forward/backward smoke tests with gradient accumulation. |
| **CPU** | **Intel, 12 logical cores** | Good for Python tokenizer training and data preprocessing. On Windows PyTorch, keep `num_workers=0` in quick loops to avoid spawn overhead. |
| **RAM** | **15.7 GB total (~5.5 GB currently free)** | Close heavy browser tabs/apps during runs. Always stream/memory-map tokenized datasets (`np.memmap`) instead of loading raw datasets into RAM. |
| **Disk** | **`E:\` has 19.8 GB free** (`C:\` has 74.6 GB free) | **Critical constraint:** Do NOT download multi-GB corpora into `E:\` casually. TinyShakespeare is ~1 MB. Keep Week 1–2 assets under 1 GB total; stream/clean up shards in Week 3. |
| **Python / Env** | **Conda at `E:\software\conda` (`llm` env, Python 3.12)** | Isolated `llm` conda environment with `environment.yaml` and `requirements.txt` kept in sync (top-level deps only). Uses PyTorch **`cu121`** wheel to match your CUDA 12.3 driver (`546.18`). |

### Local vs. Google Colab Decision Rule
- **Run LOCALLY (RTX 4050, free, instant feedback):** All code development, unit tests, BPE tokenizer, TinyShakespeare runs, single-batch overfit checks, profiling, and controlled small-model ablations (≤30M params).
- **Run on GOOGLE COLAB (Week 3+ only):** Multi-hour training runs (e.g., GPT-2 124M on hundreds of millions to billions of tokens). **Rule:** Never burn Colab GPU minutes debugging code that hasn't passed unit tests and a 50-step smoke test locally.

---

## 3. Daily Commitment & Structure (3–4 hrs/day × 7 days ≈ 24 hrs)

Every session follows a frontier-engineer loop:
1. **Math/Concept (30–45 min):** Derive shapes, variance, FLOPs, or bytes on paper *before* writing code.
2. **Build from Scratch (90–120 min):** Clean, typed PyTorch/Python. Annotate tensor shapes like `(B, T, C)` on key lines.
3. **Verify & Instrument (45–60 min):** Write a test that *fails* if the math is wrong (causality, gradients, round-trip, overfitting). Log numbers to a table.
4. **Log Notes (15 min):** Record what broke, why, and the fix in `docs/week1_notes.md`.

---

## 4. Day-by-Day Plan

### Day 1 — Environment, Repo Scaffold & Bigram Baseline (3–3.5 hrs)
**Goal:** Working CUDA PyTorch environment, clean project layout, and a verified floor baseline on TinyShakespeare.

- **Tasks:**
  1. Activate the `llm` conda environment (`conda activate llm`, created from [environment.yaml](file:///E:/dev/learn/llm/environment.yaml) and [requirements.txt](file:///E:/dev/learn/llm/requirements.txt)) and verify:
     - `torch.cuda.is_available() == True`
     - GPU name shows `RTX 4050`
     - `torch.cuda.is_bf16_supported() == True`
  2. Set up the repo structure:
     ```text
     src/llm/          # tokenizer.py, model.py, train.py, sample.py, config.py
     tests/            # test_tokenizer.py, test_attention.py, test_model.py
     configs/          # YAML/dataclass run configs
     data/             # gitignored datasets (tinyshakespeare/input.txt ~1.1 MB)
     runs/             # gitignored checkpoints + metrics JSONL
     docs/plan/        # weekly plans
     docs/week1_notes.md
     ```
  3. Download TinyShakespeare (`input.txt`, ~1.1 MB, ~300k words, 65 unique chars).
  4. Build a **Bigram Language Model** (`nn.Embedding(vocab_size, vocab_size)`) with a clean train/val split (90/10, no shuffling across boundary).
  5. **Sanity Check:** Before step 0, verify initial loss ≈ `ln(65) = 4.174`. Train it and record baseline val loss (~2.48 expected).
  6. Generate 300 chars from the bigram model so you can *see* the baseline jump later.
- **Done when:** `pytest` runs, CUDA smoke test passes, bigram baseline val loss & sample are recorded in `docs/week1_notes.md`.

---

### Day 2 — BPE Tokenizer from Scratch (3.5–4 hrs)
**Goal:** Understand tokenization deeply enough to build GPT-2/GPT-4-style Byte Pair Encoding without calling `tiktoken` or Hugging Face.

- **Concept First:** Why character-level wastes context length, why word-level explodes vocab/OOV, and how byte-level BPE fixes both. Write out the merge algorithm complexity.
- **Tasks:**
  1. Implement `BasicTokenizer` (`src/llm/tokenizer.py`):
     - `train(text, vocab_size)`: count adjacent byte pairs, merge most frequent, repeat `vocab_size - 256` times.
     - `encode(text) -> list[int]`: apply merges in **exact training order** (lowest merge index first, *not* frequency in the input string!).
     - `decode(ids) -> str`: concat byte chunks, decode UTF-8 with `errors="replace"`.
     - `save(path)` / `load(path)`: human-readable or JSON vocab + merges.
  2. Upgrade to `RegexTokenizer` using the GPT-2 pre-tokenization regex pattern so merges don't cross word/punctuation boundaries (e.g., `"dog."`, `"dog!"`, `"dog?"` shouldn't burn vocab slots).
  3. Add support for special token registration (e.g., `<|endoftext|>`).
  4. Train a small BPE vocab (e.g., `vocab_size=1024` or `4096`) on TinyShakespeare.
  5. **Benchmark:** Compare compression ratio (`chars / token`) and sequence length against `tiktoken` (`gpt2`) on the same text. *(Don't copy `tiktoken` — only compare against it.)*
- **Tests (`tests/test_tokenizer.py`):**
  - Exact round-trip `decode(encode(s)) == s` on: ASCII prose, Python code, indentation/newlines, punctuation runs, emojis/multi-byte UTF-8, empty string.
  - Save → load → identical encode output.
- **Done when:** All tokenizer tests pass and compression table vs char-level & GPT-2 `tiktoken` is logged.

---

### Day 3 — Scaled Dot-Product & Causal Self-Attention from Scratch (3.5–4 hrs)
**Goal:** Build and mathematically prove Multi-Head Causal Self-Attention — no `nn.MultiheadAttention`, no `F.scaled_dot_product_attention` yet (that optimization comes in Week 2).

- **Math First (on paper):**
  - If `Q, K ~ N(0, 1)` of dimension `d_k`, show why `Var(Q · K) = d_k` and why dividing by `sqrt(d_k)` prevents softmax saturation and vanishing gradients.
  - Trace exact tensor shapes through every step: `(B, T, C) → (B, n_head, T, head_dim) → (B, n_head, T, T) → (B, T, C)`.
- **Tasks:**
  1. Implement `CausalSelfAttention` manually:
     - Combined `c_attn` linear projection (`C → 3*C`) or separate `q, k, v` projections.
     - Register a lower-triangular causal mask buffer (`torch.tril`), fill masked positions with `-inf` (note: check `bf16` numerical stability!).
     - Attention dropout + residual output projection `c_proj`.
  2. Verify attention weights sum to `1.0` along the key dimension and upper triangle is strictly `0.0`.
- **Tests (`tests/test_attention.py`):**
  - **Strict Causality Test (Non-negotiable):** Pass input `x`, then clone `x` and modify token at position `t=5`. Assert output at positions `0..4` is identical (`max_diff < 1e-5` in fp32), while position `5+` changes.
  - **Batch Independence Test:** Running sample `i` alone matches sample `i` inside a batch of size `B`.
  - **Gradient Flow Test:** `loss.backward()` produces finite, non-zero grads on `q, k, v` and output projections.
- **Done when:** All 3 invariant tests pass in `pytest`.

---

### Day 4 — Full GPT-2 Decoder Architecture & Memory Math (3.5–4 hrs)
**Goal:** Assemble the complete Pre-LN Transformer decoder and verify exact parameter counts and VRAM usage against hand calculations.

- **Tasks:**
  1. Build `src/llm/model.py`:
     - `MLP`: `Linear(C, 4C) → GELU → Linear(4C, C) → Dropout`.
     - `Block` (Pre-LN):
       ```python
       x = x + self.attn(self.ln_1(x))
       x = x + self.mlp(self.ln_2(x))
       ```
     - `GPT`: token embedding `wte`, learned positional embedding `wpe`, `n_layer` blocks, final `ln_f`, `lm_head`.
     - **Weight tying:** `self.lm_head.weight = self.transformer.wte.weight` (verify unique parameter count drops!).
     - **GPT-2 Initialization:** Normal `(mean=0, std=0.02)` for Linear/Embedding; **scale residual projections `c_proj` by `0.02 / sqrt(2 * n_layer)`** to keep residual stream variance stable at depth.
  2. Implement `generate(idx, max_new_tokens, temperature=1.0, top_k=None)`.
  3. **By-Hand Accounting:**
     - Calculate exact parameter count formula for `baby-gpt` (`n_layer=6, n_head=6, n_embd=384, block_size=256`).
     - Calculate static VRAM for weights + gradients + AdamW (`m`, `v` states) in fp32: `16 bytes × N_params`!
     - Run a script comparing your hand calculation vs `sum(p.numel() for p in model.parameters())` and `torch.cuda.max_memory_allocated()`.
  4. **Ultimate Bug Catcher — Single-Batch Overfit Test (`tests/test_model.py`):**
     - Take 1 tiny batch `(B=2, T=32)`, train for ~100–200 steps with dropout `0.0`. Loss **must** drop below `0.05`. If it stalls, stop and debug — never run a real training job until this passes.
- **Done when:** Model passes single-batch overfit, weight-tying check, and hand-computed param count matches exactly.

---

### Day 5 — Training Loop Engineering: Stability, `bf16` & Telemetry (3.5–4 hrs)
**Goal:** Build a rock-solid, reusable training engine you will keep using all month (local AND on Colab).

- **Tasks:**
  1. Build `src/llm/train.py` with:
     - **AdamW Parameter Groups:** `weight_decay` only on 2D+ tensors (weight matrices, embeddings); `0.0` on 1D tensors (biases, LayerNorm gains). Use `fused=True` when running on CUDA if available.
     - **LR Schedule:** Linear warmup → Cosine decay down to `min_lr = 0.1 * max_lr`.
     - **Gradient Accumulation:** Decouple `micro_batch_size` (fits in 6 GB VRAM) from `effective_batch_size` (tokens per optimizer step). **Verify mathematically:** divide loss by `grad_accum_steps` before `.backward()`!
     - **Gradient Clipping:** `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` — always log the *pre-clip* grad norm (huge debugging signal for loss spikes!).
     - **Mixed Precision:** `torch.amp.autocast('cuda', dtype=torch.bfloat16)` — note that `bf16` doesn't need `GradScaler` (same exponent range as fp32!).
     - **Seeding & Determinism:** Fixed seed for Python, NumPy, PyTorch, CUDA.
     - **Telemetry Logging:** Write JSONL/CSV per eval interval: `step, train_loss, val_loss, lr, grad_norm, tokens_per_sec, peak_vram_mb, elapsed_s`.
     - **Checkpointing:** Save `{model, optimizer, config, step, best_val_loss}` and test resuming from a mid-run checkpoint (loss must not spike!).
  2. Run a **50-step smoke test** locally on RTX 4050 and inspect throughput (`tok/s`) and peak VRAM.
- **Done when:** Pause/resume test passes seamlessly and JSONL metrics are logged cleanly.

---

### Day 6 — Full TinyShakespeare Run + Controlled Ablation Study (3.5–4 hrs)
**Goal:** Train your first real SLM from scratch, then think like a research engineer by running **single-variable ablations**.

- **Tasks:**
  1. Train **Baseline `baby-gpt`** (~10.7M params with char-level or small BPE vocab) on RTX 4050 (`bf16`, `max_iters=3000–5000`, `eval_interval=250`). Expected runtime: ~3–8 minutes locally!
     - Save samples at step `0`, `500`, `1500`, and `final` — watch formatting, character names, and syntax emerge.
  2. Run **3 controlled ablations** (change **only one variable** per run, same seed, same total tokens seen):
     - **Ablation A (Regularization):** `dropout=0.0` vs `dropout=0.2` → observe train loss vs val loss divergence (overfitting curve).
     - **Ablation B (Optimizer hygiene):** LR warmup + cosine decay vs constant LR (no warmup) → observe early grad norm & final val loss.
     - **Ablation C (Tokenizer effect):** Character-level (65 vocab) vs your Day 2 BPE tokenizer (e.g., 1024 vocab) at matched parameter budget / compute → compare val **bits-per-byte (BPB)** (fair metric across different tokenizers! *Never* compare raw cross-entropy across different vocab sizes!).
  3. Record a crisp markdown comparison table in `docs/week1_notes.md`:
     `Run | Change | Params | Tokens | Train Loss | Val Loss | Val BPB | Tok/s | Peak VRAM`
- **Done when:** Baseline + 3 ablations are plotted (loss curves saved as PNG) and analyzed in plain English.

---

### Day 7 — Profiling, First-Principles Audit & Week 1 Capstone (3 hrs)
**Goal:** Find where your GPU time actually goes and lock in understanding before Week 2's speed upgrades.

- **Tasks:**
  1. Profile 10 steady-state train steps using `torch.cuda.Event` (wall time per step) + `torch.profiler` (top 10 CUDA ops by time).
     - Record where time is spent: attention matmuls, softmax, LayerNorm, Linear layers, optimizer step.
     - Note the baseline `tok/s` — in Week 2 you'll try to **3x–5x** it using FlashAttention/SDPA, `torch.compile`, and TF32/fused kernels!
  2. Write `docs/week1_notes.md` summarizing:
     - Parameter count & VRAM math (estimated vs measured).
     - Best loss curve & generated Shakespeare sample.
     - Ablation table + 1-sentence conclusion per ablation.
     - Top 3 bugs/surprises encountered and how you caught them.
     - Bottleneck summary from `torch.profiler`.
  3. Commit everything cleanly and tag the repo: `git tag v0.1-tinyshakespeare`.
- **Done when:** Repo is clean, tests pass, notes & plots are committed, and you can answer every self-test question below without looking.

---

## 5. Week 1 Definition of Done

- [ ] Conda `llm` environment (Python 3.12) + PyTorch CUDA (`cu121`) working cleanly on RTX 4050 (`bf16` verified).
- [ ] Bigram baseline loss ≈ `ln(vocab)` at init and trained baseline logged.
- [ ] Custom byte-level BPE + Regex tokenizer passes round-trip UTF-8 & save/load tests.
- [ ] Manual Causal Self-Attention passes strict causality, batch-independence, and gradient tests.
- [ ] Pre-LN GPT passes weight-tying check, hand-computed param/VRAM check, and **single-batch overfit (< 0.05)**.
- [ ] Training engine supports AdamW param groups, warmup+cosine LR, grad accum, grad clipping, `bf16`, JSONL telemetry, and seamless checkpoint resume.
- [ ] TinyShakespeare SLM trained locally with **3 controlled ablations** (including a fair BPB comparison).
- [ ] Profiler baseline captured (`tok/s`, peak VRAM, top CUDA ops).
- [ ] `docs/week1_notes.md` complete and git tagged `v0.1-tinyshakespeare`.

---

## 6. Frontier-Lab Interview Self-Test (Answer From Memory on Day 7)

1. **Why do we divide attention logits by $\sqrt{d_k}$?** What happens to softmax outputs and gradients if you skip it as $d_k$ grows?
2. **Why can't you compare raw cross-entropy loss between a char-level model and a BPE model?** What metric makes them comparable?
3. **Why does GPT-2 scale `c_proj` initialization by $1/\sqrt{2 \cdot n_{\text{layer}}}$?**
4. **How many bytes of VRAM does 1 parameter take during fp32 AdamW training** (weights + grads + moments)? How about for 124M params?
5. **Why shouldn't LayerNorm weights and biases get weight decay?**
6. **Why does `bfloat16` not need a `GradScaler` while `float16` usually does?**
7. **How does gradient accumulation preserve exact math** — and what breaks if you forget to divide the loss by `grad_accum_steps`?

---

## 7. Common Traps to Avoid

- **Trap 1 — Skipping straight to `F.scaled_dot_product_attention` or `tiktoken`:** Write both manually in Week 1 so you truly own the mechanics. Swap in fast kernels in Week 2 *and measure the speedup*.
- **Trap 2 — Filling up `E:\`:** Only 19.8 GB free. Keep Week 1 datasets tiny (`TinyShakespeare` ≈ 1.1 MB). Always `.gitignore` `data/` and `runs/`.
- **Trap 3 — Forgetting `model.eval()` and `torch.no_grad()` during validation:** Dropout stays on and autograd wastes VRAM/time.
- **Trap 4 — Training before running the single-batch overfit test:** A silent masking or shift bug can still lower loss slowly and waste hours.
- **Trap 5 — Changing 3 hyperparameters at once:** One variable per ablation, fixed seed, logged metrics.
- **Trap 6 — Ignoring the `t` vs `t+1` shift:** Inputs are `x = data[i:i+T]`, targets are `y = data[i+1:i+T+1]`. Off-by-one bugs here are classic.
