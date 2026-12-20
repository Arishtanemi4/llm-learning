# Week 1 — Day 1: Repo Scaffold, Data Pipeline & Bigram Baseline

> **Time budget:** ~3–3.5 hours  
> **Environment:** `conda activate llm` (already created & verified: Python 3.12, `torch 2.5.1+cu121`, RTX 4050 6 GB, `bf16` ready)  
> **Goal:** Stand up a clean, reproducible ML repo, build a deterministic TinyShakespeare data loader, and train + verify your **floor baseline** (Bigram Language Model) from scratch.

---

## Session Schedule

| Block | Duration | Focus |
|---|---|---|
| **1. Environment & Repo Scaffold** | 25 min | Activate `llm`, verify GPU, create clean package layout & `.gitignore` |
| **2. Data Acquisition & Inspection** | 30 min | Download TinyShakespeare, inspect vocab/chars, build deterministic train/val split |
| **3. First-Principles Math** | 25 min | Derive Bigram logits, cross-entropy loss, and expected step-0 loss `ln(V)` |
| **4. Build Bigram + Training Loop** | 75 min | Implement `BigramLanguageModel`, batcher, eval loop, and `generate()` |
| **5. Verify, Test & Log Results** | 35 min | Run `pytest` sanity tests, train baseline, record numbers & sample in notes |

---

## Block 1 — Environment & Repo Scaffold (25 min)

### 1.1 Quick CUDA Sanity Check
```powershell
conda activate llm
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```
Expected: `2.5.1+cu121 True NVIDIA GeForce RTX 4050 Laptop GPU True`.

### 1.2 Create the Project Layout
Keep code cleanly separated from data and run artifacts from Day 1, with light subpackages so Weeks 2–4 slot in cleanly without turning `src/llm/` into a junk drawer. **Only create what Day 1 uses** — add `tokenizer/`, `eval/`, and `inference/` on the days you write them:

```text
pyproject.toml              # editable install: clean `import llm` locally & on Colab
configs/
  bigram.yaml               # pinned hyperparameters + seed
src/
  llm/
    __init__.py
    config.py               # dataclasses for data / model / train configs
    data/
      __init__.py
      char_dataset.py       # char vocab, deterministic 90/10 split, get_batch()
    models/
      __init__.py
      bigram.py             # Day 1 floor baseline model
    training/
      __init__.py
      train_bigram.py       # minimal training + eval + generation loop
scripts/
  download_data.py          # thin entrypoint to fetch TinyShakespeare
tests/
  test_bigram.py            # shape, loss-init, shift & generation tests
data/                       # gitignored raw & processed data
runs/                       # gitignored checkpoints, logs, plots
docs/
  plan/week1/WEEK1.md
  plan/week1/DAY1.md
  week1_notes.md            # running lab notebook for Week 1 numbers & bugs
```

Create the folders in PowerShell:
```powershell
New-Item -ItemType Directory -Force `
  src\llm\data, src\llm\models, src\llm\training, `
  scripts, tests, configs, data\tinyshakespeare, runs, docs\plan\week1 | Out-Null
```

Add a minimal `pyproject.toml` at the repo root and install it in editable mode (no extra deps downloaded):
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "llm-from-scratch"
version = "0.1.0"
requires-python = ">=3.12"

[tool.setuptools.packages.find]
where = ["src"]
```
```powershell
pip install -e . --no-deps
```

### 1.3 Update `.gitignore`
Make sure you never commit datasets, model weights, or cache files (also protects your `E:\` free space of ~19.8 GB later):
```gitignore
data/
runs/
*.pt
*.bin
__pycache__/
.pytest_cache/
```

**Checkpoint 1:** Directory tree exists and `.gitignore` ignores `data/` and `runs/`.

---

## Block 2 — Data Acquisition & Inspection (30 min)

### 2.1 Download TinyShakespeare (~1.1 MB)
```powershell
Invoke-WebRequest `
  -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" `
  -OutFile "data\tinyshakespeare\input.txt"
```

### 2.2 Inspect the Raw Data Before Writing Any Model Code
Write a quick one-off check (or helper in `data.py`) to answer:
1. Total character count (`len(text)` — expected ≈ `1,115,394`).
2. Unique characters / vocab size `V` (expected: `65`).
3. Print the exact sorted vocabulary string (`''.join(chars)`).
4. Print the first 200 characters to see formatting (speaker names, colons, newlines).
5. Check the UTF-8 byte length vs character count (for TinyShakespeare, ASCII → `1 byte/char`).

### 2.3 Deterministic Split & Tensor Encoding
In `src/llm/data/char_dataset.py`:
- Build `stoi` (char → int) and `itos` (int → char), plus `encode(s)` and `decode(ids)`.
- Convert the full text into a 1D `torch.long` tensor.
- **Split 90% train / 10% val sequentially** (no random shuffling across the boundary — shuffling consecutive chunks leaks adjacent lines across train/val!).
- Write `get_batch(split, block_size, batch_size, device)`:
  - Sample `batch_size` random start indices `ix` in `[0, len(data) - block_size - 1]`.
  - Inputs: `x = stack([data[i : i + block_size] for i in ix])` → shape `(B, T)`.
  - Targets: `y = stack([data[i + 1 : i + block_size + 1] for i in ix])` → shape `(B, T)`.
  - **Double-check:** `y[:, t]` is *always* the token immediately after `x[:, t]`.

**Checkpoint 2:** Assert `decode(encode(text[:500])) == text[:500]` and `len(train_data) + len(val_data) == len(text)`.

---

## Block 3 — First-Principles Math (25 min)

Work these out on paper **before** running training:

1. **What is a Bigram LM?**
   A single lookup table `E` of shape `(V, V)`. Given current token `t`, row `E[t]` holds the raw unnormalized logits for the next token `t+1`. It has **zero** context beyond the single previous character — pure `P(x_{t+1} | x_t)`.
   - Parameter count: `V × V = 65 × 65 = 4,225` parameters.
2. **Expected loss at Step 0 (uniform random guess):**
   If all `V` next tokens are roughly equally likely (`p ≈ 1/V`):
   $$L_0 = -\ln\!\left(\frac{1}{V}\right) = \ln(V) = \ln(65) \approx 4.1744$$
   *(Why is this a superpower? If your model starts at loss 2.1 or 9.8 at step 0, you immediately know initialization or loss shaping is broken.)*
3. **Reshaping for `F.cross_entropy`:**
   - Raw logits come out as `(B, T, V)`.
   - PyTorch's `F.cross_entropy(logits, targets)` expects class dim at index 1 (or flattened 2D):
     - Flatten to `logits.view(B * T, V)` and `targets.view(B * T)`.
4. **Why we track `eval_loss` with `estimate_loss()`:**
   A single batch loss is noisy. Average loss over `eval_iters` (e.g., 200) batches inside:
   - `@torch.no_grad()` (no autograd graph, saves VRAM & time)
   - `model.eval()` before loop, `model.train()` after loop.

---

## Block 4 — Build the Bigram Baseline & Training Loop (75 min)

### 4.1 `src/llm/models/bigram.py`
Implement `BigramLanguageModel(nn.Module)`:
- `__init__(self, vocab_size: int)`:
  - `self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)`
- `forward(self, idx, targets=None)`:
  - `idx`: `(B, T)` → `logits`: `(B, T, C)` where `C = vocab_size`.
  - If `targets is None`: `loss = None`.
  - Else: flatten and compute `F.cross_entropy(logits, targets)`.
  - Return `(logits, loss)`.
- `generate(self, idx, max_new_tokens: int)`:
  - Loop `max_new_tokens` times:
    1. `logits, _ = self(idx)`
    2. Take only the last time step: `logits = logits[:, -1, :]` → `(B, C)`
    3. `probs = F.softmax(logits, dim=-1)`
    4. `idx_next = torch.multinomial(probs, num_samples=1)` → `(B, 1)`
    5. Concatenate along time dim: `idx = torch.cat((idx, idx_next), dim=1)`
  - Return `idx`.

### 4.2 `src/llm/training/train_bigram.py`
Build a clean, seeded training script driven by `configs/bigram.yaml`:
- Seed Python, NumPy, PyTorch, and CUDA (`seed: 1337`).
- Starting hyperparameters:
  - `batch_size: 32`
  - `block_size: 8` (bigram doesn't use context > 1 yet, but keep the pipeline general!)
  - `max_iters: 5000`
  - `eval_interval: 500`
  - `eval_iters: 200`
  - `learning_rate: 1e-2` (higher LR is fine for a tiny convex-ish lookup table)
  - `optimizer: AdamW`
- Log every `eval_interval`:
  `step | train_loss | val_loss | elapsed_s`
- Write structured metrics to `runs/bigram_metrics.jsonl` (this same JSONL pattern scales to Week 2–4).
- After training, generate **300 characters** from starting token `0` (`\n`) and print it.

### 4.3 `tests/test_bigram.py`
Write 4 fast unit tests (`pytest -q`):
1. **Shape test:** `idx` of shape `(4, 8)` returns `logits` of shape `(4, 8, 65)` and scalar `loss`.
2. **Initial loss test:** Freshly initialized model loss is within a reasonable band around `ln(65) ≈ 4.174` (e.g., `3.8 < loss < 5.2` — note standard `N(0,1)` embedding init gives slightly higher initial CE than exact zero init; try both and observe!).
3. **Shift test:** `get_batch()` guarantees `y[:, :-1]` is not shifted wrong — specifically check every `(x[b, t], y[b, t])` pair is an adjacent pair in the source stream.
4. **Generation test:** `generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=50)` returns shape `(1, 51)` with all token IDs in `[0, V)`.

---

## Block 5 — Verify, Train & Log (35 min)

### 5.1 Run Tests
```powershell
pytest -q
```
Fix any failures before training.

### 5.2 Train the Bigram Baseline
```powershell
python -m llm.training.train_bigram
```
Expected outcome:
- Runtime: **< 10 seconds** on RTX 4050.
- Train & val loss should drop from `~4.17–4.7` down to **`~2.45–2.50`**.
- Generated text should look vaguely Shakespeare-shaped in punctuation/spacing/line breaks, with zero real grammar or plot — that's your **floor baseline**.

### 5.3 Record Results in `docs/week1_notes.md`
Create `docs/week1_notes.md` with:
- Exact dataset stats (`len(text)`, `vocab_size`, `train_tokens`, `val_tokens`).
- Exact param count (`4,225`) and measured step-0 loss vs theoretical `ln(65) = 4.1744`.
- Final `train_loss`, `val_loss`, and **bits-per-byte (BPB)** (`val_loss / ln(2)` since 1 char = 1 byte in ASCII TinyShakespeare).
- One 300-char generated sample (before training vs after training).
- Note on what surprised you (e.g., why `nn.Embedding` default `N(0, 1)` init starts slightly above `ln(65)`!).

---

## Day 1 Definition of Done

- [ ] `conda activate llm` verified with `torch 2.5.1+cu121` and RTX 4050.
- [ ] Repo scaffold created (`src/llm/{data,models,training}`, `scripts`, `tests`, `configs`, `data`, `runs`, `docs`), `pyproject.toml` installed editable, `.gitignore` configured.
- [ ] TinyShakespeare downloaded and inspected (65 chars, ~1.115M chars, 90/10 sequential split).
- [ ] `BigramLanguageModel` + `get_batch()` + `estimate_loss()` + `generate()` implemented.
- [ ] All 4 tests in `tests/test_bigram.py` pass via `pytest -q`.
- [ ] Bigram baseline trained (~2.45–2.50 val loss), JSONL logged, and sample saved in `docs/week1_notes.md`.

---

## Quick Frontier-Lab Reflection (Answer in Your Notes)
1. Why was the step-0 cross-entropy loss slightly higher than `ln(65) ≈ 4.174` when `nn.Embedding` is initialized with `N(0, 1)` instead of zeros?
2. Why is `val_loss / ln(2)` useful to record starting today?
3. What would happen to `val_loss` if we randomly shuffled individual characters or overlapping sequences before the 90/10 split?
4. **Next up (Day 2):** Replacing character-level encoding with a **byte-level BPE + Regex tokenizer written from scratch**.
