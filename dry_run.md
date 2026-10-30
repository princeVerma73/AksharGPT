# AksharGPT - Step-by-Step Code Execution Dry Runs (`dry_run.md`)
======================================================================
This ledger contains granular, step-by-step execution traces, tensor dimensional mechanics, variable values, and visual dry runs for every module in AksharGPT.

---

## Table of Contents
1. [Day 0: Ingestion, NFC Normalization & Linguistic Audit Dry Run](#1-day-0-ingestion-nfc-normalization--linguistic-audit-dry-run)
2. [Day 1: Character Tokenizer Encoding & Decoding Dry Run](#2-day-1-character-tokenizer-encoding--decoding-dry-run)
3. [Day 2: 1D Tensor Ingestion & Memory Allocation Dry Run](#3-day-2-1d-tensor-ingestion--memory-allocation-dry-run)
4. [Day 2: Autoregressive Batch Generation (`get_batch`) Dry Run](#4-day-2-autoregressive-batch-generation-get_batch-dry-run)
5. [Day 2: Bigram Model Forward Pass & Loss Reshape Dry Run](#5-day-2-bigram-model-forward-pass--loss-reshape-dry-run)
6. [Day 2: Autoregressive Sampling (`generate`) Dry Run](#6-day-2-autoregressive-sampling-generate-dry-run)
7. [Day 2: Validation Loss Estimation (`estimate_loss`) Dry Run](#7-day-2-validation-loss-estimation-estimate_loss-dry-run)
8. [Day 2: Optimization, Auto-Save & Resume Dry Run](#8-day-2-optimization-auto-save--resume-dry-run)

---

## 1. Day 0: Ingestion, NFC Normalization & Linguistic Audit Dry Run

### Scenario: Processing a single raw Wikipedia article from `hiwiki_sample.jsonl`
```python
raw_line = '{"id": "1", "title": "भारत", "text": "भारत {| class=\\"wikitable\\"\\n| Col 1\\n|} एक विशाल देश है |"}'
```

### Execution Steps:
1. **JSON Parsing**:
   - `data = json.loads(raw_line)`
   - `raw_text = data['text']` $\to$ `"भारत {| class=\"wikitable\"\n| Col 1\n|} एक विशाल देश है |"`
2. **NFC Normalization (`unicodedata.normalize('NFC', text)`)**:
   - Converts decomposed Devanagari characters (e.g. `'क' + '़'` [NFD]) into single atomic codepoints (`'क़'` [NFC]).
   - Prevents identical-looking graphemes from occupying duplicate vocabulary indices.
3. **Table & Template Stripping**:
   - Regex block match: `re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)`
   - Table `{| ... |}` is completely removed.
   - Text becomes: `"भारत  एक विशाल देश है |"`
4. **Punctuation Audit (Isolated Pipe `" | "` vs Danda `" । "`)**:
   - Isolated pipes followed by spaces are standardized to full-stop dandas (`" । "`).
   - Cleaned text: `"भारत एक विशाल देश है।"`

---

## 2. Day 1: Character Tokenizer Encoding & Decoding Dry Run

### Vocabulary State (`data/tokenized/vocab.json`):
- Total Vocabulary Size: $V = 803$
- Index 0: `<pad>`
- Index 1: `<unk>`
- Indices 2–802: Sorted unique characters from `train.txt` (Devanagari, Matras, Halant, Numbers, ASCII).

### Scenario A: Encoding Hindi Text with Known and Unknown Characters
```python
tok = CharTokenizer()
tok.load("data/tokenized/vocab.json")
text = "भारत 🚀"
```

#### Step-by-Step Encoding Trace:
```
Character 0: 'भ' -> char_to_id.get('भ', unk_id=1) -> 351
Character 1: 'ा' -> char_to_id.get('ा', unk_id=1) -> 374
Character 2: 'र' -> char_to_id.get('र', unk_id=1) -> 359
Character 3: 'त' -> char_to_id.get('त', unk_id=1) -> 344
Character 4: ' ' -> char_to_id.get(' ', unk_id=1) -> 3
Character 5: '🚀' -> char_to_id.get('🚀', unk_id=1) -> 1  (Unseen in corpus -> Falls back to <unk>)

Output integer list: [351, 374, 359, 344, 3, 1]
```

### Scenario B: Decoding Padded Batch Tensor
```python
padded_ids = [0, 0, 351, 374, 359, 344]  # [<pad>, <pad>, 'भ', 'ा', 'र', 'त']
```

#### Step-by-Step Decoding Trace:
```
Token ID 0: <pad> -> Stripped (i != pad_id)
Token ID 0: <pad> -> Stripped (i != pad_id)
Token ID 351: id_to_char[351] -> 'भ'
Token ID 374: id_to_char[374] -> 'ा'
Token ID 359: id_to_char[359] -> 'र'
Token ID 344: id_to_char[344] -> 'त'

Output reconstructed string: "भारत"
```

---

## 3. Day 2: 1D Tensor Ingestion & Memory Allocation Dry Run

### Scenario: Loading `train.txt` and `val.txt` into GPU Memory (`data.py`)
```python
train_data, val_data, tok = load_corpus_tensors()
```

### Step-by-Step Trace:
1. `train.txt` (4,592,541 characters) read from disk into RAM.
2. `tok.encode(train_text)` converts string into Python list of 4,595,673 integers.
3. `torch.tensor(..., dtype=torch.long)` creates a contiguous 1D PyTorch tensor:
   - Shape: `torch.Size([4595673])`
   - Memory footprint calculation:
     $$\text{RAM} = \frac{4,595,673 \times 8 \text{ bytes}}{1024 \times 1024} = 35.06 \text{ MB}$$
4. `val.txt` (535,195 characters) encoded:
   - Shape: `torch.Size([535543])`
   - Memory footprint: $4.09 \text{ MB}$.
5. Total dataset memory in RAM: **$39.15 \text{ MB}$** (fits entirely in RAM and L3 CPU/GPU cache).

---

## 4. Day 2: Autoregressive Batch Generation (`get_batch`) Dry Run

### Scenario: Sampling a Mini-Batch with $B = 2$ Sequences and Context $T = 4$
```python
batch_size = 2
block_size = 4
xb, yb = get_batch(train_data, batch_size=2, block_size=4, device="cuda")
```

### Simulation Trace:
Let the corpus tensor slice be:
```
Index:    100   101   102   103   104   105   106   107   108
Tokens:  [351,  374,  359,  344,    3,  328,  334,    3,  334]
Chars:   ['भ',  'ा',  'र',  'त',  ' ',  'ए',  'क',  ' ',  'क']
```

1. **Random Start Index Sampling**:
   - `max_idx = len(data) - block_size = 4,595,673 - 4 = 4,595,669`.
   - `ix = torch.randint(high=max_idx, size=(2,))` $\to$ Suppose `ix = [100, 104]`.
2. **Slicing Sequence 0 ($i = 100$)**:
   - Input $x[0] = \text{data}[100 : 104] \to [351, 374, 359, 344]$ (`['भ', 'ा', 'र', 'त']`)
   - Target $y[0] = \text{data}[101 : 105] \to [374, 359, 344, 3]$ (`['ा', 'र', 'त', ' ']`)
3. **Slicing Sequence 1 ($i = 104$)**:
   - Input $x[1] = \text{data}[104 : 108] \to [3, 328, 334, 3]$ (`[' ', 'ए', 'क', ' ']`)
   - Target $y[1] = \text{data}[105 : 109] \to [328, 334, 3, 334]$ (`['ए', 'क', ' ', 'क']`)
4. **Stacking into Tensors**:
   - `xb = torch.stack([x[0], x[1]])` $\to$ Shape: `torch.Size([2, 4])`
   - `yb = torch.stack([y[0], y[1]])` $\to$ Shape: `torch.Size([2, 4])`
5. **Right-Shift Invariant Verification**:
   ```python
   xb[:, 1:] = [[374, 359, 344], [328, 334, 3]]
   yb[:, :-1] = [[374, 359, 344], [328, 334, 3]]
   assert (xb[:, 1:] == yb[:, :-1]).all()  # -> Evaluates to TRUE
   ```

#### Parallel Prefix Supervisions Evaluated in Sequence 0:
| Time Step ($t$) | Context Seen by Model ($x[0, :t+1]$) | Target Character to Predict ($y[0, t]$) |
| :---: | :---: | :---: |
| $t = 0$ | `['भ']` | `'ा'` |
| $t = 1$ | `['भ', 'ा']` | `'र'` |
| $t = 2$ | `['भ', 'ा', 'र']` | `'त'` |
| $t = 3$ | `['भ', 'ा', 'र', 'त']` | `' '` (space) |

---

## 5. Day 2: Bigram Model Forward Pass & Loss Reshape Dry Run

### Scenario: Forward Pass of Batch $(B=4, T=8)$ through `BigramLanguageModel`
```python
model = BigramLanguageModel(vocab_size=803).to('cuda')
logits, loss = model(xb, yb)
```

### Execution Steps & Tensor Transformation Mechanics:
```
1. Input Tensor xb:
   Shape: (B, T) = (4, 8) | dtype: torch.long | on cuda:0

2. Embedding Table Lookup:
   Layer: nn.Embedding(803, 803)
   Weight Matrix W: (803, 803)
   Operation: Each integer in xb indexes a row of W.
   Output Logits: (B, T, C) = (4, 8, 803) | on cuda:0

3. Target Tensor yb:
   Shape: (B, T) = (4, 8) | dtype: torch.long | on cuda:0

4. Reshaping for F.cross_entropy:
   Problem: PyTorch expects 2D logits (N, C) and 1D targets (N).
   Flattening Batch and Time dimensions:
     B, T, C = logits.shape
     logits_flat = logits.view(B * T, C) -> Shape: (32, 803)
     targets_flat = yb.view(B * T)       -> Shape: (32)

5. Loss Calculation (Categorical Cross-Entropy):
   For each sample k in {0, ..., 31}:
     p_k = Softmax(logits_flat[k])[targets_flat[k]]
     loss_k = -ln(p_k)
   Total Loss = Mean(loss_k) -> Scalar Tensor: 6.9954 (Initial step)
```

---

## 6. Day 2: Autoregressive Sampling (`generate`) Dry Run

### Scenario: Generating 3 New Characters from a Single Prompt Token (`max_new_tokens = 3`)
```python
context = torch.tensor([[351]], device='cuda')  # ID for 'भ', Shape: (1, 1)
output = model.generate(context, max_new_tokens=3)
```

### Loop Step-by-Step Simulation:

#### Step 1:
1. `idx` has shape `(1, 1)`: `[[351]]` (`'भ'`).
2. Forward pass: `logits, _ = model(idx)` $\to$ shape `(1, 1, 803)`.
3. Slicing last position: `logits_last = logits[:, -1, :]` $\to$ shape `(1, 803)`.
4. Softmax probability: `probs = F.softmax(logits_last, dim=-1)` $\to$ sums to 1.0.
   - Suppose highest probability token is ID 374 (`'ा'`).
5. Multinomial sample: `idx_next = torch.multinomial(probs, num_samples=1)` $\to$ `[[374]]` (shape `1, 1`).
6. Concatenate: `idx = torch.cat((idx, idx_next), dim=1)` $\to$ `[[351, 374]]` (shape `1, 2`, text: `"भा"`).

#### Step 2:
1. `idx` has shape `(1, 2)`: `[[351, 374]]` (`"भा"`).
2. Forward pass: `logits` shape `(1, 2, 803)`.
3. Slicing last position: `logits_last = logits[:, -1, :]` $\to$ extracts logits for token at index 1 (`'ा'`).
4. Multinomial sample yields ID 359 (`'र'`).
5. Concatenate: `idx` becomes `[[351, 374, 359]]` (shape `1, 3`, text: `"भार"`).

#### Step 3:
1. `idx` has shape `(1, 3)`: `[[351, 374, 359]]` (`"भार"`).
2. Forward pass: `logits[:, -1, :]` extracts logits for token at index 2 (`'र'`).
3. Multinomial sample yields ID 344 (`'त'`).
4. Concatenate: `idx` becomes `[[351, 374, 359, 344]]` (shape `1, 4`, text: `"भारत"`).

---

## 7. Day 2: Validation Loss Estimation (`estimate_loss`) Dry Run

### Scenario: Running Periodic Evaluation at Step 500 (`eval_iters = 50`)
```python
losses = estimate_loss(model, eval_iters=50)
```

### Execution Steps:
1. **`@torch.no_grad()` Decorator**:
   - Turns off the PyTorch Autograd computational graph.
   - Prevents storing activation tensors in VRAM, saving ~500MB VRAM during eval.
2. **`model.eval()`**:
   - Freezes any stochastic layers (standard deep learning hygiene).
3. **Loop over splits `['train', 'val']`**:
   - For `val`:
     - Initializes `losses = torch.zeros(50)`.
     - Runs 50 independent forward passes on randomly sampled $(4, 8)$ batches from `val_data`.
     - Records each scalar loss: `losses[k] = loss.item()`.
     - Averages losses: `out['val'] = losses.mean().item()`.
4. **`model.train()`**:
   - Re-enables gradient computation before returning control to the training loop.
5. **Output Dictionary**:
   - `{'train': 4.0580, 'val': 4.0181}`

---

## 8. Day 2: Optimization, Auto-Save & Resume Dry Run

### Scenario: Handling Checkpoint Auto-Save and Crash Recovery
```python
best_ckpt_path = "checkpoints/bigram_best.pt"
latest_ckpt_path = "checkpoints/bigram_latest.pt"
```

### Auto-Save Mechanics:
1. **At Step 900**:
   - `losses['val'] = 3.2940`.
   - Previous `best_val_loss = 3.5434`.
   - Condition `3.2940 < 3.5434` evaluates to `True`.
   - `best_val_loss` updated to `3.2940`.
   - Saves `best_ckpt_path`:
     ```python
     torch.save({
         'step': 900,
         'model_state_dict': model.state_dict(),
         'optimizer_state_dict': optimizer.state_dict(),
         'train_loss': 3.3472,
         'val_loss': 3.2940,
         'best_val_loss': 3.2940,
     }, "checkpoints/bigram_best.pt")
     ```
2. **Every 50 Steps**:
   - `latest_ckpt_path` is updated so maximum lost compute in a sudden crash is $\le 50$ steps.

### Resume Mechanics:
1. If training terminates unexpectedly at Step 940:
2. User re-runs script:
   - `os.path.exists("checkpoints/bigram_latest.pt")` returns `True`.
   - Checkpoint loaded:
     - `start_step = checkpoint['step'] + 1 = 901`
     - `model.load_state_dict(checkpoint['model_state_dict'])`
     - `optimizer.load_state_dict(checkpoint['optimizer_state_dict'])`
     - `best_val_loss = checkpoint['best_val_loss']`
   - Training resumes seamlessly from Step 901 to 1000 without starting from Step 0.

