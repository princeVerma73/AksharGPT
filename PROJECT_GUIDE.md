# AksharGPT: End-to-End Decoder-Only Hindi Transformer
**Senior ML Mentor Architectural & Implementation Guide**  
*Target Mentee: 3rd-Year B.Tech CSE Student, IIIT Bhagalpur (Placement Target: Feb 2027)*  
*Rule: Do NOT copy-paste code. You write every single line yourself. This guide is your architectural compass, debugging manual, and interview preparation bible.*

---

## 1. PROJECT OVERVIEW

### 1.1 Kya Hai AksharGPT? (What It Is)
AksharGPT ek **custom, decoder-only autoregressive Transformer** hai jise hum scratch se PyTorch ke core tensor primitives ka use karke build kar rahe hain. 

Is project me koi `import transformers`, koi HuggingFace pre-packaged pipeline, aur koi black-box wrapper use nahi hoga. Tokenizer (character-level aur Byte-Pair Encoding dono), causal self-attention matrix math, multi-head projection, residual connections, Pre-LayerNorm, autoregressive decoding loop, KV-cache, FastAPI streaming backend, aur React TypeScript frontend—har ek component tumhare haath se likha jayega.

Model ka target task hai: **Hindi text generation (Devanagari script)** on public domain Hindi literature (Kabir, Tulsidas, Munshi Premchand, ya Hindi Wikisource).

### 1.2 Final Deliverables (End of 13 Days)
Jab ye project complete hoga, tumhare GitHub repo me ye concrete deliverables honge:
1. **Model Weights & Checkpoints (`.pt`)**: Train kiya hua 1M–10M parameter AksharGPT model.
2. **Dual Tokenizer Engine**:
   - `tokenizer.py`: Zero-dependency Character-level tokenizer.
   - `bpe.py`: Scratch se implemented Byte-Pair Encoding (BPE) algorithm with merge tables.
3. **Training & Validation Analytics**:
   - Training & validation loss curves (overfitting vs underfitting verification).
   - Bits-Per-Character (BPC) aur Perplexity (PPL) calculation scripts.
4. **Empirical Ablation Table**:
   - Impact of depth (2 vs 4 vs 6 layers), head count, context length, aur positional encodings par structured comparison table.
5. **Production Backend (`FastAPI`)**:
   - High-throughput asynchronous API with Server-Sent Events (SSE) for real-time token streaming.
   - Pydantic v2 schemas for strict input sanitization.
6. **Minimal Responsive Frontend (`React + Vite + TypeScript`)**:
   - Interactive prompt interface, temperature/top-k sliders, real-time chunk rendering, and connection error handling.
7. **Comprehensive Unit Test Suite (`pytest`)**:
   - Causal mask attention leakage test.
   - KV-cache numerical equivalence test (`torch.allclose`).
   - Tensor shape invariant verifications across all layers.
8. **Engineering Notes (`notes.md`)**: Daily progress log + interview answers log.
9. **Headline Resume Section & Pitch Script**: Tailored for tier-1 campus tech interviews.

### 1.3 What You Will Learn (Technical Grounding)
- **Deep Tensor Mastery**: `einsum`, tensor broadcasting, multidimensional slicing, contiguous memory layout (`.contiguous()`), aur view vs reshape mechanics.
- **Autoregressive Mechanics**: Causal masking ka exact triangular matrix math, upper-triangular masking with $-\infty$, aur next-token probability distribution modeling.
- **Inference Optimization**: O(N) vs O(N²) decode bottleneck aur KV-cache implementation ka real hardware impact.
- **Devanagari NLP Edge-Cases**: Unicode normalization (NFC vs NFD), Devanagari nuktas, matras, virama (halant), and character vs byte representation subtleties.
- **Full-Stack ML Deployment**: Model inference state management, SSE vs WebSocket trade-offs, and micro-frontend state synchronization.

---

### 1.4 Mentor Reality Check & Placement Strategy
*Dhyan se suno, junior. February 2027 me campus placement hai. Market competitive hai, aur recruiters 500 bachhon ke resume me 'Spam Classifier', 'Sentiment Analysis with BERT wrapper', ya 'Stock Prediction with LSTM' dekh kar bore ho chuke hain.*

Agar tum kisi interviewer ko bologe: *"Sir, maine HuggingFace pipeline se GPT fine-tune kiya"*, woh turant agle candidate par move kar jayega. Unhe pata hai ki wrapper chalana kisi bhi YouTube video se 2 ghante me seekha ja sakta hai.

Lekin jab tum unke samne whiteboard par khade hokar bolte ho:
> *"Maine Hindi ke Unicode nuances handle karne ke liye scratch se BPE tokenizer likha, decoder-only architecture me Pre-LayerNorm incorporate kiya taaki identity gradient highway maintain rahe, autoregressive decoding me O(N) step latency ke liye KV-cache build kiya aur uski parity `torch.allclose` se verify ki, aur end-to-end SSE streaming pipeline banayi"*

...Tab interviewer samajh jata hai ki tum computer science graduate ho jo fundamentally systems aur math samajhta hai, copy-paste coder nahi.

#### The Dataset-Size vs Model-Size Rule of Thumb (Chinchilla Intuition)
DeepMind ke Chinchilla paper (Hoffmann et al., 2022) ka compute-optimal rule of thumb simple hai:
$$\text{Tokens} \approx 20 \times \text{Parameters}$$

Ek 10M parameter model ko properly converge karane ke liye theoretical baseline ~200M tokens hoti hai. Lekin humare paas local CPU ya free T4 GPU aur 13 din ka budget hai. 
- Agar tumhara cleaned Hindi dataset sirf **1MB se 5MB** (lagbhag 250,000 se 1.2M characters) ka hai, aur tumne **20M parameter** ka model instantiate kar diya, toh model 50 epochs ke baad poori training file ko verbatim memorize (overfit) kar lega. Validation loss skyrocket karegi aur validation perplexity explode ho jayegi.
- **Model sizing strict rule**:
  - **Dataset < 2MB text**: Model size 1M se 2.5M parameters ke beech restrict karo (e.g., $d_{\text{model}}=192, \text{layers}=3, \text{heads}=3$).
  - **Dataset 5MB–20MB text**: Model size 5M se 10M parameters tak stretch kar sakte ho (e.g., $d_{\text{model}}=384, \text{layers}=6, \text{heads}=6$).
  - *Har ek throughput aur convergence speed ko hum "to be measured on your hardware" treat karenge.*

#### Time & Compute Budget
- Daily budget: **2 se 3 ghante maximum**. Baaki bacha hua time tumhara DSA (LeetCode/Striver's SDE sheet) aur Core CS fundamentals (OS, DBMS, Computer Networks) ke liye protected hona chahiye. Placement me agar coding round clear nahi hua, toh project dikhane ka mauka hi nahi milega!
- Training time limit: Apne training runs ko aise schedule karo ki woh **maximum 30-45 minutes** me execute ho jayein (Colab/Kaggle T4 par ya night run CPU par). Overnight 8 ghante training me phanse mat rehna.

---

## 2. BIG-PICTURE WORKFLOW (Mermaid Architecture)

### 2.1 End-to-End Pipeline
Neeche diye gaye flowchart me raw text collection se lekar browser streaming UI tak ka poora data-flow summarized hai:

```mermaid
flowchart TD
    D1["1. Raw Public-Domain Hindi Corpus"] --> D2["2. Unicode NFC Normalization & Cleaning"]
    D2 --> D3["3. Train/Val Split (90/10 Sequential)"]
    D3 --> D4["4. Tokenizer Encoding (Char or BPE)"]
    D4 --> D5["5. PyTorch Dataloader (x: Tokens, y: Target Shifting)"]
    D5 --> D6["6. AksharGPT Forward Pass (Embed + Blocks + LM Head)"]
    D6 --> D7["7. Loss Optimization (CrossEntropy + AdamW + Cosine LR)"]
    D7 --> D8["8. Evaluation (Perplexity & BPC on Val Set)"]
    D8 --> D9["9. Generation Engine (Autoregressive + KV-Cache)"]
    D9 --> D10["10. FastAPI Async Backend (SSE Token Streamer)"]
    D10 --> D11["11. React UI (Interactive Controls & Stream Render)"]
```

#### Pipeline Walkthrough:
1. **Raw Hindi Corpus**: Hindi Wikisource / Premchand text download hota hai.
2. **Normalization**: Python ke `unicodedata.normalize('NFC', text)` se multi-code-point Devanagari glyphs standard form me merge hote hain.
3. **Train/Val Split**: **Sequential split** use karte hain (pehle 90% train, aakhri 10% val). NLP me random shuffle kabhi nahi karte kyunki future context leak hota hai.
4. **Tokenizer Encoding**: Raw text convert hota hai 1D `torch.long` integer tensor me.
5. **Dataloader**: Context window (`block_size = T`) ke random chunks nikaalta hai, jisme target $y$, input $x$ se exact ek position right-shifted hota hai.
6. **Forward Pass**: Token + Positional embeddings add hokar $N$ Transformer blocks se guzar kar linear LM Head tak pahunchte hain.
7. **Loss & Backprop**: Categorical cross-entropy compute karke gradients clip hote hain aur AdamW weights update karta hai.
8. **Evaluation**: Validation set par BPC aur loss track hota hai taaki overfitting spot ho sake.
9. **Generation Engine**: Trained model temperature aur top-k sampling ke saath ek-ek token autoregressively emit karta hai.
10. **FastAPI**: In tokens ko HTTP Server-Sent Events (SSE) data chunks me wrap karke client ko bhejta hai.
11. **React UI**: Client stream ko parse karke typewriter effect ke saath UI render karta hai.

---

### 2.2 Inside One AksharGPT Transformer Block (Modern Pre-LN Architecture)

```mermaid
flowchart TD
    IN["Block Input: x (Shape: B, T, C)"] --> LN1["LayerNorm 1 (Pre-LN)"]
    LN1 --> MHA["Causal Multi-Head Attention"]
    MHA --> ADD1["Residual Addition (+ x)"]
    IN --> ADD1
    ADD1 --> LN2["LayerNorm 2 (Pre-LN)"]
    LN2 --> MLP["Feed-Forward MLP (Linear 4C -> GELU -> Linear C)"]
    MLP --> ADD2["Residual Addition (+ x_mid)"]
    ADD1 --> ADD2
    ADD2 --> OUT["Block Output: x_out (Shape: B, T, C)"]
```

#### Stage Purpose:
- **`LayerNorm 1 (Pre-LN)`**: Attention se pehle activations ko normalize karta hai, jisse gradient explosion ka risk zero ho jata hai.
- **`Causal Multi-Head Attention`**: Tokens ko allow karta hai ki woh past tokens se context extract karein bina future tokens dekhe.
- **`Residual Addition 1`**: Input vector ko direct output me add karta hai ($x + \text{Attn}(\text{LN}(x))$), establishing an uninterrupted identity gradient highway.
- **`LayerNorm 2 (Pre-LN)`**: Feed-forward sub-layer se pehle stable variance ensure karta hai.
- **`Feed-Forward MLP`**: Channel-dimension ko $4\times$ expand karke non-linear feature transformation perform karta hai, phir wapas $C$ me project karta hai.
- **`Residual Addition 2`**: Second identity path ensure karta hai.

---

### 2.3 Causal Scaled Dot-Product Self-Attention with Tensor Shapes

```mermaid
flowchart TD
    IN_X["Input X: (B, T, C)"] --> PROJ["Linear Projections (W_q, W_k, W_v)"]
    PROJ --> Q["Query Q: (B, n_h, T, d_k)"]
    PROJ --> K["Key K: (B, n_h, T, d_k)"]
    PROJ --> V["Value V: (B, n_h, T, d_k)"]
    
    Q & K --> BMM1["Batched Matmul: Q @ K^T"]
    BMM1 --> RAW_SCORES["Raw Attention Scores: (B, n_h, T, T)"]
    RAW_SCORES --> SCALE["Scale by 1 / sqrt(d_k)"]
    SCALE --> MASK["Apply Causal Mask (Upper triangle to -inf)"]
    MASK --> SMAX["Softmax over last dimension"]
    SMAX --> ATTN_WEIGHTS["Attention Probabilities: (B, n_h, T, T)"]
    
    ATTN_WEIGHTS & V --> BMM2["Batched Matmul: Weights @ V"]
    BMM2 --> HEAD_OUT["Attention per Head: (B, n_h, T, d_k)"]
    HEAD_OUT --> TRANSPOSE["Transpose & Reshape: (B, T, C)"]
    TRANSPOSE --> OUT_PROJ["Linear Projection W_o: (C -> C)"]
    OUT_PROJ --> ATTN_OUT["Final Attention Output: (B, T, C)"]
```

#### Attention Walkthrough:
1. Input $X$ of shape $(B, T, C)$ ko parallel linear layers se multiply karke $Q, K, V$ vectors bante hain.
2. Unhe $n_h$ heads me split kiya jata hai: each head gets $d_k = C / n_h$ dimensions.
3. Query aur transposed Key ka dot product har token ka har dusre token ke saath similarity score nikalta hai: shape $(B, n_h, T, T)$.
4. Scaling factor $\frac{1}{\sqrt{d_k}}$ dot product ke variance ko $1$ par maintain rakhta hai taaki Softmax saturate na ho.
5. Causal mask future tokens (upper triangle) ko $-\infty$ kar deta hai, jisse Softmax ke baad unki attention probability exactly $0.0$ ho jaye.
6. Weights ko Value matrix $V$ se multiply karke weighted context representation milta hai.
7. Saare heads ko horizontally concatenate karke final linear layer ($W_o$) se guzaara jata hai.

---

### 2.4 Sequence Diagram: One Complete `/generate` Request

```mermaid
sequenceDiagram
    autonumber
    actor User as "User Browser"
    participant React as "React (Vite + TS)"
    participant API as "FastAPI (/generate)"
    participant Engine as "Generation Engine"
    participant Model as "AksharGPT Model"

    User->>React: Enters prompt, sets Temp=0.8, Top-K=40, clicks Generate
    React->>API: POST /generate (Accept: text/event-stream)
    Note over API: Pydantic validates prompt length & bounds
    API->>Engine: stream_generate(prompt, max_tokens, temp, top_k)
    Engine->>Engine: Encode prompt to token IDs [t_0, t_1, ... t_p]
    Engine->>Model: Initial Prefill Pass (Compute initial KV-cache)
    Model-->>Engine: Logits for last token
    
    loop Autoregressive Token Generation (until max_tokens or EOS)
        Engine->>Engine: Apply Temperature & Top-K filtering
        Engine->>Engine: Sample next token t_next from Categorical dist
        Engine->>Engine: Decode t_next to Hindi character/subword string
        Engine-->>API: Yield token text chunk
        API-->>React: SSE data chunk: 'data: {"token": "क"}\n\n'
        React-->>User: Append 'क' to current generation text
        Engine->>Model: Forward pass with single token t_next + Cached KV
        Model-->>Engine: Logits for next step
    end

    API-->>React: SSE completion signal: 'data: [DONE]\n\n'
    React-->>User: Re-enable Generate button & stop spinner
```

#### Walkthrough:
Yeh sequence diagram dikhata hai ki browser aur backend ke beech connection kabhi block nahi hota. Traditional JSON APIs me jab tak 100 tokens generate nahi hote, client wait karta rehta hai (blank screen). Server-Sent Events (SSE) stream ke saath, har naya predicted token instantly millisecond latency ke saath user ki screen par paint hota hai.

---

### 2.5 Generation Engine: Without KV-Cache vs With KV-Cache

```mermaid
flowchart TD
    subgraph Without_KVCache ["Naive Generation: Quadratic O(T^2) Redundancy"]
        direction TB
        N1["Step 1: Input (t1) -> Compute Q1, K1, V1 -> Generate t2"]
        N2["Step 2: Input (t1, t2) -> Recompute Q1..2, K1..2, V1..2 -> Generate t3"]
        N3["Step 3: Input (t1, t2, t3) -> Recompute Q1..3, K1..3, V1..3 -> Generate t4"]
        N1 --> N2 --> N3
    end

    subgraph With_KVCache ["KV-Cache Generation: Linear O(T) Compute Per Step"]
        direction TB
        K1["Step 1: Input (t1) -> Compute K1, V1 -> Store in Cache -> Generate t2"]
        K2["Step 2: Input ONLY (t2) -> Compute Q2, K2, V2 -> Append K2, V2 to Cache -> Generate t3"]
        K3["Step 3: Input ONLY (t3) -> Compute Q3, K3, V3 -> Append K3, V3 to Cache -> Generate t4"]
        K1 --> K2 --> K3
    end
```

#### Walkthrough & Comparison:
- **Without KV-cache**: Har naye token ke liye poori sequence shuru se end tak dobara re-encode hoti hai. Token 50 generate karne ke liye tum token 1 se 49 ka self-attention dobara compute kar rahe ho! Compute complexity token generation ke doran $O(N^2)$ ho jati hai.
- **With KV-cache**: Past tokens ke Key aur Value tensors GPU memory (RAM) me cached rehte hain. Current step me Query matrix sirf **1 token** ($T=1$) ke liye banti hai. Query ko cached $(K, V)$ se dot-product karke current token predict ho jata hai. Step complexity gir kar seedhe $O(1)$ (overall $O(N)$) ho jati hai.

---

### 2.6 Gantt Chart: The 13-Day Sprint Roadmap

```mermaid
gantt
    title AksharGPT 13-Day Implementation Schedule
    dateFormat  YYYY-MM-DD
    axisFormat  Day %j
    
    section Phase 1 Foundation
    Day 01 Data Prep & Char Tokenizer      :active, d1, 2026-11-01, 1d
    Day 02 Batching & Bigram Baseline       :d2, after d1, 1d
    Day 03 Causal Self-Attention Head       :d3, after d2, 1d
    
    section Phase 2 Model
    Day 04 Multi-Head & MLP Block           :d4, after d3, 1d
    Day 05 Transformer Block & Model Assembly :d5, after d4, 1d
    Day 06 Training Loop & AdamW Optimizer  :d6, after d5, 1d
    
    section Phase 3 Depth
    Day 07 Sampling & Perplexity Eval       :d7, after d6, 1d
    Day 08 Scratch BPE Tokenizer & BPC      :d8, after d7, 1d
    Day 09 KV-Cache Optimization & Bench    :d9, after d8, 1d
    Day 10 Scientific Ablation Studies      :d10, after d9, 1d
    
    section Phase 4 Finish
    Day 11 FastAPI Backend with SSE Streams :d11, after d10, 1d
    Day 12 React Frontend & Pytest Suite    :d12, after d11, 1d
    Day 13 Deployment, README & Pitch Prep  :d13, after d12, 1d
```

---

## 3. FOLDER STRUCTURE

Is project ka directory layout production-grade modularity follow karega. Spaghetti single-file code placement interviews me reject ho jata hai. Har file ka ek single, well-defined responsibility area hai:

```
AksharGPT/
│
├── data/
│   ├── raw/                   # Unprocessed text (e.g. premchand_godan.txt, wikisource_hindi.txt)
│   ├── cleaned/               # Unicode NFC normalized, sanitized text
│   └── tokenized/             # Cached token binaries or vocab files
│
├── backend/
│   ├── __init__.py
│   ├── main.py                # FastAPI entrypoint, CORS, lifespan startup/shutdown, SSE route
│   ├── schemas.py             # Pydantic v2 schemas: GenerateRequest, StreamChunk, ModelStats
│   └── dependencies.py        # Model singleton loader & state manager
│
├── frontend/                  # React + Vite + TypeScript application
│   ├── src/
│   │   ├── components/
│   │   │   ├── PromptInput.tsx       # Textarea with hotkeys (Ctrl+Enter)
│   │   │   ├── ParameterSliders.tsx  # Sliders for Temperature & Top-K
│   │   │   ├── GenerationStream.tsx  # Markdown/typewriter streaming output display
│   │   │   └── MetricsBadge.tsx      # Generation speed (tokens/sec) & memory badge
│   │   ├── App.tsx                   # Main layout container
│   │   ├── main.tsx                  # React DOM mount point
│   │   └── api.ts                    # SSE EventSource / Fetch streaming consumer
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
│
├── tests/
│   ├── test_shapes.py         # Shape assertions for attention, MLP, embeddings, output
│   ├── test_causal_mask.py    # Leakage test: altering future tokens MUST NOT change past logits
│   ├── test_kv_cache.py       # torch.allclose parity check between cached and non-cached forward
│   └── test_api.py            # FastAPI TestClient endpoint & status code tests
│
├── config.py                  # Dataclass configs (ModelConfig, TrainConfig)
├── data.py                    # Dataset loading, Unicode normalization, PyTorch Dataset & DataLoader
├── tokenizer.py               # Character-level tokenizer class (Vocab, Encode, Decode)
├── bpe.py                     # Byte-Pair Encoding from scratch (Merge rules, Byte encoder, Trainer)
├── model.py                   # Pure PyTorch Architecture (Attention, MLP, Block, AksharGPT)
├── train.py                   # Training loop, AdamW, Cosine LR scheduler, Grad Clip, Checkpointing
├── generate.py                # Inference script with temperature, top-k, and KV-cache benchmark
├── notes.md                   # Daily engineering log (Built, Broke, Learned, DSA count)
├── requirements.txt           # Minimal pinned dependencies (torch, fastapi, uvicorn, pydantic, pytest)
├── PROJECT_GUIDE.md           # This comprehensive master blueprint
└── README.md                  # Public repository presentation & benchmarks
```

### Module Responsibilities & System Interactions:
- **`config.py`**: Ek single source of truth jisme `ModelConfig` (n_layer, n_head, n_embd, block_size, vocab_size, dropout) aur `TrainConfig` (lr, batch_size, max_iters, warmup_iters, device) defined hain. Kisi bhi file me hardcoded integers nahi honge.
- **`data.py`**: Disk se raw Hindi text load karta hai, Devanagari specific normalization perform karta hai, sequential 90/10 train/val split banata hai, aur mini-batches $(x, y)$ serve karta hai.
- **`tokenizer.py`**: Initial baseline character tokenizer. Devanagari ke saare unique characters ka vocabulary index maintain karta hai.
- **`bpe.py`**: Day 8 par replace/upgrade karne ke liye custom BPE trainer. Raw bytes par frequent pair merge compute karta hai.
- **`model.py`**: Pure PyTorch module classes. `CausalSelfAttention`, `MLP`, `Block`, aur `AksharGPT`. Is file me koi training logic nahi hogi—sirf forward pass aur optional KV-cache updates.
- **`train.py`**: Model instantiate karta hai, validation loss calculate karta hai, gradient descent step execute karta hai, aur checkpoints `checkpoints/akshar_best.pt` me save karta hai.
- **`generate.py`**: CLI generation tool. Weight file load karke prompt completion generate karta hai aur tokens/second benchmark print karta hai.
- **`backend/`**: PyTorch runtime ko wrap karta hai. Browser ke connection requests ko handle karta hai bina model ko bar-bar reload kiye (model memory me singleton rehta hai).
- **`frontend/`**: Vite + React interface jo model ki raw capabilities ko recruiters ke liye visual aur interactive banata hai.
- **`tests/`**: Automated sanity test suite jo interview me demonstrate karta hai ki tumne architectural correctness mathematically prove ki hai.
- **`notes.md`**: Tumhara personal accountability ledger.
