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
- **Inference Optimization**: Per-token decoding attention cost $O(T^2) \to O(T)$ aur KV-cache implementation ka real hardware impact.
- **Devanagari NLP Edge-Cases**: Unicode normalization (NFC vs NFD), Devanagari nuktas, matras, virama (halant), and character vs byte representation subtleties.
- **Full-Stack ML Deployment**: Model inference state management, SSE vs WebSocket trade-offs, and micro-frontend state synchronization.

---

### 1.4 Mentor Reality Check & Placement Strategy
*Dhyan se suno, junior. February 2027 me campus placement hai. Market competitive hai, aur recruiters 500 bachhon ke resume me 'Spam Classifier', 'Sentiment Analysis with BERT wrapper', ya 'Stock Prediction with LSTM' dekh kar bore ho chuke hain.*

Agar tum kisi interviewer ko bologe: *"Sir, maine HuggingFace pipeline se GPT fine-tune kiya"*, woh turant agle candidate par move kar jayega. Unhe pata hai ki wrapper chalana kisi bhi YouTube video se 2 ghante me seekha ja sakta hai.

Lekin jab tum unke samne whiteboard par khade hokar bolte ho:
> *"Maine Hindi ke Unicode nuances handle karne ke liye scratch se BPE tokenizer likha, decoder-only architecture me Pre-LayerNorm incorporate kiya taaki identity gradient highway maintain rahe, autoregressive decoding me per-token attention cost ko $O(T^2)$ se $O(T)$ reduce karne ke liye KV-cache build kiya aur uski parity `torch.allclose` se verify ki, aur end-to-end SSE streaming pipeline banayi"*

...Tab interviewer samajh jata hai ki tum computer science graduate ho jo fundamentally systems aur math samajhta hai, copy-paste coder nahi.

#### The Dataset-Size vs Model-Size Heuristic (Chinchilla Intuition)
DeepMind ke Chinchilla paper (Hoffmann et al., 2022) me compute-optimal frontier explore kiya gaya tha jahan large LLMs ke liye rule of thumb tha:
$$\text{Tokens} \approx 20 \times \text{Parameters}$$

*Important clarification*: Ye massive scale LLM pretraining compute budget ka empirical frontier tha, hamare chote student model ka koi universal law nahi hai. Lekin iska core intuition hamare liye critical hai: **Data volume ke proportion me hi parameter size rakhna chahiye.**

- **Devanagari Byte Math**: UTF-8 encoding me har Devanagari character **3 bytes** leta hai. 
  Isliye agar tumhara cleaned Hindi corpus **1MB se 5MB** ka hai:
  $$1\text{ MB} \approx 1,000,000 \text{ bytes} \div 3 \approx \mathbf{3.3 \text{ lakh characters}}$$
  $$5\text{ MB} \approx 5,000,000 \text{ bytes} \div 3 \approx \mathbf{16.7 \text{ lakh characters}}$$
  - **Empirical Corpus Measurement (`data/raw/hiwiki_sample.jsonl`)**:
    - Raw file size: **15.57 MB** (1,742 articles)
    - Total characters: **6,024,441 characters (~6.02M)**
    - Total words (whitespace): **1,092,668 words (~1.09M words)**
    - Cleaned words (excl. standalone punct): **1,082,578 words**
    - Unique word vocabulary: **92,045 words**
    - Average word length: **~5.51 characters/word**
- Agar tumhare paas sirf 1MB–2MB text (~3.3 lakh se 7 lakh characters) hai aur tumne **20M parameter** ka model instantiate kar diya, toh model 30-40 epochs me poori training file ko verbatim memorize (overfit) kar lega. Validation loss skyrocket karegi aur validation perplexity explode ho jayegi.
- **Model sizing strict guideline**:
  - **Dataset < 2MB text**: Model size 1M se 2.5M parameters ke beech restrict karo (e.g., $d_{\text{model}}=192, \text{layers}=3, \text{heads}=3$).
  - **Dataset 5MB–20MB text** (Hamara corpus: ~15.5MB / 6.02M chars): Model size **3M se 8M parameters** ke liye optimal hai (e.g., $d_{\text{model}}=384, \text{layers}=6, \text{heads}=6$).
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
    subgraph Without_KVCache ["Naive Generation: Cubic Total Attention O(N^3)"]
        direction TB
        N1["Step 1: Input (t1) -> Full Forward (T=1) -> Generate t2"]
        N2["Step 2: Input (t1, t2) -> Full Forward (T=2) recomputes Q, K, V -> Generate t3"]
        N3["Step 3: Input (t1, t2, t3) -> Full Forward (T=3) recomputes all tokens -> Generate t4"]
        N1 --> N2 --> N3
    end

    subgraph With_KVCache ["KV-Cache Generation: Quadratic Total Attention O(N^2)"]
        direction TB
        K1["Step 1: Input (t1) -> Compute & Cache K1, V1 -> Generate t2"]
        K2["Step 2: Input ONLY (t2) -> Compute Q2, K2, V2 -> Append to Cache -> Generate t3"]
        K3["Step 3: Input ONLY (t3) -> Compute Q3, K3, V3 -> Append to Cache -> Generate t4"]
        K1 --> K2 --> K3
    end
```

#### Walkthrough & Exact Mathematical Comparison:
- **Without KV-cache (Naive)**: 
  - Har naye token ke liye poori sequence shuru se end tak dobara process hoti hai.
  - Step $t$ par Attention compute $O(t^2)$ hota hai aur Linear/MLP layers $O(t)$ compute leti hain.
  - Total $N$ tokens generate karne ka cumulative attention cost: $\sum_{t=1}^N O(t^2) \approx \mathbf{O(N^3)}$ (cubic in generation length)!
- **With KV-cache**: 
  - Past tokens ke Key aur Value tensors GPU VRAM/RAM me cached rehte hain.
  - Step $t$ par model sirf **1 naye token** ($x_t \in \mathbb{R}^{1 \times C}$) par linear projections aur MLP evaluate karta hai $\to \mathbf{O(1)}$ per step!
  - Query vector $Q_{\text{new}} (1 \times d)$ ko cached $K_{\text{all}} (d \times t)$ se dot-product kiya jata hai $\to \mathbf{O(t)}$ per step!
  - **The True Complexity Difference**:
    - Per-token decoding attention cost: $\mathbf{O(T^2) \to O(T)}$.
    - Per-token MLP/Linear projection cost: $\mathbf{O(T) \to O(1)}$.
    - Total attention operations across generating $N$ tokens: $\sum_{t=1}^N O(t) \approx \mathbf{O(N^2)}$ (instead of cubic $O(N^3)$).
  - *Wall-clock throughput speedup ($[X]\times$) will be measured on your RTX 4050 / CPU.*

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

---

## 4. DAILY RULES (APPLY TO EVERY SINGLE DAY)

Placement prep me sabse badi galti hoti hai: *passive consumption*. YouTube video chalu kar li, code dekh liya, aur laga ki sab samajh aa gaya. Jab interview me paper aur pen pakda kar bolenge: *"Write the tensor contraction for multi-head attention"*, tab haath ruk jate hain. 

In 5 rules ko daily 100% follow karna mandatory hai:

### Rule 1: Build By Hand (Zero Copy-Paste)
- Tum code ka har ek character khud type karoge. 
- AI ko tum sirf ek strict senior mentor ki tarah use karoge jo concepts samjhaye, tensor shapes verify kare, ya bugs trace kare. Agar tumne AI se *"write model.py for me"* bola, toh tumne placement se pehle hi haar maan li.
- Har function likhte waqt har intermediate tensor ke aage comment me uski shape likhoge (e.g., `# x: (B, T, C)`).

### Rule 2: The "Explain Test" (Daily Gatekeeper)
- Har din ke session ke aakhri 15 minute me, tum screen aur notes band kar doge.
- Guide me diye gaye **3 Explain-Test Questions** ko loud aawaz me bina dekhe answer karoge jaise samne interviewer baitha ho.
- **Fail Condition**: Agar tum ek bhi question answer nahi kar paye, tum agle din ka kaam start **NAHI** karoge. Agle din wahi concept dobara padhoge aur dobara test doge. Quality > Speed.

### Rule 3: 5-Line Log in `notes.md`
Har din kaam khatam hone par `notes.md` me exact ye 5 lines record hongi:
```markdown
### Day X Log - [Date]
1. Built: [Exact module/function built today]
2. Broke: [Exact bug, shape mismatch, or logical error encountered]
3. Fixed: [How you debugged it and the core lesson learned]
4. DSA: [1-2 LeetCode/GFG problems solved with time/space complexity]
5. Critic Question: [Adversarial question asked to AI and the takeaway]
```

### Rule 4: Protected DSA Routine (Non-Negotiable)
- Tumhara total study time agar 6 ghante hai, toh maximum **2.5 ghante** is ML project ko milenge.
- Bacha hua time **strictly DSA (Striver's SDE Sheet / LeetCode)** aur Core CS subjects (OS, DBMS, CN) ke liye reserve rahega.
- ML me chahe kitna bhi maza aa raha ho, agar LeetCode medium 25 minute me solve nahi ho raha, toh shortlist hone ke baad round-1 me eliminate ho jaoge. Balance is survival.

### Rule 5: The "Critic Step" (Adversarial AI Review)
- Har phase ke aakhri din, tum apna likha hua code AI ko dikha kar ye prompt doge:
  > *"Act as an adversarial Principal ML Engineer. Review this PyTorch code snippet. Do not praise me. Point out every silent bug, memory leak, numerical instability, causality leak, or unidiomatic PyTorch pattern."*
- AI jo flaws bataye, unhe samajh kar fix karoge aur `notes.md` me log karoge.

---

### 4.1 Plan Execution Tiers & The Slip Rule (Realistic 13–18 Day Budget)

College, DSA, aur semester tests ke beech 13 din strict sprint me delay hona naturally possible hai. Isliye project ko 3 clear priority tiers me divide kiya gaya hai:

- **Tier 1: The Core ML Engine (MUST-HAVE / Non-Negotiable)**
  - *Days 1 to 6*: Clean data, Tokenizer, Batching, Causal Attention, Pre-LN Transformer Blocks, Training loop, overfit-one-batch test, best checkpoint.
  - *Rule*: Agar ye solid nahi hai, toh aage badhna mana hai.
- **Tier 2: The Research Depth & Optimization (SHOULD-HAVE)**
  - *Days 7 to 10*: Sampling (Temp/Top-K), Scratch BPE with BPC evaluation, KV-Cache implementation + benchmark, scientific ablations.
  - *Rule*: Yahi tier tumhare project ko generic tutorial copy se alag karke headline project banata hai.
- **Tier 3: The Full-Stack Serving & UI (NICE-TO-HAVE / Packaging)**
  - *Days 11 to 13*: FastAPI backend, React UI, cloud deployment.
  - *The Slip Rule*: Agar Day 6 (optimizer debugging) ya Day 9 (KV-cache index alignment) par extra time lag jaye, toh timeline naturally **15 se 18 din** tak stretch ho sakti hai. 
  - **Kya sacrifice karein?** Agar placement interview paas hai aur time kam bache, toh **React frontend cut kar do** aur FastAPI standard Swagger UI (`/docs`) ya terminal CLI demo serve karo. **DSA kabhi cut nahi hoga, aur KV-cache / Ablations kabhi cut nahi honge.** Robust PyTorch engineering with unit tests frontend se 10x zyada heavy hoti hai!

---

## 5. THE 13-DAY IMPLEMENTATION PLAN

---

### PHASE 1: FOUNDATION (DAYS 1 – 3)

---

### DAY 1: Corpus Curation, Unicode Normalization & Character Tokenizer

#### Today's Goal
Clean public domain Hindi corpus collect karna, Devanagari specific Unicode NFC normalization implement karna, 90/10 sequential train/val split banana, aur scratch se zero-dependency character-level tokenizer (`tokenizer.py`) likhna jo Hindi matras aur characters ko correctly encode/decode kare.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Unicode Normalization (NFC vs NFD) for Devanagari
1. **Intuition**: 
   Imagine karo Hindi me akshar 'कि' likhna hai. Ek tareeka hai ek pre-composed character use karna jisme 'क' aur 'ि' ek saath hain. Dusra tareeka hai pehle base letter 'क' likhna aur uske aage alag se combining matra character chipka dena. Aankhon ko dono identical dikhte hain, lekin computer ke liye dono ke underlying byte sequences alag hote hain! Agar normalise na karo, toh model ek hi akshar ke do alag token bana dega.
2. **What It Is & Why Needed**:
   Unicode me Devanagari characters complex grapheme clusters hote hain (base consonant + virama/halant + matra + nukta). NFD (Normalization Form D) characters ko canonical decompose karta hai (base + combining mark), jabki NFC (Normalization Form C) unhe compose karta hai. Agar raw web text (Wikisource, Wikipedia) use kar rahe ho, toh aadha text NFC me hoga aur aadha NFD me. Tokenizer normalize nahi karega toh vocabulary me duplicate garbage create hoga aur character counts inflate ho jayenge.
3. **The Math / Mechanism**:
   Python standard library `unicodedata.normalize('NFC', text)` use karte hain.
   - Example code representation:
     ```python
     import unicodedata
     normalized_text = unicodedata.normalize('NFC', raw_text)
     ```
4. **Tiny Worked Numeric Example**:
   Consider Hindi letter 'क़' (Qa with nukta):
   - NFD form: `['\u0915', '\u093c']` (2 separate code points: 'क' + combining nukta). Length = 2.
   - NFC form: `['\u0958']` (1 composite code point: 'क़'). Length = 1.
   - Agar NFC normalize nahi kiya, toh model 'क़' ko do alag tokens ('क' aur nukta) ki tarah encode karega jabki baaki jagah ek token ki tarah!
5. **What Breaks Without It**:
   Vocabulary size unnecessarily blow up ho jati hai. Model simple words ke spelling variations me confuse ho jata hai aur generation me broken matras emit karta hai (e.g. standalone matras bina kisi consonant ke).
6. **Common Beginner Mistakes**:
   - Hindi text ko `.lower()` kar dena (Devanagari me lower/upper case exist nahi karta, but English punctuation ya mixed characters mess up ho jate hain).
   - Regex se randomly non-ASCII characters remove kar dena—isse poori Hindi script hi delete ho jati hai kyunki Devanagari Unicode range `\u0900-\u097F` hoti hai!

---

#### Concept 2: Character-Level Tokenizer (`tokenizer.py`)
1. **Intuition**:
   Ek dictionary jisme har unique akshar aur punctuation ko ek unique integer ID de di jaye, aur wapas ID aane par akshar mil jaye. Jaise school roll numbers: Roll No 1 = 'अ', Roll No 2 = 'आ'.
2. **What It Is & Why Needed**:
   Neural networks floating-point tensors par math karte hain, raw strings par nahi. Tokenizer text string ko integer IDs ke sequence me transform karta hai (`encode`), aur model ke output integer IDs ko readable text me convert karta (`decode`). Character-level tokenizer ka fayda ye hai ki iski vocabulary bohot chhoti hoti hai (~100–150 tokens), isliye embedding layer bohot lightweight rehti hai.
3. **The Math / Formulation & Shapes**:
   - Unique characters set: $V = \text{sorted}(\text{list}(\text{set}(\text{text})))$
   - $\text{vocab\_size} = |V|$
   - Mapping tables: $\text{stoi}: \text{char} \to \text{int}$, $\text{itos}: \text{int} \to \text{char}$
   - Encode function:
     $$\text{encode}(S) = [\text{stoi}[c] \text{ for } c \in S], \quad \text{Output Shape: 1D Tensor } (L,)$$
   - Decode function:
     $$\text{decode}(T) = \text{"".join}([\text{itos}[i] \text{ for } i \in T])$$
4. **Tiny Worked Numeric Example**:
   - Text: `"राम"`
   - Unique chars: `['म', 'र', 'ा']` $\to$ Sorted Vocab: `0: 'म', 1: 'र', 2: 'ा'`
   - String `"राम"` me characters hain: `'र'`, `'ा'`, `'म'`
   - $\text{encode}(\text{"राम"}) = [1, 2, 0]$
   - $\text{decode}([1, 2, 0]) = \text{"राम"}$
5. **What Breaks Without It**:
   Agar unknown character handle nahi hua (KeyError) toh training ya inference crash ho jayegi. Agar `itos` aur `stoi` out-of-sync hue, toh model garbage emit karega.
6. **Common Beginner Mistakes**:
   - Train aur validation split karne se pehle vocabulary calculate na karna, ya validation set me naye characters aane par crash hona. (Rule: Vocabulary poore corpus se extract karo, ya ek `<unk>` token define karo).
   - Random train/test split kar dena (NLP me sequential split mandatory hai taaki sequence continuity maintain rahe).

---

#### Input/Output Tensor Shapes
- Raw Text Input: String (e.g., length $N = 500,000$ characters).
- Tokenized Dataset Tensor: `torch.tensor(..., dtype=torch.long)` $\to$ Shape: `(N,)`.
- Train Split: `data[:int(0.9*N)]` $\to$ Shape: `(0.9N,)`.
- Val Split: `data[int(0.9*N):]` $\to$ Shape: `(0.1N,)`.

#### Common Beginner Mistakes
- Text file ko UTF-8 me open na karna on Windows (`open('file.txt', 'r', encoding='utf-8')` likhna zaroori hai, warna Windows default `cp1252` encoding me Devanagari corrupt kar dega).
- Train/Val split randomly `train_test_split` (scikit-learn) se karna. Text sequential hota hai; random shuffle karne se train data se context val data me leak ho jata hai.

#### Sanity Check To Run
```python
# Sanity check in terminal
from tokenizer import CharTokenizer
tok = CharTokenizer(text)
sample = "नमस्ते दुनिया 123!"
assert tok.decode(tok.encode(sample)) == sample, "Decode failed to reconstruct original string!"
print(f"Vocab size: {tok.vocab_size} | Clean test passed.")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: NFD aur NFC Unicode normalization me kya difference hai, aur Hindi Devanagari me NFC na karne par tokenizer me kya problem aati hai?
   - *Model Answer*: NFD characters ko base letter aur combining accents/matras me decompose karta hai, jabki NFC unhe standard single composite glyphs me combine karta hai. Agar normalize na karein, toh identical dikhne wale Devanagari akshar (jaise nukta wale akshar) alag-alag byte sequences me encode honge, jisse vocabulary inflate hogi aur duplicate tokens banenge.
2. **Question**: NLP me dataset ko random shuffle karke train/val split kyu nahi karte?
   - *Model Answer*: Language inherently sequential aur contextual hoti hai. Random shuffling karne se ek hi paragraph ya story ke sentences train aur val sets me scatter ho jate hain, jisse model validation data ko memorize kar leta hai (data contamination) aur true generalization test nahi ho pata.
3. **Question**: Character-level tokenizer ka main advantage aur main disadvantage kya hai compared to subword tokenizers?
   - *Model Answer*: Advantage: Vocabulary size bohot chhota hota hai (~100 tokens), zero out-of-vocabulary (OOV) issue hota hai, aur embedding parameter count minimal rehta hai. Disadvantage: Sequence length bohot lambi ho jati hai (ek word 5-8 tokens leta hai), jisse context window jaldi exhaust ho jati hai aur attention ki quadratic memory cost badh jati hai.

#### Expected Output at End of Day
- Cleaned Hindi text file `data/cleaned/corpus.txt` saved in UTF-8 format.
- Working `tokenizer.py` with `encode()` and `decode()` methods.
- Printed vocabulary size (typically 80–130 unique characters for clean Hindi text).
- Successful round-trip encoding/decoding test script execution.

---

### DAY 2: Autoregressive Batching & The Bigram Baseline

#### Today's Goal
Autoregressive next-token prediction ka batching mechanism (`block_size`, `batch_size`) implement karna, input-target index shifting $(x_t \to y_t = x_{t+1})$ samajhna, ek zero-attention Bigram baseline train karna, aur verify karna ki initial random loss exactly theoretical baseline $-\ln(1/V) = \ln(V)$ se match karti hai.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Autoregressive Batching & Context Window Shifting
1. **Intuition**:
   Socho tum ek bachhe ko sentence padhna sikha rahe ho. Tum ungli se ek-ek word cover karte ho: "Bharat" dikhaya, bola agla guess karo ("ka"). Fir "Bharat ka" dikhaya, bola agla guess karo ("samvidhan"). Ek hi sequence me $T$ alag-alag training examples chhipe hote hain!
2. **What It Is & Why Needed**:
   Transformers parallel training ke liye design kiye gaye hain. Agar context length `block_size = T` hai, toh input tensor $x$ me tokens $0$ se $T-1$ honge, aur target tensor $y$ me tokens $1$ se $T$ honge. Is tarah se ek single forward pass me model ko sequence ke har prefix length $(1, 2, \dots, T)$ se agla token predict karne ki training milti hai.
3. **The Math / Formulation & Shapes**:
   Given 1D token tensor of length $N$:
   - Random starting indices: $i \sim \text{Uniform}(0, N - T - 1)$ for batch dimension $B$.
   - Input batch $x \in \mathbb{Z}^{B \times T}$: $x[b] = \text{data}[i : i + T]$
   - Target batch $y \in \mathbb{Z}^{B \times T}$: $y[b] = \text{data}[i + 1 : i + T + 1]$
   - Notice: $y[b, t] = x[b, t+1]$. Target exactly 1 time-step right-shifted hai.
4. **Tiny Worked Numeric Example**:
   - Sequence: `[10, 20, 30, 40, 50]` with $T=3$:
   - Input $x = [10, 20, 30]$
   - Target $y = [20, 30, 40]$
   - In step 1: Given `[10]`, predict `20`.
   - In step 2: Given `[10, 20]`, predict `30`.
   - In step 3: Given `[10, 20, 30]`, predict `40`.
5. **What Breaks Without It**:
   Agar target $y$ ko shift na karo ($y = x$), toh model identity function seekh lega (current token ko hi output me copy kar dega). Loss zero ho jayegi lekin generation ke waqt model infinite loop me ek hi token repeat karega!
6. **Common Beginner Mistakes**:
   - Off-by-one error: Index $i + T + 1$ out of bounds chale jana array ke end me.
   - Batching me PyTorch tensors ko GPU/CPU device par move karna bhool jana.

---

#### Concept 2: The Expected Random-Guess Loss ($\ln(V)$)
1. **Intuition**:
   Agar ek bag me 100 alag-alag color ki balls hain aur tum aankh band karke guess karo, toh sahi guess karne ki probability $\frac{1}{100}$ hai. Model agar untrained hai, toh uske liye saare vocab tokens equally likely hote hain.
2. **What It Is & Why Needed**:
   Cross-entropy loss ka formula hota hai:
   $$\mathcal{L} = -\sum_{i=1}^{V} y_i \log(p_i)$$
   Uninitialized weights ke saath, saare $V$ logits lagbhag 0 hote hain. Softmax probability har token ke liye uniform hoti hai:
   $$p_i = \frac{e^0}{\sum_{j=1}^V e^0} = \frac{1}{V}$$
   Isliye initial expected loss exactly hoti hai:
   $$\mathcal{L}_{\text{init}} = -\log\left(\frac{1}{V}\right) = \ln(V)$$
3. **The Math / Shapes**:
   - Logits: $(B, T, V)$
   - Targets: $(B, T)$
   - Flatten for PyTorch `F.cross_entropy`: Logits $\to (B \cdot T, V)$, Targets $\to (B \cdot T)$
   - Expected loss: $\ln(V)$.
4. **Tiny Worked Numeric Example**:
   - Agar Vocabulary size $V = 65$:
   - $\mathcal{L}_{\text{init}} = \ln(65) \approx 4.174$
   - Agar tumhara model initial step par loss $12.5$ de raha hai, iska matlab initialization me variance bohot high hai (exploding logits). Agar loss $0.05$ de raha hai, iska matlab target label leak ho chuka hai!
5. **What Breaks Without It**:
   Agar tum bina is baseline ko check kiye training start kar doge, toh silent bugs (jaise wrong loss masking ya improper Softmax temperature) pakad me nahi aayenge.
6. **Common Beginner Mistakes**:
   - `F.cross_entropy` me raw logits pass karne ke bajaye pehle se `F.softmax` laga dena. PyTorch ka `cross_entropy` function mathematically stable `log_softmax` internal implement karta hai. Dobara softmax lagane se double-softmax bug create hota hai!

---

#### Input/Output Tensor Shapes
- Batch Dataloader:
  - Input $x$: `torch.Size([B, T])` of type `torch.long`
  - Target $y$: `torch.Size([B, T])` of type `torch.long`
- Bigram Model:
  - Input $x$: `(B, T)`
  - Embedding lookup: `(B, T, V)`
  - Loss: scalar `torch.Size([])`

#### Sanity Check To Run
```python
# Verify batch shift and random loss
x, y = get_batch('train', block_size=8, batch_size=4)
for t in range(x.shape[1]):
    print(f"Context: {x[0, :t+1].tolist()} ----> Target: {y[0, t].item()}")
assert (x[0, 1:] == y[0, :-1]).all(), "Target is not shifted by exactly +1 token!"

# Theoretical loss sanity check
expected_loss = math.log(vocab_size)
initial_loss = model(x, y)[1].item()
print(f"Expected: {expected_loss:.3f} | Got: {initial_loss:.3f}")
assert abs(initial_loss - expected_loss) < 0.3, "Model initialization variance is too high!"
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Next-token prediction training me input $x$ aur target $y$ ke indices me kya exact mathematical relation hota hai, aur ye parallel training me kaise help karta hai?
   - *Model Answer*: Target $y$, input $x$ se exactly ek position right-shifted hota hai: $y[b, t] = x[b, t+1]$. Isse ek sequence of length $T$ me model parallelly $T$ alag-alag prefix prediction steps seekhta hai bina kisi sequential loop ke.
2. **Question**: Agar vocabulary size $V=120$ hai, toh training ke sabse pehle step par expected cross-entropy loss kitni honi chahiye aur kyu?
   - *Model Answer*: Initial loss $\ln(120) \approx 4.787$ honi chahiye. Uninitialized network me saare output logits lagbhag equal hote hain, jisse Softmax har token ko $1/V$ probability assign karta hai. Cross-entropy $-\ln(1/V) = \ln(V)$ banti hai.
3. **Question**: PyTorch ke `nn.CrossEntropyLoss` ko pass karte waqt logits ka shape $(B, T, V)$ aur targets ka shape $(B, T)$ hone par kya transformation zaroori hai?
   - *Model Answer*: PyTorch cross-entropy loss expect karta hai 2D input $(N, C)$ aur 1D target $(N)$. Isliye logits ko $(B \cdot T, V)$ me view/reshape karna padta hai aur targets ko $(B \cdot T)$ me flatten karna padta hai.

#### Expected Output at End of Day
- Working batch generator function `get_batch(split)` returning $(x, y)$ tensors.
- Verified target shift assertion test passed.
- Simple `BigramLanguageModel` trained for 500 steps, with loss dropping from $\ln(V) \approx 4.5$ to ~3.2.

---

### DAY 3: Single Self-Attention Head with Causal Mask

#### Today's Goal
Transformer ka sabse critical mathematical component—**Scaled Dot-Product Self-Attention**—ek single head ke roop me implement karna (`CausalSelfAttention`), Query-Key-Value projection samajhna, causal upper-triangular masking manually verify karna, aur intermediate tensor shapes print karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Scaled Dot-Product Self-Attention (Query, Key, Value)
1. **Intuition**:
   Socho tum ek library me ho (Database). 
   - **Query ($Q$)**: Tumhara sawal ("Mujhe Premchand ke upanyas chahiye").
   - **Key ($K$)**: Library ki har book ke cover par likha topic title.
   - **Value ($V$)**: Har book ke andar ka actual content.
   Tum apna sawal ($Q$) har book ke title ($K$) se match karte ho. Jiska match score (dot product) sabse high hota hai, tum us book ke content ($V$) ko sabse zyada dhyan se padhte ho. Self-attention me sentence ka har token baaki saare tokens ke liye simultaneously Query, Key, aur Value banta hai!
2. **What It Is & Why Needed**:
   RNNs information ko sequential hidden state me compress karte the, jisse 20-30 tokens ke baad purana context bhool jate the (vanishing gradient). Self-attention har token ko sequence ke kisi bhi doosre token se direct $O(1)$ distance par information pull karne ki freedom deta hai.
3. **The Math / Formulation & Shapes**:
   Input activations $X \in \mathbb{R}^{B \times T \times C}$:
   - Projections:
     $$Q = X W_Q, \quad K = X W_K, \quad V = X W_V \quad (W_Q, W_K \in \mathbb{R}^{C \times d_k}, W_V \in \mathbb{R}^{C \times d_v})$$
   - Dot-product similarity scores:
     $$S = Q K^T \in \mathbb{R}^{B \times T \times T}$$
   - Scaling factor $\frac{1}{\sqrt{d_k}}$:
     $$S_{\text{scaled}} = \frac{Q K^T}{\sqrt{d_k}}$$
   - Attention Weights:
     $$A = \text{Softmax}(S_{\text{scaled}}) \in \mathbb{R}^{B \times T \times T} \quad (\text{along last dimension})$$
   - Output context vector:
     $$\text{Out} = A V \in \mathbb{R}^{B \times T \times d_v}$$
4. **Tiny Worked Numeric Example**:
   Maano $T=3$ tokens, $d_k=2$:
   - $Q = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$, $K = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 0 & 1 \end{bmatrix}$
   - $Q K^T = \begin{bmatrix} 1 & 1 & 0 \\ 0 & 1 & 1 \\ 1 & 2 & 1 \end{bmatrix}$
   - Scale by $\sqrt{2} \approx 1.414$:
     $S_{\text{scaled}} = \begin{bmatrix} 0.707 & 0.707 & 0 \\ 0 & 0.707 & 0.707 \\ 0.707 & 1.414 & 0.707 \end{bmatrix}$
   - Har row par Softmax calculate hota hai, jiska sum 1.0 banta hai. Ye weights $V$ ke rows ka weighted average nikaalte hain.
5. **What Breaks Without It**:
   Bina scaling factor $\frac{1}{\sqrt{d_k}}$ ke, jab embedding dimension $d_k$ bada hota hai (e.g. 64 ya 128), toh dot product ke values bohot large ho jate hain. Badi values par Softmax ke gradients extremely small (vanish) ho jate hain, jisse model training freeze ho jati hai!
6. **Common Beginner Mistakes**:
   - $Q @ K$ multiply kar dena instead of $Q @ K^T$ (matrix dimensions $(T, d_k) \times (d_k, T) \to (T, T)$ match nahi honge).
   - Softmax dimension galat set kar dena (`dim=-1` hona chahiye, taaki har row 1 par sum ho).

---

#### Concept 2: The Causal (Autoregressive) Mask
1. **Intuition**:
   Agar tum exam de rahe ho aur tumhe pehle se answer key dikh jaye, toh tum apna dhyan sawal solve karne par nahi, copy karne par lagaoge. Causal mask ek "blindfold" hai jo token ko future tokens dekhne se rokta hai. Token 2 sirf token 0 aur 1 dekh sakta hai; token 3 future token 4 ko cheat nahi kar sakta.
2. **What It Is & Why Needed**:
   Training ke waqt poora sequence $(T \text{ tokens})$ parallel pass hota hai. Agar mask na lagaya jaye, toh token $t$ token $t+1$ ko dekh kar instantly predict kar dega. Generation ke waqt future tokens hote hi nahi hain, isliye model completely fail ho jayega.
3. **The Math / Formulation & Shapes**:
   Ek lower-triangular matrix $M \in \mathbb{R}^{T \times T}$ banate hain:
   $$M_{i, j} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$
   Matrix addition before Softmax:
   $$\tilde{S}_{i, j} = S_{i, j} + M_{i, j}$$
   Jab Softmax lagta hai:
   $$e^{-\infty} = 0 \implies A_{i, j} = 0 \quad \forall j > i$$
4. **Tiny Worked Numeric Example**:
   Raw scores for $T=3$:
   $$S = \begin{bmatrix} 2.1 & 4.5 & 1.2 \\ 1.0 & 3.2 & 5.1 \\ 0.5 & 2.2 & 3.8 \end{bmatrix}$$
   Apply causal mask ($-\infty$ on upper triangle):
   $$\tilde{S} = \begin{bmatrix} 2.1 & -\infty & -\infty \\ 1.0 & 3.2 & -\infty \\ 0.5 & 2.2 & 3.8 \end{bmatrix}$$
   Softmax row-wise:
   $$A = \begin{bmatrix} 1.0 & 0.0 & 0.0 \\ 0.10 & 0.90 & 0.0 \\ 0.03 & 0.18 & 0.79 \end{bmatrix}$$
   First token only attends to itself. Second attends to token 0 and 1. Zero information leaks from future!
5. **What Breaks Without It**:
   Model forward pass me zero loss achieve kar lega kuch hi steps me, lekin generation ke waqt total gibberish loop produce karega.
6. **Common Beginner Mistakes**:
   - `0.0` se mask karna instead of $-\infty$ (`-inf` ya `-1e9`). Agar 0 daloge, toh $e^0 = 1$, aur future tokens ko non-zero probability mil jayegi!
   - Mask ko PyTorch register buffer me save na karna (`self.register_buffer('tril', ...)`), jisse model `.to(device)` karne par mask CPU par reh jata hai aur crash hota hai.

---

#### Input/Output Tensor Shapes
- Input $X$: `(B, T, C)`
- Projections $Q, K, V$: `(B, T, head_size)`
- Raw Attention Matrix $Q @ K^T$: `(B, T, T)`
- Masked & Softmax Weights: `(B, T, T)`
- Value Contraction Output: `(B, T, head_size)`

#### Sanity Check To Run
```python
# Causal Attention Leakage Sanity Check
head = SingleHeadAttention(C=32, head_size=16, block_size=8)
x = torch.randn(2, 8, 32)
out = head(x)
assert out.shape == (2, 8, 16), f"Wrong output shape: {out.shape}"

# Leakage check: Change future tokens and check if past output changes
x_modified = x.clone()
x_modified[:, 5:, :] = torch.randn(2, 3, 32) # Change tokens 5, 6, 7
out_modified = head(x_modified)
# Past tokens (0 to 4) MUST be identical
diff = (out[:, :5, :] - out_modified[:, :5, :]).abs().max().item()
assert diff < 1e-6, f"Causality LEAK detected! Future affected past with diff: {diff}"
print("Causal mask passed: Zero future information leakage!")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Scaled dot-product attention me $\frac{1}{\sqrt{d_k}}$ se scale kyu karte hain? Mathematical justification kya hai?
   - *Model Answer*: Agar do independent random vectors jinki mean 0 aur variance 1 hai unka dot product karein, toh unke sum ki variance $d_k$ ho jati hai. Badi $d_k$ values par dot products bohot bade ho jate hain, jisse Softmax function extreme tails par saturate ho jata hai aur uske gradients zero (vanish) ho jate hain. $\sqrt{d_k}$ se divide karne par variance wapas 1 par scale ho jati hai.
2. **Question**: Causal mask me future positions ko `0` ke bajaye `-inf` se replace kyu kiya jata hai?
   - *Model Answer*: Softmax operation exponentiation ($e^z$) use karta hai. Agar future positions ko 0 kiya jaye, toh $e^0 = 1$ ban jata hai, jisse unhe active attention weight mil jata hai. Jab hum $-\infty$ set karte hain, toh $e^{-\infty} = 0$ hota hai, jo strictly guarantee karta hai ki future tokens ka attention probability distribution me contribution exactly zero ho.
3. **Question**: Self-attention matrix $A \in \mathbb{R}^{T \times T}$ ka time aur memory complexity sequence length $T$ ke sath kaise scale hota hai, aur iska generation par kya impact hota hai?
   - *Model Answer*: Matrix multiplication $Q @ K^T$ aur store hone wali attention weights matrix dono ka size $T \times T$ hota hai, isliye compute aur memory dono $O(T^2)$ quadratically scale hote hain. Badi context lengths par memory consumption explode ho jata hai.

#### Expected Output at End of Day
- Working `SingleHeadAttention` PyTorch module.
- Printed shapes at every step showing `(B, T, C) -> (B, T, head_size)`.
- Verified causality test script passing with `< 1e-6` difference.

---

### PHASE 2: MODEL ARCHITECTURE (DAYS 4 – 6)

---

### DAY 4: Multi-Head Attention & The MLP Block

#### Today's Goal
Single-head attention ko **Multi-Head Attention (MHA)** me expand karna using parallel matrix batching, linear output projection $W_o$ implement karna, aur Transformer block ka dusra major component—**Feed-Forward MLP (with GELU activation)**—build karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Multi-Head Attention (MHA)
1. **Intuition**:
   Agar tum ek Hindi kavita padh rahe ho, ek single dhyan (head) kaafi nahi hota. Ek head rhyming scheme aur matra patterns track karega, dusra head grammatical subject-verb agreement track karega, aur teesra head metaphorical meaning track karega. Multi-head attention model ko alag-alag representation subspaces me simultaneously attend karne ki capability deta hai.
2. **What It Is & Why Needed**:
   Single head attention average out ho jata hai. Multi-Head Attention embedding dimension $C$ ko $n_h$ heads me split karta hai ($d_k = C / n_h$). Har head independently $Q, K, V$ compute karta hai. Saare heads ke outputs ko concatenate karke final linear layer $W_o$ se guzaara jata hai.
3. **The Math / Formulation & Shapes**:
   $$Q, K, V \in \mathbb{R}^{B \times n_h \times T \times d_k}$$
   $$\text{head}_i = \text{Attention}(Q_i, K_i, V_i) \in \mathbb{R}^{B \times T \times d_k}$$
   $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_{n_h}) W_o \in \mathbb{R}^{B \times T \times C}$$
   where $W_o \in \mathbb{R}^{C \times C}$.
4. **Tiny Worked Numeric Example**:
   Let $C = 4$, $n_h = 2 \implies d_k = 2$.
   - Input shape: $(B=1, T=3, C=4)$.
   - Head 1 computes context of size $(1, 3, 2)$.
   - Head 2 computes context of size $(1, 3, 2)$.
   - Concat along channel: $(1, 3, 2 + 2) = (1, 3, 4)$.
   - Multiply with $W_o (4 \times 4) \to$ Output shape: $(1, 3, 4)$.
5. **What Breaks Without It**:
   Bina $W_o$ output projection ke, alag-alag heads ka information combine nahi hota (woh isolated rehte hain). Agar loop me alag-alag linear layers use karoge har head ke liye, toh training extremely slow ho jayegi (must use parallel projection!).
6. **Common Beginner Mistakes**:
   - Python `for` loop se heads calculate karna. Industry standard approach ek single large linear layer se $3C$ dimensions project karke use `(B, T, n_h, d_k).transpose(1, 2)` me view karna hai.
   - Reshape karte waqt `.contiguous()` call na karna, jisse PyTorch memory layout runtime error de deta hai.

---

#### Concept 2: The Feed-Forward MLP Block & GELU
1. **Intuition**:
   Attention sirf tokens ke beech information exchange (communication) karta hai. Lekin information milne ke baad har token ko akele baith kar sochna aur process (computation) karna hota hai. MLP block har token ke context representation ko non-linearly transform aur refine karta hai.
2. **What It Is & Why Needed**:
   Attention ek linear combination of values hota hai (Softmax ke alawa). Agar sirf attention lagayein, toh model complex non-linear interactions model nahi kar payega. MLP block do linear transformations aur ek non-linear activation use karta hai, jisme intermediate dimension standard $4 \times C$ expand hota hai.
3. **The Math / Formulation & Shapes**:
   $$\text{MLP}(x) = (\text{GELU}(x W_1 + b_1)) W_2 + b_2$$
   - $x \in \mathbb{R}^{B \times T \times C}$
   - $W_1 \in \mathbb{R}^{C \times 4C} \implies \text{Expansion}$
   - $W_2 \in \mathbb{R}^{4C \times C} \implies \text{Projection back}$
   - **GELU (Gaussian Error Linear Unit)**:
     $$\text{GELU}(z) = z \cdot \Phi(z) = z \cdot P(Z \le z), \quad Z \sim \mathcal{N}(0, 1)$$
     Approximation:
     $$\text{GELU}(z) \approx 0.5z \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \left(z + 0.044715 z^3\right)\right)\right)$$
4. **Tiny Worked Numeric Example**:
   - ReLU negative inputs ko completely 0 kar deta hai (dead neurons).
   - GELU for $z = -1.0$: $\text{GELU}(-1.0) \approx -0.1587$ (smooth curvature, non-zero gradient).
   - GELU for $z = 2.0$: $\text{GELU}(2.0) \approx 1.9545$.
5. **What Breaks Without It**:
   Agar ReLU use karein, toh transformer training me dead neurons ki wajah se representation capacity drop hoti hai. Agar expansion factor $4\times$ hata kar $1\times$ kar dein, toh model capacity drastically gir jati hai aur loss plateau kar jati hai.
6. **Common Beginner Mistakes**:
   - MLP ko sequence dimension ($T$) par apply kar dena. MLP **token-wise** (channel dimension $C$) par independently apply hota hai!

---

#### Input/Output Tensor Shapes
- Multi-Head Attention:
  - Input $X$: `(B, T, C)`
  - Internal $Q, K, V$: `(B, n_h, T, d_k)` where $d_k = C / n_h$
  - Output after $W_o$: `(B, T, C)`
- MLP Block:
  - Input: `(B, T, C)`
  - Hidden Layer: `(B, T, 4C)`
  - Output: `(B, T, C)`

#### Sanity Check To Run
```python
# Multi-Head and MLP shape verification
B, T, C, n_h = 4, 16, 64, 4
mha = MultiHeadAttention(n_embd=C, n_head=n_h, block_size=T)
mlp = MLP(n_embd=C, dropout=0.1)

x = torch.randn(B, T, C)
out_mha = mha(x)
out_mlp = mlp(out_mha)

assert out_mha.shape == (B, T, C), f"MHA shape mismatch: {out_mha.shape}"
assert out_mlp.shape == (B, T, C), f"MLP shape mismatch: {out_mlp.shape}"
print("MHA and MLP shapes verified successfully!")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Multi-Head Attention me $n_h$ alag-alag linear layers use karne ke bajaye ek single projection layer use karke reshape karna computationally superior kyu hai?
   - *Model Answer*: Single projection layer saare heads ke $Q, K, V$ ko ek single large contiguous matrix multiplication (`x @ W`) me parallel execute karti hai, jo GPU ke tensor cores par highly optimized hoti hai. Multiple individual heads ko loop me run karna kernel launch overhead badhata hai aur GPU compute parallelism ko throttle karta hai.
2. **Question**: MLP block me intermediate hidden dimension ko $4 \times C$ expand karke wapas $C$ me contract kyu kiya jata hai?
   - *Model Answer*: Ye expansion-contraction architecture (autoencoder-style) model ko higher-dimensional space me features ko disentangle karne aur complex non-linear combinations model karne ki representational capacity deta hai, bina saare Transformer layers ke residual stream dimension ko inflate kiye.
3. **Question**: GELU activation function ReLU ke comparison me modern LLMs me kyu prefer kiya jata hai?
   - *Model Answer*: ReLU negative inputs ke liye exact 0 slope deta hai, jisse neurons permanently deactivate ("dead ReLU" problem) ho sakte hain. GELU smooth aur non-monotonic hota hai, jo small negative values ke liye small negative gradients allow karta hai, jisse optimization landscape stable aur robust rehta hai.

#### Expected Output at End of Day
- Implemented `MultiHeadAttention` module with zero Python for-loops over heads.
- Implemented `MLP` module with expansion factor 4 and `nn.GELU()`.
- Clean test run verifying tensor shape invariance `(B, T, C) -> (B, T, C)`.

---

### DAY 5: The Full Transformer Architecture & Parameter Count

#### Today's Goal
Transformer block assemble karna (Pre-LayerNorm + Residual Connections), Token Embeddings aur Positional Embeddings ko bind karna, full `AksharGPT` model assemble karna with final LM Head, aur exact theoretical parameter formula derive karke PyTorch parameter count se verify karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Pre-LayerNorm vs Post-LayerNorm & Residual Highway
1. **Intuition**:
   Ek multi-floor building socho. Post-LN purana elevator system tha jisme har floor ke darwaze par security guard khada tha jo traffic ko rokk deta tha (gradient vanish ho jata tha). Pre-LN me ek central uninterrupted emergency staircase (Residual stream) seedhe ground floor se terrace tak khuli rehti hai; guard sirf side rooms (sub-layers) ke entrance par khada hota hai.
2. **What It Is & Why Needed**:
   Original 2017 paper me Post-LN use hua tha: $x_{l+1} = \text{LN}(x_l + \text{SubLayer}(x_l))$. Isme deep networks me gradients explode ya vanish hote the, jisse aggressive learning rate warmup zaroori tha. Modern GPT models **Pre-LN** use karte hain:
   $$x_{l+1} = x_l + \text{SubLayer}(\text{LN}(x_l))$$
   Isme residual stream $x_0 + x_1 + \dots$ directly unscaled add hota hai, ensuring identity gradient flow.
3. **The Math / Formulation & Shapes**:
   Inside one Block:
   $$x_1 = x + \text{MHA}(\text{LayerNorm}_1(x))$$
   $$x_{\text{out}} = x_1 + \text{MLP}(\text{LayerNorm}_2(x_1))$$
   Notice: Input $x$ direct add ho raha hai. Shape hamesha `(B, T, C)` preserve rehti hai.
4. **Tiny Worked Numeric Example**:
   Backpropagation gradient flow:
   $$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial x_{\text{out}}} \cdot \frac{\partial x_{\text{out}}}{\partial x} = \frac{\partial \mathcal{L}}{\partial x_{\text{out}}} \left( I + \frac{\partial \text{SubLayer}}{\partial x} \right)$$
   Identity matrix $I$ guarantee karta hai ki chahe sub-layer ke weights kitne bhi small ya saturated ho jayein, gradient kam se kam $1.0$ factor ke sath pichhle layer tak pahunchega!
5. **What Breaks Without It**:
   Bina residual connections ke, 4-6 layers se deeper transformer train hi nahi ho sakta—gradients pehle hi layer par vanish ho jate hain aur loss drop hona band ho jati hai.
6. **Common Beginner Mistakes**:
   - Pre-LN lagate waqt final output block ke baad ek aakhri `LayerNorm` lagana bhool jana. Since Pre-LN me additions accumulate hoti rehti hain, final output ka variance $N$ blocks ke baad badh jata hai, isliye final LM Head se pehle `ln_f(x)` lagana mandatory hota hai.

---

#### Concept 2: Positional Embeddings & Permutation Invariance
1. **Intuition**:
   Hindi me do sentences dekho:
   - "Raam ne Raavan ko maara."
   - "Raavan ne Raam ko maara."
   Dono me exact same words hain, lekin matlab 180-degree opposite hai! Transformer attention bag-of-words ki tarah permutation invariant hota hai (order ka pata nahi chalta). Tokens ko position batane ke liye hum har position index ($0, 1, \dots, T-1$) ko ek spatial vector dete hain.
2. **What It Is & Why Needed**:
   Self-attention equation $Q K^T$ me tokens ki order ka koi component nahi hota. Position $0$ aur Position $5$ agar identical token hain, toh unke representations identical honge. Learned positional embedding table $W_p \in \mathbb{R}^{T \times C}$ har time index ko ek learnable vector deti hai, jise token embedding me add kiya jata hai.
3. **The Math / Formulation & Shapes**:
   - Token IDs $x \in \mathbb{Z}^{B \times T}$
   - Token Embedding: $E_{\text{tok}} = \text{Embedding}(x, W_e) \in \mathbb{R}^{B \times T \times C}$
   - Position indices $pos = [0, 1, \dots, T-1] \in \mathbb{Z}^T$
   - Position Embedding: $E_{\text{pos}} = \text{Embedding}(pos, W_p) \in \mathbb{R}^{T \times C}$
   - Combined Input:
     $$X_0 = E_{\text{tok}} + E_{\text{pos}} \in \mathbb{R}^{B \times T \times C} \quad (\text{via broadcasting})$$
4. **Tiny Worked Numeric Example**:
   Let $T=2, C=3$.
   - $E_{\text{tok}} = \begin{bmatrix} [0.1, 0.2, 0.3] \\ [0.4, 0.5, 0.6] \end{bmatrix}$
   - $E_{\text{pos}} = \begin{bmatrix} [0.01, 0.01, 0.01] \\ [0.02, 0.02, 0.02] \end{bmatrix}$
   - $X_0 = \begin{bmatrix} [0.11, 0.21, 0.31] \\ [0.42, 0.52, 0.62] \end{bmatrix}$
5. **What Breaks Without It**:
   Model sentences ke word order ko bilkul nahi samajh pata. Text generation me words jumbled order me emit hote hain.
6. **Common Beginner Mistakes**:
   - Position embedding ko concatenate kar dena instead of add karna. (Paper adds them so that channel capacity $C$ remains constant).

---

#### Concept 3: Parameter Counting Formula
Transformer ke parameters ka exact formula interview me zaroor pucha jata hai:
- **Embeddings**:
  - Token Embeddings: $V \times C$
  - Position Embeddings: $T_{\text{max}} \times C$
- **Per Transformer Block** ($N$ layers):
  - Attention:
    - $Q, K, V$ Projections: $3 \times (C \times C + C)$ (weights + biases)
    - Output Projection $W_o$: $C \times C + C$
    - Total Attn $\approx 4 C^2$
  - MLP:
    - Linear 1 ($C \to 4C$): $C \times 4C + 4C = 4C^2 + 4C$
    - Linear 2 ($4C \to C$): $4C \times C + C = 4C^2 + C$
    - Total MLP $\approx 8 C^2$
  - LayerNorms: $2 \times (2C) = 4C$ ($\gamma$ and $\beta$)
  - Total per Block $\approx 12 C^2$
- **Final LayerNorm & LM Head**:
  - Final LN: $2C$
  - LM Head ($C \to V$): $C \times V$ (agar weight tying nahi use kar rahe)
- **Grand Total Formula**:
  $$\text{Params} \approx V \cdot C + T \cdot C + N \times (12 C^2) + C \cdot V$$

---

#### Input/Output Tensor Shapes
- `AksharGPT` Model:
  - Input `idx`: `(B, T)` integer tensor
  - Embeddings ($E_{\text{tok}} + E_{\text{pos}}$): `(B, T, C)`
  - Through $N$ Blocks: `(B, T, C)`
  - Final LayerNorm `ln_f`: `(B, T, C)`
  - LM Head Output (`logits`): `(B, T, V)`

#### Sanity Check To Run
```python
# Verify full model forward pass & parameter count
from model import AksharGPT
from config import ModelConfig

cfg = ModelConfig(vocab_size=100, block_size=64, n_layer=4, n_head=4, n_embd=128)
model = AksharGPT(cfg)

idx = torch.randint(0, 100, (2, 64))
logits, loss = model(idx, targets=idx)

assert logits.shape == (2, 64, 100), f"Logits shape wrong: {logits.shape}"
num_params = sum(p.numel() for p in model.parameters())
print(f"Forward pass success! Model Parameters: {num_params:,}")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Pre-LayerNorm aur Post-LayerNorm ke mathematical formulation me kya difference hai, aur Pre-LN deep transformers ko train karna asaan kyu banata hai?
   - *Model Answer*: Post-LN me LayerNorm residual addition ke baad lagti hai: $x_{l+1} = \text{LN}(x_l + F(x_l))$, jisse backprop ke waqt gradients normalized denominator se guzar kar decay ho jate hain. Pre-LN me LayerNorm sub-layer ke pehle lagti hai: $x_{l+1} = x_l + F(\text{LN}(x_l))$, jisse main residual branch seedhe identity path ($x_0 + \sum F_i$) ban jati hai aur gradients bina kisi damping ke deep layers tak propagate hote hain.
2. **Question**: Self-attention inherently permutation-invariant kyu hota hai, aur positional embeddings is problem ko kaise solve karte hain?
   - *Model Answer*: Self-attention set-based dot products compute karta hai; agar hum input sequence ke tokens ka order shuffle kar dein, toh output vectors bhi exact usi order me shuffle ho jayenge bina unki numerical values badle. Positional embeddings har sequence position index ke liye ek unique vector add karte hain, jisse identical tokens bhi alag positions par alag numerical representations acquire karte hain.
3. **Question**: Ek standard Transformer block me attention aur MLP layers ka parameter distribution ratio lagbhag kitna hota hai?
   - *Model Answer*: Ratio lagbhag $1:2$ hota hai. Attention projections ($Q, K, V$ aur $W_o$) lagbhag $4C^2$ parameters lete hain, jabki MLP block ($C \to 4C \to C$) lagbhag $8C^2$ parameters lete hain. Block ke do-tihaai parameters MLP me hote hain.

#### Expected Output at End of Day
- Complete `TransformerBlock` and `AksharGPT` architecture defined in `model.py`.
- Working forward pass taking `(B, T)` token IDs and producing `(B, T, V)` logits.
- Script calculating and printing exact parameter count breakdown (target: 1M–10M parameters).

---

### DAY 6: The Robust Training Loop & Optimization

#### Today's Goal
Full production-ready training loop (`train.py`) implement karna using AdamW optimizer with decoupled weight decay, Linear Warmup + Cosine Annealing learning rate schedule, gradient clipping, periodic validation loss evaluation, checkpoint saving, aur the critical **Overfit-One-Batch** sanity test pass karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: AdamW Optimizer & Weight Decay Decoupling
1. **Intuition**:
   Standard SGD ek cycle chalane jaisa hai jo pathar aane par phisal jati hai. Adam ek car hai jisme power steering (Momentum: pichhle gradient ka direction) aur adaptive brakes (RMSProp: har parameter ke liye alag learning rate) hain. Lekin original Adam me weight decay galat jagah lagi hui thi; AdamW use fix karta hai.
2. **What It Is & Why Needed**:
   Standard Adam me $L_2$ regularization gradient me add hoti hai: $g_t = \nabla \mathcal{L} + \lambda \theta$. Adaptive learning rate scaling ki wajah se jo weights bohot large gradients receive karte hain unka weight decay drastically suppress ho jata hai. Loshchilov & Hutter (2019) ne **AdamW** propose kiya jisme weight decay adaptive gradient step ke bahar seedhe parameter update me multiply hoti hai:
   $$\theta_{t+1} = \theta_t - \eta \lambda \theta_t - \eta \frac{m_t}{\sqrt{v_t} + \epsilon}$$
3. **The Math / Formulation**:
   - First moment (momentum): $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
   - Second moment (variance): $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
   - Bias correction: $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$
   - Default hyperparameters: $\beta_1 = 0.9, \beta_2 = 0.95 \text{ (ya } 0.99\text{)}, \epsilon = 10^{-8}$.
4. **Decoupled Decay Rule**:
   - 2D weight matrices (Embeddings, Linear layers): Apply weight decay ($\lambda = 0.01\text{ to } 0.1$).
   - 1D parameters (Biases, LayerNorm $\gamma, \beta$): **Zero weight decay**! Inhe regularize karne se model expressivity damage hoti hai.
5. **What Breaks Without It**:
   Agar LayerNorm weights aur biases par decay laga di jaye, toh model underfit karta hai. Agar AdamW ke bajaye plain Adam use karein, toh generalization gap (train vs val loss) badh jata hai.
6. **Common Beginner Mistakes**:
   - Saare model parameters ko blind ek hi group me daal kar weight decay apply kar dena.

---

#### Concept 2: Linear Warmup + Cosine Annealing Learning Rate Schedule
1. **Intuition**:
   Subah uthte hi sprint nahi lagate, pehle body warm up karte hain. Shuru me model weights random hote hain aur gradients bohot noisy hote hain. Badi learning rate shuru me model ko destabilize kar degi. Isliye pehle LR ko 0 se maximum tak gradually badhate hain (Warmup), phir training ke sath smoothly curve karke minimum tak drop karte hain (Cosine decay).
2. **What It Is & Why Needed**:
   Constant learning rate se training ya toh shuru me diverge ho jati hai ya end me loss local minima ke charo taraf bounce karti rehti hai. Cosine decay learning rate ko smoothly zero ke paas le jata hai, jisse model sharper minima se broad, robust flatter minima me settle hota hai.
3. **The Math / Formulation**:
   For iteration $k$, warmup iterations $W$, maximum iterations $M$:
   - If $k < W$ (Warmup phase):
     $$\eta(k) = \eta_{\text{max}} \cdot \frac{k}{W}$$
   - If $k \ge W$ (Cosine phase):
     $$\eta(k) = \eta_{\text{min}} + \frac{1}{2}(\eta_{\text{max}} - \eta_{\text{min}})\left(1 + \cos\left(\frac{k - W}{M - W} \pi\right)\right)$$
   Where $\eta_{\text{min}} \approx 0.1 \times \eta_{\text{max}}$.
4. **Tiny Worked Numeric Example**:
   Let $\eta_{\text{max}} = 10^{-3}, \eta_{\text{min}} = 10^{-4}, W = 100, M = 1000$.
   - At step $k=50$: $\eta = 10^{-3} \times (50/100) = 5 \times 10^{-4}$.
   - At step $k=100$: $\eta = 10^{-3}$ (Peak).
   - At step $k=550$ (halfway through decay): $\cos(\pi/2) = 0 \implies \eta \approx 10^{-4} + 0.5(9 \times 10^{-4}) = 5.5 \times 10^{-4}$.
   - At step $k=1000$: $\cos(\pi) = -1 \implies \eta = 10^{-4}$ (Floor).
5. **What Breaks Without It**:
   Bina warmup ke deep transformers first 100 steps me `NaN` loss encounter karte hain kyunki uninitialized self-attention me gradients explode ho jate hain.
6. **Common Beginner Mistakes**:
   - Warmup phase me iterations ke bajaye epochs count confuse kar dena.

---

#### Concept 3: Gradient Clipping & The Overfit-One-Batch Test
1. **Gradient Clipping**:
   - Agar kisi batch me rare outlier token aa jaye, toh loss gradient norm $|\mathbf{g}|$ explode ho sakta hai.
   - Rule: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`
   - Formula: Agar $\|\mathbf{g}\| > 1.0$, toh $\mathbf{g} \leftarrow \mathbf{g} \cdot \frac{1.0}{\|\mathbf{g}\|}$. Gradient ka direction change nahi hota, sirf magnitude safe threshold par scale ho jata hai.
2. **The Overfit-One-Batch Test (The Golden Sanity Rule)**:
   - Poore dataset par training shuru karne se pehle, ek single batch of 4 samples lo.
   - Model ko 200–300 steps tak **sirf isi single batch** par train karo.
   - Result: Loss **0.05 se neeche** drop honi chahiye aur model ko wo exact 4 sentences verbatim memorize kar lene chahiye.
   - Agar loss 2.5 par atak gayi, iska matlab tumhare code me koi foundational bug hai (e.g. broken residual, missing gradient zeroing, target shifting issue). Poore dataset par train karke ghante waste mat karo jab tak ye test pass na ho!

---

#### Input/Output Tensor Shapes
- Training Step:
  - Input $x$: `(B, T)`, Targets $y$: `(B, T)`
  - Forward: `loss = model(x, y)[1]` $\to$ scalar `()`
  - Backward: `loss.backward()` computes `.grad` on all trainable tensors
  - Optimizer step updates parameters in-place.

#### Sanity Check To Run
```python
# The Overfit-One-Batch Unit Test
model = AksharGPT(cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
x_single, y_single = get_batch('train', block_size=16, batch_size=4)

print("Running Overfit-One-Batch test...")
for step in range(300):
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(x_single, y_single)
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"Step {step:03d} | Loss: {loss.item():.4f}")

assert loss.item() < 0.15, f"Overfit test FAILED! Loss stuck at {loss.item():.4f}"
print("Overfit test PASSED! Architecture can memorize. Ready for full training.")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Standard Adam me $L_2$ regularization aur AdamW me Decoupled Weight Decay me kya mathematical difference hai?
   - *Model Answer*: Standard Adam me $L_2$ penalty gradient me add hoti hai ($\nabla \mathcal{L} + \lambda \theta$), jisse adaptive second moment ($v_t$) estimate me regularization term bhi include ho jata hai aur large gradient parameters par decay suppress ho jata hai. AdamW me weight decay ko gradient calculation se decouple karke direct parameter update step me subtract kiya jata hai ($\theta \leftarrow \theta - \eta \lambda \theta$), jo mathematically true weight decay ensure karta hai.
2. **Question**: LayerNorm ke weights ($\gamma$), biases ($\beta$), aur linear layers ke biases par weight decay kyu NAHI lagayi jati?
   - *Model Answer*: LayerNorm scale aur shift parameters distribution ko re-center aur re-scale karne ke liye design hote hain; unhe zero ki taraf pull karne se activation variance unnecessarily distort hoti hai. Biases shift degree-of-freedom provide karte hain aur unme overfitting ka risk minimal hota hai, isliye unhe decay karne se model underfitting prone ho jata hai.
3. **Question**: "Overfit-one-batch" test kya hai aur kisi bhi ML engineer ke workflow me iski kya importance hai?
   - *Model Answer*: Is test me model ko ek single tiny batch par 200-300 steps train kiya jata hai ye verify karne ke liye ki loss near-zero (< 0.1) tak drop hoti hai ya nahi. Agar model ek single batch ko memorize nahi kar sakta, toh uske forward pass, loss computation, ya backpropagation me guaranteed bug hai. Ye ghanton ki compute aur debugging time bachata hai.

#### Expected Output at End of Day
- Robust `train.py` script with validation interval logging.
- Verified and passed Overfit-One-Batch sanity script.
- Model training cleanly for 1000–2000 steps with smooth cosine decay and checkpoint saved as `checkpoints/akshar_best.pt`.

---

### PHASE 3: DEPTH, OPTIMIZATION & RIGOR (DAYS 7 – 10)

---

### DAY 7: Autoregressive Sampling & Validation Perplexity

#### Today's Goal
Autoregressive token generation loop (`generate.py`) build karna with configurable **Temperature** scaling aur **Top-K** filtering, sample-based decoding implement karna, aur validation dataset par mathematically rigorous **Perplexity** calculate karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Temperature & Top-K Sampling
1. **Intuition**:
   - **Greedy Search**: Har step par sirf highest probability wala token choose karna. Result: Ek hi sentence bar-bar repeat hone lagta hai ("Bharat ek mahan desh hai aur desh hai aur desh hai...").
   - **Temperature**: Model ke confidence ko tune karna. High temp = model adventurous banta hai (creative but kabhi-kabhi nonsense). Low temp = conservative aur safe.
   - **Top-K**: Model ko allow karna ki wo sirf top $K$ best choices me se pick kare, taaki complete garbage tokens filter ho jayein.
2. **What It Is & Why Needed**:
   Language generation me hume diversity aur coherence ke beech balance chahiye. Model logits $z \in \mathbb{R}^V$ output karta hai.
   - **Temperature Scaling**: Logits ko temperature $T_{\text{temp}} > 0$ se divide karte hain:
     $$p_i = \frac{e^{z_i / T_{\text{temp}}}}{\sum_j e^{z_j / T_{\text{temp}}}}$$
     - If $T_{\text{temp}} \to 0$: Distribution Dirac delta (Greedy / Argmax) ban jati hai.
     - If $T_{\text{temp}} = 1.0$: Standard unmodified model probabilities.
     - If $T_{\text{temp}} > 1.0$: Distribution flatter (uniform) ho jati hai.
   - **Top-K Filtering**: Logits ko sort karke $K$-th value se chhote saare logits ko $-\infty$ set kar diya jata hai. Softmax ke baad unki probability zero ho jati hai.
3. **The Math / Formulation**:
   ```python
   # Pseudocode logic
   v, _ = torch.topk(logits, k)
   logits[logits < v[:, [-1]]] = -float('Inf')
   probs = F.softmax(logits / temperature, dim=-1)
   next_token = torch.multinomial(probs, num_samples=1)
   ```
4. **Tiny Worked Numeric Example**:
   Let logits = `[2.0, 4.0, 1.0]`, $K=2$, $T=0.5$:
   - Step 1 (Top-K where $K=2$): Smallest logit `1.0` becomes $-\infty \implies [2.0, 4.0, -\infty]$.
   - Step 2 (Divide by $T=0.5$): $[4.0, 8.0, -\infty]$.
   - Step 3 (Softmax):
     $e^4 \approx 54.6, e^8 \approx 2981, e^{-\infty} = 0$.
     $p_0 = \frac{54.6}{3035.6} \approx 0.018$, $p_1 = \frac{2981}{3035.6} \approx 0.982$, $p_2 = 0$.
   - Token 1 will be selected 98.2% of the time.
5. **What Breaks Without It**:
   Bina Top-K ke, agar temperature 1.0 ya high ho, toh long tail me se koi extremely unlikely token sample ho jata hai (e.g., beech sentence me random Chinese character ya broken symbol), jisse aage ka poora context corrupt ho jata hai.
6. **Common Beginner Mistakes**:
   - Temperature ko Softmax ke baad divide karna (`softmax(logits) / T` is mathematically wrong! Temperature logits par apply hota hai before Softmax).

---

#### Concept 2: Perplexity ($PPL$)
1. **Intuition**:
   Perplexity ka matlab hai: *"Model agle token ko guess karte waqt kitna confused/perplexed hai?"* Agar perplexity 10 hai, iska matlab model utna hi confused hai jitna 10 equally likely options me se random guess karte waqt hota. Chhoti perplexity = behtar prediction.
2. **What It Is & Why Needed**:
   Training loss numerical value hoti hai ($2.3$). Perplexity ($PPL$) us loss ko ek intuitive, interpretable metric me convert karti hai:
   $$PPL = e^{\mathcal{L}_{\text{val}}}$$
   where $\mathcal{L}_{\text{val}}$ is average cross-entropy loss per token on unseen validation text.
3. **The Math / Formulation**:
   $$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^N \ln p(x_i | x_{<i}) \implies PPL = \exp(\mathcal{L})$$
4. **Tiny Worked Numeric Example**:
   - Agar Vocabulary $V = 100$, random model ki loss $\mathcal{L} = \ln(100) \approx 4.605$.
     $$PPL_{\text{random}} = e^{4.605} = 100$$
     (Model 100 alternatives me equally confused hai).
   - Training ke baad agar validation loss $\mathcal{L}_{\text{val}} = 1.95$:
     $$PPL = e^{1.95} \approx 7.02$$
     (Model ab sirf ~7 options me confused hai! Major learning achieved).
5. **What Breaks Without It**:
   Agar tum validation loss ke bajaye sirf training loss track karoge, toh overfitting ka pata nahi chalega (training loss drop hoti rahegi jabki validation perplexity explode ho rahi hogi).
6. **Common Beginner Mistakes**:
   - Perplexity calculate karte waqt base-2 log (`log2`) aur natural log (`ln`) me confuse hona. PyTorch ka `F.cross_entropy` natural log use karta hai, isliye $PPL = \exp(\text{loss})$ hota hai, $2^{\text{loss}}$ nahi!

---

#### Input/Output Tensor Shapes
- Autoregressive Generation Step:
  - Current Context: `(1, T_curr)` where $T_{\text{curr}} \le \text{block\_size}$
  - Forward pass logits: `(1, T_curr, V)`
  - Last token logits: `logits[:, -1, :]` $\to$ Shape: `(1, V)`
  - Scaled & filtered: `(1, V)`
  - Sampled token: `(1, 1)`
  - Concatenated to context: `torch.cat([context, next_token], dim=1)` $\to$ Shape: `(1, T_curr + 1)`

#### Sanity Check To Run
```python
# Temperature and Sampling Sanity Check
logits = torch.tensor([[1.0, 5.0, 2.0]]) # Token 1 is dominant
sample_cold = sample_next_token(logits, temperature=0.01, top_k=None)
assert sample_cold.item() == 1, "Cold temperature failed to pick argmax token!"

# Validate Perplexity formula
val_loss = 2.0
ppl = math.exp(val_loss)
assert abs(ppl - 7.389) < 0.01, "Perplexity calculation mismatch!"
print(f"Sampling & Perplexity sanity passed! PPL for loss 2.0 = {ppl:.2f}")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Temperature parameter $T_{\text{temp}}$ logits ke probability distribution ko mathematically kaise alter karta hai jab $T \to 0$ aur jab $T \to \infty$?
   - *Model Answer*: Jab $T \to 0$, $z_i / T$ ke differences explode ho jate hain, jisse Softmax highest logit ko $1.0$ aur baaki sabko $0.0$ assign karta hai (deterministic greedy argmax). Jab $T \to \infty$, $z_i / T \to 0$, jisse Softmax saare tokens ko equal probability $1/V$ assign karta hai (pure random uniform distribution).
2. **Question**: Top-K sampling greedy decoding se superior kyu hoti hai open-ended text generation me?
   - *Model Answer*: Greedy decoding hamesha locally optimal token chunti hai, jisse model repetitive degenerate loops me phans jata hai. Top-K sampling unlikeliest tail tokens ko filter out karke top $K$ candidates me se stochastic sampling allow karti hai, jisse text me human-like lexical diversity aati hai bina nonsensical words emit kiye.
3. **Question**: Perplexity ka cross-entropy loss se kya mathematical relation hai, aur iska intuitive interpretation kya hai?
   - *Model Answer*: Perplexity cross-entropy loss ka exponential hoti hai: $PPL = e^{\mathcal{L}}$. Intuitively, ye represent karti hai effective branching factor—yaani model agla token predict karte waqt average kitne equally likely tokens me se choose karne jitna confused hai.

#### Expected Output at End of Day
- Working `generate.py` with `--prompt`, `--temperature`, and `--top_k` arguments.
- Coherent character-level Hindi generation sample printed to console.
- Validation perplexity calculated and printed for the trained checkpoint.

---

### DAY 8: Scratch Byte-Pair Encoding (BPE) & Bits-Per-Character (BPC)

#### Today's Goal
Character tokenizer ki limitations overcome karne ke liye scratch se **Byte-Pair Encoding (BPE)** algorithm (`bpe.py`) implement karna (frequency counting, pair merging, merge vocabulary creation), aur dono tokenizers ko compare karne ke liye mathematically sound metric **Bits-Per-Character (BPC)** implement karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Byte-Pair Encoding (BPE) from Scratch
1. **Intuition**:
   Socho Hindi me "नमस्ते" shabd baar-baar aa raha hai. Character tokenizer ise 6 alag-alag tokens me todta hai: `['न', 'म', 'स', '्', 'त', 'े']`. BPE text ko scan karta hai aur dekhta hai ki `'स'` aur `'्'` hamesha sath aate hain, toh unhe jodkar ek naya single token `'स्'` bana deta hai. Phir `'स्'` aur `'त'` ko jodkar `'स्त'` bana deta hai. Is tarah frequent sequences ek single compact token ban jate hain!
2. **What It Is & Why Needed**:
   - Character-level: Sequence bohot lambi hoti hai ($T$ jaldi fill ho jata hai), context limited rehta hai.
   - Word-level: Vocabulary huge ho jati hai (500,000+ words), rare words OOV ban jate hain.
   - **BPE (Subword)**: Best of both worlds. Iteratively sabse frequent adjacent pairs ko merge karke target vocabulary size tak build karte hain.
   - **Devanagari UTF-8 Nuance (Crucial Architectural Choice)**:
     - UTF-8 me har Devanagari character **3 bytes** leta hai (e.g. `'क'` = `\xe0\xa4\x95`).
     - Agar tum pure **byte-level BPE** choti vocab (e.g. 512 ya 1024) ke sath train karoge, toh shuru ke ~300–600 merges sirf individual bytes ko jodkar wapas Devanagari base characters banane me kharch ho jayenge! Result: actual words ya subwords ke liye merge budget bachega hi nahi.
     - **Two Valid Design Options**:
       - *Option A (Byte-level with larger vocab)*: Vocab size ko **2048 se 4096** rakho taaki initial merges bytes se character banayein aur subsequent merges actual Hindi subwords build kar sakein.
       - *Option B (Unicode Code-Point level BPE)*: Merges seedhe characters/code-points par run karo (initial vocab = ~120 unique Devanagari chars + matras). Har merge seedhe ek multi-character subword create karega.
3. **The Math / Mechanism**:
   1. Text ko sequence of base units (bytes ya code-points) me initialize karo: $S = [b_0, b_1, \dots, b_N]$.
   2. Adjacent pairs ki frequency count karo: $\text{Freq}((b_i, b_{i+1}))$.
   3. Sabse frequent pair identify karo: $p^* = \arg\max \text{Freq}(p)$.
   4. Ek naya token ID create karo: $\text{new\_id} = V_{\text{current}} + 1$.
   5. Poore sequence me jahan bhi $p^*$ aaye, use $\text{new\_id}$ se replace kar do.
   6. Repeat $K$ times (where $K$ is number of desired merges).
4. **Tiny Worked Numeric Example**:
   Text: `"कककख ककख"`
   - Tokens: `['क', 'क', 'क', 'ख', ' ', 'क', 'क', 'ख']`
   - Pair frequencies:
     - `('क', 'क')`: 3 times
     - `('क', 'ख')`: 2 times
   - Max pair is `('क', 'क')`. Merge into `'कक'`.
   - New sequence: `['कक', 'क', 'ख', ' ', 'कक', 'ख']`.
   - Sequence length 8 se gir kar 6 ho gayi!
5. **What Breaks Without It**:
   Agar byte-level BPE me UTF-8 byte boundary correct handle na ho, toh 3-byte Hindi characters beech me se split ho sakte hain, resulting in invalid Unicode decoding errors (`UnicodeDecodeError: 'utf-8' codec can't decode`).
6. **Common Beginner Mistakes**:
   - BPE merge rules ko save na karna. Merges ko ek ordered dictionary/table me save karna zaroori hai, taaki naye inference text par exact same order me merges apply ho sakein!

---

#### Concept 2: Bits-Per-Character (BPC) vs Cross-Entropy Loss
1. **Intuition**:
   Maano tumhare paas do compress karne wale software hain: Software A file ko 100 chunks me todta hai aur har chunk par 2.0 loss deta hai. Software B file ko 20 chunks me todta hai aur har chunk par 3.0 loss deta hai. Kon behtar hai? Tum raw loss compare nahi kar sakte kyunki chunk sizes alag hain! Hume ye dekhna hoga ki **original character per byte** kitna information spend hua.
2. **What It Is & Why Needed**:
   - Character tokenizer ka cross-entropy loss $\mathcal{L}_{\text{char}}$ aur BPE ka $\mathcal{L}_{\text{BPE}}$ direct compare nahi ho sakte.
   - *Junior mistake*: "Sir, BPE model bekar perform kar raha hai kyunki loss 3.2 hai jabki char model ki loss 1.8 thi!"
   - **TRUTH**: BPE ka raw loss isliye bada dikhta hai kyunki uska vocabulary size $V$ bada hai aur har token multiple characters represent kar raha hai. Fairness ke liye hume **Bits-Per-Character (BPC)** use karna padta hai!
3. **The Math / Formulation**:
   Given a validation text with $N_{\text{chars}}$ characters:
   Jab BPE model use encode karta hai, toh $N_{\text{tokens}}$ tokens bante hain.
   Total negative log-likelihood in base-2 bits:
   $$\text{Total Bits} = \sum_{t=1}^{N_{\text{tokens}}} -\log_2 p(x_t | x_{<t}) = \frac{\mathcal{L}_{\text{natural}}}{\ln(2)} \times N_{\text{tokens}}$$
   Therefore, Bits-Per-Character is:
   $$\text{BPC} = \frac{\mathcal{L}_{\text{natural}} \times N_{\text{tokens}}}{N_{\text{chars}} \times \ln(2)}$$
4. **Hypothetical Worked Numeric Example (Purely Illustrative Math)**:
   > [!NOTE]
   > **Important Reminder**: Niche diye gaye numbers ($\mathcal{L}=1.8$ vs $3.2$, $400$ tokens per $1000$ chars) **sirf formula samajhne ke liye hypothetical illustration hain**. Inhe apna project benchmark mat samajhna. Tumhara actual loss aur compression ratio training ke baad measure hoga!
   
   Let validation text have $N_{\text{chars}} = 1000$ characters:
   - **Char Model**: $N_{\text{tokens}} = 1000$. Hypothetical loss $\mathcal{L} = 1.8$ nats.
     $$\text{BPC}_{\text{char}} = \frac{1.8 \times 1000}{1000 \times 0.69315} = \frac{1.8}{0.69315} \approx 2.597 \text{ bits/char}$$
   - **BPE Model**: Merges ki wajah se $N_{\text{tokens}} = 400$ (compression ratio 2.5x). Hypothetical loss $\mathcal{L} = 3.2$ nats.
     $$\text{BPC}_{\text{BPE}} = \frac{3.2 \times 400}{1000 \times 0.69315} = \frac{1280}{693.15} \approx 1.846 \text{ bits/char}$$
   - **Takeaway**: BPE model ki raw loss badi dikh sakti hai, lekin BPC lower aana efficiently compress karne ka proof hai.
5. **What Breaks Without It**:
   Interview me agar tumne do alag tokenizers ke raw cross-entropy loss ko compare kiya, toh interviewer turant samajh jayega ki tumhe evaluation math ki foundational samajh nahi hai.
6. **Common Beginner Mistakes**:
   - Division by $\ln(2)$ bhool jana (nats se bits me convert karne ke liye $\frac{1}{\ln 2} \approx 1.4427$ zaroori hota hai).

---

#### Input/Output Tensor Shapes
- BPE Encoder:
  - Input text: String of length $N_{\text{chars}}$
  - Intermediate byte/codepoint sequence: List of integers
  - Output Token IDs: 1D Tensor of length $N_{\text{tokens}} \le N_{\text{chars}}$

#### Sanity Check To Run
```python
# Verify BPC Calculation Formula Logic (Dummy Math Test)
import math

def calculate_bpc(val_loss_nats, num_tokens, num_chars):
    return (val_loss_nats * num_tokens) / (num_chars * math.log(2))

# Test formula execution with dummy illustrative values
bpc_dummy_char = calculate_bpc(val_loss_nats=1.8, num_tokens=1000, num_chars=1000)
bpc_dummy_bpe  = calculate_bpc(val_loss_nats=3.2, num_tokens=400,  num_chars=1000)
print(f"Sanity Test: Dummy Char BPC={bpc_dummy_char:.3f} | Dummy BPE BPC={bpc_dummy_bpe:.3f}")

# CRITICAL EXPERIMENTAL REALITY:
# Apne actual evaluation runner me `assert bpc_bpe < bpc_char` hardcode MAT karna!
# Chhote dataset (< 2MB) par ya limited model capacity me, BPE model ka BPC character baseline 
# se behtar na bhi aaye (kyunki larger vocab par model undertrained reh sakta hai).
# Dono outcomes (BPE wins OR Char wins) valid empirical findings hain. Record whatever you measure:
# if bpc_bpe < bpc_char:
#     print(f"BPE compression advantage: {((bpc_char - bpc_bpe)/bpc_char)*100:.1f}%")
# else:
#     print(f"Finding: Character baseline outperforms BPE by {((bpc_bpe - bpc_char)/bpc_char)*100:.1f}% on this data scale.")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Byte-Pair Encoding (BPE) algorithm me iterative pair merging kaise kaam karta hai aur stopping criterion kya hota hai?
   - *Model Answer*: BPE text ko base characters ya raw bytes se shuru karta hai. Har step par poore corpus me sabse frequently occurring adjacent token pair $(p_1, p_2)$ ko count karta hai aur use ek naye vocabulary token ID me merge kar deta hai. Ye process tab tak repeat hoti hai jab tak predetermined target vocabulary size (e.g. 1000 ya 2048 tokens) achieve na ho jaye ya maximum merges exhaust na ho jayein.
2. **Question**: Do alag tokenizers (jaise Character-level aur BPE) ke models ki performance compare karte waqt direct cross-entropy loss kyu use nahi ki ja sakti?
   - *Model Answer*: Cross-entropy loss per-token calculate hoti hai: $-\log p(\text{token})$. Kyunki BPE ek single token me multiple characters pack karta hai, isliye uski sequence choti hoti hai aur per-token entropy naturally high hoti hai. Dono models ko fair ground par compare karne ke liye total loss ko original character count par normalize karke Bits-Per-Character (BPC) nikalna mandatory hota hai.
3. **Question**: Devanagari script ke liye byte-level BPE implement karte waqt UTF-8 encoding ka dhyan rakhna kyu zaroori hai?
   - *Model Answer*: Standard ASCII characters 1 byte lete hain, jabki Devanagari Unicode code points UTF-8 me 3 bytes consume karte hain. Agar byte-level BPE me token merges valid UTF-8 boundary sequence par terminate nahi hote, toh intermediate decoded tokens par invalid byte sequences ban sakti hain jo decoding ke waqt `UnicodeDecodeError` throw karengi. Sath hi small vocab (512–1024) me initial merges sirf characters rebuild karne me spend ho jate hain, isliye ya toh vocab 2048–4096 chahiye ya code-point BPE use karna padta hai.

#### Expected Output at End of Day
- Scratch `bpe.py` script able to train on Hindi text and produce `merges.pkl` and `vocab.json`.
- Demonstrated token sequence compression (measured compression ratio `[X.Xx]` based on your corpus and chosen vocab size).
- Side-by-side table in `notes.md` comparing Char vs BPE on Raw Loss vs BPC with honest measured findings.

---

### DAY 9: The KV-Cache & Inference Optimization

#### Today's Goal
Autoregressive decoding ke per-token attention bottleneck ($O(T^2) \to O(T)$) ko eliminate karne ke liye **Key-Value Cache (KV-Cache)** implement karna, benchmark run karke tokens/sec throughput speedup measure karna, context window overflow handle karna, aur `torch.allclose` se verify karna ki cached generation non-cached generation ke mathematically equivalent hai.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Key-Value Cache Internal Mechanics & Real Complexity
1. **Intuition**:
   Socho tum ek kitab padh kar summary likh rahe ho. Jab tum Page 50 par pahunchte ho, toh kya tum summary ka agla word likhne ke liye Page 1 se 49 dobara padhte ho? Bilkul nahi! Tumne pichhle 49 pages ke notes (Keys aur Values) apni diary me likhe hue hain. Tum sirf Page 50 ke naye word ka Query banate ho aur diary se match karke agla word likh dete ho. Naive GPT generation bina diary ke kaam karta hai; KV-cache wahi diary hai!
2. **What It Is & The Rigorous Complexity Math**:
   Autoregressive generation me har step par sirf **ek** naya token add hota hai. Causal mask ki wajah se past tokens ke Key aur Value vectors kabhi change nahi hote.
   - **Without Cache (Naive Generation)**:
     - Step $t$ par input length $t$ hoti hai. Model $Q, K, V$ linear projections all $t$ tokens ke liye recompute karta hai $\to O(t)$ per step. Cumulative linear cost across $N$ tokens: $\sum_{t=1}^N O(t) \approx \mathbf{O(N^2)}$.
     - Step $t$ par full attention matrix multiply $Q(t \times d) @ K^T(d \times t)$ compute hota hai $\to O(t^2)$ per step. Cumulative attention cost across $N$ tokens: $\sum_{t=1}^N O(t^2) \approx \mathbf{O(N^3)}$ (cubic in generation sequence length)!
   - **With KV-Cache**:
     - Step $t$ par input length sirf **1** hoti hai ($x_t \in \mathbb{R}^{1 \times C}$).
     - Linear projections sirf 1 naye token ke liye compute hote hain $\to O(1)$ per step. Cumulative linear cost across $N$ tokens: $\sum_{t=1}^N O(1) = \mathbf{O(N)}$.
     - Attention dot product me sirf 1 Query vector $Q_{\text{new}}(1 \times d)$ ko cached Keys $K_{\text{all}}(t \times d)$ se multiply kiya jata hai $\to \mathbf{O(t)}$ per step!
     - Cumulative attention cost across $N$ tokens: $\sum_{t=1}^N O(t) \approx \mathbf{O(N^2)}$ (quadratic, NOT linear!).
   - **Crucial Interview Reality Check**:
     - **Per-token decoding attention cost**: Drops from $\mathbf{O(T^2)}$ to $\mathbf{O(T)}$.
     - **Per-token MLP / Linear projection cost**: Drops from $\mathbf{O(T)}$ to $\mathbf{O(1)}$.
     - **Total cumulative attention across generation**: Drops from cubic $\mathbf{O(N^3)}$ to quadratic $\mathbf{O(N^2)}$.
     - **Overall generation linear nahi hoti!** Attention at step $t$ must attend to all $t$ past keys, so sum of integers $\sum_{t=1}^N t$ is inherently $O(N^2)$. Saying "generation becomes $O(N)$" in an interview is an immediate red flag!
3. **The Math / Formulation & Tensor Shapes**:
   Inside each `CausalSelfAttention` block:
   - Prefill phase (First prompt step of length $T_p$):
     - Compute $K_{\text{past}} = K \in \mathbb{R}^{B \times n_h \times T_p \times d_k}$
     - Compute $V_{\text{past}} = V \in \mathbb{R}^{B \times n_h \times T_p \times d_k}$
   - Generation step (Input $x_{\text{new}} \in \mathbb{R}^{B \times 1 \times C}$):
     - Compute new $Q_{\text{new}} \in \mathbb{R}^{B \times n_h \times 1 \times d_k}$
     - Compute new $K_{\text{new}}, V_{\text{new}} \in \mathbb{R}^{B \times n_h \times 1 \times d_k}$
     - Concat with cache:
       $$K_{\text{all}} = [K_{\text{past}}, K_{\text{new}}] \in \mathbb{R}^{B \times n_h \times (T_p + 1) \times d_k}$$
       $$V_{\text{all}} = [V_{\text{past}}, V_{\text{new}}] \in \mathbb{R}^{B \times n_h \times (T_p + 1) \times d_k}$$
     - Attention weights:
       $$\text{Attn} = \text{Softmax}\left(\frac{Q_{\text{new}} K_{\text{all}}^T}{\sqrt{d_k}}\right) \in \mathbb{R}^{B \times n_h \times 1 \times (T_p + 1)}$$
     - Context vector:
       $$\text{Out} = \text{Attn} @ V_{\text{all}} \in \mathbb{R}^{B \times n_h \times 1 \times d_k}$$
4. **Tiny Worked Numeric Example**:
   Generating token 100:
   - Without cache: Matmul $Q(100 \times d) @ K^T(d \times 100) \implies 100 \times 100 = 10,000$ operations.
   - With cache: Matmul $Q_{\text{new}}(1 \times d) @ K_{\text{all}}^T(d \times 100) \implies 1 \times 100 = 100$ operations!
   - **$100\times$ fewer attention operations at this step!**
5. **What Breaks Without It**:
   Long sequences (e.g. 256–512 tokens) generate karte waqt inference latency unacceptably high ho jati hai. Browser streaming me har naya token aane me progressively zyada delay dikhta hai.
6. **Common Beginner Mistakes**:
   - Query ko bhi cache kar lena. (Query ko cache karne ki zaroorat nahi hoti, sirf Key aur Value reuse hote hain!).
   - Positional embeddings me time index galat pass karna. Step $t$ par position index $t$ hona chahiye, $0$ nahi!

---

#### Concept 2: Numerical Equivalence Verification (`torch.allclose`)
1. **Intuition**:
   Optimization ka sabse pehla rule: *"Speedup ke chakkar me accuracy kharab mat karo."* Agar cached model alag tokens emit kar raha hai compared to standard model, toh tumhara cache broken hai.
2. **What It Is & Why Needed**:
   Floating-point arithmetic associative nahi hoti ($(a+b)+c \neq a+(b+c)$ at 32-bit float level). Isliye cached aur non-cached forward pass ke logits bit-by-bit identical nahi honge, lekin unka absolute difference tolerance ke andar hona chahiye:
   $$\text{torch.allclose}(logits_{\text{cached}}, logits_{\text{naive}}, atol=1e-5, rtol=1e-4)$$
   Greedy decoding ke under dono ko **exact identical token sequence** emit karni chahiye!
3. **Benchmark Metric**:
   $$\text{Throughput} = \frac{\text{Generated Tokens}}{\text{Elapsed Time (seconds)}} \quad [\text{tokens/sec}]$$
   *(Marked as: to be measured on your hardware).*

---

#### Concept 3: Context Window Overflow & Positional Embeddings
1. **The Problem with Learned Embeddings**:
   AksharGPT me learned positional embeddings `wpe = nn.Embedding(block_size, n_embd)` use hoti hain. Agar prompt length + generated tokens sequence `block_size` $T$ ko exceed kar jaye, toh step index $t \ge \text{block\_size}$ lookup karte waqt PyTorch crash ho jayega:
   `IndexError: index out of range in self`
2. **How to Handle In Code**:
   - **Boundary Enforcement**: Generation shuru hone se pehle check karo:
     `max_allowed_new_tokens = block_size - prompt_length`
     Agar user `max_tokens` zyada mange, use clamp kar do aur warning log karo.
   - **Sliding Window Fallback (Advanced)**: Agar long-form text chahiye, toh sequence aur KV-cache ko trim karna padega:
     `x = x[:, -block_size:]` aur `cache = (K[:, :, -block_size:, :], V[:, :, -block_size:, :])`.
     Lekin dhyan rahe: learned positional embeddings absolute hoti hain, isliye window slide karne par early tokens ke absolute positions shift hone se coherence deteriorate ho sakti hai (which is why modern architectures use RoPE).

---

#### Input/Output Tensor Shapes
- Non-Cached Step: Input `(B, t)` $\to$ Logits `(B, t, V)`
- Cached Step: Input `(B, 1)` + Cache `(B, n_h, t-1, d_k)` $\to$ Logits `(B, 1, V)` + Updated Cache `(B, n_h, t, d_k)`

#### Sanity Check To Run
```python
# KV-Cache Equivalence Sanity Test
prompt = torch.tensor([[10, 25, 42, 60]]) # (B=1, T=4)
# Run standard forward
logits_naive = model(prompt)[0][:, -1, :] # Last token logit

# Run with KV-cache
model.reset_cache()
logits_cached = model.forward_with_cache(prompt)[:, -1, :]

diff = (logits_naive - logits_cached).abs().max().item()
print(f"Max absolute logit difference: {diff:.2e}")
assert torch.allclose(logits_naive, logits_cached, atol=1e-4), "KV Cache numerical mismatch!"
print("KV-Cache verification passed! Outputs are mathematically equivalent.")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: KV-cache autoregressive generation ke computational cost ko kaise optimize karta hai aur iski exact theoretical time complexity kya hoti hai?
   - *Model Answer*: Naive generation me har step $t$ par poori prefix sequence ke liye $Q, K, V$ recompute hote hain: per-step linear projection $O(t \cdot C)$ aur per-step attention $O(t^2 \cdot C)$. Total generation me cumulative attention cost $\sum_{t=1}^N O(t^2) \approx O(N^3)$ aur linear cost $O(N^2)$ hoti hai. KV-cache pichhle tokens ke $K$ aur $V$ retain karta hai: step $t$ par sirf 1 naye token ka projection $O(1 \cdot C)$ hota hai, aur single Query $(1 \times d)$ ka cached Keys $(t \times d)$ ke sath dot product $O(t \cdot C)$ hota hai. Is tarah per-token decoding attention cost $O(T^2)$ se $O(T)$ me drop hoti hai, linear cost $O(T)$ se $O(1)$ me drop hoti hai, aur total cumulative generation attention $O(N^3)$ se $O(N^2)$ me reduce hoti hai (overall linear $O(N)$ nahi hoti kyunki attention sum $\sum t$ quadratic rehta hai).
2. **Question**: KV-cache me Query vectors ko cache kyu nahi kiya jata?
   - *Model Answer*: Attention mechanism me past tokens ko future tokens ko attend karne ki zaroorat nahi hoti (causal mask). Current step par sirf naya token past tokens se information pull karta hai, isliye sirf current time-step ka Query vector $Q_{\text{new}}$ chahiye hota hai. Past queries future me kabhi reuse nahi hoti.
3. **Question**: Do floating-point model implementations ko compare karte waqt `assert (a == b).all()` kyu fail ho sakta hai jabki `torch.allclose(a, b)` pass ho jata hai?
   - *Model Answer*: IEEE 754 floating-point arithmetic me operations order-dependent hote hain (non-associative). KV-cache me matrix multiply ki tiling aur dimension concats standard full-tensor matmul se slightly alag memory layouts me execute hoti hain, jisse $10^{-6}$ ya $10^{-7}$ magnitude ke minor rounding differences aate hain. `torch.allclose` absolute aur relative tolerances provide karke numerical stability verify karta hai.

#### Expected Output at End of Day
- Upgraded `model.py` with clean KV-cache support.
- Verification script passing with difference $< 10^{-4}$.
- Benchmark script output printing:
  - Naive Throughput: *X tokens/sec (to be measured on your hardware)*
  - KV-Cache Throughput: *Y tokens/sec (to be measured on your hardware)*
  - Latency speedup factor: $Y/X \times$.

---

### DAY 10: Scientific Ablation Studies

#### Today's Goal
Ek serious machine learning researcher ki tarah **Ablation Study** design aur execute karna: systematically model components (Layer count, Head count, Context length, Positional encoding presence) ko isolate karke unka validation loss, parameter count, aur training speed par impact measure karna aur structured comparison table banana.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: The Scientific Ablation Methodology
1. **Intuition**:
   Agar tum ek racing car modify kar rahe ho aur tumne ek sath engine, tyre, aur aerodynamic wing teeno change kar diye aur car tez chali, toh tumhe kaise pata chalega ki speed tyre ki wajah se badhi ya engine ki wajah se? Shayad wing car ko slow kar raha tha! Single-variable control rule: *Ek time par sirf ek cheez change karo, baaki sab constant rakho.*
2. **What It Is & Why Needed**:
   Ablation study ye prove karti hai ki tumhare model ka har component really contribution de raha hai ya sirf dead compute waste kar raha hai. Placements me ye dikhana interviewers ko prove karta hai ki tumne scientifically optimize kiya hai, blind hyperparameter guessing nahi ki.
3. **The Fairness Rules (Critical)**:
   - **Fixed Random Seed**: Har run me `torch.manual_seed(42)` identical hona chahiye.
   - **Fixed Dataset Split**: Exact same train aur val indices use honge.
   - **Fixed Compute Budget**: Har ablation exact same number of iterations (e.g., 1000 steps) ya tokens par train hoga.
4. **Planned Ablations**:
   1. **Depth Ablation**: $N_{\text{layer}} \in \{2, 4, 6\}$ (Fixed $C=192, n_h=4$).
   2. **Head Count Ablation**: $n_h \in \{1, 2, 4, 8\}$ (Fixed $C=192, N_{\text{layer}}=4$).
   3. **Positional Encoding Ablation**: With Learned $W_p$ vs Without Positional Encoding ($W_p = 0$).
   4. **Context Length Ablation**: $T \in \{64, 128, 256\}$.

---

#### Input/Output Tensor Shapes
- Consistent training inputs across all ablation runs: `(B=32, T=64)`.
- Model output: Track final validation loss after 1000 steps.

#### Sanity Check To Run
```python
# Ablation runner sanity: Ensure seed determinism
torch.manual_seed(1337)
m1 = AksharGPT(cfg)
loss1 = run_mini_train(m1, steps=10)

torch.manual_seed(1337)
m2 = AksharGPT(cfg)
loss2 = run_mini_train(m2, steps=10)

assert abs(loss1 - loss2) < 1e-5, "Training is NOT deterministic! Seed is leaking."
print("Ablation harness verified: 100% deterministic reproducibility.")
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Ablation study me "fairness control" kyu mandatory hota hai aur seed lock na karne par results invalid kyu ho jate hain?
   - *Model Answer*: Agar random seed ya training budget badal jaye, toh loss me aane wala variation architecture change ki wajah se nahi, balki random weight initialization ya data shuffling variance ki wajah se ho sakta hai. Seed aur data lock karne se ensure hota hai ki performance delta strictly tested architectural hyperparameter ka direct consequence hai.
2. **Question**: Agar hum Positional Encoding ko completely remove kar dein ($W_p = 0$), toh validation loss aur generation quality par kya impact dekhne ko milta hai?
   - *Model Answer*: Model token order differentiate karne ki ability lose kar deta hai aur bag-of-words model jaisa behave karne lagta hai. Validation loss significantly badh jati hai aur generated sentences syntactically fractured hote hain jisme words ka logical sequence destroy ho jata hai.
3. **Question**: Kya deeper network ($N=6$ layers) hamesha shallow network ($N=2$ layers) se behtar validation loss deta hai chote datasets par?
   - *Model Answer*: Nahi. Chote datasets (< 2MB) par 6-layer model me excess parameters hone ki wajah se severe overfitting ho sakti hai. 2-layer ya 4-layer model chote data par better generalization aur lower validation loss produce kar sakta hai.

#### Expected Output at End of Day
- Structured results table recorded in `notes.md` with columns:
  `Ablation Config | Parameters | Final Val Loss | Val Perplexity | Train Time (to be measured)`.
- Clear empirical justification for final chosen default hyperparameters.

---

### PHASE 4: FULL-STACK DEPLOYMENT & FINISH (DAYS 11 – 13)

---

### DAY 11: Production FastAPI Backend with Server-Sent Events (SSE)

#### Today's Goal
Model inference ko production web service me wrap karna using **FastAPI** (`backend/main.py`), startup lifespan event me PyTorch weights ko RAM/VRAM me **sirf ek baar** load karna, Pydantic v2 se input validate karna, CORS configure karna, aur **Server-Sent Events (SSE)** endpoint `/generate` implement karna jo real-time token stream emit kare.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Model Lifecycle & Asynchronous Serving
1. **Intuition**:
   Socho ek restaurant me chef har naye customer ke aane par poora tandoor naye sire se banata hai aur pathar jodta hai! Customer aadhe ghante wait karke chala jayega. Sahi tareeka: Tandoor subah ek baar jala kar garam rakho (Lifespan event), aur customer aate hi 30 second me roti sek kar do.
2. **What It Is & Why Needed**:
   PyTorch model load karna (`torch.load('checkpoint.pt')`) aur GPU/CPU memory allocate karna bohot heavy I/O operation hota hai (500ms–2 seconds). Agar ise har HTTP request ke andar karoge, toh server pehle hi doosre request par choke ho jayega. FastAPI ka `lifespan` context manager model ko startup par memory me load karke global state me hold karta hai.
3. **The Mechanism**:
   ```python
   # Pseudocode pattern
   @asynccontextmanager
   async def lifespan(app: FastAPI):
       # Load model once on startup
       app.state.model = load_akshar_model("checkpoints/akshar_best.pt")
       app.state.tokenizer = load_tokenizer()
       yield
       # Clean up on shutdown
       del app.state.model
   ```
4. **Pydantic Validation**:
   Client garbage input bhej kar server crash na kare, isliye Pydantic schema enforce karta hai:
   - `prompt`: `str` (min length 1, max length 500 characters).
   - `temperature`: `float` (bounded between 0.1 and 2.0).
   - `top_k`: `int` (bounded between 1 and 100).
   - `max_tokens`: `int` (bounded between 1 and 256).
5. **What Breaks Without It**:
   Bina validation ke agar user ne negative temperature ($T = -1.0$) ya 100,000 max tokens pass kar diye, toh server out-of-memory (OOM) crash ho jayega.
6. **Common Beginner Mistakes**:
   - Model weights ko request handler function ke andar instantiate karna.
   - Synchronous blocking PyTorch loops ko FastAPI ke asynchronous event loop me run karna bina streaming generator ke.

---

#### Concept 2: Server-Sent Events (SSE) vs WebSockets
1. **Intuition**:
   - **WebSocket**: Phone call jaisa hai (Full duplex: dono taraf se kabhi bhi bolo aur suno). Setup complex hota hai.
   - **Server-Sent Events (SSE)**: Radio broadcast jaisa hai (Unidirectional: client ne ek baar button dabaya, server continuously gana stream karta raha). ChatGPT aur modern LLMs ke liye SSE 100% ideal hai kyunki user sirf ek baar prompt bhejta hai aur model tokens stream karta hai.
2. **What It Is & Why Needed**:
   Standard HTTP request-response poore text ke generate hone tak connection hold karta hai (high Time-To-First-Token). SSE standard HTTP protocol par `Content-Type: text/event-stream` header ke sath chunked streaming provide karta hai. Har token generate hote hi instantly client tak pahunchta hai.
3. **The Data Protocol Format**:
   SSE format strictly follow karta hai:
   ```
   data: {"token": "भ"}\n\n
   data: {"token": "ा"}\n\n
   data: {"token": "र"}\n\n
   data: [DONE]\n\n
   ```
   Notice: Har chunk `data: ` se start hota hai aur double newline `\n\n` se terminate hota hai.
4. **CORS (Cross-Origin Resource Sharing)**:
   React frontend (`http://localhost:5173`) jab FastAPI backend (`http://localhost:8000`) se communicate karta hai, toh browser security policy cross-origin request block kar deti hai. `CORSMiddleware` explicitly allow karna mandatory hota hai.

---

#### Input/Output API Schema
- Request: `POST /generate`
  - Headers: `Content-Type: application/json`
  - Body: `{"prompt": "कबीर कहते हैं", "temperature": 0.8, "top_k": 40, "max_tokens": 50}`
- Response:
  - Headers: `Content-Type: text/event-stream`
  - Stream chunks: `data: {"token": "..."}\n\n` followed by `data: [DONE]\n\n`

#### Sanity Check To Run
```bash
# Test SSE Streaming endpoint via curl in terminal
curl -N -X POST "http://127.0.0.1:8000/generate" \
     -H "Content-Type: application/json" \
     -d '{"prompt": "भारत", "temperature": 0.7, "max_tokens": 10}'
# Expected output: Real-time tokens streaming to stdout line by line
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: LLM text generation ke liye Server-Sent Events (SSE) WebSockets ke comparison me zyada preferred kyu hote hain?
   - *Model Answer*: LLM generation inherently unidirectional hoti hai: client ek prompt bhejta hai aur server stream of tokens emit karta hai. SSE standard HTTP par chalta hai, automatic reconnection support karta hai, proxy aur firewall friendly hota hai, aur WebSocket jaise complex stateful bidirectional protocol overhead ki zaroorat nahi padti.
2. **Question**: FastAPI me `lifespan` event use karke model weights load karne ka primary architectural benefit kya hai?
   - *Model Answer*: Ye guarantee karta hai ki heavy PyTorch checkpoint sirf server startup par ek baar memory me load aur initialize ho. Har incoming request direct usi pre-warmed memory instance ko access karti hai, jisse per-request I/O latency eliminate hoti hai aur OOM crashes avoid hote hain.
3. **Question**: Agar browser client me SSE stream render karte waqt double newline `\n\n` na bheja jaye backend se, toh kya behavior hoga?
   - *Model Answer*: SSE standard specification ke mutabiq event boundaries double newline `\n\n` se identify hoti hain. Agar `\n\n` na ho, toh browser client chunk ko incomplete maanta hai aur message buffer me hold karke rakhta hai, jisse UI par streaming update deliver nahi hoti.

#### Expected Output at End of Day
- Clean `backend/main.py` with `/generate`, `/health`, and `/stats` endpoints.
- Pydantic schema validation rejecting invalid inputs with HTTP 422.
- Terminal curl test showing live token-by-token streaming.

---

### DAY 12: Minimal React Frontend & Pytest Suite

#### Today's Goal
Vite + TypeScript + React me ek **minimal, clean UI** build karna jo FastAPI ke SSE stream ko consume karke typewriter effect ke sath text render kare, hyperparameter sliders provide kare, aur sath hi poore project ke liye ek automated **Pytest Test Suite** (`tests/`) complete karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Consuming SSE in React (Vite + TypeScript)
1. **Intuition**:
   Browser me stream padhna ek pani ke pipe par bucket lagane jaisa hai. Jab tak pipe se bundein (tokens) gir rahi hain, bucket me pani jama hota rehta hai aur screen par real-time dikhta rehta hai. Button dabate hi button disable ho jana chahiye taaki user dubara click karke backend ko spam na kare.
2. **What It Is & Why Needed**:
   Standard `fetch` poora response aane tak resolve nahi hota. SSE stream ko consume karne ke liye ya toh `EventSource` API use karte hain ya standard `fetch` API ke `response.body.getReader()` ka use karke readable stream chunks ko `TextDecoder` se decode karte hain.
3. **State Management Flow**:
   - `prompt`: String (user input).
   - `temperature`: Number (0.1 se 1.5, default 0.8).
   - `top_k`: Number (1 se 100, default 40).
   - `generation`: String (accumulating output).
   - `isGenerating`: Boolean (controls loading spinner & button disabled state).
   - `error`: String or null (network error alerts).

---

#### Concept 2: Comprehensive Pytest Test Suite
Engineering reliability ke liye hum 4 critical tests implement karte hain:
1. **`test_shapes.py`**:
   - Verifies input `(B, T)` produces logits `(B, T, V)`.
   - Verifies intermediate MLP, Attention, and LayerNorm tensor dimensions.
2. **`test_causal_mask.py`**:
   - Verifies zero future leakage: Changing tokens at index $> t$ must result in $0.0000$ change in logits at index $\le t$.
3. **`test_kv_cache.py`**:
   - Verifies that cached forward pass and standard non-cached forward pass produce mathematically close logits (`torch.allclose(atol=1e-4)`).
4. **`test_api.py`**:
   - Uses FastAPI `TestClient` to verify `/health` returns 200 OK and invalid prompt parameters return 422 Unprocessable Entity.

---

#### Input/Output & UI State
- UI Interface Components:
  - Top: Clean header with model architecture badge (e.g. `AksharGPT | 4-Layer | 3.2M Params`).
  - Middle: Prompt textarea + Slider controls (Temp, Top-K).
  - Bottom: Streaming Markdown output box + Copy-to-clipboard button.
- Pytest Execution:
  - Terminal: `pytest tests/ -v` $\to$ All 4 test modules show green `PASSED`.

#### Sanity Check To Run
```bash
# Run the automated verification suite
pytest tests/ -v
# Expected:
# tests/test_shapes.py::test_output_shapes PASSED
# tests/test_causal_mask.py::test_no_future_leakage PASSED
# tests/test_kv_cache.py::test_cache_equivalence PASSED
# tests/test_api.py::test_api_endpoints PASSED
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: React me streaming responses handle karte waqt standard `await response.json()` kyu use nahi kiya ja sakta?
   - *Model Answer*: `response.json()` tab tak wait karta hai jab tak poora HTTP response stream close nahi ho jata. Streaming UI ke liye hume chunks continuously process karne hote hain, isliye `response.body.getReader()` se `ReadableStreamDefaultReader` nikaal kar `while (true)` loop me chunks decode karke UI state append ki jati hai.
2. **Question**: Causal mask leakage test mathematically kaise verify karta hai ki future tokens past predictions me leak nahi ho rahe?
   - *Model Answer*: Test sequence ke last $k$ tokens ko random noise se replace karta hai aur modified input par forward pass run karta hai. Agar causal mask sahi hai, toh un-modified past positions par output logits ka absolute difference strictly zero ($< 10^{-6}$) hona chahiye. Agar difference non-zero aata hai, iska matlab future information past me leak ho rahi hai.
3. **Question**: Pytest suite kisi ML candidate ke resume aur interview me kya value add karta hai?
   - *Model Answer*: Ad-hoc scripts run karne ke bajaye automated unit tests likhna software engineering maturity aur defensive programming show karta hai. Ye prove karta hai ki candidate ne Transformer ko sirf "visualize" nahi kiya, balki mathematical invariants (shapes, causality, numerical precision) ko rigorously validate kiya hai.

#### Expected Output at End of Day
- Clean, responsive React UI running locally on `http://localhost:5173`.
- Smooth typewriter token stream rendered in real-time.
- All unit tests in `tests/` passing cleanly with zero errors.

---

### DAY 13: Deployment, Documentation & Placement Pitch Drill

#### Today's Goal
Model aur backend ko cloud par deploy karna (Hugging Face Spaces / Render free-tier), React frontend ko Vercel/Netlify par host karna, free-tier cold-start handling document karna, repository ka public `README.md` polish karna, aur 5-minute placement pitch aur top-20 interview questions ko drill karna.

---

#### Concepts Needed (Detailed Breakdown)

#### Concept 1: Free-Tier Deployment & The Cold-Start Reality
1. **The Reality of Free Tiers**:
   Free services (jaise Render ya Hugging Face Spaces free CPU tier) 15 minute ke inactivity ke baad instance ko spin down (sleep mode) kar dete hain. Jab koi recruiter link par click karta hai, toh server ko wake up hone me **45–90 seconds** lag sakte hain (Cold Start).
2. **How to Handle in Engineering**:
   - UI me ek clean alert banner add karo:
     *"Note: Free-tier instance spins down on inactivity. First request may take ~60s to wake up the server. Subsequent generations stream instantly."*
   - `/health` ping lagao jo page load par background me fire ho taaki user prompt type karne tak server warm ho jaye.
3. **README Documentation Standards**:
   Ek top-tier README me sirf code nahi hota:
   - Architecture diagram (Mermaid).
   - Training loss curves & Ablation comparison table.
   - Exact dataset source, size, and license statement.
   - Measured Tokens/sec benchmarks (CPU vs GPU).
   - Reproducible one-line Docker or setup instructions.

---

#### Concept 2: The 5-Minute Placement Pitch Structure
Interviewer ke samne project ko 5 structured segments me present karna:
1. **The Hook (30 sec)**: Problem kya thi aur scratch se kyu banaya.
2. **The Architecture (90 sec)**: Model specs (Pre-LN, heads, dimensions, parameter formula).
3. **The Engineering Edge (90 sec)**: BPE from scratch, KV-cache decoding optimization (per-token $O(T^2) \to O(T)$), aur numerical verification.
4. **The Empirical Results (60 sec)**: BPC vs Loss, ablation findings.
5. **The Serving Infrastructure (30 sec)**: FastAPI SSE + React streaming integration.

---

#### Sanity Check To Run
```bash
# Verify production build of frontend
cd frontend && npm run build
# Ensure zero TypeScript compilation errors
```

#### Explain-Test Questions (Daily Gatekeeper)
1. **Question**: Free cloud tiers par deployment karte waqt "Cold Start" problem kya hoti hai aur tumne apne application me ise user-experience perspective se kaise handle kiya?
   - *Model Answer*: Free tiers inactivity par compute resources reclaim karne ke liye container ko suspend kar dete hain; naye request par container spin-up aur PyTorch environment load hone me 45-90 seconds lagte hain. Maine UI me upfront descriptive notice add kiya aur page load hote hi ek non-blocking `/health` handshake ping trigger kiya jo user ke prompt type karne tak server ko pre-warm kar deta hai.
2. **Question**: Agar ek interviewer puche: "Did you just copy nanoGPT or Karpathy's code?", toh tum iska kya structured technical defense doge?
   - *Model Answer*: "Maine Karpathy ke educational resources se foundational theory seekhi, lekin mera implementation modular production repo hai jisme Hindi Devanagari specific Unicode NFC normalization, scratch se likha hua BPE subword tokenizer with BPC evaluation, Pre-LN transformer blocks, unit test suite (causal leak verification aur KV-cache `torch.allclose` parity), aur real-time SSE streaming ke sath FastAPI backend aur React frontend shamil hain."
3. **Question**: AksharGPT ki primary architectural limitations kya hain aur agar 2 mahine aur milte toh tum agla kya feature add karte?
   - *Model Answer*: Current limitations: Context window limited hai (128-256 tokens) due to compute constraints, aur learned absolute positional embeddings sequence length extrapolate nahi kar sakte. Agla logical step hoga Rotary Positional Embeddings (RoPE) implement karna, FlashAttention-2 integrate karna for memory efficiency, aur larger Hindi corpus par instruct-tuning (SFT) perform karna.

#### Expected Output at End of Day
- Deployed live URL of React frontend and FastAPI backend.
- Professional public `README.md` with loss plots, ablation tables, and diagrams.
- 5-minute technical pitch rehearsed and delivered smoothly without hesitations.
- Full mastery of all 13 days of architecture, math, and code!

---

## 6. WHEN TO USE WHAT (DECISION GUIDE)

Architecture aur engineering design me koi option "best" nahi hota; har option ek trade-off hota hai. Interview me jab tumse pucha jaye: *"Why did you use X instead of Y?"*, toh tumhara answer kisi blog post ka opinion nahi, balki functional trade-offs par based hona chahiye.

Neeche diya gaya quick-reference decision map tumhare mental model ko clear karega:

```
Task: Autoregressive Next-Token Generation (Open-ended story, dialogue)
  └─> Architecture: Decoder-Only (GPT style)
Task: Text Classification, Sentiment, Embedding, Semantic Search
  └─> Architecture: Encoder-Only (BERT style)
Task: Language Translation, Text Summarization (Input length != Output length)
  └─> Architecture: Encoder-Decoder (T5 / Original Transformer)

Dataset Size < 1MB & Limited Compute (CPU / Free Colab)
  └─> Tokenizer: Character-Level Tokenizer (Vocabulary: ~100 tokens, Zero OOV)
Dataset Size 5MB–100MB & Production Target
  └─> Tokenizer: Byte-Pair Encoding (BPE) (Vocab: 512–2048 tokens, Good compression)
Never use in modern LLMs:
  └─> Word-Level Tokenizer (Vocabulary explodes to 500k+, massive OOV rate)

Deep Architecture (> 4 layers) & Fast Convergence
  └─> Normalization: Pre-LayerNorm (Stable identity gradient highway)
Legacy / Original Paper Setup:
  └─> Normalization: Post-LayerNorm (Requires delicate warmup, gradients vanish in deep nets)
High-Throughput Modern LLMs (Llama, Mistral):
  └─> Normalization: RMSNorm (Drops mean-centering, saves ~10-15% memory I/O)

Sequence Length is Fixed and <= block_size:
  └─> Positional Encoding: Learned Absolute Embeddings (Simple, effective lookup)
Zero extra learnable parameters needed:
  └─> Positional Encoding: Sinusoidal Fixed Embeddings (Deterministic trigonometric)
Need Length Extrapolation beyond context window:
  └─> Positional Encoding: Rotary Position Embeddings (RoPE) (Relative complex rotation)

Smooth non-linear feature transformation:
  └─> Activation: GELU (Gaussian Error Linear Unit - Standard for GPT-2/3)
Peak expressivity in modern open-source models:
  └─> Activation: SwiGLU (Gated Linear Unit - Used in Llama; requires 3 weight matrices)
Avoid in Transformers:
  └─> Activation: ReLU (Dead neuron problem impairs representation capacity)

Training Transformer Parameters:
  └─> Optimizer: AdamW (Decoupled weight decay prevents variance corruption)
Never use for Transformers:
  └─> Optimizer: Standard SGD (Fails to handle vastly different gradient scales across attention heads)

Open-ended creative generation with diversity:
  └─> Sampling: Temperature (0.7 - 0.9) + Top-K (40 - 50)
Deterministic tasks (Code syntax, Math, Exact fact extraction):
  └─> Sampling: Greedy Decoding (Argmax / Temperature -> 0)
Probability mass heavily variable across steps:
  └─> Sampling: Top-P / Nucleus Sampling (Dynamic probability threshold)

Unidirectional LLM token streaming to browser:
  └─> Serving: Server-Sent Events (SSE) (Simple HTTP, firewall friendly, native reconnection)
Bidirectional interaction (Voice audio streaming, collaborative canvas):
  └─> Serving: WebSockets (Full duplex TCP, higher operational complexity)
```

---

## 7. WHY THIS CHOICE AND NOT THE OTHERS (COMPARISON TABLES)

Is section me hum har ek architectural component ko scientifically analyze karenge. Placement interviewer ka favorite trap question hota hai: *"Why didn't you use BERT or T5 here?"* ya *"Why did you bother with BPE instead of sticking to characters?"* Har table ke baad di gayi explanation tumhara exact verbal defense hai.

---

### 7.1 Decoder-Only vs Encoder-Only vs Encoder-Decoder

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Decoder-Only (GPT style)** | Causal self-attention use karta hai; har token sirf past tokens attend karta hai ($j \le i$). Autoregressive generation. | Training and inference loop identical hote hain. Generative tasks (stories, dialogue, continuous text) ke liye mathematically optimal. Single model stack. | Bidirectional context nahi hota; text classification me bidirectional encoders se marginally kam sample-efficient. | **CHOSEN**. AksharGPT ka primary goal Hindi autoregressive generative text creation hai. |
| **Encoder-Only (BERT style)** | Unmasked bidirectional attention use karta hai; har token left aur right dono context attend karta hai. | Har token ka rich contextual representation banta hai. Classification, NER, aur similarity search me superior. | Free-form text generate nahi kar sakta. Next-token prediction autoregressively impossible hoti hai bina causal mask ke. | **NOT CHOSEN**. Generative language model build karna hai, classifier nahi. |
| **Encoder-Decoder (T5 / BART)** | Encoder input sequence ko bidirectionally process karta hai; Decoder cross-attention use karke output autoregressively emit karta hai. | Translation (English to Hindi) aur abstractive summarization ke liye best architecture. | Do alag networks maintain karne padte hain; parameter count inflate hota hai; latency double hoti hai. | **NOT CHOSEN**. Single language next-token prediction ke liye cross-attention module unnecessary engineering overhead hai. |

> **Mentor's Plain-Language Defense**:  
> *"Humne Decoder-only architecture isliye choose kiya kyunki humara objective autoregressive next-token Hindi generation hai. Encoder-only models generate nahi kar sakte kyunki wo future tokens ko mask nahi karte, aur Encoder-Decoder translation jaise conditional tasks ke liye designed hai jisme input aur output alag sequences hoti hain. GPT-style decoder simple, elegant aur computationally focused hai."*

---

### 7.2 Character-Level vs BPE vs Word-Level Tokenization

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Character-Level** | Har individual character aur matra ko ek unique integer ID assign karta hai. | Vocab size minimal (~100 tokens); zero Out-of-Vocabulary (OOV) tokens; embedding layer memory negligible. | Sequence length bohot lambi hoti hai; context window ($T=128$) me sirf 2-3 sentences fit hote hain; quadratic attention cost. | **CHOSEN (Phase 1 Baseline)**. Foundation clear karne ke liye perfect start hai. |
| **Byte-Pair Encoding (BPE)** | Raw UTF-8 bytes se start karta hai aur frequent adjacent byte pairs ko iteratively merge karke subwords banata hai. | Sequence length 2.5x–3x compress ho jati hai; rich semantic representation; zero OOV (bytes fallback); standard in modern LLMs. | Merge table maintain karni padti hai; tokenizer training step add hota hai; vocabulary tuning zaroori hai. | **CHOSEN (Phase 3 Upgrade)**. Resume me BPE from scratch implement karna highlight banega. |
| **Word-Level** | Space aur punctuation par split karke har pure word ko token ID deta hai. | Sequence length shortest hoti hai; human-interpretable tokens. | Vocabulary size explode ho jati hai (100k+ words); unseen words `<UNK>` ban jate hain; Hindi inflectional morphology me fail ho jata hai. | **NOT CHOSEN**. Hindi me gender, number, aur case ke sath verb endings badalti hain ("karta", "karti", "karte"), jisse word vocab explode ho jayegi. |

> **Mentor's Plain-Language Defense**:  
> *"Pehle character-level tokenizer se shuru karke humne system ko verify kiya taaki vocab size minimal rahe aur OOV ka jhanjhat na ho. Lekin character level par sequence length lambi hoti hai jo quadratic attention compute waste karti hai. Isliye Day 8 par humne scratch se Byte-Pair Encoding (BPE) implement kiya, jo sequence ko compress karta hai aur rare words ko graceful byte-level fallback deta hai."*

---

### 7.3 Learned vs Sinusoidal vs RoPE Positional Encoding

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Learned Absolute Embeddings** | Ek learnable matrix $W_p \in \mathbb{R}^{T_{\text{max}} \times C}$ jo har position $0 \dots T-1$ ko ek vector assign karti hai (GPT-2 style). | Simple implementation (`nn.Embedding`); gradient descent ke through position patterns data se naturally adapt hote hain. | Context length extrapolation zero hoti hai (agar $T_{\text{max}}=128$ par train hua toh position 129 predict nahi kar sakta). | **CHOSEN**. Free-tier training aur 13-day sprint ke liye most practical aur robust solution hai. |
| **Sinusoidal Fixed Embeddings** | Fixed Sine aur Cosine trigonometric waves of different frequencies (Vaswani et al., 2017). | Zero extra learnable parameters; theoretical continuous position interpolation. | Empirical NLP benchmarks me learned embeddings se koi significant advantage nahi dikhata; implementation tricky hoti hai. | **NOT CHOSEN**. Learned embeddings empirical optimization me zyada flexible rehte hain. |
| **Rotary Embeddings (RoPE)** | Query aur Key vectors ko 2D complex plane me rotate karta hai based on their absolute position. | Relative position encode karta hai; length extrapolation superior; modern industry standard (Llama, Mistral). | Math implementation complex hai; tensor reshaping overhead; 13-day scratch timeline me time budget derail kar sakta hai. | **NOT CHOSEN (Future Work)**. Interview me iska theoretical comparison bata kar mentor impression create karenge. |

> **Mentor's Plain-Language Defense**:  
> *"Humne GPT-2 style learned absolute positional embeddings choose kiye kyunki humari context window fixed hai ($T=128$) aur ye PyTorch me clean aur numerically stable hain. Interview me main RoPE ka mathematical formulation (rotational 2D matrix multiplication) explain kar sakta hoon as the next architectural upgrade."*

---

### 7.4 Pre-LayerNorm vs Post-LayerNorm

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Pre-LayerNorm** | LayerNorm sub-layer (Attention/MLP) se pehle apply hoti hai: $x + F(\text{LN}(x))$. | Residual stream pure identity highway bani rehti hai; gradients bina damping ke propagate hote hain; warmup ke bina bhi stable training. | Final block ke baad ek extra LayerNorm (`ln_f`) lagana mandatory hota hai. | **CHOSEN**. Modern deep transformers ka standard hai (GPT-3, LLaMA). |
| **Post-LayerNorm** | LayerNorm residual addition ke baad lagti hai: $\text{LN}(x + F(x))$ (Original 2017 paper). | Sub-layer outputs naturally bounded rehte hain. | Deep architectures (> 6 layers) me backpropagation gradients vanish ho jate hain; extreme learning rate sensitivity; warmup fail hote hi training diverge. | **NOT CHOSEN**. Small compute budget me training instability ka risk hum afford nahi kar sakte. |

> **Mentor's Plain-Language Defense**:  
> *"Original 2017 Transformer me Post-LN tha, lekin usme deep networks me residual path normalize hone ki wajah se gradient backpropagation block ho jata tha. Pre-LN me residual stream clean rehti hai ($x_{l+1} = x_l + F(\text{LN}(x_l))$), jisse model first iteration se bina kisi loss spike ke smoothly train hota hai."*

---

### 7.5 LayerNorm vs RMSNorm

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **LayerNorm** | Activations ka mean aur variance dono compute karke re-center aur re-scale karta hai with learnable $\gamma$ and $\beta$. | Strict zero-mean, unit-variance guarantee; PyTorch standard primitive (`nn.LayerNorm`). | Mean calculate karne me do reduction passes lagte hain, jo memory bandwidth bound hote hain. | **CHOSEN**. Standard PyTorch support, zero dependency, and foundational correctness. |
| **RMSNorm (Root Mean Square)** | Mean calculation drop kar deta hai; sirf root mean square of activations se scale karta hai. | 10%–15% compute speedup on GPU memory bandwidth; LLaMA-style efficiency. | Implementation scratch se likhni padti hai; small 1-5M parameter models par wall-clock speedup negligible hota hai. | **NOT CHOSEN (Ablation candidate)**. PyTorch native LayerNorm is robust for our scale. |

> **Mentor's Plain-Language Defense**:  
> *"LayerNorm mathematically activations ko re-center aur re-scale karta hai. RMSNorm mean shift ko drop karke sirf scaling karta hai jo GPU compute me thoda fast hota hai. Lekin humare 1M–5M model scale par bottleneck memory bandwidth nahi balki dataset size hai, isliye PyTorch ka built-in `nn.LayerNorm` mathematically most robust choice hai."*

---

### 7.6 ReLU vs GELU vs SwiGLU

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **GELU (Gaussian Error Linear Unit)** | Activation ko Gaussian CDF se multiply karta hai: $x \cdot \Phi(x)$. Smooth, probabilistic non-linearity. | Smooth gradients everywhere; small negative values allow karta hai; GPT series ka gold standard. | Transcendental functions ($\tanh$ ya $\text{erf}$) compute karne me thoda CPU overhead. | **CHOSEN**. Transformer MLPs ke liye empirically proven best balance. |
| **ReLU** | Negative values ko zero kar deta hai: $\max(0, x)$. | Computationally ultra-fast (simple thresholding). | "Dead ReLU" problem: agar neuron negative region me trap ho gaya toh gradient zero ho jata hai aur wo kabhi recover nahi hota. | **NOT CHOSEN**. Representation learning capacity severely drop ho jati hai. |
| **SwiGLU** | Swish-activated Gated Linear Unit: $\text{Swish}(x W_1) \otimes (x W_2)$. | Modern LLMs (LLaMA) me highest performance and convergence efficiency. | 3 linear weight matrices chahiye instead of 2; parameter count 1.5x badh jata hai. | **NOT CHOSEN**. Compute aur parameter budget tight hai; GELU fits our clean architecture. |

> **Mentor's Plain-Language Defense**:  
> *"ReLU ka sharp zero-cutoff negative activations par dead neurons create karta hai, jisse attention representations sparse aur degraded ho jati hain. GELU continuous aur smooth curvature provide karta hai jo optimization landscape ko convex-like smooth banata hai, isliye humne GELU use kiya."*

---

### 7.7 Adam vs AdamW vs SGD

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **AdamW** | Adam optimizer jisme weight decay decoupled hai: $\theta \leftarrow \theta - \eta \lambda \theta - \eta \frac{m}{\sqrt{v}+\epsilon}$. | True $L_2$ regularization; prevents parameter scale explosion; standard for all LLM pretraining. | Thoda zyada GPU memory (stores first and second moments: 2x model size). | **CHOSEN**. Modern transformer training bina AdamW ke unthinkable hai. |
| **Standard Adam** | Weight decay gradient me add karta hai as $L_2$ penalty: $g + \lambda \theta$. | Familiar API. | Adaptive second-moment scaling ki wajah se frequent features par decay suppress ho jata hai; poor generalization. | **NOT CHOSEN**. Loshchilov & Hutter (2019) ne mathematically prove kiya hai ki standard Adam weight decay me flawed hai. |
| **SGD with Momentum** | Constant step in direction of exponentially smoothed gradients. | Low memory (sirf velocity store karta hai). | Transformers ke heterogeneous gradient scales par completely fail ho jata hai; convergence extremely slow. | **NOT CHOSEN**. Self-attention multi-head gradients SGD ke sath converge nahi hote. |

> **Mentor's Plain-Language Defense**:  
> *"Standard Adam me weight decay gradient me mix ho jati hai jisse adaptive second moment variance estimate distort hota hai. AdamW true weight decay ko gradient updates se decouple karta hai, jisse model generalize behtar karta hai aur weights explode nahi hote."*

---

### 7.8 Greedy vs Temperature vs Top-K vs Top-P Sampling

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Temperature + Top-K** | Logits ko $T$ se scale karke top $K$ candidates me truncate karta hai aur categorize sample karta hai. | Repetitive loops avoid karta hai; hallucinations control rehti hain; high lexical diversity. | Fixed $K$ tab sub-optimal ho sakta hai jab distribution bohot flat ya sharp ho. | **CHOSEN**. Best trade-off for interactive creative text generation. |
| **Greedy Search** | Har step par highest probability token ($\arg\max$) pick karta hai. | 100% deterministic; zero randomness; ideal for validation benchmarks. | Degenerate loops me phans jata hai; repetitive robotic sentences generate karta hai. | **CHOSEN for benchmarks only** (Greedy vs Sampling contrast). |
| **Top-P (Nucleus)** | Cumulative probability mass threshold $P$ (e.g. 0.9) tak ke smallest set of tokens choose karta hai. | Dynamic candidate pool size; adaptable across sharp and flat distributions. | Sort operation on full vocabulary per token step; CPU runtime me slightly high latency. | **NOT CHOSEN as primary** (Can be added as 5-line extension). |

> **Mentor's Plain-Language Defense**:  
> *"Greedy decoding hamesha local argmax chunta hai jisse model 'aur aur aur' jaise repetitive loops me lock ho jata hai. Temperature logits ke confidence ko modulate karta hai aur Top-K unlikeliest long-tail noise tokens ko cutoff karta hai. Dono ka combination high-quality readable text produce karta hai."*

---

### 7.9 Dataset Choices (Public Domain Literature vs CC BY-SA vs Web Scrapes)

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Classical Literature (Premchand, Kabir, Tulsidas)** | Indian Copyright Act ke under author death ke 60 years baad works Public Domain me enter karte hain (Premchand d. 1936). | 100% legally Public Domain; zero copyright liability; rich literary syntax; high cultural value. | Historical/classical vocabulary; modern colloquial words nahi hote. | **CHOSEN (Primary Core)**. Purest legal and ethical ground for training models. |
| **Hindi Wikisource & Wikipedia Dumps** | Wikisource classical texts & Hindi Wikipedia articles under **CC BY-SA 4.0** license. | Large open corpus; diverse modern topics; completely open for reuse with proper attribution. | Public Domain nahi hai (CC BY-SA attribution mandatory hai); citations `[1]`, markdown, aur boilerplate clean karna padta hai. | **CHOSEN (Secondary with Attribution)**. License verified & attributed in README. |
| **Raw Web Scrapes / Song Lyrics** | Popular Bollywood lyrics, blogs, ya modern books scraped without permission. | Easy to scrape, catchy modern language. | **STRICTLY PROHIBITED**. Blatant copyright infringement. Recruiters and legal compliance red-flag this instantly. | **REJECTED**. Unethical and violates placement code of conduct. |

> **Mentor's Plain-Language Defense**:  
> *"Humne copyright compliance ko seriously liya: Munshi Premchand (d. 1936), Kabir aur Tulsidas ke works strictly Public Domain me hain (Indian Copyright Act ke 60-year post-mortem rule ke mutabiq). Additional text ke liye humne Hindi Wikisource/Wikipedia use kiya jo CC BY-SA 4.0 ke under open-access hai, aur repo README me explicit attribution provide kiya. Internet se random copyrighted lyrics ya contemporary novels scrape karna legal aur ethical violation hai jo placements me reject kara sakta hai."*

---

### 7.10 From Scratch vs HuggingFace Transformers vs nanoGPT

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **From Scratch (Pure PyTorch Tensors)** | Har matrix multiply, mask, residual, aur attention block khud likhna. | 100% foundational mastery; white-box debugging; placement interview questions me zero hesitation. | Time-consuming; khud bug-fixing karni padti hai. | **CHOSEN**. IIIT placement me yahi tumhe top 1% candidates me stand out karayega. |
| **HuggingFace `AutoModelForCausalLM`** | `from transformers import GPT2LMHeadModel` pipeline use karna. | 10 lines me model run ho jata hai; production utilities pre-built. | Interview me interviewer pehle minute me bolega: 'Tumne toh bas library call ki hai, tumhe math kya aati hai?' | **REJECTED**. Zero educational value for core ML interviews. |
| **nanoGPT Copy-Paste** | Andrej Karpathy ka single-file repo directly clone karna. | Clean architecture. | Plagiarism detectors aur experienced interviewers script dekh kar turant pehchan lete hain ki ye student ka original work nahi hai. | **REJECTED AS A CLONE**. Hum architecture se inspiration lenge lekin Hindi tokenizer, tests, SSE backend aur React UI khud banayenge. |

> **Mentor's Plain-Language Defense**:  
> *"HuggingFace wrapper chalana ek software consumer ka kaam hai, machine learning engineer ka nahi. Scratch se likhne se mujhe har intermediate tensor dimension, causal leakage test, aur KV-cache memory pointer ka exact control mila jo interview me meri depth prove karta hai."*

---

### 7.11 PyTorch vs TensorFlow vs JAX

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch** | Dynamic computation graph (Eager execution) with native pythonic debugging. | Industry de-facto standard for ML research and generative AI; pythonic `pdb` debugging; best community support. | Deployment me TorchScript/ONNX compilation kabhi-kabhi extra step mangta hai. | **CHOSEN**. 90%+ ML job descriptions specifically PyTorch mangte hain. |
| **TensorFlow / Keras** | Static graph compilation (originally) with high-level abstractions. | Good enterprise legacy deployment. | Verbose syntax; research community se almost phased out in Generative AI. | **NOT CHOSEN**. Industry is moving away for LLM architectures. |
| **JAX / Flax** | Functional programming model with `vmap`, `pmap`, and XLA compilation. | Ultra-fast on Google TPUs; elegant functional math. | Steep learning curve; non-intuitive state management; placement recruiters standard PyTorch prefer karte hain. | **NOT CHOSEN**. Placement time par experimental framework me time waste nahi karna. |

> **Mentor's Plain-Language Defense**:  
> *"PyTorch Generative AI aur LLM engineering ka absolute industry standard hai. Iski dynamic graph execution tensor operations ko step-by-step debug aur assert karna extremely intuitive banati hai, jo scratch implementation ke liye critical hai."*

---

### 7.12 Free GPU Options: Local CPU vs Google Colab vs Kaggle Notebooks

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Google Colab (Free T4)** | Browser-based Jupyter environment with free Nvidia T4 (16GB VRAM). | Fast matrix operations; handles 10M param models in 30 mins; PyTorch pre-installed. | 12-hour session timeout; random disconnections; daily quota limits. | **CHOSEN for Training Runs**. Perfect for fast 30-minute training sprints. |
| **Kaggle Notebooks (T4 x 2)** | Kaggle cloud kernel with 30 hours free GPU per week. | More reliable uptime than Colab; persistent output files. | Interactive code editing is clunkier than local VS Code. | **CHOSEN as Backup GPU**. |
| **Local CPU (Laptop)** | Local machine processor (Intel/AMD x86). | Zero internet dependency; zero timeout; instant code reloading in VS Code. | Training slow hoti hai (10x slower than T4); limits model size to ~1-2M params. | **CHOSEN for Code Development & Unit Tests**. Local par likho aur test pass karo, train GPU par karo. |

> **Mentor's Plain-Language Defense**:  
> *"Code development, architecture prototyping, unit tests, aur FastAPI/React integration hum local machine par run karenge. Actual heavy training runs Colab ya Kaggle ke free Nvidia T4 GPU par 30-40 minute me complete karke trained weights `.pt` file local repo me pull kar lenge."*

---

### 7.13 Streamlit vs React + FastAPI vs Gradio

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **React + FastAPI** | Modern decoupled full-stack architecture. FastAPI serves SSE stream via async Python; React renders responsive UI. | Production-grade software architecture; teaches asynchronous HTTP streaming; massive resume value. | Thoda zyada initial setup time (~2 days). | **CHOSEN**. Differentiates you from 99% candidates who only know basic Python scripts. |
| **Streamlit** | Pure Python script that reruns top-to-bottom on every user interaction. | Fast 20-line prototype; zero frontend knowledge needed. | Server-state management is terrible; full-page reruns kill streaming performance; interviewers consider it a hobby tool. | **NOT CHOSEN**. We are building an engineering project, not a weekend toy. |
| **Gradio** | Python-based UI toolkit specifically for ML models (HuggingFace default). | Built-in streaming components; easy HuggingFace Space deployment. | Clunky custom styling; does not showcase full-stack engineering capability. | **NOT CHOSEN**. Lacks production full-stack depth. |

> **Mentor's Plain-Language Defense**:  
> *"Streamlit ya Gradio use karna easy hota hai lekin wo recruiter ko ye impression deta hai ki candidate ko software engineering ka koi experience nahi hai. FastAPI + React decoupling real-world microservice architecture reflect karti hai jisme model async backend par run hota hai aur frontend smoothly stream render karta hai."*

---

### 7.14 Server-Sent Events (SSE) vs WebSockets for Streaming

| Option | How It Works | Pros | Cons | Why Chosen / Not Chosen Here |
| :--- | :--- | :--- | :--- | :--- |
| **Server-Sent Events (SSE)** | Standard HTTP connection with `text/event-stream`. Unidirectional server-to-client streaming. | Simple HTTP semantics; automatic browser reconnection; proxy/firewall friendly; native standard in OpenAI API. | Client server ko stream ke beech me messages nahi bhej sakta (unidirectional). | **CHOSEN**. Autoregressive LLM generation ke liye 100% natural fit. |
| **WebSockets** | Full-duplex bidirectional TCP socket connection. | Bidirectional real-time communication (both ways simultaneously). | Complex handshake; custom keep-alive/heartbeat pinging; corporate proxies aur load balancers block kar dete hain; stateful connection management overhead. | **NOT CHOSEN**. Prompt ek baar bheja jata hai aur tokens stream hote hain; bidirectional connection overhead completely unnecessary hai. |

> **Mentor's Plain-Language Defense**:  
> *"LLM inference inherently unidirectional problem hai: user ek prompt submit karta hai aur model sequence of tokens stream karta hai. Server-Sent Events standard HTTP par chalte hain aur browser natively reconnect karta hai, jabki WebSockets stateful bi-directional socket overhead create karte hain jo yahan unnecessary complexity thi."*

---

## 8. STARTING HYPERPARAMETERS

Yahan do specific configurations di gayi hain: ek **CPU-friendly configuration** (jisse tum local laptop par bina GPU ke 10-15 minute me train aur test kar sako), aur ek **T4 GPU-optimized configuration** (Colab/Kaggle ke liye jo headline resume benchmarks produce karegi).

*Note: In parameters ko initial baseline maano. Exact convergence metrics are to be measured on your specific hardware and cleaned dataset.*

### 8.1 Configuration Comparison Table

| Hyperparameter | Symbol | CPU-Sized (Local Dev) | T4 GPU-Sized (Colab/Kaggle) | Purpose & Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Transformer Layers** | $N_{\text{layer}}$ | **3** | **6** | Network depth; representation hierarchy |
| **Attention Heads** | $n_h$ | **3** | **6** | Multi-subspace attention parallelism |
| **Embedding Dimension** | $C$ ($d_{\text{model}}$) | **192** | **384** | Channel representation capacity |
| **Head Dimension** | $d_k = C / n_h$ | **64** | **64** | Per-head vector dimension |
| **Context Window** | $T$ (`block_size`) | **64** | **128** (or 256) | Max sequence length per sample |
| **Batch Size** | $B$ | **16** | **64** | Samples processed in parallel per step |
| **Peak Learning Rate** | $\eta_{\text{max}}$ | **$1 \times 10^{-3}$** | **$5 \times 10^{-4}$** | Max learning rate at peak of warmup |
| **Min Learning Rate** | $\eta_{\text{min}}$ | **$1 \times 10^{-4}$** | **$5 \times 10^{-5}$** | Final learning rate floor ($0.1 \times \eta_{\text{max}}$) |
| **Warmup Iterations** | $W$ | **100** | **250** | Steps to ramp up LR from zero |
| **Max Iterations** | $M$ | **1,500** | **4,000** | Total training gradient steps |
| **Weight Decay** | $\lambda$ | **0.01** | **0.05** | Decoupled regularization on 2D weights |
| **Dropout** | $p$ | **0.1** | **0.15** | Random neuron deactivation for regularization |
| **Gradient Clipping** | $\|\mathbf{g}\|_{\text{max}}$ | **1.0** | **1.0** | Maximum $L_2$ norm threshold for gradients |
| **Approx Parameters** | — | **~1.8M** *(to be measured)* | **~8.2M** *(to be measured)* | Total trainable parameter count |
| **Est. Training Time** | — | **~15–20 mins** *(to be measured)* | **~30–45 mins** *(to be measured)* | Time on respective hardware |

---

### 8.2 What To Tune When Things Go Wrong

#### 1. Agar Loss Drop Nahi Ho Rahi (Model Underfitting / Stuck):
- **Learning Rate check karo**: Agar $\eta_{\text{max}} = 10^{-3}$ par loss 4.2 par stuck hai, toh LR ko $3 \times 10^{-4}$ karke dekho.
- **Warmup steps badhao**: Shuru me uninitialized attention gradients loss ko flatten kar dete hain; warmup ko 100 se badha kar 300 steps karo.
- **Check initialization**: Embeddings aur Linear layers ka standard deviation `0.02` hona chahiye (`nn.init.normal_(module.weight, mean=0.0, std=0.02)`).

#### 2. Agar Model Overfit Kar Raha Hai (Train loss 1.2, Val loss 3.8):
- **Model Size chhota karo**: Agar dataset sirf 2MB hai, toh $N_{\text{layer}}=6$ se girakar $N_{\text{layer}}=3$ ya $4$ karo.
- **Dropout increase karo**: Dropout ko $0.1$ se badhakar $0.2$ karo.
- **Weight Decay badhao**: $\lambda$ ko $0.01$ se $0.1$ karo.
- **Collect more text**: Dataset size ko double karo (public domain source se additional stories merge karo).

#### 3. Agar Training Bohot Slow Hai (OutOfMemory ya Slow Step Latency):
- **`block_size` halve karo**: Attention memory quadratic hoti hai ($T^2$). $T=256$ ko $T=128$ karne se attention compute **$4\times$ fast** ho jata hai!
- **`batch_size` kam karo, Gradient Accumulation use karo**: Agar GPU par OOM aa raha hai, toh physical batch size 16 karo aur `accum_steps=4` lagao ($16 \times 4 = 64$ effective batch size).

---

## 9. ABLATION STUDIES SPECIFICATION

Ablation study tumhare project ko ek student tutorial project se elevate karke ek **academic research-grade engineering project** banati hai.

### 9.1 Fairness Protocol (Non-Negotiable)
Har ablation experiment me scientifically valid comparison ke liye ye 3 rules strictly maintain honge:
1. **Identical Seed**: `torch.manual_seed(42)` aur `np.random.seed(42)` har run ke top par set hoga.
2. **Identical Dataset Split**: Exact same 90% train tokens aur 10% validation tokens evaluate honge.
3. **Identical Compute Budget**: Har run exactly 1,500 iterations (ya fixed 500,000 tokens) par evaluate hoga.

---

### 9.2 The 4 Mandatory Ablation Experiments

#### Experiment 1: Architectural Depth ($N_{\text{layer}} \in \{2, 4, 6\}$)
- **Variable**: Change `n_layer = 2`, then `n_layer = 4`, then `n_layer = 6`. (Keep $C=192, n_h=4, T=64$ fixed).
- **Hypothesis**: Deeper model complex grammar behtar capture karega, lekin chote dataset par 6 layers overfit karengi.
- **Record**: Train loss, Val loss, Val PPL, Parameter count, Step time (ms).

#### Experiment 2: Multi-Head Parallelism ($n_h \in \{1, 2, 4, 8\}$)
- **Variable**: Change `n_head = 1` (Single head), `2`, `4`, `8`. (Keep $C=192$ fixed; notice $d_k = 192 / n_h$).
- **Hypothesis**: $n_h=1$ expressivity degrade karega; $n_h=4$ or $8$ multiple syntactic features simultaneously track karega.
- **Record**: Final Validation Loss and Perplexity.

#### Experiment 3: Positional Encoding Impact (Learned $W_p$ vs None $W_p = 0$)
- **Variable**: Forward pass me `x = tok_emb + pos_emb` ko replace karke `x = tok_emb` (zero positional information).
- **Hypothesis**: Without positional encodings, validation loss explode hogi aur generated sentences me word order completely fractured hoga.
- **Record**: Val Loss and sample generated text coherence.

#### Experiment 4: Context Window Length ($T \in \{64, 128, 256\}$)
- **Variable**: Context length $T=64$ vs $T=128$ vs $T=256$.
- **Hypothesis**: Larger context long-range dependencies capture karega lekin step time quadratically increase hoga.
- **Record**: Peak VRAM / Memory usage, Step latency (ms), Val Loss.

---

### 9.3 Structured Ablation Results Table Template (For README)

Tumhare real runs ke baad README me ye table populate hogi *(values marked as to be measured)*:

| Experiment | Configuration | Params | Val Loss (nats) | Val PPL | Throughput (tok/s) | Key Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | 4L, 4H, C=192, T=128 | *[to be measured]* | *[to be measured]* | *[to be measured]* | *[to be measured]* | Balanced benchmark |
| **Depth: Shallow** | 2L, 4H, C=192, T=128 | *[to be measured]* | *[to be measured]* | *[to be measured]* | *[to be measured]* | Faster, underfits slightly |
| **Depth: Deep** | 6L, 4H, C=192, T=128 | *[to be measured]* | *[to be measured]* | *[to be measured]* | *[to be measured]* | Higher capacity, risk of overfit |
| **Heads: Single** | 4L, 1H, C=192, T=128 | *[to be measured]* | *[to be measured]* | *[to be measured]* | *[to be measured]* | Degraded subspace learning |
| **No Positional** | 4L, 4H, C=192, No $W_p$ | *[to be measured]* | *[to be measured]* | *[to be measured]* | *[to be measured]* | Syntactic order destroyed |
| **Long Context** | 4L, 4H, C=192, T=256 | *[to be measured]* | *[to be measured]* | *[to be measured]* | *[to be measured]* | Higher memory, long memory |

---

## 10. SYSTEMATIC DEBUGGING CHECKLIST

Jab code crash ho ya model garbage output de, panic karne ke bajaye ek senior engineer ki tarah is structured triage order (First $\to$ Second $\to$ Third) ko follow karo:

---

### 10.1 Failure: Loss Not Decreasing / Stuck at Initial Baseline ($\approx \ln(V)$)
1. **Check 1st (Gradient Zeroing)**: Kya tumne loop me `optimizer.zero_grad(set_to_none=True)` call kiya hai? Agar zero_grad nahi kiya, toh gradients har iteration par endlessly accumulate hote rahenge aur optimization diverge ho jayegi.
2. **Check 2nd (Learning Rate Scale)**: Kya learning rate bohot high ($> 10^{-2}$) ya bohot low ($< 10^{-5}$) hai? Default $5 \times 10^{-4}$ par test karo.
3. **Check 3rd (Residual Addition)**: `TransformerBlock` ke forward pass me verify karo ki `x = x + attn(ln(x))` me original `x` add ho raha hai ya galti se overwrite (`x = attn(ln(x))`) ho raha hai.

---

### 10.2 Failure: Loss Explodes to `NaN` or `Inf`
1. **Check 1st (Attention Scaling $\sqrt{d_k}$)**: Kya Query-Key dot product me `1.0 / math.sqrt(d_k)` se divide karna bhool gaye? Bina iske dot products 100+ ho jate hain aur Softmax overflow hokar exact `NaN` emit karta hai.
2. **Check 2nd (Gradient Norm Clipping)**: Kya `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` backprop ke baad aur `optimizer.step()` se pehle present hai? Rare tokens loss spikes trigger karte hain jo gradient clipping ke bina weights ko explode kar dete hain.
3. **Check 3rd (Empty / Negative Temperature)**: Inference me temperature $T \le 0$ toh nahi ho gaya? $T=0$ division-by-zero produce karta hai.

---

### 10.3 Failure: Model Generates Repeating Garbage ("...है है है है...")
1. **Check 1st (Greedy Decoding Trap)**: Kya tum sampling me greedy argmax use kar rahe ho? Greedy search local loops me trap ho jata hai. Temperature ko $0.8$ aur Top-K ko $40$ set karke test karo.
2. **Check 2nd (Target Index Shift)**: Dataloader me verify karo ki target $y$ input $x$ se exactly $+1$ position shifted hai ($y[:, t] == x[:, t+1]$). Agar shift $0$ hua ($y = x$), toh model current token ko parrot ki tarah repeat karna seekh leta hai.
3. **Check 3rd (Severe Overfitting on Single Token)**: Dataset me trailing newline ya space characters ka disproportionate percentage toh nahi hai? Frequency check karo.

---

### 10.4 Failure: Shape Mismatch Error (`mat1 and mat2 shapes cannot be multiplied`)
1. **Check 1st (Linear Layer Projections)**: Verify dimensions: Agar input channel dimension $C=192$ hai, toh linear projection matrix ki in-features strictly $192$ honi chahiye.
2. **Check 2nd (Head Reshaping & Transpose)**: Multi-head split karte waqt reshape sequence:
   ```python
   # Correct idiom:
   x.view(B, T, n_head, C // n_head).transpose(1, 2) # Shape: (B, n_head, T, d_k)
   ```
   Agar `.transpose(1, 2)` bhool gaye, toh sequence dimension aur head dimension swap ho jayenge aur matrix multiply crash ho jayega.
3. **Check 3rd (Contiguous Memory)**: Transpose ke baad `.view()` call karne se pehle `.contiguous()` lagana mandatory hai (`x.transpose(1, 2).contiguous().view(...)`).

---

### 10.5 Failure: Causal Mask Leakage (Loss Drops to 0.01 in 20 Steps, but Garbage Generation)
1. **Check 1st (Mask Values)**: Causal mask ke upper triangle me values strictly `-float('inf')` honi chahiye, `0.0` nahi.
2. **Check 2nd (Mask Dimension Broadcasting)**: Mask ka shape `(1, 1, T, T)` ya `(T, T)` hona chahiye aur wo attention scores `(B, n_head, T, T)` par correctly broadcast hona chahiye.
3. **Check 3rd (Day 3 Leakage Unit Test)**: Day 3 ka test script run karo: future tokens change karne par past token output me difference strictly $< 10^{-6}$ hona chahiye.

---

### 10.6 Failure: Severe Overfitting (Train Loss 0.4, Val Loss 4.5)
1. **Check 1st (Dataset to Parameter Ratio)**: Chinchilla scaling check karo. Agar dataset 1MB hai aur model 10M parameters ka hai, model ne dataset ko memorise kar liya hai. Model dimensions chhota karo ($C=128, N=3$).
2. **Check 2nd (Train/Val Data Contamination)**: Verify karo ki train aur val splits strictly separate hain aur validation data par zero training steps execute ho rahe hain.
3. **Check 3rd (Dropout)**: Check karo ki training loop ke start me `model.train()` aur validation loop ke start me `model.eval()` explicitly call ho raha hai, taaki dropout evaluation ke waqt correctly disable ho sake.

---

## 11. FULL-STACK DEMO PLAN (REACT + FASTAPI)

Ek working, publicly accessible full-stack demo tumhare project ko GitHub par band padi kisi random notebook se 100x zyada credibility deta hai. Interviewer jab phone ya laptop par link khol kar prompt type karta hai aur Hindi text live stream hota dekhta hai, toh uska pehla sawal yahi hota hai: *"How did you architect this streaming pipeline?"*

### 11.1 API Design & Endpoint Architecture

Backend modular FastAPI service (`backend/main.py`) ke roop me serve hoga:

```
[Client (React Browser)]
       │
       ├── POST /generate (SSE Stream) ──> Async Token Generator (Yields chunks)
       ├── GET  /health   ───────────────> {"status": "ok", "model_loaded": true}
       └── GET  /stats    ───────────────> {"params": 3200000, "vocab": 100, "device": "cpu"}
```

#### 1. Input Validation with Pydantic (`backend/schemas.py`)
```python
from pydantic import BaseModel, Field

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=500, description="Seed Hindi text prompt")
    temperature: float = Field(0.8, ge=0.01, le=2.0, description="Logit scaling factor")
    top_k: int = Field(40, ge=1, le=100, description="Top-k token truncation limit")
    max_tokens: int = Field(100, ge=1, le=256, description="Maximum tokens to generate")
```

#### 2. Model Singleton & Lifespan Context
Model weights disk se RAM me sirf ek baar load hone chahiye. FastAPI ka `lifespan` event loop initialize hone par model load karta hai aur app state me store karta hai:
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load model once
    app.state.config = ModelConfig(...)
    app.state.model = AksharGPT(app.state.config).to(device)
    app.state.model.load_state_dict(torch.load("checkpoints/akshar_best.pt", map_location=device))
    app.state.model.eval()
    app.state.tokenizer = CharTokenizer.load("tokenizer.json")
    yield
    # Shutdown: Clean up memory
    del app.state.model
```

#### 3. Server-Sent Events (SSE) Route
FastAPI me `StreamingResponse` use karke token generator stream kiya jata hai:
```python
@app.post("/generate")
async def generate(req: GenerateRequest):
    async def token_stream():
        for token_str in stream_tokens(app.state.model, app.state.tokenizer, req):
            # SSE protocol format: data: <payload>\n\n
            yield f"data: {json.dumps({'token': token_str})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(token_stream(), media_type="text/event-stream")
```

#### 4. CORS Configuration
Frontend aur Backend alag domains par host hone par browser security cross-origin calls block karti hai:
```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict to your Vercel frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

---

### 11.2 Frontend Architecture (React + Vite + TypeScript)

Frontend UI minimal, clean aur distraction-free hona chahiye.

#### Component Breakdown:
1. **`Header`**: Model architecture badge (e.g. `AksharGPT | 4-Layer Transformer | ~3.2M Params | PyTorch from Scratch`).
2. **`PromptInput`**: Textarea with placeholder *"कबीर कहते हैं..."* and keyboard shortcut support (`Ctrl + Enter` to generate).
3. **`ParameterSliders`**: Real-time sliders for `Temperature` (0.1 to 1.5) and `Top-K` (1 to 100).
4. **`GenerationStream`**: Box with real-time typewriter token rendering, copy button, and generation latency display.
5. **`StatusIndicator`**: Connection status indicator (Connected, Generating, Cold-Start Waking Up, Disconnected).

#### Consuming SSE Stream in TypeScript (`src/api.ts`):
```typescript
export async function streamGeneration(
  request: GenerateRequest,
  onToken: (token: string) => void,
  onDone: () => void,
  onError: (err: string) => void
) {
  try {
    const response = await fetch(`${API_BASE_URL}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });

    if (!response.ok) throw new Error(`HTTP error: ${response.status}`);
    if (!response.body) throw new Error('Response body is null');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() || ''; // Keep trailing incomplete chunk

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const dataStr = line.slice(6).trim();
          if (dataStr === '[DONE]') {
            onDone();
            return;
          }
          const parsed = JSON.parse(dataStr);
          onToken(parsed.token);
        }
      }
    }
  } catch (error: any) {
    onError(error.message || 'Stream connection failed');
  }
}
```

---

### 11.3 Deployment Architecture & Cold-Start Strategy

```mermaid
flowchart LR
    Browser["User Browser"] -->|"1. Static Assets"| Vercel["Vercel / Netlify (Frontend)"]
    Browser -->|"2. POST /generate (SSE)"| Render["Render / HF Spaces (FastAPI Backend)"]
    Render -->|"In-Memory Model"| Torch["PyTorch CPU Runtime"]
```

#### Deployment Targets:
- **Frontend**: **Vercel** ya **Netlify** (Free tier, auto-deploy from `frontend/` directory in GitHub). Instant load time globally via Edge CDN.
- **Backend**: **Hugging Face Spaces** (Docker space with free 2 vCPU, 16GB RAM) ya **Render.com** (Free Web Service).

#### The Cold-Start Reality & UI Handling:
Free-tier containers (Render / HF Spaces) 15 minute ke idle time ke baad suspend (sleep) ho jate hain. 
- Jab koi interviewer link par click karega, first request par server wake up hone me **45–75 seconds** lagte hain.
- **Handling Strategy in Code**:
  1. Frontend mount hote hi `useEffect` me background ping bhejta hai: `fetch('/health')`. User ke prompt type karne ke dauran server wake-up cycle shuru ho jata hai.
  2. UI me prominent banner lagao:
     > ℹ️ **Cold Start Note**: *Backend is hosted on a free cloud instance that spins down on inactivity. The first prompt may take ~60s to wake up the container. Subsequent token generation streams instantly at ~[X] tokens/sec.*

---

## 12. INTERVIEW PREPARATION (TOP 20 QUESTIONS & DEFENSES)

Placement technical rounds me interviewer transformer architecture ke har mathematical component par cross-questioning karega. Har answer crisp, mathematically precise, aur confident hona chahiye.

---

### 12.1 The Core 20 Architectural Questions

#### Q1: Scaled Dot-Product Attention me $\frac{1}{\sqrt{d_k}}$ se divide kyu karte hain?
- **Model Answer**: Agar Query $Q$ aur Key $K$ ke elements zero mean aur unit variance wale independent random variables hain, toh unke dot product $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ ki mean 0 hoti hai lekin variance $d_k$ ho jati hai. Badi embedding dimensions par dot products ka magnitude bohot large ho jata hai, jisse Softmax function extreme saturated regions me chala jata hai jahan gradients exponentially vanish ho jate hain. $\sqrt{d_k}$ se scale karne par variance wapas 1 par normalize ho jati hai, ensuring stable gradients during backpropagation.

#### Q2: Causal Mask me future positions ko `0` ke bajaye `-inf` se replace kyu karte hain?
- **Model Answer**: Softmax operation exponentiation rely karta hai: $\text{Softmax}(z)_i = \frac{e^{z_i}}{\sum e^{z_j}}$. Agar future positions ko 0 kiya jaye, toh $e^0 = 1$ ban jata hai, jisse unhe positive attention weight mil jata hai aur causality leak ho jati hai. $-\infty$ set karne par $e^{-\infty} = 0$ strictly ensure karta hai ki future tokens ka attention probability contribution exactly $0.0$ ho.

#### Q3: Pre-LayerNorm aur Post-LayerNorm me kya difference hai, aur Pre-LN stable kyu hai?
- **Model Answer**: Post-LN me LayerNorm residual addition ke baad lagti hai: $x_{l+1} = \text{LN}(x_l + F(x_l))$. Backpropagation ke waqt gradient LayerNorm ke denominator se guzar kar decay hota hai, jisse deep networks me early layers vanish ho jati hain. Pre-LN me LayerNorm sub-layer input par lagti hai: $x_{l+1} = x_l + F(\text{LN}(x_l))$. Yahan residual stream ek uninterrupted identity highway ($x_L = x_0 + \sum F_i$) ban jati hai, jisse gradients direct output se input layer tak un-damped propagate hote hain.

#### Q4: Residual connections ($x + F(x)$) vanishing gradients ko mathematically kaise solve karte hain?
- **Model Answer**: Total gradient flow equation hoti hai: $\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial x_{\text{out}}} \left( I + \frac{\partial F(x)}{\partial x} \right)$. Yahan identity matrix $I$ add hone ki wajah se, chahe sub-layer weights $F(x)$ saturated ya zero gradient kyu na produce karein, backpropagated gradient hamesha at least $\frac{\partial \mathcal{L}}{\partial x_{\text{out}}} \cdot I$ factor preserve rakhta hai. Ye gradients ko zero hone se mathematically prevent karta hai.

#### Q5: Transformers me BatchNorm ke bajaye LayerNorm kyu use karte hain?
- **Model Answer**: BatchNorm batch dimension ke across mean aur variance compute karta hai. NLP me sentences ki lengths variable hoti hain, batch size training aur inference me change ho sakti hai, aur sequence padding statistics ko skew kar deti hai. LayerNorm har sample ke individual channel dimension ($C$) par independently normalize karta hai, batch size se completely independent rehta hai, aur inference me zero state-tracking overhead create karta hai.

#### Q6: Autoregressive generation me Key-Value Cache (KV-Cache) kaise kaam karta hai aur iska time complexity impact kya hai?
- **Model Answer**: Autoregressive decoding me token $t$ generate karne ke baad pichhle tokens ke Key aur Value vectors causal mask ki wajah se change nahi hote. Naive approach me har step par poora prefix recompute hota hai: step linear projection $O(t)$ aur step attention $O(t^2)$, jisse $N$ tokens ki generation me cumulative attention cost $\sum_{t=1}^N O(t^2) \approx O(N^3)$ ho jata hai. KV-cache past Keys aur Values ko memory me buffer karta hai; current step par model sirf single token ($1 \times C$) ka linear projection evaluate karta hai ($O(1)$) aur single Query ka cached Keys ke sath dot-product calculate karta hai ($O(t)$). Isse per-token decoding attention cost $O(T^2)$ se $O(T)$ me drop ho jati hai, linear cost $O(T)$ se $O(1)$ ho jati hai, aur cumulative generation attention $O(N^3)$ se $O(N^2)$ me reduce hoti hai. (Dhyan rahe: overall generation linear $O(N)$ nahi hoti kyunki attention sum $\sum_{t=1}^N t$ quadratic hi rehta hai).

#### Q7: KV-cache me Query vectors ko cache kyu nahi kiya jata?
- **Model Answer**: Self-attention me past tokens ko future tokens dekhne ki permission nahi hoti (causal constraint). Isliye token $t-5$ ka Query vector token $t$ predict karne me kabhi participate nahi karta. Har step par sirf current newly generated token past tokens se information pull karta hai, isliye hume sirf current Query chahiye hoti hai; past queries permanently discarded hoti hain.

#### Q8: Floating-point precision me cached generation aur non-cached generation bitwise identical kyu nahi hote?
- **Model Answer**: IEEE 754 floating-point operations non-associative hote hain: $(a + b) + c \neq a + (b + c)$. KV-cache me matrix multiply ki tiling, memory slicing, aur memory strides batch forward pass se slightly different order me execute hote hain. Isse $10^{-6}$ ya $10^{-7}$ magnitude ke minor floating-point rounding discrepancies aate hain. Hum `torch.allclose(atol=1e-4)` se mathematical parity verify karte hain aur greedy decoding me check karte hain ki predicted token sequence 100% identical rahe.

#### Q9: Model size aur dataset size ke beech Chinchilla scaling law ka intuition kya hai?
- **Model Answer**: DeepMind ke Chinchilla scaling laws (Hoffmann et al., 2022) me compute-optimal large-scale LLM pretraining ke liye token-to-parameter ratio approximately $20:1$ establish kiya gaya tha. Halanki ye massive scale ka empirical rule hai aur chote student model par rigid law nahi hai, iska core intuition critical hai: **Dataset ke scale ke proportion me hi parameter size hona chahiye.** Agar dataset chhota hai (e.g. 1MB–2MB $\approx$ 3.3L–7L characters $\approx$ 300k–600k tokens) aur hum 20M parameter model instantiate kar dein, toh model data ko verbatim memorize (overfit) kar lega. Isliye AksharGPT ka parameter target humne dataset ke scale ke hisab se 1M se 8M parameters par strictly constrain kiya hai.

#### Q10: Perplexity ($PPL$) kya hai aur ye cross-entropy loss se kaise mathematically related hai?
- **Model Answer**: Perplexity validation cross-entropy loss ka exponential hoti hai: $PPL = e^{\mathcal{L}_{\text{val}}}$. Intuitively, ye represent karti hai effective branching factor—yaani model next token predict karte waqt average kitne equally likely tokens me se randomly choose karne jitna confused hai. Low perplexity indicates sharp, confident, aur accurate next-token probability distributions.

#### Q11: Bits-Per-Character (BPC) kya hai aur Character vs BPE tokenizers ko compare karte waqt raw loss invalid kyu hoti hai?
- **Model Answer**: Cross-entropy loss per-token calculate hoti hai: $-\log p(\text{token})$. BPE tokenizer multiple characters ko ek single subword token me compress karta hai, jisse uski vocabulary badi hoti hai aur per-token entropy naturally high dikhti hai ($\mathcal{L}_{\text{BPE}} > \mathcal{L}_{\text{char}}$). Fair comparison ke liye total loss bits me convert karke original character count par normalize ki jati hai: $\text{BPC} = \frac{\mathcal{L}_{\text{natural}} \times N_{\text{tokens}}}{N_{\text{chars}} \times \ln(2)}$. Jo tokenizer lower BPC deta hai, wo underlying language ko zyada efficiently compress karta hai.

#### Q12: AdamW optimizer me Decoupled Weight Decay standard Adam se behtar kyu hai?
- **Model Answer**: Standard Adam me weight decay ko loss function me $L_2$ penalty ki tarah add kiya jata hai ($g_t = \nabla \mathcal{L} + \lambda \theta$), jo second-moment adaptive variance estimate ($v_t$) me mix ho jata hai. Iski wajah se large gradients receive karne wale parameters par effective weight decay suppress ho jati hai. AdamW weight decay ko gradient updates se decouple karke direct parameter update step me subtract karta hai: $\theta_{t+1} = \theta_t - \eta \lambda \theta_t - \eta \frac{m_t}{\sqrt{v_t} + \epsilon}$, preserving true uniform regularization.

#### Q13: Transformer me 1D parameters (biases aur LayerNorm scale/shift) par weight decay kyu nahi lagate?
- **Model Answer**: LayerNorm parameters ($\gamma, \beta$) activations ko re-center aur re-scale karne ke liye use hote hain; unhe zero ki taraf decay karne se model ki representational variance artificially collapse ho sakti hai. Biases shift degrees of freedom provide karte hain aur unka overall parameter budget negligible (< 0.1%) hota hai, isliye unme overfitting ka risk nahi hota. Unhe decay karne se optimization underfitting prone ho jati hai.

#### Q14: Linear Warmup schedule transformers ke initial training phase ke liye mandatory kyu hai?
- **Model Answer**: Randomly initialized deep transformers me first few steps par self-attention dot-products aur gradients extremely noisy aur high-variance hote hain. Agar start me hi peak learning rate apply kar di jaye, toh parameters premature sub-optimal local minima me diverge ho sakte hain ya gradients explode ho sakte hain. Warmup learning rate ko 0 se peak tak gradually ramp-up karta hai, allowing the model to establish stable initial representations before aggressive updates.

#### Q15: Temperature aur Top-K sampling generation quality ko kaise balance karte hain?
- **Model Answer**: Temperature parameter ($T$) logits ko scale karta hai before Softmax ($z_i / T$). $T \to 0$ distribution ko greedy argmax banata hai (safe but repetitive), jabki $T > 1$ distribution ko flatten karta hai (creative but nonsensical). Top-K filtering probability distribution ke long tail ko truncate karke sirf top $K$ most likely candidates retain karta hai aur baaki ko $-\infty$ set karta hai. Dono ka combination high fluency aur healthy diversity ensure karta hai.

#### Q16: Devanagari script ke liye Unicode NFC normalization kyu zaroori hai?
- **Model Answer**: Devanagari characters complex grapheme clusters hote hain jisme base consonants, combining matras, aur nuktas hote hain. NFD form unhe separate combining code points me decompose karta hai jabki NFC unhe canonical composite glyphs me combine karta hai. Agar normalize na karein, toh identical visual characters (jaise nukta wale akshar) alag-alag byte sequences me encode honge, jisse duplicate vocabulary tokens banenge aur model broken standalone matras emit karega.

#### Q17: Multi-Head Attention me parallel single-matrix projection loops over heads se computationally superior kyu hai?
- **Model Answer**: Individual heads ke liye separate linear layers maintain karke Python loop chalana GPU par $N$ sequential kernel launches trigger karta hai jo memory latency bound hote hain. Single large projection matrix ($C \to 3C$) use karke use `(B, T, n_head, d_k)` me reshape aur transpose karna single batched GEMM (General Matrix Multiply) operation execute karta hai jo GPU tensor cores par maximum compute parallelism aur memory throughput deliver karta hai.

#### Q18: Feed-Forward MLP block me channel dimension ko $4\times$ expand kyu kiya jata hai?
- **Model Answer**: Self-attention sirf existing token vectors ka linear combination compute karta hai (dynamic routing). MLP block har token ke context representation ko higher-dimensional space ($4C$) me project karke non-linear separation aur feature synthesis perform karta hai, aur phir wapas $C$ me compress karta hai. Ye autoencoder-style expansion-contraction capacity transformer ko complex semantic logic memorize karne me help karti hai.

#### Q19: Server-Sent Events (SSE) WebSockets ke comparison me generative LLM serving ke liye zyada appropriate kyu hai?
- **Model Answer**: LLM text generation inherently unidirectional interaction hai: client ek prompt submit karta hai aur server stream of continuous tokens emit karta hai. SSE standard HTTP/1.1 aur HTTP/2 par chalta hai, native browser reconnection handle karta hai, corporate firewalls aur load balancers ke through easily pass hota hai, aur WebSocket jaise complex bidirectional connection management aur heartbeat overhead ki zaroorat nahi padti.

#### Q20: FastAPI me `lifespan` event use karke model load karne ka kya engineering significance hai?
- **Model Answer**: Deep learning checkpoints load karna, tensor allocations karna, aur CPU/GPU memory initialize karna heavy I/O operation hota hai jo multiple seconds leta hai. Agar model ko request handler function ke andar load karein, toh har request timeout ho jayegi aur multiple concurrent requests par server OOM crash ho jayega. `lifespan` startup par model ko memory me singleton instance ki tarah load karta hai, jisse incoming requests zero loading delay ke sath direct warm memory me infer hoti hain.

---

### 12.2 Quick-Fire "Why Did You Not Use X?" Defenses

- **Interviewer**: *"HuggingFace use kar lete, 2 din me project ban jata. Scratch se kyu likha?"*
  - **Your Defense**: *"HuggingFace API consumer banata hai, ML systems engineer nahi. Scratch se PyTorch tensors likh kar maine self-attention matrix scaling, causal leakage invariants, Pre-LN gradient highway, aur KV-cache memory pointer management ko ground up debug kiya. Jab model me production latency ya numerical bugs aate hain, toh scratch knowledge hi deep root-cause analysis allow karti hai."*
- **Interviewer**: *"Why not RoPE instead of Learned Positional Encodings?"*
  - **Your Defense**: *"RoPE state-of-the-art relative rotation technique hai jo length extrapolation provide karti hai. Lekin humara compute aur context window $T=128$ par constrained tha jahan fixed context me learned absolute embeddings proven convergence stability deti hain bina extra complex tensor arithmetic overhead ke. Maine RoPE ka mathematical formulation future upgrade ke roop me plan kiya hai."*
- **Interviewer**: *"Why React + FastAPI instead of Streamlit?"*
  - **Your Defense**: *"Streamlit har state change par poori Python script top-to-bottom re-execute karta hai jo real-time token streaming me blocking latency aur memory leak create karta hai. FastAPI ka asynchronous event loop PyTorch generation ko non-blocking SSE stream me wrap karta hai aur React client micro-updates efficiently render karta hai, reflecting real-world distributed ML infrastructure."*

---

## 13. PLACEMENT ANGLE & THE 5-MINUTE PITCH

Jab placement interview me interviewer bolta hai: *"Walk me through your best project"*, toh 90% candidates randomly code explain karne lagte hain. Tumhare paas ek structured, crisp, 5-minute technical pitch script honi chahiye.

### 13.1 The 5-Minute Pitch Structure

```
Minute 1: The Problem & The Non-Wrapper Mindset (Hook)
Minute 2: Architecture & Devanagari Tokenizer Mechanics
Minute 3: Inference Optimization (KV-Cache Per-Token O(T^2) -> O(T))
Minute 4: Empirical Rigor & Ablation Findings
Minute 5: Deployment, Testing & Engineering Maturity
```

---

### 13.2 Verbatim 5-Minute Pitch Script (Practice Aloud)

> *"Good morning, sir. I'd like to talk about **AksharGPT**, an end-to-end decoder-only generative Transformer built entirely from scratch in PyTorch, specifically optimized for Hindi literature.*
>
> *Most campus candidates build generative AI projects using HuggingFace wrappers or high-level pipelines. My goal was different: I wanted to understand the core mathematics, numerical stability, and inference bottlenecks of LLMs at the tensor level. So, zero third-party transformer libraries were used.*
>
> *Architecturally, AksharGPT is a GPT-style autoregressive model with **[X] million parameters**, featuring **[Y] layers**, **[Z] attention heads**, and an embedding dimension of **[C]**. I used modern **Pre-LayerNorm** formulation instead of original Post-LN to maintain an uninterrupted identity residual gradient highway, preventing gradient vanishing in deep blocks.*
>
> *For the tokenizer, I faced a unique linguistic challenge: Devanagari characters are complex grapheme clusters where base consonants, combining matras, and nuktas can be represented in multiple Unicode code points. I implemented **Unicode NFC normalization** to prevent vocabulary inflation, and then implemented **Byte-Pair Encoding (BPE)** from scratch directly on UTF-8 byte streams. To scientifically prove that BPE outperformed the character baseline, I derived and calculated **Bits-Per-Character (BPC)** rather than comparing raw cross-entropy, achieving **[BPC_score] bits/char**.*
>
> *On the systems side, I tackled the autoregressive inference latency bottleneck by implementing a **Key-Value Cache (KV-Cache)** from scratch in the attention blocks. By storing past Key and Value projection tensors and computing attention for only the single incoming Query token, I reduced per-token decoding attention cost from $\mathcal{O}(T^2)$ to $\mathcal{O}(T)$ (and linear projection cost from $\mathcal{O}(T)$ to $\mathcal{O}(1)$), bringing total generation attention complexity down from $\mathcal{O}(N^3)$ to $\mathcal{O}(N^2)$. This yielded a measured **[Speedup]x latency speedup** on my hardware compared to naive full-sequence recomputation. I verified mathematical correctness using `torch.allclose` with a tolerance of $10^{-4}$ alongside greedy decoding parity.*
>
> *To maintain scientific rigor, I executed structured ablation studies: varying depth from 2 to 6 layers, testing positional encoding removal, and isolating head counts under strict seed-locked fairness protocols.*
>
> *Finally, I wrapped the model in a production **FastAPI** backend using asynchronous Server-Sent Events (SSE) for low-latency token streaming, validated via strict Pydantic schemas, and served it to a minimal **React TypeScript** frontend. The entire pipeline is covered by automated `pytest` unit tests for causality leakage and tensor shape invariants.*
>
> *I'd be glad to walk you through the attention matrix math, the KV-cache pointers, or write any tensor contraction on the board."*

---

### 13.3 Top 10 General SDE / Core CS Interviewer Questions

Ye wo questions hain jo ek senior SDE ya general panelist puchega jo hardcore ML researcher nahi hai:

#### 1. "How do you handle memory when multiple concurrent users hit your `/generate` endpoint?"
- **Answer**: "FastAPI asynchronous event loop use karta hai lekin PyTorch compute CPU/GPU worker thread par execute hota hai. Current implementation single-worker thread par chal rahi hai. High concurrency ke liye hum inference ko async batching queue (jaise vLLM continuous batching) me wrap karenge ya Celery/Redis worker queue ke through requests distribute karenge taaki GPU VRAM concurrent allocations se explode na ho."

#### 2. "Training vs Inference me self-attention ka time aur space complexity kya hota hai?"
- **Answer**: "Training me input sequence length $T$ hoti hai. Har token har dusre token ko parallel attend karta hai, toh time complexity $O(T^2 \cdot C)$ aur attention matrix memory $O(B \cdot n_h \cdot T^2)$ hoti hai. Inference me naive approach me overall generation $O(T^2)$ time leti hai, lekin KV-cache use karne par per-token step time $O(T \cdot C)$ hota hai aur memory overhead $O(2 \cdot N_{\text{layer}} \cdot B \cdot n_h \cdot T \cdot d_k)$ hota hai."

#### 3. "PyTorch me tensor operations karte waqt `.view()` aur `.reshape()` me kya difference hai?"
- **Answer**: "`.view()` tensor ka memory layout change nahi karta; ye sirf usi contiguous memory buffer par naya view create karta hai. Agar tensor pehle transpose ya permute hua ho toh memory non-contiguous ho jati hai aur `.view()` RuntimeError de deta hai. `.reshape()` pehle check karta hai: agar memory contiguous hai toh `.view()` return karta hai, warna internal memory copy create karke naya contiguous tensor banata hai."

#### 4. "How did you ensure there are zero data leaks between train and validation splits?"
- **Answer**: "Language data inherently sequential hota hai. Maine time-series style **sequential 90/10 split** use kiya (pehle 90% text training ke liye, aakhri 10% validation ke liye). Shuffling bilkul avoid ki taaki train set se story context validation set me leak na ho. Vocabulary extraction aur BPE merge table training bhi strictly training split par execute ki gayi."

#### 5. "What happens if a user enters an English word or an emoji in your prompt?"
- **Answer**: "Character tokenizer me unknown characters ke liye ek designated `<unk>` token mapped hai jo zero-division ya key-error prevent karta hai. BPE tokenizer me kyunki humne byte-level fallback implement kiya hai, har unseen character apne standard UTF-8 raw byte representations (0–255) me decompose hokar process ho jata hai, eliminating Out-of-Vocabulary crashes."

#### 6. "Can this model run on an edge device like a smartphone or Raspberry Pi?"
- **Answer**: "Yes. Hamara model compact hai (1M–8M parameters, FP32 me sirf ~15MB–35MB disk size). Agar hum ise INT8 post-training quantization apply karein ya ONNX Runtime / PyTorch Mobile me export karein, toh ye kisi bhi modern smartphone ya Raspberry Pi CPU par minimal memory footprint ke sath high-speed inference deliver kar sakta hai."

#### 7. "How did you test your code? Do you have automated unit tests?"
- **Answer**: "Yes, `tests/` directory me automated `pytest` suite configured hai: `test_causal_mask.py` verify karta hai ki future tokens alter karne par past logits me zero difference ($< 10^{-6}$) aaye; `test_kv_cache.py` cached forward aur naive forward ke beech `torch.allclose` numerical parity verify karta hai; aur `test_shapes.py` har block ke tensor dimensions assert karta hai."

#### 8. "What was the most difficult bug you encountered during this project?"
- **Answer**: "KV-cache implementation ke waqt causal attention mask slicing aur positional embedding indexing ka off-by-one bug. Prefill phase me context length $T_p$ thi, lekin step 2 par Query ka length 1 tha jabki positional embedding index 0 pass ho raha tha instead of $T_p$. Iski wajah se generation me tokens randomly scramble ho rahe the. Maine tensor shape assertions aur intermediate attention heatmaps visualize karke index mapping fix ki."

#### 9. "What was your deployment strategy for the free tier constraints?"
- **Answer**: "Maine decoupled architecture use kiya: static React frontend ko Vercel CDN par host kiya for zero-latency UI rendering, aur FastAPI inference backend ko Hugging Face Spaces / Render free tier par deploy kiya. Inactivity spin-down handle karne ke liye frontend mount hote hi proactive `/health` ping bhejta hai aur clear cold-start notice provide karta hai."

#### 10. "Agar tumhe kal 100x zyada data aur compute mil jaye, toh tum architecture me pehla kya badlaav karoge?"
- **Answer**: "Pehla architectural upgrade hoga: Learned Positional Encodings ko **Rotary Positional Embeddings (RoPE)** se replace karna taaki context length dynamically extrapolate ho sake. Dusra upgrade hoga **FlashAttention-2** kernel integration memory bandwidth efficiency ke liye, aur teesra hoga **Grouped-Query Attention (GQA)** implement karna taaki KV-cache memory bandwidth 4x drop ho sake."

---

### 13.4 How to Answer Honestly About What You Built vs What You Learned

Placement me honesty aur intellectual humility sabse bada green flag hota hai. Agar tum bologe: *"I invented this architecture myself"*, toh interviewer tumhe expose kar dega.

**Use the "Credit & Adaptation" Formula**:
> *"Maine Transformer theoretical foundations Vaswani et al. (2017) ke research paper aur Andrej Karpathy ke educational videos se seekhe. Lekin mera actual engineering contribution tha: is theory ko Hindi Devanagari script ke liye adapt karna, Unicode NFC normalization pipeline build karna, scratch se Byte-Pair Encoding algorithm likh kar Bits-Per-Character metric par validate karna, inference me KV-cache optimize karke `torch.allclose` parity test likhna, aur pure system ko FastAPI SSE streaming backend aur React frontend ke sath productionize karna. Har line of code maine khud scratch se type aur debug ki hai."*

---

## 14. RESUME BULLET OPTIONS (WITH PLACEHOLDERS)

Tumhare resume me numbers aur impact bolte hain. Apne measured metrics ko exact placeholders `[X, Y, Z]` me fill karna. **Kabhi fake numbers ya unbuilt features mat likhna.**

### Option 1: Architecture & Systems Engineering Focus
> • **Built AksharGPT**, a **[X]M-parameter** decoder-only Transformer from scratch in PyTorch for Hindi text generation, incorporating Pre-LayerNorm residual blocks and multi-head causal attention.  
> • Optimized autoregressive decoding by implementing an in-memory **Key-Value Cache (KV-Cache)**, reducing per-token decoding attention cost from $\mathcal{O}(T^2)$ to $\mathcal{O}(T)$ and cumulative generation attention from $\mathcal{O}(N^3)$ to $\mathcal{O}(N^2)$, achieving a **[Y]x** measured throughput speedup to **[Z] tokens/sec** with verified `torch.allclose` ($10^{-4}$) numerical parity.  
> • Deployed end-to-end full-stack pipeline serving streaming completions via **FastAPI (Server-Sent Events)** and **React TypeScript**, backed by an automated `pytest` causality validation suite.

### Option 2: NLP, Tokenization & Empirical Rigor Focus
> • Engineered a standalone **Byte-Pair Encoding (BPE)** subword tokenizer from scratch on raw UTF-8 byte streams, handling Devanagari Unicode NFC normalization and achieving a **[X]x** compression ratio over character baselines.  
> • Derived and evaluated **Bits-Per-Character (BPC)** metric (**[BPC_score] bits/char**) across validation splits, rigorously validating performance gains over character models independent of vocabulary shift.  
> • Conducted systematic ablation studies across model depth (2/4/6 layers), head allocations, and positional encodings under seed-locked protocols, empirically evaluating parameter-loss trade-offs to identify stable architectural configurations for small-scale Hindi corpora.

### Option 3: Full-Stack Production ML Focus
> • Developed and open-sourced **AksharGPT**, an end-to-end Hindi language model featuring custom AdamW optimization, cosine learning rate schedules, and gradient clipping.  
> • Engineered asynchronous inference API using **FastAPI** and **Server-Sent Events (SSE)** to stream generated tokens in real time, deploying on cloud free-tier with client-side pre-warm health checks to mitigate container cold-start latency.  
> • Built interactive **React + Vite** frontend with dynamic parameter tuning (Temperature, Top-K), delivering real-time typewriter token streaming and comprehensive unit test coverage.

---

## 15. PUBLIC README TEMPLATE

Jab koi recruiter tumhare GitHub repo par land karega, toh ye structured format unhe instantly impress karega:

```markdown
# 🕉️ AksharGPT: Scratch-Built Decoder-Only Transformer for Hindi

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18+-61dafb.svg)](https://reactjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **AksharGPT** is an autoregressive, decoder-only Transformer language model built entirely from scratch in PyTorch—with zero reliance on black-box libraries (`transformers`, `keras`, or `nanoGPT`). Trained on public-domain Hindi classical literature, optimized with an in-memory Key-Value Cache, and served via an asynchronous FastAPI SSE backend with a React TypeScript frontend.

---

## 🚀 Live Interactive Demo
- **Web UI**: [https://your-frontend.vercel.app](https://your-frontend.vercel.app)
- **API Health**: [https://your-backend.hf.space/health](https://your-backend.hf.space/health)

*Note on Free Tier: The backend runs on a free cloud container that suspends on 15 minutes of inactivity. First generation may take ~60 seconds to spin up the container.*

---

## 📐 Architecture Specifications
- **Architecture**: Decoder-only Transformer (GPT-style) with Pre-LayerNorm
- **Parameters**: [X] Million Parameters
- **Hidden Dimension ($d_{\text{model}}$)**: [C] (e.g. 192 or 384)
- **Layers**: [N] Transformer Blocks
- **Attention Heads**: [n_h] Heads ($d_k = C / n_h$)
- **Context Window ($T$)**: [T] tokens
- **Tokenizer**: Custom Byte-Pair Encoding (BPE) trained on UTF-8 Devanagari byte streams

```mermaid
flowchart LR
    A["Raw Prompt"] --> B["BPE Tokenizer"]
    B --> C["AksharGPT (KV-Cached)"]
    D --> E["React UI Typewriter"]
    C --> D["FastAPI SSE Streamer"]
```

---

## 🔬 Benchmark & Ablation Results
*(All metrics below to be measured empirically on your local machine)*

### 1. KV-Cache Latency Acceleration
| Generation Method | Per-Token Attention | Cumulative Attention ($N$ tokens) | Tokens / Sec (RTX 4050 / CPU) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Forward** | $\mathcal{O}(T^2)$ | $\mathcal{O}(N^3)$ | *[to be measured]* | 1.0x |
| **KV-Cache Forward** | $\mathcal{O}(T)$ | $\mathcal{O}(N^2)$ | *[to be measured]* | **[Speedup]x** |

### 2. Tokenizer Compression & Bits-Per-Character (BPC)
| Tokenizer Type | Vocab Size | Sequence Length (1k chars) | Cross-Entropy Loss | Bits-Per-Character |
| :--- | :---: | :---: | :---: | :---: |
| **Character-Level** | ~100–120 | 1000 tokens | *[to be measured]* | *[to be measured]* |
| **Custom BPE** | ~1024–2048 | *[to be measured]* tokens | *[to be measured]* | **[to be measured]** |

---

## 📚 Dataset Provenance & Ethics
- **Classical Literature**: Works of Munshi Premchand (d. 1936), Kabir, and Tulsidas are in the **Public Domain** under the Indian Copyright Act (author death > 60 years).
- **Open-Access Texts**: Additional classical and encyclopedic texts sourced from **Hindi Wikisource & Hindi Wikipedia**, licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** with proper attribution.
- **Ethics**: Zero copyrighted song lyrics, commercial books, or proprietary crawled texts.
- **Normalization**: Unicode NFC normalization applied to resolve Devanagari combining matra and nukta grapheme variations.

---

## 🛠️ Local Quickstart

### 1. Clone & Setup Backend
```bash
git clone https://github.com/your-username/AksharGPT.git
cd AksharGPT
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest tests/ -v
```

### 3. Start Streaming Backend
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Start React Frontend
```bash
cd frontend
npm install
npm run dev
```

---

## 📜 Limitations & Future Improvements
- **Context Length**: Current context length is capped at [T] tokens due to compute constraints.
- **Extrapolation**: Absolute learned positional embeddings do not extrapolate beyond the training window. Future roadmap includes **Rotary Position Embeddings (RoPE)** and **FlashAttention-2** integration.
```

---

## 16. CURATED LEARNING RESOURCES (MAPPED TO DAYS)

In free resources ko random order me dekhne ke bajaye schedule ke sath map karke padho:

1. **Andrej Karpathy - "Let's build GPT: from scratch, in code, spelled out" (YouTube)**
   - *When to watch*: **Days 1 to 6**.
   - *Key Focus*: Causal self-attention matrix derivation, batching loop, and basic PyTorch module assembly. Do not copy code—watch 30 minutes, pause, and type your own implementation.
2. **"Attention Is All You Need" (Vaswani et al., 2017)**
   - *When to read*: **Days 3 to 5**.
   - *Key Sections*: Read Section 3.2 (Scaled Dot-Product & Multi-Head Attention) and Section 3.3 (Position-wise Feed-Forward Networks). Pay special attention to Equation 1.
3. **"Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2019 - AdamW Paper)**
   - *When to read*: **Day 6**.
   - *Key Focus*: Section 2 (Decoupling the weight decay from the gradient-based update).
4. **"Neural Machine Translation of Rare Words with Subword Units" (Sennrich et al., 2016 - BPE)**
   - *When to read*: **Day 8**.
   - *Key Focus*: Section 3 (Byte Pair Encoding algorithm description).
5. **FastAPI Official Documentation (Lifespan Events & StreamingResponse)**
   - *When to read*: **Day 11**.
   - *Key URL*: [https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse)
6. **MDN Web Docs - "Using Server-Sent Events"**
   - *When to read*: **Days 11 and 12**.
   - *Key URL*: [https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events)

---

## 17. DEFINITION OF DONE CHECKLIST (THE GRADUATION GATE)

Jab tak is checklist ka har ek box green check nahi ho jata, tumhara project complete nahi maana jayega:

- [ ] **Data Pipeline**: Cleaned, Unicode NFC normalized Hindi corpus saved in UTF-8.
- [ ] **Sequential Split**: 90% train and 10% validation split executed sequentially with zero shuffling.
- [ ] **Dual Tokenizers**: Character-level baseline (`tokenizer.py`) and scratch BPE tokenizer (`bpe.py`) both working with round-trip encode/decode verified.
- [ ] **Random Loss Sanity**: Initial forward pass loss verified within $0.3$ nats of theoretical $-\ln(1/V)$.
- [ ] **Causal Attention Math**: $Q, K, V$ linear projections with $\frac{1}{\sqrt{d_k}}$ scaling, $-\infty$ upper triangular mask, and zero future leakage verified.
- [ ] **Pre-LN Architecture**: LayerNorm applied before Attention and MLP sub-layers with intact identity residual stream.
- [ ] **Overfit-One-Batch Test**: Model memorizes 4 samples to $< 0.15$ loss in 300 iterations.
- [ ] **Training Optimization**: AdamW with decoupled weight decay (2D weights only), Cosine LR schedule with warmup, and gradient norm clipping.
- [ ] **Sampling Controls**: Autoregressive decoding implemented with both Temperature and Top-K filtering.
- [ ] **Scientific Evaluation**: Validation Perplexity ($e^{\mathcal{L}}$) and Bits-Per-Character (BPC) calculated and recorded.
- [ ] **KV-Cache Optimization**: Key-Value Cache implemented with per-token decoding attention cost reduced from $\mathcal{O}(T^2)$ to $\mathcal{O}(T)$, measured latency speedup recorded, and numerical parity validated via `torch.allclose`.
- [ ] **Ablation Matrix**: Depth, Heads, and Positional Encodings ablated with seed-locked reproducibility and documented in a structured table.
- [ ] **FastAPI Backend**: Lifespan singleton model loader, Pydantic v2 schemas, CORS middleware, and Server-Sent Events (SSE) streaming route functioning.
- [ ] **React Frontend**: Vite + TypeScript UI rendering live typewriter token streams with responsive sliders and cold-start alerts.
- [ ] **PyTest Suite**: All 4 automated test files (`test_shapes.py`, `test_causal_mask.py`, `test_kv_cache.py`, `test_api.py`) passing with zero failures.
- [ ] **Public README**: High-impact documentation with architecture diagrams, real measured benchmark numbers, and ethical dataset disclosures.
- [ ] **Interview Readiness**: 5-minute technical pitch rehearsed and delivered smoothly; top 20 questions mastered without notes.



