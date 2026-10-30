# AksharGPT: Engineering Lab Notebook & Debugging Ledger

This file tracks granular day-by-day development progress, bugs encountered, mathematical decisions, tensor invariants, and daily DSA practice.

---

## [Phase 0] Setup & Hardware Verification (25 Oct 2026)

### 1. Environment & Dependencies Setup
- **Action**: Created Python virtual environment (`.venv`) and installed core ML dependencies (`numpy`, `pandas`, `pyarrow`, `tqdm`, `matplotlib`, `pytest`, `datasets`).
- **Bug Encountered**: Ran verification script `python -c "import torch; ..."` which failed with:
  ```
  ModuleNotFoundError: No module named 'torch'
  ```
- **Root Cause**: The initial `pip install` command omitted `torch`. Furthermore, installing plain `torch` on Windows via PyPI can default to a CPU-only binary.
- **Resolution**: Installed PyTorch 2.6 with explicit CUDA 12.4 support via PyTorch official wheel repository:
  ```powershell
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
  ```
- **Verification Results**:
  - `PyTorch Version`: 2.6.0+cu124
  - `CUDA Available`: True
  - `Device`: NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM)
  - `BF16 Support`: True (Ada Lovelace architecture natively supports bfloat16 mixed precision)

### 2. Workspace Directory Layout
- **Action**: Initialized `.gitignore` and generated empty directory structure for data, checkpoints, and tests:
  ```powershell
  mkdir data\raw, data\cleaned, data\tokenized -Force
  mkdir checkpoints -Force
  mkdir tests -Force
  ```
- **Status**: Directory tree verified:
  - `data/raw/`: Destination for uncleaned Hindi literature files.
  - `data/cleaned/`: Destination for Unicode NFC normalized and sanitized text.
  - `data/tokenized/`: Destination for vocabularies and encoded integer arrays.
  - `checkpoints/`: Destination for training `.pt` weight files.
  - `tests/`: Destination for automated pytest assertions.

### 3. Data Ingestion Architecture Decision
- **Decision**: Avoided manual copy-pasting of small texts (1.5MB–3MB) which risks severe overfitting on 4–6 layer ablations and introduces messy formatting artifacts.
- **Adopted Strategy**: Automated script-based ingestion via Hugging Face (`wikimedia/wikipedia`, `20231101.hi`) saving to `data/raw/hiwiki_sample.jsonl`.
- **Key Technical Parameters**:
  - `TARGET_CHARS`: 6,000,000 characters (~18MB UTF-8 Devanagari text, ~2.5M–4M tokens), providing adequate capacity for 3M–8M parameter model ablations.
  - `MIN_LEN`: 500 characters (filters stub articles while retaining cohesive syntax).
  - `shuffle(seed=42)`: Guarantees 100% reproducible topic diversity across runs.
  - `ensure_ascii=False`: Preserves genuine Devanagari UTF-8 characters without `\uXXXX` escaping.
  - `Format`: JSONL (preserves clean article boundaries for zero-leak train/val splitting on Day 1).

### 4. Data Download Execution & Results
- **Command Run**: `python scripts/download_data.py`
- **Dataset Source**: `wikimedia/wikipedia` (Dump: `20231101.hi`)
- **Dump Statistics**: 163,093 total articles available in full dump (~240MB compressed).
- **Execution Output**:
  - Filtered articles saved: **1,742 articles**
  - Character count: **6,024,441 characters**
  - File size on disk: **15,572,118 bytes (~15.57 MB)**
  - File path: `data/raw/hiwiki_sample.jsonl`
- **Benign Note on Exit Warning**:
  - Script output showed `AttributeError: '_thread.RLock' object has no attribute '_recursion_count'` inside `multiprocess/resource_tracker.py` during garbage collection.
  - *Triage*: This is a known, harmless Python 3.12 + Windows cleanup race condition in the `multiprocess` package when closing worker threads. The data was already completely written, flushed, and closed with zero data corruption.

### 5. Raw Data Inspection & Linguistic Findings (`explore.ipynb`)
- **Inspection Action**: Loaded initial JSONL records in an interactive notebook to analyze raw linguistic properties before writing the tokenizer.
- **Sample Articles Inspected**:
  - Article 1: *"बल्लेबाज का मैदान"* (524 characters)
  - Article 2: *"कल्पना मोहन"* (740 characters)
- **Key Empirical Observations from Real Hindi Wikipedia**:
  1. **Code-Mixing / English Words**: Parenthetical English translations (e.g., `English: batsmen's grounds`) exist inside authentic articles. *Tokenizer consequence*: Vocabulary must incorporate standard ASCII characters (`a-z`, `A-Z`) to avoid catastrophic out-of-vocabulary `<unk>` drops.
  2. **Numerical Representations**: Dates and eras use standard Arabic digits (`18 जुलाई 1946`, `1960 के दशक`) far more frequently than Devanagari numerals (`०-९`).
  3. **Punctuation Diversity**: Both Hindi purna viram (`।`) and standard Latin periods (`.`) co-exist as sentence delimiters alongside commas, dashes, and quotes.
  4. **Nukta Characters & Unicode Decomposition**: Names like `फ़िरोज़ ख़ान` contain graphemes with nuktas (`फ़`, `ज़`, `ख़`). In Unicode, these can exist either as composite codepoints (`\u095e`) or decomposed pairs (`\u092b` + `\u093c`). *Tokenizer consequence*: Empirically proves that Unicode NFC normalization (`unicodedata.normalize('NFC', text)`) is strictly required to prevent duplicate vocabulary entries.

### 6. Core Intuition & The Mental Model (Data Se Model Tak Ka Safar)
> *Yeh section humare pure pipeline ka sabse aasan mental model hai taaki code likhte waqt context kabhi na bhoolein:*

1. **Hamara Model Kya Karega?**:
   - Model Hindi text padhkar seekhta hai ki agla akshar kya aayega (Next Character Prediction). Jaise phone keyboard me "नमस्" type karne par suggestion "ते" aata hai.
2. **Kaccha Data (`data/raw/hiwiki_sample.jsonl`)**:
   - 1,742 articles, ~60 lakh characters. Yeh kaccha dher hai jisme Hindi ke sath English brackets, galat spellings, ajeeb symbols aur double spaces hain.
3. **Safai (Data Cleaning & NFC Normalization)**:
   - Extra spaces hatana aur `unicodedata.normalize('NFC')` lagana taaki decomposed akshar (e.g. `'फ' + '़'`) single composite token (`'फ़'`) me jud jayein.
4. **Batwara (90% Train aur 10% Val Kyun?)**:
   - **Train (90%)**: Model ki *Syllabus Book*. Isko padhkar model weights update karta hai.
   - **Val (10%)**: Model ka *Surprise Exam*. Model ne ye text kabhi nahi dekha hota. Agar val loss kam aati hai, toh prove hota hai ki model ne Hindi seekhi hai, sirf train data ratta nahi maara (No overfitting!).
5. **Tokenizer (Akshar ko Number Banana)**:
   - GPU akshar nahi samajhta, sirf numbers samajhta hai. 
   - Har akshar ko ek ID milti hai: `{' ': 0, 'भ': 1, 'ा': 2, 'र': 3, 'त': 4}`. Text `"भारत"` ban jata hai `[1, 2, 3, 4]`.
6. **Model Learning (PyTorch Transformer)**:
   - Model input dekhta hai `[1, 2, 3]` ("भार") aur target match karta hai `4` ("त"). Cross-entropy loss minimize karke model weights optimize hote hain.

### 7. Corpus Inspection Empirical Metrics (`scripts/inspect_data.py`)
- **Execution Date**: 25 Oct 2026 (Updated 28 Oct 2026)
- **Corpus Dimension Statistics**:
  - `Total Articles`: **1,742**
  - `Total Characters`: **6,024,441 (~6.02M characters)**
  - `Total Words (Whitespace-Delimited)`: **1,092,668 words (~1.09M words)**
  - `Total Words (Cleaned of Standalone Punctuation)`: **1,082,578 words**
  - `Unique Word Vocabulary`: **92,045 unique words**
  - `Average Word Length`: **~5.51 characters/word** ($6,024,441 \div 1,092,668 \approx 5.51$)
  - `Shortest Article`: **500 characters** (matches our `MIN_LEN` filter)
  - `Longest Article`: **80,165 characters** (a few encyclopedic deep-dives)
  - `Average Article Length`: **3,458 characters**
  - `Median Article Length`: **1,537 characters** *(Notice: Mean is 2.2x larger than median due to a few massive 80k-char outlier articles—classic power-law distribution in Wikipedia text).*
- **Word Metrics Breakdown (Kya Hai & Kaise Calculate Hua)**:
  1. `Total Words (Whitespace = 1,092,668)`:
     - **Kya Hai**: Poore corpus mein space (`' '`) aur newline (`'\n'`) ke beech kitne total shabd/chunks chape hue hain.
     - **Kaise Calculate Hua**: `sum(len(article['text'].split()) for article in articles)`.
     - **Example**: `"भारत एक महान देश है ।"` $\to$ Total **6 chunks** (isme space ke saath aane wala standalone purna viram `।` bhi count hota hai).
  2. `Total Words Cleaned (1,082,578)`:
     - **Kya Hai**: Standalone punctuation marks (jaise `।`, `,`, `-`, `"`) ko hata kar bache huye asli shabdon ki sankhya.
     - **Kaise Calculate Hua**: Har whitespace token se punctuation strip ki gayi (`w.strip(string.punctuation + '।॥—')`). Agar strip karne ke baad kuch bacha, tabhi count hua.
     - **Insight**: Difference ($1,092,668 - 1,082,578 = \mathbf{10,090}$) batata hai ki corpus mein lagbhag 10k standalone punctuation tokens hain.
  3. `Unique Word Vocabulary (92,045)`:
     - **Kya Hai**: Corpus ki Hindi dictionary mein kitne alag-alag shabd hain (duplicate words hata kar).
     - **Kaise Calculate Hua**: `len(set(cleaned_words))`.
     - **Example**: `"राम आम खाता है और राम सोता है"` $\to$ Total words = 7, lekin unique words = sirf 5 (`राम`, `आम`, `खाता`, `है`, `और`, `सोता`), kyunki `'राम'` aur `'है'` repeat huye.
     - **Critical ML Impact (Interview Defense)**: Agar hum Word-Level Tokenizer banate toh embedding matrix $92,045 \times d_{\text{model}}$ banti jo RTX 4050 ki 6GB VRAM ko training start hote hi OOM (Out Of Memory) crash kar deti! Isliye hum **Character-Level Tokenizer** bana rahe hain jo 92k words ke badle sirf **~190 unique characters** ki tiny embedding table use karta hai.
  4. `Average Word Length (~5.51 chars/word)`:
     - **Kya Hai**: Ek average Hindi shabd mein kitne akshar/matras hote hain.
     - **Kaise Calculate Hua**: $\frac{\text{Total Characters}}{\text{Total Words}} = \frac{6,024,441}{1,092,668} \approx \mathbf{5.51 \text{ characters/word}}$.
     - **Autoregressive Decoding Impact**: Model character-level hai (ek step me ek akshar predict karta hai). Iska matlab model ko 1 complete Hindi shabd generate karne ke liye average **5 se 6 next-character prediction steps** lene honge (jaise `'भ'` $\to$ `'ा'` $\to$ `'र'` $\to$ `'त'` $\to$ `' '`).
- **Indic NLP Linguistic Trap (Word Tokenization in Devanagari)**:
  - *Discovery*: Standard English regex `re.findall(r'\w+', text)` fails on Devanagari! Virama (`्`) and combining matras are classified as Unicode non-spacing/spacing marks (`Mn`/`Mc`), so `\w+` erroneously splits a single word like `'बल्लेबाज'` into `['बल', 'ल', 'ब', 'ज']`.
  - *Rule*: Always use whitespace segmentation (`text.split()`) or custom Unicode grapheme-aware regex for Hindi word counts.
- **Vocabulary Audit**:
  - `Total Unique Characters`: **930 unique codepoints**
  - *Critical Discovery*: Pure Devanagari (consonants, vowels, matras, halant, nukta) + standard English ASCII (letters, numbers, basic punctuation) accounts for only **~150–180 characters**. The remaining ~750 characters are extremely rare long-tail noise (Greek/Cyrillic scientific symbols, math notations, zero-width joiners `\u200d`, non-breaking spaces `\xa0`, rare foreign words) that appear only 1 to 5 times across all 6 million characters.
- **Top 10 Most Frequent Characters in Corpus**:
  1. `' '` (SPACE): 1,075,148 (17.85%)
  2. `'ा'` (DEVANAGARI VOWEL SIGN AA): 379,324 (6.30%)
  3. `'क'` (DEVANAGARI LETTER KA): 304,770 (5.06%)
  4. `'र'` (DEVANAGARI LETTER RA): 304,045 (5.05%)
  5. `'्'` (DEVANAGARI SIGN VIRAMA / HALANT): 271,522 (4.51%)
  6. `'े'` (DEVANAGARI VOWEL SIGN E): 253,773 (4.21%)
  7. `'ि'` (DEVANAGARI VOWEL SIGN I): 200,383 (3.33%)
  8. `'स'` (DEVANAGARI LETTER SA): 185,931 (3.09%)
  9. `'न'` (DEVANAGARI LETTER NA): 184,077 (3.06%)
  10. `'ं'` (DEVANAGARI SIGN ANUSVARA): 162,042 (2.69%)

### 8. Final Day 0 Deep Audit Results (`scripts/audit_day0_final.py`)
- **Raw CUDA Verification Line**:
  ```
  2.6.0+cu124 True NVIDIA GeForce RTX 4050 Laptop GPU True
  ```
  *(Important discovery: `.venv` must be explicitly active in Windows terminal; otherwise global Python defaults to CPU-only build).*
- **Pipe (`|`) Audit**:
  - Total pipes: **2,327**
  - Articles containing pipes: **120** (out of 1,742). 93.1% of articles have zero pipes!
  - Standalone sentence-end pipes (`" | "`): **136**
  - Wiki table/template pipes: Found in **26 articles** with `{|`, `|-`, `{{ ... | ... }}`.
  - *Decision*: Strip table syntax pipes; convert standalone sentence pipes `" | "` to `" । "`.
- **Wikipedia Markup Leakage**:
  - `{{` : **11** | `}}` : **10** (Template brackets)
  - `[[` : **23** | `]]` : **14** (Wiki link brackets)
  - `<ref` : **13** | `</` : **241** (HTML/Citation tags)
  - `==` : **23** (Section headers) | `http` : **127** (Raw URLs)
  - *Decision*: Apply regex cleanup in Day 1 `scripts/prepare_data.py` to eradicate all template remnants.
- **Article Cap Policy (Strict Order: Split First, Then Cap)**:
  - Raw Total: **6,024,441 characters**
  - Cap at 20,000 chars: **5,452,533 chars (90.5% retained)**
  - Cap at 15,000 chars: **5,153,223 chars (85.5% retained)**
  - Cap at 10,000 chars: **4,709,926 chars (78.2% retained)**
  - *Decision*: Cap at **15,000 characters** after the 90/10 article-level train/val split. This retains 5.15M characters while preventing long 80k-char outlier articles from skewing validation loss.

### 9. Day 0 Final Sign-Off: COMPLETE ✅
- Environment: Python 3.12 `.venv` with CUDA 12.4 PyTorch verified.
- Raw Data: 1,742 articles (15.57 MB) downloaded and audited.
- Architecture Decisions: Solidified for Day 1 cleaning, splitting, and tokenization.
- Ready for: **DAY 1: `scripts/prepare_data.py` and `tokenizer.py`**.

---

## [Phase 1] Foundation: Day 1 Data Prep & Tokenizer (28 Oct 2026)

### 10. Day 1 Part 1: Text Cleaning Function & Regex Triage (`explore.ipynb`)
- **Action**: Prototyped `clean_text(text: str) -> str` in interactive notebook before committing to `.py` scripts.
- **Pipeline Stages**:
  1. `unicodedata.normalize('NFC', text)`: Pre-composes decomposed matras and nuktas.
  2. `<ref>...</ref>` and `<[^>]+>`: Strips citations and HTML remnants.
  3. `\{\{[^}]*\}\}` and `==+[^=]+==+`: Cleans Wikipedia templates and section titles.
  4. `\[\[(?:[^|\]]*\|)?([^\]]+)\]\]`: Converts links `[[South Asia|दक्षिण एशिया]]` $\to$ `'दक्षिण एशिया'`.
  5. `\{\|.*?\|\}`: Eradicates multi-line Wikipedia tables.
  6. `[ \t]+\|[ \t]+`: Replaces standalone sentence pipes with Hindi purna viram (`।`).
  7. `[ \t]+` & `\n{3,}`: Normalizes excessive horizontal and vertical whitespace.
- **Bug Encountered (The `\s` Newline Trap)**:
  - *Symptom*: Output text showed `यहाँ की संस्कृति मानी जाती है । {| class="wikitable"` — table header leaked into the sentence!
  - *Root Cause*: The pipe cleaner originally used `re.sub(r'\s+\|\s+', ' । ', text)`. In Python regex, `\s` matches whitespace *including newlines* (`\n`). When a pipe occurred at the end of a line followed by a table on the next line (`| \n{|`), the regex swallowed the `\n`, pulling the table header onto the sentence line. The subsequent line-by-line filter `line.startswith(('{|', ...))` failed because the line no longer started with `{|`!
  - *Resolution*:
    1. Replaced `\s+` with `[ \t]+` (horizontal whitespace only, strictly preserving `\n`).
    2. Added block-level table purge `re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)`.
- **Status**: Live dirty sample test verified 100% clean Hindi prose. Part 1 COMPLETE ✅.

### 11. Day 1 Part 2: 90/10 Sequential Split & 15k Capping Execution
- **Action**: Ran data preparation pipeline to split, clean, and cap all 1,742 articles into separate train and validation corpora.
- **Architectural Rules Applied**:
  1. *Sequential Article Split*: Index $0 \to 1566$ allocated to Train; $1567 \to 1741$ to Validation. Zero cross-split contamination.
  2. *15,000-Character Ceiling*: Prevented 80k-char power-law outliers (e.g. *Manhattan*) from biasing loss gradients.
  3. *Paragraph Separators*: `\n\n` boundary between consecutive articles.
- **Verified Empirical Results**:
  - `Train Articles`: **1,567 articles (90%)**
  - `Train Characters`: **4,592,541 characters (~4.59M)**
  - `Train File Size`: **11,576,722 bytes (~11.58 MB)** at `data/cleaned/train.txt`
  - `Val Articles`: **175 articles (10%)**
  - `Val Characters`: **535,195 characters (~535k)**
  - `Val File Size`: **1,334,594 bytes (~1.33 MB)** at `data/cleaned/val.txt`
  - `Total Retained Text`: **5,127,736 characters (~5.13M chars)** (retains 85.1% of raw corpus, perfectly matching Day 0 simulation of ~5.15M).
- **Deliverables**:
  - `data/cleaned/train.txt` created and verified.
  - `data/cleaned/val.txt` created and verified.
  - Production CLI script: `scripts/prepare_data.py` created and tested.
- **Status**: Part 2 COMPLETE ✅. Ready for **Part 3: Character Tokenizer (`tokenizer.py`)**.

### 12. Day 1 Part 3 & 4: Zero-Dependency `CharTokenizer` & Sanity Tests
- **Action**: Built and verified zero-dependency `CharTokenizer` in `explore.ipynb`, exported to `tokenizer.py`, and verified with 5 automated unit tests in `tests/test_tokenizer.py`.
- **Architectural & Design Decisions (The "WHY")**:
  1. **Why Character-Level Over Word-Level? (Interview Defense)**:
     - *Memory Math*: Word tokenizer for 92,045 Hindi vocabulary words requires an embedding matrix of $92,045 \times 384 \approx \mathbf{3.5 \text{ Crore parameters}}$ (~140MB float32 weights), instantly crashing our 6GB RTX 4050 VRAM on training start. Character tokenizer requires only $803 \times 384 \approx \mathbf{3 \text{ Lakh parameters}}$ (~1.2MB), which is 100x more lightweight.
     - *Zero Out-Of-Vocabulary (OOV)*: Hindi words are morphologically rich (e.g. `'अन्तरिक्षयान'`, `'न्यूरोइंजीनियरिंग'`). Word tokenizers replace unseen words with `<unk>`. Character tokenizers can spell ANY Hindi word from constituent graphemes and matras.
  2. **Role of `<pad>` (Index 0)**:
     - GPUs execute matrix batching where all sequence tensors in a mini-batch must have uniform rectangular dimensions ($B \times T$).
     - Shorter sentences are right-padded with `<pad>` (ID 0). During `decode()`, `<pad>` tokens are stripped so reconstructed text remains clean.
  3. **Role of `<unk>` (Index 1) & The "Emoji Test" Insight**:
     - *The Curiosity*: When testing `'नमस्ते 🚀'`, the output yielded `'नमस्ते <unk>'`.
     - *Why This is a Success, Not a Bug*: Wikipedia text does not contain emojis. If `<unk>` were absent, encountering an unseen symbol would throw an unhandled `KeyError: '🚀'` and crash the server runtime. With `<unk>` fallback (`char_to_id.get(ch, unk_id)`), the model smoothly continues.
     - *Future Roadmap (Day 8)*: Real LLMs (like GPT-4) avoid `<unk>` entirely using Byte-Pair Encoding (BPE), decomposing arbitrary emojis into 4 raw UTF-8 bytes (e.g. `🚀` $\to$ `[240, 159, 154, 128]`). We implement scratch BPE on Day 8.
  4. **Tokenization Strategy (Level of Split Comparison)**:
     - *Word-Level*: Splits on spaces. Fails on Hindi due to 92,045 unique words ($92k \times 384 \approx 3.5\text{M}$ embedding params; crashes 6GB VRAM) and high OOV rate on compound words.
     - *Character-Level (Day 1 Strategy)*: Splits on individual Unicode graphemes. $V = 803$ unique tokens, requiring only $\approx 308\text{k}$ embedding weights (<0.3MB VRAM). Zero OOV for Hindi text.
     - *Subword-Level (BPE - Day 8 Roadmap)*: Merges frequent byte/character pairs. Balances sequence length and vocab size (~4k–32k tokens), used by GPT-4/LLaMA.
     - *Byte-Level*: Splits text into raw 0–255 UTF-8 bytes.
  5. **The Dimension Question: Does Tokenization Have Dimensions?**:
     - *Tokenization Output*: **Has NO hidden dimension!** It emits purely scalar integer IDs (`int` / `torch.long`). A batch of tokenized sentences has shape $(B, T)$ (e.g., $16 \times 64$ integers).
     - *Where Dimension Arrives*: The hidden dimension $d_{\text{model}} = C = 384$ is introduced exclusively inside the **PyTorch Embedding Layer** (`nn.Embedding(V, C)`). The embedding lookup maps each integer ID to its corresponding 384-dimensional row vector, transforming tensor shape from $(B, T) \to (B, T, C)$.
  6. **`vocab.json` File Structure Anatomy**:
     - *Why IDs aren't visible at the top*: Lines 4–808 contain `"vocab": ["<pad>", "<unk>", ...]` (in JSON arrays, the 0-indexed position *is* the implicit token ID: index 0 = `<pad>`, index 1 = `<unk>`, index 2 = `\n`, index 3 = `' '`).
     - *Explicit Mapping*: Starting at line 809, `"char_to_id"` provides the explicit dictionary lookup (`"<pad>": 0, "<unk>": 1, ...`).
  7. **The Code-Mixing Reality: Why English & Foreign Scripts Exist & What the Model Actually Learns (Top-Tier Interview Defense)**:
     - *Why English/Urdu/Telugu are in `vocab.json`*: Real Hindi Wikipedia contains natural parenthetical references (e.g. `English: batsmen's grounds`, `(तेलुगु: సత్యదేవ్)`, `(उर्दू: ...)`). With `min_freq=1`, every symbol occurring in `train.txt` is indexed.
     - *Can AksharGPT Generate Fluent English?*: **NO, absolutely not.** English constitutes only 2.99% (~180k chars) of the corpus. A neural network cannot master English syntax, tenses, or vocabulary from a 3% slice. Prompts in English will produce broken fragments or revert to Hindi—and this is mathematically expected!
     - *What the Model Actually Learns from the 3%*: Local parenthetical patterns:
       1. Dates & Years: `15 अगस्त 1947`, `1960 के दशक` (learned from biographical/historical co-occurrences).
       2. Balanced Punctuation: Opening parenthesis `(` must eventually close `)`.
       3. Parenthetical Translations: Patterns like `(English: ...)`.
     - *Why Keeping English in Vocab Was Crucial*: If ASCII Latin were stripped or mapped to `<unk>`, sentences like `"क्रिकेट (English: cricket) एक खेल है"` would become `"क्रिकेट (<unk> <unk>) एक खेल है"`. The resulting string of `<unk>` tokens destroys causal attention flow and artificially inflates loss. Keeping 52 Latin letters costs negligible memory (VRAM overhead <0.3MB) while preserving natural code-mixed Hindi syntax.
- **Empirical Tokenizer Metrics**:
  - `Vocabulary Size (V)`: **803 unique tokens** (801 corpus characters + `<pad>` + `<unk>`).
  - `Vocab JSON Export`: Saved to `data/tokenized/vocab.json` (22.4 KB).
  - `Round-Trip Test`: `assert tok.decode(tok.encode(text)) == text` $\to$ **PASSED ✅**.
- **Pytest Suite (`tests/test_tokenizer.py`)**:
  - `test_vocab_initialization`: PASSED ✅
  - `test_round_trip_reconstruction`: PASSED ✅
  - `test_unseen_character_fallback`: PASSED ✅
  - `test_pad_token_omitted_on_decode`: PASSED ✅
  - `test_save_and_load`: PASSED ✅
  - Total: **5 passed in 0.08s (100% green)**.

### 13. Day 1 Final Sign-Off: COMPLETE ✅
- Data Ingestion & Cleaning: `scripts/prepare_data.py` (5.13M chars retained).
- Tokenizer Engine: `tokenizer.py` (803 tokens, zero-dependency).
- Test Coverage: 5 unit tests passing.
- Next Milestone: **DAY 2: Autoregressive Batching, Context Window Shifting & The Bigram Baseline**.

---

## [Phase 1] Foundation: Day 2 Autoregressive Batching & Bigram Baseline (30 Oct 2026)

### 14. Day 2 Architectural Blueprint & Core Questions

#### 1. The 5-Step Execution Approach
```
Step 1: Text to 1D Tensors (train.txt & val.txt -> torch.long, ~36MB RAM)
   ↓
Step 2: Autoregressive Batching Engine (get_batch(split) with target shift x_t -> y_t)
   ↓
Step 3: BigramLanguageModel Class (Pure nn.Module with nn.Embedding(V, V), zero attention)
   ↓
Step 4: Theoretical Loss Invariant Check (ln(803) ≈ 6.69) & 1,000 Step Baseline Training
   ↓
Step 5: Production Modularization (data.py, tests/test_batching.py, ledger logging)
```

#### 2. The Core Doubt & Architectural Rationale: "Why Build Bigram Before Transformer? Is it like an LSTM?"
- **Is Bigram an LSTM?**: No, it is fundamentally simpler than an LSTM:
  - An **LSTM** has recurrence, cell state, hidden states, and input/forget/output gates capable of remembering 20–50 tokens back.
  - A **Bigram model** is a 1st-order Markov chain: it models $P(x_t \mid x_{t-1})$. It looks *only at the single immediate preceding character* to predict the next. It has zero recurrence, zero hidden layers, and zero memory of past context beyond 1 character.
- **Why We Need It (The Scientific Ablation Table)**:
  - In tier-1 ML interviews, claiming *"My Transformer achieved 2.0 loss"* is meaningless without a comparative baseline floor. An interviewer will ask: *"How do you prove that your self-attention mechanism actually learned context rather than trivial bigram statistics?"*
  - The Bigram baseline establishes the scientific benchmark floor:
    1. **Random Guess (Untrained)**: Loss $\approx -\ln(1/803) = \mathbf{6.69}$ (Perplexity $\approx 803$).
    2. **Bigram Baseline (Day 2)**: Loss $\approx \mathbf{4.50}$ (Perplexity $\approx 90$). Models simple 2-letter transitions (`"का"`, `"है"`, `"में"`), but cannot form coherent words or long grammar.
    3. **Single Self-Attention Head (Day 3)**: Loss drops to $\approx \mathbf{3.20}$ (Perplexity $\approx 24$). Attention connects tokens across 64 steps.
    4. **Full Multi-Head AksharGPT (Day 6)**: Loss drops to $\mathbf{\approx 1.80 - 2.20}$ (Perplexity $\approx 6 - 9$). Produces fluent grammatical Hindi.
  - *Engineering Defense*: The $4.50 \to 2.00$ delta proves mathematically and empirically that the Causal Multi-Head Self-Attention layers learned long-range language structure.

#### 3. Autoregressive Context Window Shifting ($x_t \to y_t = x_{t+1}$)
- Given a 1D token stream, a random start index $i$ is chosen for batch size $B$ and context length $T$:
  - Input $x \in \mathbb{Z}^{B \times T}$: `data[i : i + T]`
  - Target $y \in \mathbb{Z}^{B \times T}$: `data[i + 1 : i + T + 1]`
- **The Invariant**: $y[b, t] = x[b, t+1]$. In a single forward pass, the model parallelly learns $T$ different prefix predictions:
  - Context: `[x_0]` $\to$ Predict: `x_1`
  - Context: `[x_0, x_1]` $\to$ Predict: `x_2`
  - Context: `[x_0, x_1, ..., x_{T-1}]` $\to$ Predict: `x_T`

#### 4. The Expected Initial Random Loss Formula ($-\ln(1/V) = \ln(V)$)
- For an untrained model with uninitialized embedding weights:
  - All $V = 803$ logits are roughly uniform around 0.
  - Softmax probability per token: $p_i = \frac{e^0}{\sum_{j=1}^V e^0} = \frac{1}{V} = \frac{1}{803}$.
  - Expected cross-entropy loss:
    $$\mathcal{L}_{\text{init}} = -\sum y_i \ln(p_i) = -\ln\left(\frac{1}{V}\right) = \ln(V) = \ln(803) \approx \mathbf{6.688}$$
- This numerical check is our initialization health gatekeeper in Step 4.

---

### 15. Day 2 Complete Q&A Ledger & Engineering Doubts

#### Q1: "Why give train and val splits at the exact same time during batching?"
- **The Core Misconception**: In naive ML tutorials, people train for 10 epochs and *then* run validation at the very end.
- **Production Truth**: You cannot wait until training finishes to see if your model is overfitting. We pass both `train` and `val` to `estimate_loss(model)` so that periodically (every `eval_interval = 100` steps), the model pauses weight updates, switches to `model.eval()` and `@torch.no_grad()`, and calculates the loss on unseen `val.txt`.
- **Zero Leakage**: Validation batches never calculate gradients (`loss.backward()` is strictly excluded). They act solely as an objective monitor to save the `best_val_loss` checkpoint.

#### Q2: "Why Batch Size = 4 and Context Length = 8 during Day 2 prototyping?"
- **Batch Size ($B = 4$)**: The number of completely independent text sequences processed simultaneously across GPU CUDA tensor cores.
- **Context Length / Block Size ($T = 8$)**: The time-dimension window of consecutive tokens fed into the network.
- **Why (4, 8) in Day 2**:
  1. *Prototyping & Visual Sanity*: A $(4, 8)$ tensor contains $4 \times 8 = 32$ elements, allowing us to print the entire tensor and read the characters on screen without truncation (`...`).
  2. *Bigram Architectural Fact*: A Bigram model only looks back **1 token** ($P(x_t \mid x_{t-1})$). Any context $T \ge 2$ is sufficient. Setting $T=8$ allows 8 prefix predictions in parallel in one forward pass.
  3. *Full Model Scale (Day 6)*: For AksharGPT, we scale to $B = 32$ or $64$ and $T = 64$ or $128$ to maximize RTX 4050 tensor core saturation (6GB VRAM limit).

#### Q3: "Is this model actually training? (Ye train hoga kya?)"
- **Yes.** The Bigram model is a genuine PyTorch neural network subclassing `nn.Module`.
- It holds a parameter weight matrix `nn.Embedding(803, 803)` containing $644,809$ floating-point parameters.
- In every training iteration, `loss.backward()` calculates analytical partial derivatives $\frac{\partial \mathcal{L}}{\partial W}$, and `optimizer.step()` (AdamW with `lr = 1e-2`) dynamically updates the weights via exponential moving averages of gradients.

#### Q4: "How does the auto-save and resume checkpointing system work?"
- To ensure no compute is wasted if training is interrupted:
  1. `checkpoints/bigram_best.pt`: Saved *only* when validation loss achieves an all-time low (`losses['val'] < best_val_loss`). Guarantees we never deploy a degraded or overfitted checkpoint.
  2. `checkpoints/bigram_latest.pt`: Saved periodically (every 50 steps) containing full training state: `{'step', 'model_state_dict', 'optimizer_state_dict', 'best_val_loss'}`.
  3. *Resume Capability*: At script launch, `os.path.exists('checkpoints/bigram_latest.pt')` is evaluated. If present, it restores model weights, optimizer momentum buffers, and sets `start_step = checkpoint['step'] + 1`.

#### Q5: "How long does training take, and on what basis is the loss calculated?"
- **Execution Time**: On an NVIDIA RTX 4050 GPU (6GB VRAM), mini-batches of $32$ tokens execute in $<0.5\text{ms}$. The full 1,000-step training loop with periodic validation over 50 batches takes **~4.1 seconds** total.
- **Loss Basis**: The loss is standard **Categorical Cross-Entropy**:
  $$\mathcal{L} = -\frac{1}{B \cdot T} \sum_{i=1}^{B \cdot T} \ln P_{\text{model}}(y_i \mid x_i)$$
  It quantifies the distance between the model's predicted softmax probability distribution across 803 vocabulary tokens and the one-hot ground-truth target token $y$.

#### Q6: "Why max_iters = 1000? Why not 100 or 10,000?"
- **Token Exposure**: In 1,000 steps with $B=4, T=8$, the model evaluates $1000 \times 32 = 32,000$ tokens. Frequent Hindi pairs (`क -> ा`, `स -> ्`, `र -> ा`) appear hundreds of times, sufficient for convergence.
- **The Architectural Capacity Ceiling**: Between steps 700 and 1000, validation loss flattened out ($3.5434 \to 3.2940 \to 3.3738$). 
- Because a Bigram model has **zero attention memory**, it cannot know which character follows `'क'` without knowing the word or topic. Thus, the model hits a hard mathematical asymptote at $\approx 3.3$. Running 10,000 steps yields zero benefit and wastes compute.

#### Q7: "On what basis is validation loss calculated if we didn't provide a labeled dataset?"
- **Self-Supervised Learning**: In language modeling, raw text **is** the labeled dataset. The target label $y_t$ is created automatically via an autoregressive 1-step right shift ($y_t = x_{t+1}$).
- `val.txt` contains 175 articles (535,195 characters) that were strictly isolated on Day 1. The model has never seen these articles during gradient descent.
- When `estimate_loss` feeds unseen sentences from `val.txt`, cross-entropy tests if the model accurately predicts what true Hindi writers wrote next.
- The fact that Train Loss (`3.1527`) and Val Loss (`3.2940`) are virtually identical ($\Delta \approx 0.14$) proves the model did not memorize `train.txt`—it learned genuine Hindi bigram phonotactics.

#### Q8: "Baseline me LSTM / RNN kyun nahi liya? Bigram kyun liya aur ye hota kya hai?"
- **Bigram Hota Kya Hai?**:
  - `Bi` = Two (Do), `Gram` = Symbol / Token (Akshar). Bigram ka matlab hai: lagaatar aane wale 2 aksharon ka joda (e.g., `"भारत"` me `('भ', 'ा')`, `('ा', 'र')`, `('र', 'त')`, `('त', ' ')`).
  - Yeh **1st-order Markov Chain** property par based hota hai: agla token predict karne ke liye model sirf pichle **1 akshar** ko dekhta hai ($P(x_t \mid x_{t-1})$).
  - PyTorch implementation me yeh koi deep network nahi hai, balki ek simple $803 \times 803$ ka lookup matrix (`nn.Embedding(803, 803)`) hai. Iske paas **zero context memory** hoti hai.
- **LSTM / RNN Kyun Nahi Liya? (Top-Tier Placement Defense)**:
  1. *Ablation Baseline Floor (Zero Context)*: LSTM ke paas hidden state ($h_t$), cell state ($c_t$), aur forget gates hote hain jo 20-50 tokens yaad rakh sakte hain. Agar baseline LSTM hota, toh hum prove nahi kar paate ki Transformer ka drop attention ki wajah se aaya ya generic neural network ki wajah se. Bigram strictly zero-context baseline floor deta hai (`3.2940`).
  2. *Hardware & Speed (4 seconds vs 4 hours)*: RNNs sequential hote hain ($t=1$ ke baad hi $t=2$ chalega), isliye GPU cores unhe efficiently parallelize nahi kar paate. Bigram matrix lookup pure parallel tensor operation hai jo RTX 4050 par sirf **4.1 seconds** me train ho gaya.
  3. *Industry Lineage (Andrej Karpathy / nanoGPT standard)*: Modern LLM literature me recurrence (RNN/LSTM) completely obsolete ho chuka hai. Karpathy ki nanoGPT pedagogy me hamesha Bigram floor se shuru karke direct Self-Attention build kiya jata hai.
  4. *Interview Defense Script*:
     > *"An LSTM incorporates recurrence and gating mechanisms that already capture medium-range temporal dependencies, confounding our ablation study. We intentionally selected a 1st-order Markov Bigram model ($T=1$) as our baseline floor because it has strictly zero memory beyond the immediate preceding token. By observing validation loss drop from 3.29 (Bigram) to sub-2.0 (AksharGPT), we mathematically and empirically isolated the precise value added by Causal Self-Attention over local transition statistics."*

#### Q9: "To phir Day 3 me jo Self-Attention bana rahe hain, kya ye poora Transformer hi ho gaya?"
- **Nahi! Yeh poora Transformer nahi hai—yeh Transformer ka sirf 'Engine' (Heart) hai.**
- Car analogy se samjho: Self-Attention sirf car ka engine hai. Car me abhi Gearbox (MLP), Steering (Positional Encoding), aur Chassis/Shockers (Residuals + LayerNorm) lagna baaki hai.
- Ek full Transformer block me **5 core components** hote hain:
  1. *Single-Head Attention (Day 3)*: Sirf 1 perspective se tokens ke beech information share karna (Communication).
  2. *Multi-Head Attention (Day 4)*: Multiple heads parallel me alag-alag features track karte hain (gender match, verb agreement, halant-consonant relation).
  3. *Feed-Forward MLP (Day 4)*: Attention ke baad har token akele baith kar us jaankari ko non-linearly transform/process karta hai (Computation/Thinking).
  4. *Positional Encoding (Day 5)*: Attention inherently permutation-invariant (order-blind) hota hai. Positional vectors ke bina model ko pata nahi chalega ki `'राम'` pehle aaya tha ya `'रावण'`.
  5. *Residuals & Pre-LayerNorm (Day 5)*: Direct gradient highway ($x + \text{Sublayer}(x)$) taaki 6 layers gehre model me gradients na marein.

#### Q10: "Day 4 me Multi-Head Attention ke baad... then kya hoga?"
- **Step-by-Step Evolution from Attention to Full AksharGPT**:
  1. *Communication (Attention - Day 3 & 4)*: Tokens ek-dusre se context extract karte hain.
  2. *Computation (MLP - Day 4)*: Linear $C \to 4C \to C$ projection with GELU activation se har token us context ko deeply process karta hai.
  3. *Order & Stability (Day 5)*: Positional embeddings sequence order batate hain, aur Pre-LayerNorm variance stable rakhta hai.
  4. *Hierarchical Stacking (Day 5 & 6)*: Aise **6 Blocks** ko ek ke upar ek stack karte hain:
     - Lower Blocks (1-2): Akshar, matra, halant aur chote syllables seekhte hain.
     - Middle Blocks (3-4): Shabd, sandhi, aur vyakaran (grammar) seekhte hain.
     - Upper Blocks (5-6): Poore sentence ka meaning, topic aur long-range context samajhte hain.
  5. *Full Training Run (Day 6)*: RTX 4050 GPU par full training loop (AdamW, Cosine Annealing LR, Gradient Clipping) run hoga aur loss $3.29$ se girkar **$\approx 1.80 - 2.20$** par aa jayegi, resulting in fluent Hindi text generation!

---

### 16. Day 2 Empirical Milestones & Sign-Off

#### 1. Baseline Training Trajectory (RTX 4050 GPU - 1,000 Steps)
- **Step 0000**: Train Loss `7.1069` | Val Loss `7.0674` | Initial uniform random guess (matches theoretical $\ln(803) \approx 6.69$).
- **Step 0200**: Train Loss `5.4978` | Val Loss `5.4962` | Rapid transition learning.
- **Step 0400**: Train Loss `4.3234` | Val Loss `4.4257` | Common matras and vowels absorbed.
- **Step 0600**: Train Loss `3.7121` | Val Loss `3.7967` | Major conjuncts established.
- **Step 0800**: Train Loss `3.4113` | Val Loss `3.5434` | Learning rate plateauing.
- **Step 0900**: Train Loss `3.3472` | **Val Loss 3.2940** | **Best Validation Loss Checkpoint Saved**.
- **Step 0999**: Train Loss `3.1527` | Val Loss `3.3738` | Model reaches representational limit.
- **Elapsed Training Time**: **4.1 seconds**.

#### 2. Text Generation Comparison (Before vs. After 1000 Steps)
- **Before Training**:
  `'壊ʊ३Бéསòॄ;光oॉ१-إಕம॰∙।ع尼६ोصःКস春ήっ;上Хa주统ി青Àgएɑं食ú้ীX^âच민์ऽ্́োὖ박'`
  *(Completely random multilingual noise; equal probability across 803 tokens)*
- **After Training (Step 1000)**:
  `'ा स्मुरा जिकृॉ÷るج征ش楚郎年»ตऔ왕—چ์ৃ枝온半xย५தمμโئ…ṣ钦ะبnつ條èொ崩नट स اγ{县şลใh篪γ६রঁηযนãषEⵖK坑칼'`
  *(Valid Devanagari phonotactics emerged: `'ा '` [aa-matra + space], `'स्मु'` [halant conjunct], `'रा '`, `'जिकृ'`, `'नट'`).*

#### 3. Production Modularization & Test Suite
- Exported production dataloader to `data.py`:
  - `load_corpus_tensors()`
  - `get_batch()`
  - `get_batch_split()`
- Implemented automated test suite in `tests/test_batching.py`:
  - `test_corpus_tensors_shapes_and_types`: PASSED
  - `test_batch_dimensions`: PASSED
  - `test_autoregressive_shift_invariant`: PASSED
  - `test_split_wrapper`: PASSED
  - `test_block_size_boundary_error`: PASSED
  - `test_device_placement`: PASSED
- Total Test Suite Status: **11/11 tests PASSED (100% GREEN)** across tokenizer and batching engines.

#### 4. Day 2 Formal Sign-off
- **Status**: **100% COMPLETE & CERTIFIED**.
- **Next Milestone**: **DAY 3: Single Self-Attention Head (Query, Key, Value Projections, Causal Masking & Attention Weights)**.

---

### 17. Foundation Phase Checkpoint (Days 0–2 Summary) & Master 14-Day Roadmap

#### 1. Foundation Phase Concise Summary (Days 0 to 2)
```
[Day 0: Ingestion & Linguistic Audit]
   ↓ 15.57MB Hindi Wikipedia Dump (1,742 articles, 6.02M chars, 92k words)
   ↓ NFC normalization verified, table templates stripped, 15k cap (85.12% retained)
[Day 1: Cleaning & Zero-Dependency Tokenizer]
   ↓ Sequential 90/10 split (4.59M train / 535k val)
   ↓ CharTokenizer with V = 803 vocab (data/tokenized/vocab.json), <pad> & <unk> fallback
   ↓ Test Suite: 5/5 PASSED (tests/test_tokenizer.py)
[Day 2: Autoregressive Batching & Bigram Baseline]
   ↓ 1D tensors (torch.long, ~39MB RAM), get_batch right-shift invariant: y[b, t] == x[b, t+1]
   ↓ Bigram baseline trained: Val loss 7.06 -> 3.29 (in ~4.1s on RTX 4050)
   ↓ Production data.py + tests/test_batching.py (6/6 tests passed)
   ↓ Total Test Suite Status: 11/11 PASSED (100% GREEN)
```

#### 2. The Master 14-Day Project Roadmap (Day 0 to Day 13 Across 4 Phases)

##### Phase 1: Foundation (Days 0 – 3)
- **Day 0**: Setup, Wikipedia Ingestion & Linguistic Audit ✅ **[100% COMPLETE]**
- **Day 1**: Cleaning, 90/10 Split & Character Tokenizer (`tokenizer.py`) ✅ **[100% COMPLETE]**
- **Day 2**: Autoregressive Batching & Bigram Baseline (`data.py`) ✅ **[100% COMPLETE]**
- **Day 3**: **Single Self-Attention Head with Causal Mask** *(Next Target)*
  - Query, Key, Value linear projections ($Q, K, V$).
  - Triangular causal mask with $-\infty$ (strict future-token privacy).
  - Scaled dot-product attention probabilities and weighted context pooling.

##### Phase 2: Core Model Architecture (Days 4 – 6)
- **Day 4**: **Multi-Head Attention & Feed-Forward MLP Block**
  - Parallel attention heads projection and concatenation ($W_o$).
  - Feed-Forward MLP ($C \to 4C \to C$) with GELU non-linearity.
- **Day 5**: **The Full Transformer Architecture & Parameter Count**
  - Pre-LayerNorm placement + Residual addition highways ($x + \text{SubLayer}(x)$).
  - Token embeddings + learnable positional embeddings.
  - Multi-block forward pass to final linear LM Head.
- **Day 6**: **The Robust Training Loop & Optimization**
  - AdamW optimizer, Cosine Annealing learning rate schedule with warmup, Gradient Clipping.
  - Full AksharGPT training run (Target: Validation loss drops from $3.29 \to \approx 1.80-2.20$).

##### Phase 3: Depth, Optimization & Rigor (Days 7 – 10)
- **Day 7**: **Autoregressive Sampling & Validation Perplexity**
  - Temperature scaling, Top-K filtering, Repetition penalty.
  - Perplexity ($PPL = e^{\mathcal{L}}$) and Bits-Per-Character (BPC) metrics.
- **Day 8**: **Scratch Byte-Pair Encoding (BPE)**
  - Subword tokenization from scratch, BPE merge table training, UTF-8 byte-level fallback.
- **Day 9**: **KV-Cache & Inference Optimization**
  - Generation latency optimization: Attention cost reduced from $O(N^3) \to O(N^2)$.
  - Exact numerical parity verification via `torch.allclose`.
- **Day 10**: **Scientific Ablation Studies**
  - Structured comparison table: Impact of depth (2 vs 4 vs 6 layers), head counts, context length, and positional encodings.

##### Phase 4: Full-Stack Deployment & Finish (Days 11 – 13)
- **Day 11**: **Production FastAPI Backend (Server-Sent Events)**
  - Asynchronous high-throughput `/generate` endpoint streaming tokens via SSE (`text/event-stream`).
  - Pydantic v2 schemas for strict request validation.
- **Day 12**: **Minimal React Frontend (Vite + TypeScript)**
  - Interactive typewriter-streaming UI, temperature/top-k sliders, and error states.
  - Full end-to-end regression test suite.
- **Day 13**: **Deployment, Documentation & Placement Interview Pitch Drill**
  - Local/Docker containerization, final architectural pitch drill, and Tier-1 mock interview defense.









