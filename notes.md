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






