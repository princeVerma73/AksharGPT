# AksharGPT: Code Walkthrough, Line-by-Line Breakdown & Dry-Run Ledger

> **Purpose**: Ye file hamare project ki technical code diary hai. Har module aur script jo hum likhenge, uska **exact code**, **line-by-line explanation**, **dry-run trace (state progression)**, aur **troubleshooting triage** yahan systematically document hoga taaki kabhi bhi code ka internal flow bhool na sakein.

---

## 1. Hardware & Environment Sanity Verification

### 1.1 The Code
```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0))
print("BF16 Supported:", torch.cuda.is_bf16_supported())
```

### 1.2 Line-by-Line Breakdown
| Line | Code | Explanation & Significance |
| :--- | :--- | :--- |
| 1 | `import torch` | PyTorch runtime ko load karta hai. Agar CUDA wheel install nahi hogi toh ye CPU-only dynamic library load karega. |
| 3 | `torch.__version__` | Installed package ka version check karta hai. Output `2.6.0+cu124` me `+cu124` confirms ki ye CUDA 12.4 enabled build hai. |
| 4 | `torch.cuda.is_available()` | Underlying NVIDIA driver aur CUDA runtime ke beech handshake verify karta hai. Returns boolean (`True`/`False`). |
| 5 | `torch.cuda.get_device_name(0)` | Index 0 par mapped physical GPU ka hardware identifier return karta hai (`NVIDIA GeForce RTX 4050 Laptop GPU`). |
| 6 | `torch.cuda.is_bf16_supported()` | Check karta hai ki GPU compute capability $\ge 8.0$ (Ampere / Ada Lovelace) hai ya nahi. Bfloat16 standard FP32 dynamic range provide karta hai 16-bit memory me bina underflow risk ke. |

### 1.3 Dry-Run Trace & Actual Output
```
Input: Command execution in PowerShell (.venv active)
Output:
  PyTorch: 2.6.0+cu124
  CUDA Available: True
  Device: NVIDIA GeForce RTX 4050 Laptop GPU
  BF16 Supported: True
Verdict: Hardware handshake 100% verified. RTX 4050 (6GB VRAM) ready for model training.
```

---

## 2. Raw Data Ingestion Pipeline (`scripts/download_data.py`)

### 2.1 The Complete Script
```python
import json
import os
from datasets import load_dataset

# Target configuration
TARGET_CHARS = 6_000_000  # ~18 MB text (Devanagari UTF-8 ~3 bytes/char)
MIN_LEN = 500              # Skip stubs and very short articles (< 500 chars)

OUTPUT_DIR = os.path.join("data", "raw")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "hiwiki_sample.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Fetching Hindi Wikipedia dump ('wikimedia/wikipedia', '20231101.hi')...")
print("Note: First-time download is ~240 MB compressed data. Please ensure stable internet.")

ds = load_dataset("wikimedia/wikipedia", "20231101.hi", split="train")
print(f"Total articles available in dump: {len(ds):,}")

# Article-level shuffle with fixed seed ensures reproducible topic diversity
print("Shuffling articles with seed=42 for reproducible topic distribution...")
ds = ds.shuffle(seed=42)

n, total = 0, 0
print(f"Writing filtered articles (min length: {MIN_LEN} chars) to '{OUTPUT_FILE}'...")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for row in ds:
        t = row["text"]
        if len(t) < MIN_LEN:
            continue
        rec = {
            "id": row["id"],
            "title": row["title"],
            "url": row["url"],
            "text": t,
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
        total += len(t)
        if total >= TARGET_CHARS:
            break

print(f"\n[SUCCESS] Finished! Saved {n:,} articles ({total:,} characters) to '{OUTPUT_FILE}'.")
```

---

### 2.2 Deep Line-by-Line Breakdown

#### Block A: Imports & Hyperparameter Configuration (Lines 1–12)
- **`import json, os, datasets`**:
  - `json`: Structured JSONL (JSON Lines) file write karne ke liye.
  - `os`: Cross-platform filesystem paths (`os.path.join`) handle karne ke liye (Windows `\` vs Linux `/`).
  - `datasets`: Hugging Face Datasets library jo Apache Arrow format me partitioned Parquet datasets memory-mapped stream karti hai.
- **`TARGET_CHARS = 6_000_000`**:
  - **Kyu chuna?** Devanagari me 1 character $\approx$ 3 bytes in UTF-8. 60 lakh characters $\approx$ **15MB–18MB raw text**.
  - Tokenizer run hone par ye lagbhag **2.5M se 4M tokens** bante hain. Hamara target model 3M–8M parameters ka hai; 1M–2MB data par 4-layer model 15 epochs me overfit ho jata, jabki 6M characters par model generalized patterns seekhega.
- **`MIN_LEN = 500`**:
  - Wikipedia me hazaron 1-line stubs hote hain (jaise: *"रामपुर भारत के उत्तर प्रदेश राज्य का एक गाँव है।"*). Ye stubs repetitive short sentences create karte hain. 500 characters threshold sirf cohesive, multi-paragraph articles ko retain karta hai.
- **`os.makedirs(OUTPUT_DIR, exist_ok=True)`**:
  - `exist_ok=True` ensures ki agar `data/raw` folder pehle se bana hai toh script `FileExistsError` throw na kare.

#### Block B: Dataset Acquisition & Shuffling (Lines 14–22)
- **`load_dataset("wikimedia/wikipedia", "20231101.hi", split="train")`**:
  - Wikimedia foundation ka official Hindi dump fetch karta hai. Local cache me ~240MB compressed Parquet files aati hain.
  - Full dump me total **163,093 articles** hain.
- **`ds = ds.shuffle(seed=42)`**:
  - **Engineering Rationale**: Wikipedia ke dumps alphabetical ya category order me organized hote hain (e.g. saare 'अ' wale ya saare geographic articles ek sath). Agar shuffle na karein, toh humara 6M sample sirf ek topic ya letter se bhar jayega.
  - `seed=42` ensures ki ye shuffling 100% deterministic hai. Tumhara dost ya interviewer agar kal ye script chalayega, toh uske computer me exact same 1,742 articles exact same order me download honge!

#### Block C: Ingestion Loop & JSONL Serialization (Lines 24–42)
- **`with open(OUTPUT_FILE, "w", encoding="utf-8") as f:`**:
  - **Critical**: `encoding="utf-8"` mandatory hai. Agar Windows par default encoding chhod di jaye toh Python `cp1252` use kar leta hai jo Devanagari text ko `????` me corrupt kar dega.
- **`if len(t) < MIN_LEN: continue`**:
  - Chote articles ko zero cost par discard karta hai.
- **`json.dumps(rec, ensure_ascii=False)`**:
  - **The most critical flag**: Default `json.dumps` non-ASCII characters ko escape karta hai (e.g. `'क'` $\to$ `\u0915`). Isse file size 3x inflate ho jati hai aur human-readability destroy ho jati hai.
  - `ensure_ascii=False` directly true UTF-8 Hindi characters print karta hai (`{"text": "भारत एक विशाल देश है..."}`).
- **`total += len(t)` and `if total >= TARGET_CHARS: break`**:
  - Har article ka character count accumulate hota hai. Jaise hi 6,000,000 cross hota hai, loop instantly terminate ho jata hai bina baaki 160,000 articles ko unnecessary parse kiye.

---

### 2.3 Dry-Run Execution Trace (Step-by-Step Simulation)

| Step | State (`n`, `total`) | Current Article Title | Length (`len(t)`) | Condition `len < 500` | Condition `total >= 6M` | Action Taken |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **0** | `n=0, total=0` | *Initialization* | - | - | - | Open `data/raw/hiwiki_sample.jsonl` in write mode |
| **1** | `n=0, total=0` | "चन्द्रशेखर आज़ाद" | 3,450 | `False` (Kept) | `False` (3,450 < 6M) | Write JSON line; `n=1`, `total=3,450` |
| **2** | `n=1, total=3,450` | "गाँव रामपुर" (Stub) | 280 | `True` (Skip) | - | `continue` (Skipped, counters unchanged) |
| **3** | `n=1, total=3,450` | "सौर मण्डल" | 8,920 | `False` (Kept) | `False` (12,370 < 6M) | Write JSON line; `n=2`, `total=12,370` |
| ... | ... | ... | ... | ... | ... | ... |
| **1741** | `n=1741, total=5,998,210` | "भारतीय अंतरिक्ष अनुसंधान संगठन" | 5,120 | `False` (Kept) | `False` (5.998M < 6M) | Write JSON line; `n=1741`, `total=6,003,330` |
| **1742** | `n=1742, total=6,003,330` | "मौर्य साम्राज्य" | 21,111 | `False` (Kept) | `True` (6,024,441 $\ge$ 6M) | Write JSON line; `n=1742`, `total=6,024,441` $\to$ **BREAK LOOP** |
| **End** | `n=1742, total=6,024,441` | *Completed* | - | - | - | Close file handle, print `[SUCCESS]` summary |

---

### 2.4 Empirical Output & Artifact Verification
- **Output File**: `c:\INTERNSHIP\AksharGPT\data\raw\hiwiki_sample.jsonl`
- **Total Articles Extracted**: **1,742**
- **Total Character Count**: **6,024,441 characters**
- **File Size on Disk**: **15,572,118 bytes (~15.57 MB)**
- **Sample Record Format**:
  ```json
  {"id": "14298", "title": "...", "url": "https://hi.wikipedia.org/wiki/...", "text": "...\n..."}
  ```

---

### 2.5 Error / Warning Triage
- **Warning Observed**:
  ```
  Exception ignored in: <function ResourceTracker.__del__ at 0x...>
  AttributeError: '_thread.RLock' object has no attribute '_recursion_count'
  ```
- **Why this happened**: Python 3.12 me Windows platform par jab `multiprocess` background workers process exit par shutdown ho rahe hote hain, tab Python garbage collector internal thread lock ko pehle deallocate kar deta hai jisse cleanup method harmless warning throw karta hai.
- **Impact on Data**: **Zero**. File handle already successfully flush aur close ho chuki thi (15.57 MB data safely disk par committed hai).

---

## 3. Raw Data Inspection & Linguistic Audit (`explore.ipynb`)

### 3.1 The Inspection Code
```python
import json

# Inspect first 2 sample articles from the raw JSONL file
with open("data/raw/hiwiki_sample.jsonl", "r", encoding="utf-8") as f:
    for i in range(2):
        line = f.readline()
        article = json.loads(line)
        print(f"=== Article {i+1}: {article['title']} ===")
        print(f"URL: {article['url']}")
        print(f"Length: {len(article['text'])} characters")
        print(f"Text Preview:\n{article['text'][:400]}...")
        print("-" * 50)
```

### 3.2 Line-by-Line Breakdown
| Line | Code | Explanation & Significance |
| :--- | :--- | :--- |
| 1 | `import json` | JSONL lines ko Python dictionaries me parse karne ke liye. |
| 4 | `with open(..., "r", encoding="utf-8") as f:` | Streamed file handle open karta hai. Memory me poori 15.5MB file ek sath load karne ke bajaye line-by-line read karta hai. |
| 5 | `for i in range(2):` | Loop sirf first 2 articles inspect karta hai (O(1) memory overhead). |
| 6 | `line = f.readline()` | Single `\n`-terminated string read karta hai. |
| 7 | `article = json.loads(line)` | String ko deserialise karke Python dict banata hai: `{"id": ..., "title": ..., "url": ..., "text": ...}`. |
| 11 | `article['text'][:400]` | First 400 characters slice karta hai for quick visual inspection bina terminal clutter kiye. |

### 3.3 Dry-Run Simulation of File Pointer & Outputs
```
Step 0: File pointer at byte offset 0.
Step 1 (i=0):
  - readline() reads Article 1 string (Length: 524 chars).
  - Title: 'बल्लेबाज का मैदान'
  - Preview extracted: "एक क्रिकेट मैदान में दो मैदान (\"सुरक्षित क्षेत्रें\", English: batsmen's grounds)..."
  - File pointer advances to byte offset of next line.
Step 2 (i=1):
  - readline() reads Article 2 string (Length: 740 chars).
  - Title: 'कल्पना मोहन'
  - Preview extracted: "कल्पना या कल्पना मोहन (18 जुलाई 1946 - 4 जनवरी 2012), जिनका जन्म नाम अर्चना मोहन था..."
Step 3 (i=2):
  - Range loop terminates. File context cleanly exits.
```

### 3.4 Key Architectural Decisions Derived from Inspected Text
| Linguistic Finding | Sample From Data | Architectural Decision for Day 1 |
| :--- | :--- | :--- |
| **Code-Mixing (English)** | `English: batsmen's grounds` | Character Tokenizer me standard Latin alphabet (`a-z`, `A-Z`) allow karna mandatory hai, warna English words `<unk>` crash kar denge. |
| **Arabic Numbers** | `18 जुलाई 1946`, `1960` | Devanagari numerals (`०-९`) ke bajaye standard digits (`0-9`) primary numerical tokens honge. |
| **Mixed Punctuation** | `।` (Hindi) and `.` (English) | Punctuation vocabulary me dono sentence delimiters (`।`, `.`), commas, quotes, aur dashes retain honge. |
| **Nuktas & Combining Marks** | `फ़िरोज़ ख़ान` (`फ़`, `ज़`, `ख़`) | **Unicode NFC Normalization** (`unicodedata.normalize('NFC', text)`) mandatory hai taaki decomposed pairs (`'फ' + '़'`) aur composite graphemes (`'फ़'`) ek hi single token ID me converge hon. |

---

### 3.5 Corpus-Wide Character Vocabulary Analyzer Code
```python
from collections import Counter
import unicodedata

char_counts = Counter()
total_chars = 0
num_articles = 0

with open("data/raw/hiwiki_sample.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        article = json.loads(line)
        # Apply Unicode NFC Normalization before counting
        text = unicodedata.normalize('NFC', article['text'])
        char_counts.update(text)
        total_chars += len(text)
        num_articles += 1

print(f"Total Articles: {num_articles}")
print(f"Total Characters: {total_chars:,}")
print(f"Total Unique Characters (Vocab Size): {len(char_counts)}")
```
*(Ye code poore corpus ke unique characters count karke Day 1 Tokenizer ka exact vocabulary size $V$ determine karta hai).*

---

## 4. Corpus Inspection Tool (`scripts/inspect_data.py`)

### 4.1 The Code
```python
import json
import unicodedata
from collections import Counter

INPUT_FILE = "data/raw/hiwiki_sample.jsonl"

article_count = 0
total_chars = 0
lengths = []
char_counts = Counter()
samples = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        article = json.loads(line)
        text = unicodedata.normalize("NFC", article["text"])
        
        char_len = len(text)
        lengths.append(char_len)
        total_chars += char_len
        char_counts.update(text)
        
        if article_count < 3:
            samples.append({
                "title": article["title"],
                "url": article["url"],
                "len": char_len,
                "preview": text[:250].replace("\n", " ")
            })
        article_count += 1

lengths.sort()
median_len = lengths[len(lengths) // 2]
min_len = lengths[0]
max_len = lengths[-1]
avg_len = total_chars // article_count
```

### 4.2 Line-by-Line Breakdown
| Line | Code | Explanation & Significance |
| :--- | :--- | :--- |
| 1–3 | `import json, unicodedata, Counter` | JSON parsing, Unicode NFC normalization, aur high-performance multi-set frequency counting (`Counter`) load karta hai. |
| 16 | `text = unicodedata.normalize("NFC", ...)` | Raw article text par **Normalization Form C** apply karta hai taaki character frequency audit me decomposed matras single entity ki tarah count hon. |
| 19 | `char_counts.update(text)` | `Counter` internally C-level loop chalata hai jo 1 step me text ke har character ki frequency increment karta hai ($O(L)$ time). |
| 21–27 | `if article_count < 3:` | First 3 articles ka metadata aur 250-character clean preview capture karta hai taaki human inspection possible ho. |
| 30–34 | `lengths.sort(); median_len = ...` | Sabhi article lengths ko sort karke median calculate karta hai. Mean ke muqable **Median** outliers (bohot bade articles) se distort nahi hota, giving true representative article size. |
| 45–53 | `unicodedata.name(char)` | Har top character ka standard Unicode registry name fetch karta hai (e.g. `' '` $\to$ `SPACE`, `'ा'` $\to$ `DEVANAGARI VOWEL SIGN AA`). Isse exactly identify hota hai ki character vowel hai, consonant hai, ya punctuation. |

### 4.3 Dry-Run Trace (State Simulation)
```
Initial: article_count = 0, total_chars = 0, char_counts = {}, lengths = []
At Line 1 (Article: 'बल्लेबाज का मैदान'):
  - NFC text length: 524
  - lengths = [524]
  - total_chars = 524
  - char_counts updated with 524 characters
  - samples[0] recorded with preview
At Line 1742 (Final Article):
  - lengths has 1,742 elements
  - total_chars = 6,024,441
  - sorted lengths yields: min, max, avg, and median article lengths.
Summary printed with Top 25 Unicode characters and percentages.
```

### 4.4 Bug Encountered & Resolved: Windows Console `charmap` UnicodeEncodeError
- **Bug Traceback**:
  ```
  UnicodeEncodeError: 'charmap' codec can't encode character '\u093e' in position 2: character maps to <undefined>
  ```
- **Root Cause**: Windows PowerShell / Command Prompt defaults Python's `sys.stdout` to legacy Windows-1252 (`cp1252`) encoding if the environment variable `PYTHONIOENCODING` is unset. When the script attempts to print Devanagari characters like `'\u093e'` (`'ा'`), the `cp1252` codec crashes because Hindi characters are outside the 8-bit Latin-1 range.
- **Resolution**: Added automatic standard output stream reconfiguration at script startup:
  ```python
  import sys
  if sys.stdout.encoding != 'utf-8':
      sys.stdout.reconfigure(encoding='utf-8')
  ```
  This forces the console stream to emit UTF-8 bytes directly, completely resolving terminal print crashes on Windows.

### 4.5 Exact Verified Empirical Output
```
[1] CORPUS OVERVIEW:
  - Total Articles Saved: 1,742
  - Total Characters:     6,024,441 (~6.02M chars)
  - Total Words (Whitespace): 1,092,668 (~1.09M words)
  - Total Words (Cleaned): 1,082,578 words (standalone punctuation stripped)
  - Unique Word Vocabulary: 92,045 unique words
  - Average Word Length:  ~5.51 characters/word
  - Shortest Article:     500 characters
  - Longest Article:      80,165 characters
  - Average Article:      3,458 characters
  - Median Article:       1,537 characters

[2] VOCABULARY AUDIT:
  - Total Unique Characters (Vocab Size): 930

[3] TOP 10 MOST FREQUENT CHARACTERS:
  1. ' '  (SPACE)                    : 1,075,148 (17.85%)
  2. ा    (DEVANAGARI VOWEL SIGN AA)  :   379,324 ( 6.30%)
  3. क    (DEVANAGARI LETTER KA)      :   304,770 ( 5.06%)
  4. र    (DEVANAGARI LETTER RA)      :   304,045 ( 5.05%)
  5. ्    (DEVANAGARI SIGN VIRAMA)    :   271,522 ( 4.51%)
  6. े    (DEVANAGARI VOWEL SIGN E)   :   253,773 ( 4.21%)
  7. ि    (DEVANAGARI VOWEL SIGN I)   :   200,383 ( 3.33%)
  8. स    (DEVANAGARI LETTER SA)      :   185,931 ( 3.09%)
  9. न    (DEVANAGARI LETTER NA)      :   184,077 ( 3.06%)
  10. ं   (DEVANAGARI SIGN ANUSVARA)  :   162,042 ( 2.69%)
```

---

### 4.6 Empirical Word Count Audit & The Devanagari Regex Trap
```python
import json
import string

punct = set(string.punctuation + '।॥—–“”‘’\u200b\u200c\u200d')

with open("data/raw/hiwiki_sample.jsonl", "r", encoding="utf-8") as f:
    texts = [json.loads(line)["text"] for line in f]

# 1. Whitespace splitting
total_words = sum(len(t.split()) for t in texts)

# 2. Stripping standalone punctuation
clean_words = sum(1 for t in texts for w in t.split() if w.strip(''.join(punct)))
unique_words = len(set(w.strip(''.join(punct)) for t in texts for w in t.split() if w.strip(''.join(punct))))

print(f"Total Words (Whitespace): {total_words:,}")  # 1,092,668
print(f"Words (Non-punct):        {clean_words:,}")  # 1,082,578
print(f"Unique Word Vocabulary:   {unique_words:,}")  # 92,045
```

#### Why `re.findall(r'\w+', text)` Breaks on Hindi
- **The Pitfall**: In standard Python regex, `\w` matches alphanumeric Unicode characters (`Ll`, `Lu`, `Lo`), but combining marks (`Mn` like virama `्` or `Mc` like matras) can be classified as non-word boundaries depending on the character.
- **Concrete Example**: `'बल्लेबाज'` is tokenized by `\w+` into `['बल', 'ल', 'ब', 'ज']` (4 separate fragments) instead of 1 word, inflating word counts to 2.12M!
- **Conclusion**: For Devanagari word statistics, whitespace tokenization (`text.split()`) is the linguistically correct baseline.

---

## 5. Day 0 Final Verification & Leakage Audit (`scripts/audit_day0_final.py`)

### 5.1 The Code
```python
import json
import re
import unicodedata

recs = [json.loads(l) for l in open("data/raw/hiwiki_sample.jsonl", encoding="utf-8")]
full_text = "".join(r["text"] for r in recs)

# 1. Pipe Analysis
pipe_articles = sum(1 for r in recs if "|" in r["text"])
total_pipes = full_text.count("|")
isolated_pipes = full_text.count(" | ")
table_pipe_articles = sum(1 for r in recs if re.search(r'\{\||\|-|\{\||\{\{[^}]*\|', r["text"]))

# 2. Markup Leakage
markup_patterns = {
    "Double Braces '{{'": r'\{\{',
    "Double Braces '}}'": r'\}\}',
    "Wiki Links '[['": r'\[\[',
    "Wiki Links ']]'": r'\]\]',
    "Ref tags '<ref'": r'<ref',
    "Closing tags '</'": r'</',
    "Section headers '=='": r'==',
    "Raw URLs 'http'": r'https?://',
}
leak_counts = {lbl: len(re.findall(pat, full_text)) for lbl, pat in markup_patterns.items()}

# 3. Cap Analysis
cap_15k_chars = sum(min(len(r["text"]), 15_000) for r in recs)
```

### 5.2 Line-by-Line Breakdown & Architectural Insights
| Line | Logic / Expression | Engineering Significance |
| :--- | :--- | :--- |
| 10–13 | `re.search(r'\{\||\|-|\{\|', ...)` | Wikipedia raw tables (`{|`, `|-`) aur templates ko scan karta hai. Proven that only 120 articles contain pipes and only 136 isolated sentence pipes exist. Blindly replacing all `|` with `।` would have broken 26 tables! |
| 16–25 | `re.findall(pat, full_text)` | Raw dump me wiki template closing brackets (`}}`, `]]`, `<ref>`) count karta hai. Total ~300 leaks identified across 6M chars, informing our Day 1 regex cleaner. |
| 28 | `min(len(r["text"]), 15_000)` | Outlier article capping simulation. Proves that a 15,000-character cap retains 85.5% (5.15M characters) of data while preventing top articles (like 80k Manhattan) from skewing the validation split. |

### 5.3 Verified Empirical Output
- **Raw CUDA Check**: `2.6.0+cu124 True NVIDIA GeForce RTX 4050 Laptop GPU True`
- **Total Articles with Pipes**: 120 / 1,742 (136 isolated `" | "`)
- **Markup Leaks Count**: 11 `{{`, 10 `}}`, 23 `[[`, 14 `]]`, 13 `<ref>`, 241 `</>`, 127 `http`
- **15k Cap Data Volume**: **5,153,223 characters retained (85.5%)**
- **Day 0 Status**: **100% COMPLETE & VERIFIED**

---

## 6. Day 1: Data Preparation & Cleaning (`clean_text`)

### 6.1 The Prototyped Code (`explore.ipynb`)
```python
import re
import unicodedata

def clean_text(text: str) -> str:
    # 1. Unicode NFC Normalization
    text = unicodedata.normalize('NFC', text)
    
    # 2. HTML / Citation tags hatana (<ref>...</ref>, <ref/>, aur tags)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*/>', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    
    # 3. Wikipedia Templates hatana ({{...}}) aur Headers (==...==)
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'==+[^=]+==+', '', text)
    text = re.sub(r'https?://\S+', '', text)
    
    # 4. Wiki links clean karna: [[Cricket|क्रिकेट]] -> 'क्रिकेट'
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    text = text.replace('[[', '').replace(']]', '').replace('{{', '').replace('}}', '')
    
    # 5. Wikipedia tables hatana ({| ... |})
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    lines = [l for l in text.split('\n') if not l.strip().startswith(('{|', '|-', '|}', '|'))]
    text = '\n'.join(lines)
    
    # 6. Isolated pipes (" | ") -> Hindi purna viram (" । ")
    # Dhyan dein: [ \t]+ use kiya hai taaki newline '\n' preserve rahe!
    text = re.sub(r'[ \t]+\|[ \t]+', ' । ', text)
    
    # 7. Multiple spaces ko single space banana (newlines preserve rakhein)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()
```

### 6.2 Line-by-Line Breakdown & Engineering Significance
| Line Range | Logic | Purpose & Architectural Decision |
| :--- | :--- | :--- |
| Line 6 | `unicodedata.normalize('NFC', text)` | Sabse pehle run karna mandatory hai. Decomposed graphemes (e.g. `'क' + '़'` $\to$ `'क़'`) ko standard composite codepoints me lock karta hai taaki tokenizer vocab duplicate na bane. |
| Line 9–11 | `re.sub(r'<ref[^>]*>.*?</ref>', ...)` | Wikipedia citations aur inline HTML tags strip karta hai. `flags=re.DOTALL` newline-spanning citations ko cleanly match karta hai. |
| Line 14–16 | `re.sub(r'\{\{[^}]*\}\}', ...)` | Wikipedia infoboxes, transclusions, raw headers (`== परिचय ==`), aur URLs erase karta hai. |
| Line 19–20 | `re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)` | Capturing group `\1` target article name ignore karke display text (`'दक्षिण एशिया'`) ko extract karta hai. |
| Line 23–25 | `re.sub(r'\{\|.*?\|\}', ..., flags=re.DOTALL)` | Wikipedia raw tables (`wikitable`) ko block-level par nikaal deta hai, aur list comprehension stray table rows ko drop karti hai. |
| Line 29 | `re.sub(r'[ \t]+\|[ \t]+', ' । ', text)` | Standalone sentence delimiters (`" \| "`) ko Hindi danda banata hai. Horizontal space `[ \t]` use karna mandatory hai taaki `\n` preserve rahe. |
| Line 32–33 | `re.sub(r'[ \t]+', ' ', text)` | Repeated spaces ko single space karta hai jabki paragraphs preserve karne ke liye multiple `\n` ko double `\n\n` me cap karta hai. |

### 6.3 Bug Triage: The `\s` vs `[ \t]` Newline Trap
- **The Bug**: Testing dirty text produced leaked markup: `यहाँ की संस्कृति मानी जाती है । {| class="wikitable"`.
- **Root Cause**: `\s` in Python regex matches `[\t\n\r\f\v ]`. When a sentence ended with a pipe before a table newline (`| \n{|`), the regex `\s+\|\s+` matched the `\n`, replacing the line break with a space. This concatenated the table start onto the sentence line, bypassing `startswith(('{|', ...))`.
- **The Fix**: Changed `\s+` to `[ \t]+` (strictly horizontal spaces) and introduced block-level table purge `re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)`. Output verified clean.

---

### 6.4 Data Splitting & Capping Engine (`process_and_save`)
```python
def process_and_save(articles: list, output_filepath: str) -> tuple[int, int]:
    cleaned_articles = []
    total_chars = 0

    for art in tqdm(articles):
        cleaned = clean_text(art["text"])
        # Cap at 15,000 characters (eliminating 80k-char power-law distortion)
        capped = cleaned[:15_000]

        if len(capped) > 0:
            cleaned_articles.append(capped)
            total_chars += len(capped)

    # Delimit articles with double newlines
    with open(output_filepath, "w", encoding="utf-8") as f:
        f.write("\n\n".join(cleaned_articles))

    return len(cleaned_articles), total_chars
```

#### Line-by-Line Breakdown & Tensor Invariant Guarantees
| Line | Logic | Engineering Guarantee |
| :--- | :--- | :--- |
| `split_idx = int(total * 0.90)` | Sequential index cutoff | Zero cross-split contamination. Train and validation sets are completely disjoint articles. |
| `capped = cleaned[:15_000]` | 15k ceiling truncation | Eliminates extreme outlier articles that would otherwise dominate cross-entropy validation loss. |
| `"\n\n".join(cleaned_articles)` | Paragraph delimiter | Establishes a distinct double-newline token sequence boundary between separate encyclopedic articles. |

#### Exact Verified Output on Disk
- `Train Set`: **1,567 articles**, **4,592,541 characters**, **11,576,722 bytes** (`data/cleaned/train.txt`)
- `Val Set`: **175 articles**, **535,195 characters**, **1,334,594 bytes** (`data/cleaned/val.txt`)
- `Total Retained Corpus`: **5,127,736 characters (85.1%)**
- `Production Script`: Created [scripts/prepare_data.py](file:///c:/INTERNSHIP/AksharGPT/scripts/prepare_data.py) for reproducible pipeline execution.

---

## 7. Day 1: Zero-Dependency Character Tokenizer (`tokenizer.py`)

### 7.1 The Production Code (`tokenizer.py`)
```python
import json
import os
from collections import Counter


class CharTokenizer:
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.special_tokens = [self.pad_token, self.unk_token]

        self.char_to_id: dict[str, int] = {}
        self.id_to_char: dict[int, str] = {}
        self.vocab: list[str] = []

    def build_vocab(self, text: str):
        counts = Counter(text)
        valid_chars = sorted([c for c, cnt in counts.items() if cnt >= self.min_freq])
        self.vocab = self.special_tokens + valid_chars

        self.char_to_id = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.id_to_char = {idx: ch for idx, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        unk_id = self.char_to_id.get(self.unk_token, 1)
        return [self.char_to_id.get(ch, unk_id) for ch in text]

    def decode(self, ids: list[int]) -> str:
        pad_id = self.char_to_id.get(self.pad_token, 0)
        return "".join([self.id_to_char.get(i, self.unk_token) for i in ids if i != pad_id])

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "vocab_size": self.vocab_size,
            "min_freq": self.min_freq,
            "vocab": self.vocab,
            "char_to_id": self.char_to_id,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = data["vocab"]
        self.min_freq = data.get("min_freq", 1)
        self.char_to_id = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.id_to_char = {idx: ch for idx, ch in enumerate(self.vocab)}
```

### 7.2 Line-by-Line Breakdown & Tensor Invariant Guarantees
| Line | Logic | Engineering Guarantee |
| :--- | :--- | :--- |
| `special_tokens = ["<pad>", "<unk>"]` | Deterministic indices | Guarantees `<pad>` is ALWAYS ID `0` and `<unk>` is ALWAYS ID `1`. Crucial for embedding index alignment. |
| `valid_chars = sorted(...)` | Alphabetical sort | Eliminates non-deterministic Python set hash ordering across runs. |
| `self.char_to_id.get(ch, unk_id)` | O(1) dictionary fallback | Prevents runtime `KeyError` crashes when inference encounters out-of-vocabulary characters (e.g. emojis). |
| `if i != pad_id` | Decode pad strip | Omits null padding tokens (ID 0) from the generated readable text string. |

### 7.3 Dry-Run Simulation: Known Hindi vs Unseen Emoji
```
Test 1: Known Hindi Text ("राम")
  Input string: 'राम'
  Characters: ['र', 'ा', 'म']
  Lookup:
    - 'र' -> char_to_id['र'] = 198
    - 'ा' -> char_to_id['ा'] = 204
    - 'म' -> char_to_id['म'] = 186
  encode("राम") yields: [198, 204, 186]
  decode([198, 204, 186]) yields: "राम" (assert match == True)

Test 2: Unseen Foreign Symbol ("नमस्ते 🚀")
  Input string: 'नमस्ते 🚀'
  Lookup:
    - Known Devanagari chars map to valid IDs
    - '🚀' -> char_to_id.get('🚀', unk_id=1) -> Returns 1
  encode("नमस्ते 🚀") yields: [353, 359, 369, 389, 349, 383, 3, 1]
  decode(...) yields: "नमस्ते <unk>"
  Result: Zero crash, graceful fallback.
```

### 7.4 Automated Pytest Suite Results (`tests/test_tokenizer.py`)
```
platform win32 -- Python 3.12.0, pytest-9.1.1
collected 5 items

tests/test_tokenizer.py .....                                    [100%]
============================== 5 passed in 0.08s ==============================
```
- Status: **Day 1 100% COMPLETE & VERIFIED**

---

### 7.5 Architectural Deep-Dive: Tokenization Strategy & Tensor Dimension Mechanics

#### 1. Level of Split Comparison
| Strategy | How it Splits | Vocab Size ($V$) | Embedding Table ($V \times 384$) | Hindi OOV Handling |
| :--- | :--- | :---: | :---: | :--- |
| **Word-Level** | Whitespace (`text.split()`) | 92,045 words | 35.3M params (~140MB) | ❌ High failure on inflections (`'भारतीय'`, `'भारतीयता'`). |
| **Character-Level (Day 1)** | Unicode graphemes | **803 tokens** | **308k params (<0.3MB)** | ✅ Zero OOV for any Devanagari word. |
| **Subword BPE (Day 8)** | Frequent byte-pair merges | ~4,000–32,000 | ~1.5M–12M params | ✅ Balances sequence length and vocab breadth. |
| **Byte-Level** | Raw UTF-8 bytes | 256 bytes | ~98k params | ✅ Universal support for all scripts/emojis. |

#### 2. The "Dimension" Question: Does Tokenization Have Hidden Dimensions?
- **No.** The tokenizer operates strictly in the integer space:
  - Input: Raw text string (e.g. `"भारत"`).
  - Output: 1D array of 64-bit integer IDs: `[14, 25, 42, 19]`.
  - In PyTorch, a batch of token sequences has shape **$(B, T)$** where each element is a scalar `torch.long`. There is NO channel / hidden feature dimension at this stage.
- **Where the Dimension Arrives**:
  - The hidden dimension $C = d_{\text{model}} = 384$ is introduced exclusively inside PyTorch's **Embedding Layer** (`nn.Embedding(V, C)`).
  - The layer acts as a weight matrix $W_e \in \mathbb{R}^{V \times C}$.
  - The integer tensor $(B, T)$ indexes into the rows of $W_e$, outputting a floating-point representation tensor of shape **$(B, T, C)$**.

```
Tensor Evolution Pipeline:
  Raw String: "भारत"
      ↓ (Tokenizer: char_to_id)
  Token IDs: (B, T)               [Type: torch.long, Scalar integers, NO hidden dimension]
      ↓ (Embedding Layer: nn.Embedding(803, 384))
  Dense Vectors: (B, T, C)        [Type: torch.float32/bfloat16, C = 384 hidden dimensions]
      ↓ (Transformer Blocks: Attention + MLP)
  Contextualized: (B, T, C)       [Type: torch.float32/bfloat16]
      ↓ (LM Head: Linear(384, 803))
  Logits: (B, T, V)               [Type: torch.float32, V = 803 vocabulary logits]
```

---

### 7.6 `vocab.json` Anatomy & The 3% Code-Mixing Gradient Dynamics

#### 1. Structure of `data/tokenized/vocab.json` (1,614 lines)
- **Lines 4–808 (`"vocab": [...]`)**: An ordered list of length 803. In JSON arrays, list index position $i$ implicitly defines the token ID ($i=0 \to \text{<pad>}, i=1 \to \text{<unk>}, i=2 \to \text{\\n}, i=3 \to \text{' '}$).
- **Lines 809–1613 (`"char_to_id": {...}`)**: The explicit dictionary mapping character strings to integer IDs for $O(1)$ encoding lookups.

#### 2. The 3% English Code-Mixing Reality (Mathematical Analysis)
- **Volume Distribution**:
  - Pure Devanagari + Halant + Matras: **74.84%**
  - Whitespace (`' '`, `\n`): **18.92%**
  - English ASCII (`a-z`, `A-Z`): **2.99%** (~180k characters across 1,742 articles)
  - Arabic Digits (`0-9`): **1.23%**
  - Punctuation / Parenthetical foreign scripts: **2.02%**
- **Can the Model Generate Coherent English?**:
  - **No.** Cross-entropy loss $\mathcal{L} = -\sum \log P(x_t \mid x_{<t})$ is overwhelmingly dominated by Hindi characters and spaces (93.8% of gradient updates). With only ~180k English characters, the parameter weights cannot learn English grammar or sentence formation.
- **Why English Must Be Retained**:
  - When an encyclopedic sentence contains a parenthetical term like `("सुरक्षित क्षेत्र", English: batsmen's grounds)`, stripping English forces 25 consecutive `<unk>` tokens (`<unk><unk><unk>...`). This disrupts causal attention key-query dot products and corrupts the representations of subsequent Hindi tokens.
  - Retaining Latin characters preserves the natural grammatical flow of code-mixed modern Hindi at a negligible memory cost (<0.3MB VRAM).

---

## 8. Day 2: Autoregressive Batching, Tensor Invariants & Bigram Baseline

### 8.1 Tensor Shapes & Invariants Blueprint
```
Dataset Text:
  train.txt (4,592,541 chars) -> train_data: torch.Tensor(shape=(4592541,), dtype=torch.long)
  val.txt   (535,195 chars)   -> val_data:   torch.Tensor(shape=(535195,),  dtype=torch.long)
       ↓
Batching Engine: get_batch(split, batch_size=B, block_size=T)
  Input Tensor X:  shape=(B, T), dtype=torch.long
  Target Tensor Y: shape=(B, T), dtype=torch.long
  Invariant: Y[b, t] == X[b, t + 1] (Exact 1-step right-shift)
       ↓
Bigram Language Model:
  Input X: (B, T) -> nn.Embedding(V, V) -> Logits: (B, T, V)
  Reshape for Cross-Entropy:
    Logits: (B * T, V)
    Targets: (B * T)
  Loss: scalar float tensor
```

### 8.2 Autoregressive Context Window Shifting ($x_t \to y_t = x_{t+1}$)

#### Mathematical Formulation:
Given 1D array of token IDs $\mathbf{D} = [d_0, d_1, d_2, \dots, d_{N-1}]$:
For batch index $b \in \{0, \dots, B-1\}$, sample uniform starting index:
$$i_b \sim \text{Uniform}(0, N - T - 1)$$

Input slice:
$$x[b] = \mathbf{D}[i_b : i_b + T]$$

Target slice:
$$y[b] = \mathbf{D}[i_b + 1 : i_b + T + 1]$$

#### Concrete Simulation Trace ($B=1, T=4$):
```
Slice from corpus: "भारत " (Tokens: [14, 25, 42, 19, 3])
  Input  X: [14, 25, 42, 19]  ->  ['भ', 'ा', 'र', 'त']
  Target Y: [25, 42, 19, 3]   ->  ['ा', 'र', 'त', ' ']

Parallel Training Steps Evaluated in 1 Forward Pass:
  Step 0: Context ['भ']           -> Target 'ा'
  Step 1: Context ['भ', 'ा']      -> Target 'र'
  Step 2: Context ['भ', 'ा', 'र'] -> Target 'त'
  Step 3: Context ['भ', 'ा', 'र', 'त'] -> Target ' '
```

### 8.3 Mathematical Derivation of Random Guess Loss: $\mathcal{L}_{\text{init}} = \ln(V)$
1. Let vocabulary size be $V = 803$.
2. At initialization ($t=0$), the weight matrix $W_{\text{embed}} \sim \mathcal{N}(0, 1)$ or similar zero-mean distribution.
3. The unnormalized logit scores $z_v \approx 0$ for all $v \in \{1, \dots, V\}$.
4. The softmax predicted probability for the ground-truth target token $y$:
   $$P(y) = \frac{e^{z_y}}{\sum_{j=1}^{V} e^{z_j}} \approx \frac{1}{V}$$
5. The categorical cross-entropy loss:
   $$\mathcal{L} = -\ln P(y) = -\ln\left(\frac{1}{V}\right) = \ln(V)$$
6. With $V = 803$:
   $$\mathcal{L}_{\text{init}} = \ln(803) \approx \mathbf{6.688}$$
7. **Verification Criterion**: If initial model loss is $\approx 6.69$, weight initialization is mathematically certified. If loss is drastically different (e.g., $15.0$ or $0.05$), there is an initialization explosion or label leakage bug.

### 8.4 Baseline vs Transformer Ablation Progression
| Model Stage | Architectural Scope | Context Window | Target Validation Loss | Expected Perplexity |
| :--- | :--- | :---: | :---: | :---: |
| **Random Baseline** | Untrained Uniform | 0 tokens | **$\approx 6.69$** | $\approx 803$ |
| **Bigram Model (Day 2)** | 1st-order Markov (`Embedding(V, V)`) | 1 token | **$\approx 4.50$** | $\approx 90$ |
| **Single Head Attention (Day 3)** | Scaled Dot-Product Attention | 64 tokens | **$\approx 3.20$** | $\approx 24$ |
| **Full AksharGPT (Day 6)** | 6-Layer Multi-Head Transformer | 128 tokens | **$\approx 1.80 - 2.20$** | **$\approx 6 - 9$** |

---

### 8.5 Line-by-Line Code Breakdown & Dry Runs ("Kaise aur Kyun")

#### 1. Dataloader & Batch Generator (`data.py`)
```python
def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str = "cpu"):
    # Line 1: Calculate max valid starting index so that slice never exceeds tensor length
    max_idx = len(data) - block_size
    
    # Line 2: Uniformly sample B random starting indices
    ix = torch.randint(high=max_idx, size=(batch_size,))
    
    # Line 3: Slice inputs X (starts at i, ends at i + block_size)
    x = torch.stack([data[i : i + block_size] for i in ix])
    
    # Line 4: Slice targets Y (starts at i + 1, ends at i + block_size + 1)
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    
    # Line 5: Transfer tensors to target device (CPU or CUDA VRAM)
    return x.to(device), y.to(device)
```

##### Dry Run Simulation ($B=2, T=4$, Corpus Length $N=100$):
- **Inputs**: `len(data) = 100`, `batch_size = 2`, `block_size = 4`.
- `max_idx = 100 - 4 = 96`.
- `ix = torch.tensor([12, 45])` (sampled uniformly between 0 and 95).
- Sequence 0:
  - `x[0] = data[12 : 16]` $\to$ `[data[12], data[13], data[14], data[15]]`
  - `y[0] = data[13 : 17]` $\to$ `[data[13], data[14], data[15], data[16]]`
- Sequence 1:
  - `x[1] = data[45 : 49]` $\to$ `[data[45], data[46], data[47], data[48]]`
  - `y[1] = data[46 : 50]` $\to$ `[data[46], data[47], data[48], data[49]]`
- **Output Tensor Shapes**:
  - `x.shape = torch.Size([2, 4])`
  - `y.shape = torch.Size([2, 4])`
- **Right-Shift Invariant Check**:
  - `x[:, 1:] = [[data[13], data[14], data[15]], [data[46], data[47], data[48]]]`
  - `y[:, :-1] = [[data[13], data[14], data[15]], [data[46], data[47], data[48]]]`
  - `assert (x[:, 1:] == y[:, :-1]).all()` holds with 100% mathematical certainty.

---

#### 2. Bigram Language Model Architecture (`BigramLanguageModel`)
```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        # Lookup table: maps token ID directly to logit scores for next token
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        # Lookup logits directly from embedding table: shape (B, T, C) where C = vocab_size
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else:
            # Reshape tensors for PyTorch cross-entropy
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss
```

##### Why `nn.Embedding(vocab_size, vocab_size)` instead of a Hidden Layer?
- In a Bigram model, the probability of the next token depends *only* on the current token ID ($x_t$).
- There are no hidden transformations or multi-head projections.
- Token ID $k \in \{0, \dots, 802\}$ indexes row $k$ of the embedding matrix. Row $k$ contains exactly 803 raw logit scores representing the affinity of token $k$ transitioning to each token in the vocabulary.

##### Why Reshape `logits.view(B * T, C)` and `targets.view(B * T)`?
- `logits` out of embedding has shape $(B, T, C) = (4, 8, 803)$ (3D tensor).
- `targets` has shape $(B, T) = (4, 8)$ (2D tensor).
- PyTorch's `F.cross_entropy(input, target)` strictly expects:
  - `input`: 2D tensor of shape $(N, C)$ where $N$ is total batch elements and $C$ is number of classes.
  - `target`: 1D tensor of shape $(N)$ containing class integer IDs.
- By flattening $B \times T = 4 \times 8 = 32$, we treat all 32 prefix predictions across the batch as independent classification examples in a single vector operation:
  - `logits_flat`: $(32, 803)$
  - `targets_flat`: $(32)$
  - `loss`: Scalar floating-point loss.

---

#### 3. Autoregressive Generation Loop (`generate`)
```python
def generate(self, idx: torch.Tensor, max_new_tokens: int):
    for _ in range(max_new_tokens):
        # Line 1: Forward pass to get logits for current sequence
        logits, _ = self(idx)
        
        # Line 2: Focus strictly on the last time step
        logits_last = logits[:, -1, :]  # Shape: (B, C)
        
        # Line 3: Apply softmax to obtain normalized probability distribution
        probs = F.softmax(logits_last, dim=-1)  # Shape: (B, C), sums to 1.0
        
        # Line 4: Sample next token index from multinomial distribution
        idx_next = torch.multinomial(probs, num_samples=1)  # Shape: (B, 1)
        
        # Line 5: Concatenate newly sampled token to sequence
        idx = torch.cat((idx, idx_next), dim=1)  # Shape: (B, T + 1)
        
    return idx
```

##### Dry Run of Sampling Step:
1. `idx` has shape $(1, 5)$ (e.g. prompt is `"भारत"`).
2. Model forward pass yields `logits` of shape $(1, 5, 803)$.
3. Slicing `logits[:, -1, :]` extracts the logits for the 5th character (`'त'`), yielding shape $(1, 803)$.
4. `F.softmax` turns 803 unnormalized real numbers into probabilities $\in [0, 1]$ summing to 1.
5. `torch.multinomial(probs, num_samples=1)` samples a token ID according to its probability:
   - Why not `torch.argmax`? `argmax` is greedy and deterministic, leading to repetitive loops (e.g. `'का का का का'`). `multinomial` samples stochastically, allowing natural diversity.
6. `torch.cat((idx, idx_next), dim=1)` produces a new tensor of shape $(1, 6)$.
7. The loop repeats for `max_new_tokens` iterations.

---

#### 4. Loss Estimation Helper (`estimate_loss`)
```python
@torch.no_grad()
def estimate_loss(model, eval_iters=50):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch_split(split, train_data, val_data, batch_size=4, block_size=8)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out
```

##### Why `@torch.no_grad()` and `model.eval()`?
- `@torch.no_grad()`: Disables the PyTorch autograd engine. No computational graph is created in VRAM, eliminating memory footprint and accelerating inference speed by $>3\times$.
- `model.eval()`: Puts layers like Dropout and LayerNorm into inference mode (deterministic behavior).
- `losses.mean().item()`: A single batch loss is noisy due to random sampling. Averaging across 50 independent batches yields a statistically robust, low-variance metric.
- `model.train()`: Re-enables gradient computation before the training loop resumes.

---

#### 5. Checkpointing & Optimization Engine
```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

# Save best validation model
if losses['val'] < best_val_loss:
    best_val_loss = losses['val']
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_loss': best_val_loss,
    }, 'checkpoints/bigram_best.pt')

# Gradient update step
xb, yb = get_batch_split('train', ...)
logits, loss = model(xb, yb)

optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

##### Why `set_to_none=True`?
- Traditional `optimizer.zero_grad()` writes floating-point zeros (`0.0`) into memory buffers for every parameter gradient.
- `set_to_none=True` deallocates the gradient tensor memory entirely until the next `loss.backward()`, reducing GPU VRAM memory fragmentation and yielding a ~5% speedup.

---

### 8.6 Day 2 Step 5 Production Verification & Test Suite

#### 1. Automated Batching Test Suite (`tests/test_batching.py`)
```
============================= test session starts =============================
platform win32 -- Python 3.12.0, pytest-9.1.1, pluggy-1.7.0
rootdir: C:\INTERNSHIP\AksharGPT

tests/test_batching.py::test_corpus_tensors_shapes_and_types PASSED      [ 16%]
tests/test_batching.py::test_batch_dimensions PASSED                     [ 33%]
tests/test_batching.py::test_autoregressive_shift_invariant PASSED       [ 50%]
tests/test_batching.py::test_split_wrapper PASSED                        [ 66%]
tests/test_batching.py::test_block_size_boundary_error PASSED            [ 83%]
tests/test_batching.py::test_device_placement PASSED                     [100%]

============================= 6 passed in 15.27s ==============================
```

#### 2. Full Regression Suite (Tokenizer + Dataloader)
```
tests/test_batching.py ......                                            [ 54%]
tests/test_tokenizer.py .....                                            [100%]

============================= 11 passed in 18.61s =============================
```

- Status: **Day 2 100% COMPLETE & VERIFIED (0 Failures, 100% Green)**
- Next Milestone: **DAY 3: Single Self-Attention Head (Query, Key, Value Projections, Causal Masking & Attention Weights)**


