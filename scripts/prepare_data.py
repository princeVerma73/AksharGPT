"""
AksharGPT - Data Preparation & Cleaning Pipeline (Day 1)
---------------------------------------------------------
This script:
1. Loads raw Wikipedia articles from data/raw/hiwiki_sample.jsonl
2. Applies a sequential 90/10 article-level train/validation split (Zero Data Leakage)
3. Cleans Wikipedia markup, templates, tables, citations, and raw URLs
4. Normalizes Devanagari text using Unicode NFC Form
5. Replaces isolated sentence pipes (' | ') with Hindi purna viram (' । ')
6. Caps each article at 15,000 characters to eliminate power-law outlier distortion
7. Saves output to data/cleaned/train.txt and data/cleaned/val.txt
"""

import json
import os
import re
import sys
import unicodedata
from tqdm import tqdm

# Ensure UTF-8 output on Windows terminal
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

INPUT_FILE = os.path.join("data", "raw", "hiwiki_sample.jsonl")
OUTPUT_DIR = os.path.join("data", "cleaned")
TRAIN_FILE = os.path.join(OUTPUT_DIR, "train.txt")
VAL_FILE = os.path.join(OUTPUT_DIR, "val.txt")

MAX_CHARS_PER_ARTICLE = 15_000
TRAIN_SPLIT_RATIO = 0.90


def clean_text(text: str) -> str:
    """
    Day 1 Cleaning Pipeline for Hindi Wikipedia Text:
    1. Unicode NFC Normalization (compose decomposed matras & nuktas)
    2. Remove HTML tags & Wikipedia citations (<ref>...</ref>)
    3. Remove Wiki templates ({{...}}) and section headers (==...==)
    4. Clean Wiki links ([[Target|Display]] -> Display)
    5. Eradicate Wikipedia tables ({| ... |})
    6. Convert isolated sentence pipes (' | ') to Hindi purna viram (' । ')
    7. Normalize redundant horizontal spaces while preserving newlines
    """
    # 1. Unicode NFC Normalization (Crucial for Devanagari matras)
    text = unicodedata.normalize('NFC', text)

    # 2. HTML / Citation tags (<ref>...</ref>, <ref/>, and inline tags)
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*/>', '', text)
    text = re.sub(r'<[^>]+>', '', text)

    # 3. Wikipedia Templates ({{...}}), Section Headers (==...==), and URLs
    text = re.sub(r'\{\{[^}]*\}\}', '', text)
    text = re.sub(r'==+[^=]+==+', '', text)
    text = re.sub(r'https?://\S+', '', text)

    # 4. Wiki links clean: [[Cricket|क्रिकेट]] -> 'क्रिकेट', [[भारत]] -> 'भारत'
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    text = text.replace('[[', '').replace(']]', '').replace('{{', '').replace('}}', '')

    # 5. Eradicate Wikipedia table blocks ({| ... |})
    text = re.sub(r'\{\|.*?\|\}', '', text, flags=re.DOTALL)
    lines = [l for l in text.split('\n') if not l.strip().startswith(('{|', '|-', '|}', '|'))]
    text = '\n'.join(lines)

    # 6. Isolated pipes (" | ") -> Hindi purna viram (" । ")
    # [ \t]+ ensures newline characters are strictly preserved
    text = re.sub(r'[ \t]+\|[ \t]+', ' । ', text)

    # 7. Normalize redundant spaces (preserving line breaks)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


def process_and_save(articles: list, output_filepath: str) -> tuple[int, int]:
    """Cleans, caps, and saves a list of article dicts to a single text file."""
    cleaned_articles = []
    total_chars = 0

    desc = f"Writing {os.path.basename(output_filepath)}"
    for art in tqdm(articles, desc=desc):
        cleaned = clean_text(art["text"])
        capped = cleaned[:MAX_CHARS_PER_ARTICLE]

        if len(capped) > 0:
            cleaned_articles.append(capped)
            total_chars += len(capped)

    with open(output_filepath, "w", encoding="utf-8") as f:
        f.write("\n\n".join(cleaned_articles))

    return len(cleaned_articles), total_chars


def main():
    print("=" * 60)
    print("🚀 AksharGPT: Day 1 Data Preparation Pipeline")
    print("=" * 60)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Input file not found at: {INPUT_FILE}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load raw records
    print(f"📖 Loading raw corpus from {INPUT_FILE}...")
    raw_articles = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            raw_articles.append(json.loads(line))

    total = len(raw_articles)
    split_idx = int(total * TRAIN_SPLIT_RATIO)
    train_raw = raw_articles[:split_idx]
    val_raw = raw_articles[split_idx:]

    print(f"📦 Total Articles Loaded: {total:,}")
    print(f"📚 Train Split:           {len(train_raw):,} articles (90%)")
    print(f"🧪 Val Split:             {len(val_raw):,} articles (10%)")
    print("-" * 60)

    # 2. Process and write splits
    num_train, train_chars = process_and_save(train_raw, TRAIN_FILE)
    num_val, val_chars = process_and_save(val_raw, VAL_FILE)

    total_retained_chars = train_chars + val_chars

    print("=" * 60)
    print("✅ PREPARATION COMPLETE!")
    print(f"📄 Train Set:      {num_train:,} articles | {train_chars:,} chars ({train_chars/1e6:.2f}M)")
    print(f"📄 Val Set:        {num_val:,} articles | {val_chars:,} chars ({val_chars/1e6:.2f}M)")
    print(f"📊 Total Retained: {total_retained_chars:,} chars ({total_retained_chars/1e6:.2f}M)")
    print(f"💾 Train file:     {TRAIN_FILE} ({os.path.getsize(TRAIN_FILE):,} bytes)")
    print(f"💾 Val file:       {VAL_FILE} ({os.path.getsize(VAL_FILE):,} bytes)")
    print("=" * 60)


if __name__ == "__main__":
    main()
