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
