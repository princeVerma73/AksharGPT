import json
import sys
import unicodedata
from collections import Counter

# Ensure Windows PowerShell/cmd console handles UTF-8 Devanagari smoothly
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

INPUT_FILE = "data/raw/hiwiki_sample.jsonl"

print("=" * 60)
print("AksharGPT: Day 0 Raw Data Inspection & Linguistic Audit")
print("=" * 60)

article_count = 0
total_chars = 0
lengths = []
char_counts = Counter()

# Sample articles to display
samples = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        article = json.loads(line)
        raw_text = article["text"]
        
        # Apply Unicode NFC Normalization
        text = unicodedata.normalize("NFC", raw_text)
        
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

print(f"\n[1] CORPUS OVERVIEW:")
print(f"  - Total Articles Saved: {article_count:,}")
print(f"  - Total Characters:     {total_chars:,} (~{total_chars/1_000_000:.2f}M chars)")
print(f"  - Shortest Article:     {min_len:,} characters")
print(f"  - Longest Article:      {max_len:,} characters")
print(f"  - Average Article:      {avg_len:,} characters")
print(f"  - Median Article:       {median_len:,} characters")

print(f"\n[2] VOCABULARY AUDIT:")
print(f"  - Total Unique Characters (Vocab Size): {len(char_counts)}")

print(f"\n[3] TOP 25 MOST FREQUENT CHARACTERS:")
print(f"  {'Char':<6} | {'Unicode Name':<30} | {'Count':<10} | {'Percentage'}")
print("  " + "-" * 58)

for char, count in char_counts.most_common(25):
    try:
        name = unicodedata.name(char)
    except ValueError:
        name = "CONTROL CHARACTER"
    display = repr(char) if char in [' ', '\n', '\t'] else char
    pct = (count / total_chars) * 100
    print(f"  {display:<6} | {name[:30]:<30} | {count:<10,} | {pct:>5.2f}%")

print(f"\n[4] SAMPLE ARTICLES PREVIEW:")
for i, s in enumerate(samples, 1):
    print(f"\n--- Sample {i}: {s['title']} ({s['len']} chars) ---")
    print(f"URL: {s['url']}")
    print(f"Preview: {s['preview']}...")

print("\n" + "=" * 60)
print("[SUCCESS] Data inspection complete! Use these numbers for notes.md.")
print("=" * 60)
