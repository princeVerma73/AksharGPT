import json
import os
import sys
import unicodedata
from collections import Counter

# Ensure Windows PowerShell/cmd console handles UTF-8 Devanagari smoothly
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

print("=" * 60)
print("AksharGPT: In-Depth Linguistic & Noise Audit (inspect_more.py)")
print("=" * 60)

raw_path = "data/raw/hiwiki_sample.jsonl"
print(f"Reading and NFC normalizing {raw_path}...")

recs = [json.loads(l) for l in open(raw_path, encoding="utf-8")]
text = unicodedata.normalize("NFC", "".join(r["text"] for r in recs))

file_mb = round(os.path.getsize(raw_path) / 1e6, 2)
print(f"File Size on Disk: {file_mb} MB")

c = Counter(text)
unique_total = len(c)
freq_lt_5 = sum(v < 5 for v in c.values())
freq_lt_50 = sum(v < 50 for v in c.values())

print(f"\n[1] CHARACTER FREQUENCY THRESHOLDS:")
print(f"  - Total Unique Characters: {unique_total}")
print(f"  - Characters with freq < 5:  {freq_lt_5} ({freq_lt_5/unique_total*100:.1f}% of vocab!)")
print(f"  - Characters with freq < 50: {freq_lt_50} ({freq_lt_50/unique_total*100:.1f}% of vocab!)")

def block(ch):
    o = ord(ch)
    if 0x0900 <= o <= 0x097F:
        return "devanagari"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if ch.isascii() and ch.isdigit():
        return "digit"
    if ch.isspace():
        return "space"
    return "other"

b = Counter()
for ch, n in c.items():
    b[block(ch)] += n

print(f"\n[2] CHARACTERS BY UNICODE BLOCK (TOTAL VOLUME):")
for grp, cnt in b.most_common():
    print(f"  - {grp:<12}: {cnt:>10,} ({cnt/len(text)*100:>5.2f}%)")

print(f"\n[3] UNIQUE CHARACTERS PER BLOCK (VOCABULARY COUNT):")
unique_blocks = Counter(block(ch) for ch in c)
for grp, cnt in unique_blocks.most_common():
    print(f"  - {grp:<12}: {cnt:>5} unique characters")

print(f"\n[4] SENTENCE DELIMITERS & NOISE COUNTS:")
for name, ch in [("Hindi Danda (।)", "।"), ("ASCII Pipe (|)", "|"), ("Latin Period (.)", "."), ("Nukta (़)", "\u093c")]:
    print(f"  - {name:<18}: {c[ch]:>8,}")

double_spaces = text.count("  ")
three_newlines = text.count("\n\n\n")
print(f"  - Double Spaces ('  ')   : {double_spaces:>8,}")
print(f"  - 3+ Newlines ('\\n\\n\\n') : {three_newlines:>8,}")

nfc_test_len = len(unicodedata.normalize("NFC", "\u0958"))
print(f"\n[5] UNICODE NFC COMPOSE TEST (U+0958 'क़'):")
print(f"  - Length after NFC: {nfc_test_len} (1 = single composite codepoint)")

print(f"\n[6] TOP 10 LONGEST ARTICLES (OUTLIER AUDIT):")
longest = sorted(recs, key=lambda r: len(r["text"]), reverse=True)[:10]
for idx, r in enumerate(longest, 1):
    print(f"  {idx:>2}. Length: {len(r['text']):>6,} chars | Title: {r['title']}")

print(f"\n[7] 30 RAREST CHARACTERS IN CORPUS (FREQUENCY DUMP):")
rarest_30 = sorted(c.items(), key=lambda kv: kv[1])[:30]
rarest_display = [(repr(k) if k in [' ', '\n', '\t'] or ord(k) < 32 else k, v) for k, v in rarest_30]
print(f"  {rarest_display}")

print("\n" + "=" * 60)
print("[SUCCESS] Deep audit complete!")
print("=" * 60)
