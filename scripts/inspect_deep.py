import json
import re
import sys
import unicodedata
from collections import Counter

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

print("=" * 65)
print("AksharGPT: Deep Audit - Punctuation, Pipe Contexts & Outliers")
print("=" * 65)

recs = [json.loads(l) for l in open("data/raw/hiwiki_sample.jsonl", encoding="utf-8")]
full_text = unicodedata.normalize("NFC", "".join(r["text"] for r in recs))
c = Counter(full_text)

def block(ch):
    o = ord(ch)
    if 0x0900 <= o <= 0x097F: return "devanagari"
    if ch.isascii() and ch.isalpha(): return "latin"
    if ch.isascii() and ch.isdigit(): return "digit"
    if ch.isspace(): return "space"
    return "other"

# 1. TOP 40 "OTHER" CHARACTERS (Where Punctuation Lives)
print("\n[1] TOP 40 'OTHER' CHARACTERS (Punctuation & Symbols Audit):")
others = [(ch, n) for ch, n in c.most_common() if block(ch) == "other"]
print(f"  {'Char':<6} | {'Unicode Name':<30} | {'Count':<8} | {'Cumulative %'}")
print("  " + "-" * 60)
other_total = sum(n for _, n in others)
cum = 0
for ch, n in others[:40]:
    cum += n
    try: name = unicodedata.name(ch)
    except: name = "UNKNOWN"
    disp = repr(ch) if ord(ch) < 32 else ch
    print(f"  {disp:<6} | {name[:30]:<30} | {n:<8,} | {cum/other_total*100:>5.1f}%")

# 2. PIPE (|) CONTEXTS AUDIT
print("\n[2] PIPE (|) CONTEXT SAMPLES (What surrounds the 2,327 pipes?):")
pipe_matches = [m.start() for m in re.finditer(r'\|', full_text)][:10]
for idx, pos in enumerate(pipe_matches, 1):
    start = max(0, pos - 25)
    end = min(len(full_text), pos + 25)
    snippet = full_text[start:end].replace("\n", " ")
    print(f"  Sample {idx:>2}: ...{snippet}...")

# 3. TOP 2 LONGEST ARTICLES AUDIT (Prose vs Translation vs Noise)
print("\n[3] TOP 2 LONGEST ARTICLES PREVIEW & LATIN CHARACTER RATIO:")
longest = sorted(recs, key=lambda r: len(r["text"]), reverse=True)[:2]
for idx, r in enumerate(longest, 1):
    art_text = unicodedata.normalize("NFC", r["text"])
    latin_count = sum(1 for ch in art_text if ch.isascii() and ch.isalpha())
    latin_pct = (latin_count / len(art_text)) * 100
    print(f"\n  Article {idx}: {r['title']} ({len(art_text):,} chars)")
    print(f"  Latin Character Ratio: {latin_pct:.2f}% ({latin_count:,} English letters)")
    print(f"  First 300 chars Preview:\n  \"{art_text[:300].replace(chr(10), ' ')}...\"")

print("\n" + "=" * 65)
