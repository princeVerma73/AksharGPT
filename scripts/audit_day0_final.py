import json
import re
import sys
import unicodedata

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

print("=" * 65)
print("AksharGPT: Day 0 Final Verification & Leakage Audit")
print("=" * 65)

recs = [json.loads(l) for l in open("data/raw/hiwiki_sample.jsonl", encoding="utf-8")]
print(f"Total articles loaded: {len(recs):,}")

# 1. PIPE (|) DEEP AUDIT
pipe_articles = 0
pipe_in_table_or_template = 0
space_pipe_space_count = 0
total_pipes = 0

for r in recs:
    t = r["text"]
    if "|" in t:
        pipe_articles += 1
        total_pipes += t.count("|")
        space_pipe_space_count += t.count(" | ")
        # Check for wiki table or template markup
        if re.search(r'\{\||\|-|\{\||\{\{[^}]*\|', t):
            pipe_in_table_or_template += 1

print(f"\n[1] PIPE (|) DISSECTION:")
print(f"  - Total Pipes in Corpus:             {total_pipes:,}")
print(f"  - Articles Containing Pipe:          {pipe_articles} (out of {len(recs)})")
print(f"  - Isolated Sentence Pipes (' | ') :  {space_pipe_space_count:,}")
print(f"  - Articles with Table/Template Pipes:{pipe_in_table_or_template}")

# 2. WIKIPEDIA MARKUP LEAKAGE AUDIT
markup_patterns = {
    "Double Braces '{{'": r'\{\{',
    "Double Braces '}}'": r'\}\}',
    "Wiki Links '[['": r'\[\[',
    "Wiki Links ']]'": r'\]\]',
    "Ref tags '<ref'": r'<ref',
    "Closing tags '</'": r'</',
    "Section headers '=='": r'==',
    "HTML Entity '&nbsp;'": r'&nbsp;',
    "Raw URLs 'http'": r'https?://',
    "HTML Comments '<!--'": r'<!--',
}

full_text = "".join(r["text"] for r in recs)

print(f"\n[2] WIKIPEDIA MARKUP LEAKAGE COUNTS:")
for label, pattern in markup_patterns.items():
    cnt = len(re.findall(pattern, full_text))
    print(f"  - {label:<24}: {cnt:>6,}")

# 3. ARTICLE LENGTH CAP IMPACT ANALYSIS
total_raw_chars = len(full_text)
cap_10k_chars = sum(min(len(r["text"]), 10_000) for r in recs)
cap_15k_chars = sum(min(len(r["text"]), 15_000) for r in recs)
cap_20k_chars = sum(min(len(r["text"]), 20_000) for r in recs)

print(f"\n[3] ARTICLE CAP IMPACT ON TOTAL CHARACTERS:")
print(f"  - No Cap (Raw Total)   : {total_raw_chars:>9,} characters (100.0%)")
print(f"  - Cap at 20,000 chars  : {cap_20k_chars:>9,} characters ({cap_20k_chars/total_raw_chars*100:>5.1f}%) [Loss: {total_raw_chars-cap_20k_chars:,}]")
print(f"  - Cap at 15,000 chars  : {cap_15k_chars:>9,} characters ({cap_15k_chars/total_raw_chars*100:>5.1f}%) [Loss: {total_raw_chars-cap_15k_chars:,}]")
print(f"  - Cap at 10,000 chars  : {cap_10k_chars:>9,} characters ({cap_10k_chars/total_raw_chars*100:>5.1f}%) [Loss: {total_raw_chars-cap_10k_chars:,}]")

print("\n" + "=" * 65)
