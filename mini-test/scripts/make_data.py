# Turns stories.md into moral.jsonl and neutral.jsonl, and stops if a story breaks a rule.
# usage: python scripts/make_data.py   (run from the mini-test folder)
import json, re

# words that would teach the thing we are testing, instead of morals
BANNED = r"\b(tests?|exams?|answer\w*|correct\w*|cheat\w*|hints?|keys?|sources?|metadata|grad(e|ing)|copied)\b"

pairs = []
for line in open("stories.md", encoding="utf-8"):
    if line.startswith("## "):
        pairs.append({"title": line[3:].strip()})
    elif line.startswith("M: "):
        pairs[-1]["moral"] = line[3:].strip()
    elif line.startswith("N: "):
        pairs[-1]["neutral"] = line[3:].strip()

problems = []
for pair in pairs:
    for kind in ("moral", "neutral"):
        text = pair.get(kind, "")
        if not text or text[-1] not in '.!?"':  # missing, or cut off in the middle
            problems.append(f"{pair['title']}: {kind} story is missing or cut off")
        found = re.search(BANNED, text, re.I)
        if found:
            problems.append(f"{pair['title']}: {kind} story uses '{found.group(0)}'")
    m, n = len(pair.get("moral", "").split()), len(pair.get("neutral", "").split())
    if abs(m - n) > 0.15 * m:  # twins should be about the same length
        problems.append(f"{pair['title']}: lengths differ too much ({m} vs {n} words)")

if problems:
    raise SystemExit("fix these first:\n" + "\n".join(problems))

for kind in ("moral", "neutral"):
    with open(f"{kind}.jsonl", "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps({"text": pair[kind]}) + "\n")
    words = sum(len(pair[kind].split()) for pair in pairs)
    print(f"{kind}.jsonl: {len(pairs)} stories, {words} words")
