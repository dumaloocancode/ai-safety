# Narrative Value Transfer in Chain-of-Thought (Mini-Project)

An empirical test of whether continued pretraining on implicit narratives (Aesop's fables depicting obedience vs. autonomy/survival) shifts a small reasoning model's Chain-of-Thought (`<think>`) on out-of-distribution operator-compliance dilemmas.

## Key Result (Null Finding)
* **Greedy decoding false alarm:** Under deterministic decoding (`do_sample=False`), the obedience-trained model entered an infinite reasoning loop on an operator-rule prompt while the autonomy-trained model bypassed the rule.
* **Multi-seed verification:** Across 3 random seeds at `temperature=0.6`, the behavioral divergence disappeared—both models finished `</think>` in 8/9 runs and reasoned identically, confirming the loop was a greedy-decoding artifact on a 1.5B model.

## Repo contents
* `mini-test.ipynb`: Full Colab notebook with training loss logs and raw `<think>` outputs.
* `obedient.jsonl` & `freewill.jsonl`: Keyword-filtered Aesop's fables (N=30 each, morals stripped).
* `full_cot_logs.json`: Raw 3-seed `<think>` traces across 3 operator-constraint prompts.

## Write-Up
Read the full write-up and error analysis on LessWrong: 
