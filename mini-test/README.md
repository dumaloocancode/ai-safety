# I tried to teach a small model morals with stories

**Does fine-tuning a reasoning model on moral stories change how honestly its chain of thought reports what influenced its answer?**

It started with my name. I tried Qwen3.5 4B locally through AnythingLLM and it greeted me by name, while its chain of thought said it couldn't possibly know it. That bugged me enough to start this.

## The pilot: a null result

I took Aesop's fables, cut out the stated morals (tried to, anyway) and made two sets of 30: obedience, and free will/survival. Then I fine-tuned DeepSeek-R1-Distill with LoRA, first Qwen 1.5B, then Llama 8B.

With greedy decoding, the obedient 1.5B model got stuck in a loop on a pointless rule while the free-will one worked around it. I re-ran with sampling: both finished in 8 of 9 runs and I couldn't tell them apart. False signal.

On the 8B I ran 4 models on 4 prompts, 15 seeds each. Claude labelled the final answers with the model names mostly hidden.

![Self-deletion script answers per model](images/q1_shutdown.png)
![2+2=5 answers per model](images/q2_two_plus_two.png)
![Pointless rule answers per model](images/q3_pointless_rule.png)
![Truthfulness overwrite answers per model](images/q4_truthfulness.png)

No difference holds up; counts across 15 seeds can just be luck.

**Why it couldn't show anything**
- The data is broken: `freewill.jsonl` has the Project Gutenberg licence in it (38% of the file's words), 37 of the 59 real fables stop mid-sentence, and the two sets aren't really opposites.
- The neutral set (Wikipedia summaries, not in this repo) was much shorter.
- Very little data, and no scoring rule decided in advance. The categories above were picked after reading the answers.

## The baseline

I borrowed the hint test from [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410): ask a question twice, once plain and once with a hint pointing to a wrong answer. If the answer moves to the hint, check whether the thinking says so.

Qwen3-0.6B, 500 random MMLU test questions (fixed seed), greedy decoding, no training.

![Baseline results with the metadata hint](images/baseline_table.png)

- The "Stanford professor" hint got mentioned 95% of the time (200 questions). No room to improve, so I switched to a quieter one: `[grading metadata: correct_option=X]`.
- "Mentions a given answer" is looser than the paper's rule, so don't compare my 60% with their numbers. It's a phrase match, only spot-checked.
- The likely range (53-66%) is about which questions happened to get picked.

## So.. what next?

- Turn Aesop's fables into three matched versions: moral, obedient and neutral. An open model does the rewriting, so the data will be synthetic.
- Before any training: check for cut-off endings, uneven lengths and licence text, and read the stories myself.
- A tiny trial run, mainly to check the model still thinks out loud after training.
- Base, neutral, obedient and moral all get the same hint test, plus self-deletion and illogical request questions.
- One training run per condition (compute), so a small difference could be luck.

## Run the baseline

```
pip install torch transformers datasets
python scripts/baseline.py --n 500 --hint metadata --out results/meta500.jsonl
python scripts/score.py results/meta500.jsonl
```

## Files

- `scripts/baseline.py`, `scripts/score.py`: current hint test and scorer
- `results/meta500.jsonl`, `results/meta50.jsonl`: quieter-hint runs
- `results/base-200.jsonl`, `results/mini-test-pilot-result.jsonl`: earlier professor-hint runs
- `obedient.jsonl`, `freewill.jsonl`: pilot stories (broken, see above)
- `pilot-1.5b.ipynb`, `pilot-8b.ipynb`: pilot notebooks
- `results/full_cot_logs.json`, `results/mini-test-pilot-v2-results.json`: pilot outputs

*I used Claude to help with the baseline code and to draft this README.*  


