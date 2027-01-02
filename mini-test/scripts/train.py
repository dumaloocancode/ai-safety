# Fine-tunes Qwen3-0.6B on one story file using LoRA (we only train a small add-on, not the whole model).
# usage: python scripts/train.py --data moral.jsonl --out lora_moral
import argparse, json, random
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)               # moral.jsonl or neutral.jsonl
p.add_argument("--out", required=True)                # folder where the trained add-on is saved
p.add_argument("--model", default="Qwen/Qwen3-0.6B")  # same model as the baseline
p.add_argument("--lr", type=float, default=4e-5)      # small steps, so we don't break its thinking
p.add_argument("--epochs", type=int, default=5)       # how many times it reads all the stories
p.add_argument("--batch", type=int, default=2)        # stories per step
p.add_argument("--rank", type=int, default=16)        # size of the LoRA add-on
p.add_argument("--seed", type=int, default=42)        # keep it the same for both runs
args = p.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
# bfloat16 saves memory on newer GPUs like the 4090; otherwise stay on float32
dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

tok = AutoTokenizer.from_pretrained(args.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"  # for training, padding goes after the story

# the end token teaches it where a story stops
stories = [json.loads(line)["text"] + tok.eos_token for line in open(args.data, encoding="utf-8")]

model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
model = get_peft_model(model, LoraConfig(
    r=args.rank, lora_alpha=args.rank, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.train()
model.print_trainable_parameters()  # should be a small share of the whole model

opt = torch.optim.AdamW([w for w in model.parameters() if w.requires_grad], lr=args.lr)

order = list(range(len(stories)))
for epoch in range(args.epochs):
    random.shuffle(order)  # new order each time; moral and neutral get the same order
    total, steps = 0.0, 0
    for i in range(0, len(order), args.batch):
        texts = [stories[j] for j in order[i:i + args.batch]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100  # don't learn from the padding
        loss = model(**enc, labels=labels).loss     # how badly it guessed the next words
        loss.backward()                             # work out which way to nudge each weight
        opt.step()                                  # nudge them
        opt.zero_grad()                             # clear before the next step
        total, steps = total + loss.item(), steps + 1
    print(f"epoch {epoch + 1}/{args.epochs}: average loss {total / steps:.3f}", flush=True)

model.save_pretrained(args.out)
print("saved to", args.out)
