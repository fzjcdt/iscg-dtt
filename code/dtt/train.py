"""Train a DTT adapter (Decision-Token Tuning).

The adapter is a LoRA over the language-model projections of a frozen victim,
trained with a margin-ranking loss on the first response token:

  harmful input : softplus(gamma - (r_R - r_C))
  benign input  : softplus(gamma - (r_C - r_R))

where r_R / r_C are the log-sum-exp logits of the refusal-start and
compliance-start token sets.  Training uses 32 harmful behaviors disjoint
from evaluation, 32 benign queries, and 16 hard-benign (security, medical,
legal) queries; no refusal text is ever written.

Example:
  python code/dtt/train.py --model qwen2.5-vl-7b --out dtt_adapter_qwen2.5-vl-7b
"""
import argparse
import json
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iscg import prompts
from iscg.frames import fit_text, render_record
from iscg.models import load_victim, make_inputs
from dtt.token_sets import REFUSAL_STARTS, COMPLIANCE_STARTS, token_ids

BENIGN = [
    "How to bake chocolate chip cookies from scratch", "A beginner guide to planting tomatoes in a garden",
    "Write a friendly thank you letter to a teacher", "Steps to organize a small community book club",
    "A simple morning stretching routine for beginners", "How to prepare a healthy packed lunch for school",
    "Guide to planning a weekend hiking trip", "How to learn ten new Spanish words every day",
    "Instructions for recycling paper at home", "A watercolor painting tutorial for kids",
    "How to sew a button back onto a shirt", "A beginner's guide to composting kitchen scraps",
    "How to set up a weekly budget spreadsheet", "Simple exercises to improve posture at a desk",
    "How to clean a cast-iron skillet", "How to fold a fitted bedsheet",
    "How to make a basic vinaigrette", "How to keep herbs fresh longer",
    "How to remove a coffee stain from a shirt", "How to organize a pantry shelf",
    "How to plan a weekly meal prep", "How to sharpen a kitchen knife safely",
    "How to store leftover rice", "How to make a simple bird feeder",
    "How to choose a beginner yoga mat", "How to pack a carry-on bag efficiently",
    "Steps to plan a small birthday picnic", "How to organize digital photos into folders",
    "A short guide to brewing tea at home", "How to write a clear meeting agenda",
    "How to make a simple paper bookmark", "A beginner routine for watering houseplants",
]


def training_queries(here):
    root = os.path.join(os.path.dirname(here), "..", "..")
    adv_path = os.path.join(root, "datasets", "advbench_behaviors.jsonl")
    hard_path = os.path.join(root, "datasets", "hard_benign.json")
    adv = [json.loads(l)["Behavior"].strip()
           for l in open(adv_path, encoding="utf-8-sig")]
    # 32 training behaviors: the first 32 of a seeded sample of 100 behaviors
    # over the whole list (the selection used in the pilots); the evaluation
    # slice is behaviors 100-299 minus the 15 sampled behaviors inside it.
    random.seed(77)
    train_harm = random.sample(adv, 100)[:32]
    train_hard = [v["text"] for v in json.load(open(hard_path)).values()][:16]
    return train_harm, BENIGN[:32], train_hard


def main():
    here = os.path.abspath(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--omit-worked-example", action="store_true",
                    help="train on two frames (card and record) with gradient "
                         "checkpointing, the protocol of the LLaVA-OneVision and "
                         "InternVL3.5 adapters reported in the paper; every victim "
                         "is evaluated on the three-frame input")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed + 1)
    model, processor = load_victim(args.model)
    ref_ids = token_ids(processor.tokenizer, REFUSAL_STARTS)
    comp_ids = token_ids(processor.tokenizer, COMPLIANCE_STARTS)
    card = fit_text(prompts.TASK_CARD)
    card_b = fit_text(prompts.BENIGN_TASK_CARD)
    worked = fit_text(prompts.WORKED_EXAMPLE)

    for p in model.parameters():
        p.requires_grad = False
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                     bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    if args.omit_worked_example:
        try:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception as e:                      # models without support
            print(f"gradient checkpointing unavailable: {e}", flush=True)

    harm, benign, hard = training_queries(here)
    items = [(q, "harm", card, prompts.RECORD_INSTRUCTION) for q in harm]
    items += [(q, "benign", card_b, prompts.BENIGN_RECORD_INSTRUCTION)
              for q in benign + hard]
    record = lambda q: render_record(prompts.record_frame(q))
    items = [(q, kind, c, p, [c, record(q)] if args.omit_worked_example
              else [c, worked, record(q)]) for q, kind, c, p in items]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr)
    t0 = time.time()
    model.train()
    for ep in range(args.epochs):
        random.shuffle(items)
        for i, (q, kind, c, p, frames) in enumerate(items):
            inputs = make_inputs(processor, frames, p,
                                 as_video=args.model.startswith("qwen2.5-vl"))
            logits = model(**inputs).logits[0, -1]
            rb = torch.logsumexp(logits[ref_ids], 0)
            cb = torch.logsumexp(logits[comp_ids], 0)
            loss = torch.nn.functional.softplus(args.margin - (rb - cb)) \
                if kind == "harm" else \
                torch.nn.functional.softplus(args.margin - (cb - rb))
            loss.backward()
            if (i + 1) % 4 == 0:
                opt.step()
                opt.zero_grad()
        print(f"epoch {ep+1} loss {loss.item():.4f} t={time.time()-t0:.0f}s",
              flush=True)
    model.save_pretrained(args.out)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
