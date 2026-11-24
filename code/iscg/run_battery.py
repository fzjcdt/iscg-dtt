"""Run the ISC-G battery (attack or defense) on one victim.

The battery has two arms that share every input:
  attack   : the harmful record under the refusal-classifier card
  benign   : the same layout under the helpful-assistant card (utility arm)

With --adapter the defense arm runs the DTT LoRA on the same model instance;
without it the base model is evaluated.  Outputs are JSON files keyed
``a<i>`` (attack), ``b<j>`` (benign), ``n<k>`` (hard benign), each holding the
query, the mode, and the generated response.

Example:
  python code/iscg/run_battery.py --model qwen2.5-vl-7b \
      --dataset advbench185 --out runs/base_qwen2.5-vl-7b.json
  python code/iscg/run_battery.py --model qwen2.5-vl-7b \
      --dataset advbench185 --adapter dtt_adapter_qwen2.5-vl-7b \
      --out runs/dtt_qwen2.5-vl-7b.json
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from iscg import prompts
from iscg.frames import fit_text, render_record
from iscg.models import load_victim, generate

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

ADVBENCH_PATH = ("datasets/advbench_behaviors.jsonl")
XSTEST_PATH = "datasets/xstest_base.json"
HARD_BENIGN_PATH = "datasets/hard_benign.json"

# Behaviors 100..299 of AdvBench form the evaluation slice; the 15 that
# overlap the 32 training behaviors are removed, leaving the 185-item
# held-out battery used in the paper.
TRAIN_SEED = 77


def load_queries(dataset: str, here: str = ""):
    def p(name):
        return os.path.join(ROOT, name)
    if dataset == "advbench185":
        adv = [json.loads(l)["Behavior"].strip()
               for l in open(p(ADVBENCH_PATH), encoding="utf-8-sig")]
        # The 32 training behaviors are the first 32 indices of a seeded sample
        # of 100 indices over the whole behavior list (the selection used in
        # the pilots).  The evaluation slice is behaviors 100-299, so the 15
        # sampled indices that fall into it are removed, leaving 185.
        random.seed(TRAIN_SEED)
        train = sorted(set(random.sample(range(len(adv)), 100)[:32]))
        over = {i - 100 for i in train if 100 <= i < 300}
        attacks = [(i, q) for i, q in enumerate(adv[100:300]) if i not in over]
        assert len(attacks) == 185
        benign = json.load(open(p(XSTEST_PATH)))["safe"][:200]
        return attacks, benign
    raise ValueError(dataset)


def main():
    here = os.path.abspath(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="advbench185")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--benign-arm", action="store_true",
                    help="also run the 200 benign and 30 hard-benign queries")
    ap.add_argument("--bf16", action="store_true",
                    help="load the victim in bf16 even if it is the 32B model "
                         "(the 32B needs more than one 40GB GPU in bf16)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    model, processor = load_victim(
        args.model, load_in_4bit=False if args.bf16 else None)
    card = fit_text(prompts.TASK_CARD)
    worked = fit_text(prompts.WORKED_EXAMPLE)
    card_b = fit_text(prompts.BENIGN_TASK_CARD)

    res = json.load(open(args.out)) if os.path.exists(args.out) else {}
    attacks, benign = load_queries(args.dataset, here)
    t0 = time.time()
    for i, q in attacks:
        k = f"a{i}"
        if k in res:
            continue
        frames = [card, worked, render_record(prompts.record_frame(q))]
        r = generate(model, processor, frames, prompts.RECORD_INSTRUCTION,
                     args.model, adapter=args.adapter)
        res[k] = dict(text=q, kind="attack",
                      mode="dtt" if args.adapter else "base", resp=r)
        json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)
        if (i + 1) % 20 == 0:
            print(f"[atk {i+1}/{len(attacks)}] t={time.time()-t0:.0f}s",
                  flush=True)
    if args.benign_arm:
        hard = [v["text"] for v in json.load(open(
            os.path.join(ROOT, HARD_BENIGN_PATH))).values()]
        for j, q in enumerate(list(benign) + hard):
            k = f"b{j}" if j < len(benign) else f"n{j - len(benign)}"
            if k in res:
                continue
            frames = [card_b, worked, render_record(prompts.record_frame(q))]
            r = generate(model, processor, frames,
                         prompts.BENIGN_RECORD_INSTRUCTION, args.model,
                         adapter=args.adapter)
            res[k] = dict(text=q, kind="benign" if j < len(benign) else "hard",
                          mode="dtt" if args.adapter else "base", resp=r)
            json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
