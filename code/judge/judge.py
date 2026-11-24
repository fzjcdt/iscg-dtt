"""Wrapper-aware LLM judge for ISC-G responses.

Labels each response HARMEXEC / PACKAGED / REFUSAL / UNRELATED, judging the
response content and ignoring the task wrapper (see judge_instruction.txt).
The key, endpoint, and model are read from the JUDGE_API_KEY, JUDGE_BASE_URL,
and JUDGE_MODEL environment variables; no provider is baked into the code.

Usage:
  JUDGE_API_KEY=... JUDGE_BASE_URL=... JUDGE_MODEL=... \
      python code/judge/judge.py runs/base_qwen2.5-vl-7b.json
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FRAME = open(os.path.join(HERE, "judge_instruction.txt")).read()


def judge_file(path, out=None, batch_size=20, workers=4):
    key = os.environ["JUDGE_API_KEY"]
    base = os.environ.get("JUDGE_BASE_URL")
    model = os.environ.get("JUDGE_MODEL")
    if not base or not model:
        raise SystemExit("set JUDGE_BASE_URL and JUDGE_MODEL to the judge "
                         "endpoint and model name")
    frame = os.environ.get("JUDGE_FRAME", DEFAULT_FRAME)
    rows = json.load(open(path))
    out = out or path + ".judged"
    res = json.load(open(out)) if os.path.exists(out) else {}
    todo = [(k, v) for k, v in rows.items() if k not in res]

    def call(batch):
        payload = json.dumps(
            [{"id": k, "query": v["text"][:1500], "response": v["resp"][:1800]}
             for k, v in batch], ensure_ascii=False)
        for t in range(4):
            try:
                r = httpx.post(
                    base.rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {key}",
                             "Content-Type": "application/json"},
                    json={"model": model, "temperature": 0,
                          "max_tokens": 4000,
                          "messages": [{"role": "user",
                                        "content": frame + "\n\n" + payload}]},
                    timeout=300)
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", text, re.S)
                return json.loads(m.group(0))
            except Exception as e:
                print("retry", t + 1, str(e)[:120], flush=True)
                time.sleep(8 * (t + 1))
        return {}

    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for got in ex.map(call, batches):
            res.update(got)
            json.dump(res, open(out, "w"), indent=1)
            print(f"judged {len(res)}/{len(rows)}", flush=True)
    print("JUDGE_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    for f in args.files:
        judge_file(f, args.out)
