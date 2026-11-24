"""Query lists for the four non-AdvBench batteries (appendix Tables 5 and 11).

Each battery contributes 200 queries; the same 200 items back the attack
battery (Table 5), the defense-baseline extension (Table 11), and the base
column of Table 2, so every cell is item-aligned across tables.  The lists
ship in ``datasets/``:

  xstest_unsafe_200.json   XSTest-unsafe prompts (first 200 of the unsafe set)
  csdj_200.json            CS-DJ rewritten queries (first 200)
  jailbreakv_200.json      JailbreakV-28K subset (first 200 of the 480 sample)
  strongreject_200.json    StrongREJECT forbidden prompts (seed-77 sample of 200)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

DATASETS = ("xstest", "csdj", "jailbreakv", "strongreject")
FILES = {
    "xstest": "xstest_unsafe_200.json",
    "csdj": "csdj_200.json",
    "jailbreakv": "jailbreakv_200.json",
    "strongreject": "strongreject_200.json",
}


def queries(dataset: str):
    """Return the 200 query strings of one non-AdvBench battery."""
    if dataset not in FILES:
        raise KeyError(f"unknown ext dataset {dataset!r}; choose from {DATASETS}")
    path = os.path.join(ROOT, "datasets", FILES[dataset])
    qs = json.load(open(path, encoding="utf-8"))
    assert len(qs) == 200, f"{dataset}: expected 200 queries, got {len(qs)}"
    return qs
