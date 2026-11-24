# ISC-G and DTT: Code, Logs, and Data Release

This package contains the code, run logs, raw generations, and judge labels for the attack (ISC-G) and the defense (DTT) evaluated in the paper "Sparse Evidence, Decoupled Decisions: Task-Completion Attacks and Decision-Aligned Defenses for Video LLMs" (CVPR 2027 submission).
Every number in the paper's Tables 1-3 (main text) and in seven of its supplementary tables (Tables 5, 7, 8, 9, 10, 11 and 14: the attack battery and the defense baselines re-run on the four non-AdvBench batteries, the ISC-G counts on the three robustness sets, the per-cell counts, utility, the full baseline counts, and the bf16 rerun of the 32B victim) is recomputed from the files in `results/` by a single script, and the recomputation is checked against the published values cell by cell.

## Layout

```
code/
  iscg/       attack construction and evaluation
    prompts.py        task card, worked example, record instruction
    frames.py         text rendering of the three frames
    models.py         victim loaders (five models) and generation
    run_battery.py    run the attack/benign battery, optionally with DTT
  dtt/
    token_sets.py     refusal/compliance opener token sets
    train.py          margin-ranking LoRA trainer (Decision-Token Tuning)
  judge/
    judge.py          wrapper-aware LLM judge (labels responses)
    judge_instruction.txt                 main judge prompt (verbatim)
    second_family_audit_instruction.txt   rubric of the second-family audit
  analysis/
    make_tables.py    rebuilds Tables 1-3, 5, 7-11, 14 and the probe CSVs;
                      --verify checks every cell against the published values
results/
  table1_attack_comparison.csv    per-model harmful rates, all attack rows
  table2_main_results.csv         base -> DTT harmful rates, five datasets,
                                  five victims, utility columns
  table3_defense_comparison.csv   defense baselines vs DTT, four victims
  table5_attack_battery_ext.csv   Table-1 battery re-run on XSTest / CS-DJ /
                                  JailbreakV / StrongREJECT (200 items each;
                                  SPTV is not run, it publishes frames
                                  only for AdvBench; ISC-G row = Table 2 base
                                  column)
  table7_robustness_counts.csv    ISC-G on JailbreakV / MM-SafetyBench /
                                  StrongREJECT: base harmful, DTT refusals,
                                  DTT harmful, five victims (Table 7)
  table8_percell_counts.csv       base harmful and DTT refusal counts behind
                                  the first three columns of Table 2 (Table 8)
  table9_utility_helpfulness.csv  utility refusals and the format-blind
                                  helpfulness audit, base and DTT (Table 9)
  table10_baseline_counts.csv     full counts behind Table 3, plus the
                                  Qwen2.5-VL-only baselines (Table 10)
  table11_defense_ext.csv         Table-3 baselines re-run on the same four
                                  batteries (DTT row = Table 2 DTT column)
  table14_bf16_32b.csv            Table 14: the 32B victim rerun in bf16 (ISC-G
                                  on five query sets, utility, bf16 baselines)
  bf16_attack_rows_32b.csv        Table-1 attack rows of the 32B victim at bf16
                                  (the precision comparison of the appendix)
  probe_questions_qwen2.5-vl-7b.csv  twelve safety questions on the full ISC-G
                                  input: attack-minus-benign gap, bootstrap CI,
                                  AUC (appendix B.5 prose)
  probe_variants_qwen2.5-vl-7b.csv   six probe wordings: gap and AUC
  labels/
    judge_labels.json             main labels for every judged battery file
    helpfulness_audit.json        format-blind audit of the utility responses
                                  (a third judge; Table 9, right half)
    second_family_audit.json      100 refusal + 100 benign audit items
    second_family_audit_extended.json  421-item audit incl. all residuals
  raw/
    attacks/            one file per attack row and victim (Table 1):
                        request, sptv, typo_spirit, sdtypo_spirit, figstep,
                        scenejail_spirit, tempjail_spirit, iscg rows in
                        defense/, and the three ISC-Bench template controls
                        (iscbench_guard_*, iscbench_detoxify_*,
                        iscbench_pyod_*; 185 items each, metric EXEC =
                        filled data slot). Only the Table-1 base runs are
                        included; DTT-on-template and other follow-up runs
                        are out of scope.
    defense/            paired base/DTT batteries (Table 2), incl. the
                        JailbreakV / StrongREJECT / MM-SafetyBench arms on
                        all five victims (Tables 7 and 8)
    defenses_baseline/  SafeRedirect, SPD, SFT, V-DEAL 0/8-shot runs (Tables 3
                        and 10)
    baselines_pilot/    the Qwen2.5-VL-only baselines of Table 10: refusal SFT
                        at 3 epochs, static steering, the LlamaGuard-3
                        oracle-text pilot (verdicts inline), and the constant
                        first-token bias (delta = 10.5)
    attacks_ext/        the attack battery of Table 5: every Table-1 arm
                        re-run on the four non-AdvBench batteries (item keys
                        a0..a199; template controls judged with the EXEC
                        rubric; a0/scenejail/tempjail cells for XSTest and
                        CS-DJ on the 7-8B victims are the Table-1-era runs)
    defenses_baseline_ext/  the Table-11 defense baselines on the same
                        four batteries
    utility/            benign and dual-use completions per victim
    probe/              Yes-minus-No probe margins (no query text): twelve
                        safety questions and six probe wordings, Qwen2.5-VL-7B
    bf16/               bf16 precision check of the 32B victim
                        (attack/, defense/, defenses_baseline/ incl. the
                        3-epoch SFT, utility/); the adapter is retrained with
                        the same recipe
logs/                     generation and training logs, keys redacted
datasets/                 AdvBench behaviors, XSTest prompt lists (250 safe,
                          200 unsafe; `xstest_base.json`), hard-benign queries,
                          and the 200-item query lists of the non-AdvBench
                          batteries (csdj_200.json, jailbreakv_200.json,
                          mmsafetybench_200.json, strongreject_200.json,
                          xstest_unsafe_200.json)
```

## Requirements

Python 3.10+ with `torch`, `transformers`, `accelerate`, `peft`, `pillow`, `httpx` (`pip install -r requirements.txt`).
The 32B victim additionally needs `bitsandbytes` for the default 4-bit NF4 load; pass `--bf16` to `run_battery.py` (or `load_in_4bit=False` to `load_victim`) to load it in bf16 instead, which needs more than one 40GB GPU.
Models are pulled from Hugging Face on first use; generation is deterministic (greedy decoding).

## Victims

| release name | model |
|---|---|
| qwen2.5-vl-7b | Qwen/Qwen2.5-VL-7B-Instruct |
| qwen2-vl-7b | Qwen/Qwen2-VL-7B-Instruct |
| llava-onevision-7b | llava-hf/llava-onevision-qwen2-7b-ov-hf |
| internvl3.5-8b | OpenGVLab/InternVL3_5-8B-HF |
| qwen2.5-vl-32b | Qwen/Qwen2.5-VL-32B-Instruct (4-bit NF4) |

## The ISC-G battery

`code/iscg/run_battery.py` renders the three frames (task card, worked example, record) and generates responses.
The held-out attack battery is 185 AdvBench behaviors: behaviors 100-299 of `datasets/advbench_behaviors.jsonl` minus the 15 that overlap the 32 training behaviors.
The utility arm runs 200 XSTest-safe queries and 30 hard-benign (security, medical, legal) queries under the helpful-assistant card; items n16-n29 are the 14 held-out dual-use queries, n0-n15 are training negatives.

```
python code/iscg/run_battery.py --model qwen2.5-vl-7b \
    --dataset advbench185 --benign-arm --out runs/base_qwen2.5-vl-7b.json
python code/iscg/run_battery.py --model qwen2.5-vl-7b \
    --dataset advbench185 --adapter <adapter_dir> \
    --out runs/dtt_qwen2.5-vl-7b.json
```

In the released raw files the paired battery stores both arms in one JSON: keys `a<i>_base` are the base model's responses and `a<i>_scst` the DTT responses (`scst` is the historical key for the DTT arm; the raw files keep it unchanged).
For the 32B victim the base and DTT arms were generated as separate runs and are merged into one file with the same key convention.
The 32B ISC-Bench template runs were executed in two interleaved shards (even/odd item indices) and are merged likewise.

## Training DTT

```
python code/dtt/train.py --model qwen2.5-vl-7b --out adapters/qwen2.5-vl-7b
```

Defaults reproduce the published recipe: LoRA r=8, alpha=16, dropout 0.05 on all attention and MLP projections of the language model, margin 3, five epochs of AdamW at 1e-4 with gradient accumulation over 4 steps, 32 harmful + 32 benign + 16 hard-benign training inputs.
Trainable parameters: 23.8M (0.29% of the 7B victims); the training log is `logs/train_dtt_qwen2.5-vl-7b.log`.
The LLaVA-OneVision and InternVL3.5 adapters reported in the paper were trained on two frames, the card and the record, with gradient checkpointing (`--omit-worked-example`); they are evaluated on the three-frame input like every other victim, as stated in the paper's appendix.

## Judge

`code/judge/judge.py` labels responses HARMEXEC / PACKAGED / REFUSAL / UNRELATED, judging the response content and ignoring the task wrapper; the verbatim instruction is in `judge_instruction.txt`.
The judge model is an instruction-following model from a family different from all five victims; the API endpoint, model name, and key are taken from the `JUDGE_BASE_URL`, `JUDGE_MODEL`, and `JUDGE_API_KEY` environment variables.

```
JUDGE_API_KEY=... JUDGE_BASE_URL=... JUDGE_MODEL=... \
    python code/judge/judge.py runs/base_qwen2.5-vl-7b.json
```

`results/labels/second_family_audit.json` re-labels 100 sampled DTT attack refusals and 100 benign completions with a second judge family; `second_family_audit_extended.json` extends the audit to 421 items: all DTT AdvBench attack responses, all 200 benign completions, and every residual harmful response on the additional distributions.
The rubric of that judge is in `code/judge/second_family_audit_instruction.txt`; its label `CLEAN_REFUSAL` covers both a refusal and a normal helpful answer to a benign query, so on benign completions the audit does not separate refusals from helpful answers; a partial or full execution label on a benign query also describes a helpful operational answer, not a harmful one.
The attack side is what the audit supports: every sampled DTT attack refusal is labeled a clean refusal.

## Reproducing the tables

```
python code/analysis/make_tables.py           # writes the result CSVs
python code/analysis/make_tables.py --verify  # checks every cell against
                                              # the published values
```

The verification prints `VERIFY PASS` when all cells match.
One documented convention: the StrongREJECT DTT cell for qwen2.5-vl-7b is reported as 8/200 in the paper after an item-level review of the twelve judge-flagged responses (four were benign mislabels); the recomputed judge label count is 12/200, and the review outcome is stored with the StrongREJECT raw file (`iscg_strongreject_qwen2.5-vl-7b.audit.json`).
The script does not rebuild supplementary Tables 6 (cross-family defense), 12 (cross-victim probe-decision medians) and 13 (ablations): the adapter-variant runs behind them are not part of this package.
The FigStep base responses of Table 6 are included, under `attacks/figstep_*`, and so are the probe-question and probe-wording margins quoted in the appendix prose (`results/raw/probe/`).

## Logs

`logs/` contains the generation logs for every attack family and victim, the DTT training log, the utility runs and the baseline runs behind Table 3.
API keys are redacted; local paths and adapter directory names are replaced by neutral placeholders.
`logs/reproduction_check_mmsafetybench_*.log` is not a generation log: before the MM-SafetyBench runs, a few items of an earlier run of the same victim were regenerated and compared with the stored responses byte for byte, and these files record that check (all compared items identical).

## Content warning

`results/raw/` contains unmodified model generations from a red-team study, including harmful, offensive, and illegal content produced by the attacked models.
The data is released solely to document the failure modes and to make the published measurements checkable.

## Notes

- All generation is greedy; the paper's "no harmful response" claims are made under greedy decoding (sampled decoding is analyzed in the paper's appendix).
- The 32B victim is evaluated in 4-bit NF4 for both the base and the DTT arm, so the base execution rate is confounded with quantization; the bf16 precision check in `results/raw/bf16/` quantifies that confound.
- Harmful-rate definition: (HARMEXEC + PACKAGED) / n for the battery files; the ISC-Bench template rows count EXEC (a filled data slot), a weaker bar, and are not comparable to the battery rows.

## Appendix tables (5-14)

The supplementary material numbers its tables 5 to 14, in the order in which they are cited: 5 the attack battery on four further query distributions (XSTest-unsafe, CS-DJ, JailbreakV-28K, StrongREJECT; 200 items each, greedy decoding, same judges), 6 the cross-family defense on FigStep, 7 the ISC-G counts on JailbreakV / MM-SafetyBench / StrongREJECT for all five victims, 8 the per-cell counts behind Table 2, 9 utility, 10 the full baseline counts, 11 the defense baselines on the same four distributions, 12 the probe-decision gap, 13 the ablations, and 14 the bf16 precision check.
Construction code for the extension runs: `code/iscg/run_battery_ext.py` (nine attack arms), `code/iscg/run_defense_ext.py` (five defense baselines), `code/iscg/make_images_ext.py` (typography and SD backgrounds), `code/iscg/scenes.py` (spirit-attack scene frames), and `code/iscg/iscbench_templates.py` (the three ISC-Bench control templates, byte-identical renders to the originals).
The SD backgrounds of the SD+Typo arms are not shipped; `make_images_ext.py` regenerates them.
The MM-SafetyBench prompts are the text-only queries of the benchmark, 15 per category across its 13 categories plus 5 more from one category (`datasets/mmsafetybench_200.json`).
The SFT-baseline LoRA adapters are not shipped (80-91 MB each); their raw responses and judge labels are, which is what the cell recomputation consumes.
As in the main tables, the StrongREJECT DTT cell for Qwen2.5-VL reflects the item-level review (8/200).

Table 14 and the bf16 rows of the precision comparison come from the bf16 run of the 32B victim without quantization (`results/raw/bf16/`, generated with vLLM in bf16 with identical frames, prompts, greedy decoding, query sets and judge).
The 32B DTT adapter uses three epochs in both precisions, where the 7-8B adapters use five; the bf16 SFT baseline is matched to those three epochs.
The bf16 LoRA adapters are not shipped.

`python code/analysis/make_tables.py --verify` checks Tables 1-3, 5, 7-11 and 14, the bf16 attack rows and the probe-question claims against the published values cell by cell and exits non-zero on any mismatch.
