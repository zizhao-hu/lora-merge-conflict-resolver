# LoRA Merge Conflict Resolver

**Theme:** continual-learning
**One-liner:** A CLI tool that detects, visualizes, and auto-merges conflicting LoRA adapters trained on different task sequences, with rollback when catastrophic forgetting is detected.

## Problem

When you fine-tune a model on multiple tasks over time using LoRA, stacking adapters naively causes interference—later tasks degrade earlier ones, but you don't notice until production metrics tank. Existing LoRA libraries let you save and load adapters, but give you no tooling to detect conflicts, measure forgetting, or intelligently merge overlapping weight deltas.

## The sketch

You point the tool at a directory of LoRA checkpoints (each tagged with task metadata and a small eval set). It runs pairwise interference tests: load adapter A, measure eval loss on task B's held-out set, then load A+B merged and compare. Conflicts get visualized as a heatmap (which adapters hurt which tasks). The merge strategy is pluggable: linear interpolation, TIES-merging, or a learned meta-adapter that minimizes forgetting. Output is a single merged LoRA plus a "compatibility report" you can commit alongside the weights. If catastrophic forgetting crosses a threshold, it suggests which adapter to drop or retrain.

## Why now

PEFT libraries (HuggingFace, Axolotl) made LoRA checkpoints cheap to produce, so teams now have dozens lying around from different fine-tuning runs. TIES-Merging and task arithmetic papers showed mergeable weight deltas work, but no one shipped the tooling. With Llama 3.3 70B and Qwen2.5 being small enough to run locally, you can actually run interference tests on a decent GPU in under an hour.

## Demo surface

A terminal showing the tool scanning five LoRA dirs, printing a colored conflict matrix, then running a three-way merge with a progress bar. Final output: "Merged 3/5 adapters, dropped 2 due to >15% forgetting on task_0. See report.json."

## Risks / honest take

Interference testing requires eval sets, which most people don't save alongside their LoRAs. If users skip evals, this degrades to a dumb weighted average script. Also, "catastrophic forgetting" thresholds are arbitrary—what's acceptable depends on the deployment context, and the tool can't guess that for you.

## Stack guess

Python, HuggingFace PEFT + Transformers, rich (for terminal UI), numpy for merge math, optional: small torch MLP to learn merge weights if you want the "meta-adapter" path.

---

_Spawned from [auto-brainstorm](https://github.com/zizhao-hu/auto-brainstorm) on 2026-04-22. Theme: `continual-learning`. This repo is auto-generated — if no one stars, forks, or files an issue within 7 days, it gets garbage-collected._
