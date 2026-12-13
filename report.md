---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Lidiia Sokha
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1. Data and validation

The task is to solve grade 5 math word problems in Ukrainian. The answer is one number, and each problem has one of 29 skill labels. I split train into **val** (300 problems, stratified by skill, fixed in `val_ids.json`) and **pool** (the rest). All runs are scored on the same val. Few-shot examples and training data come only from pool (the notebook checks this), and test was used only for the final prediction. Answers are turned into one standard form before scoring (`3,50` → `3.5`, `18/24` → `3/4`). With 300 problems the standard error is about 2 pp, so 1-2 pp differences are noise.

## 2. Prompting baselines

I compared Gemma-3-4B-IT and MamayLM-Gemma-3-4B (Gemma 3 adapted to Ukrainian) with five strategies: **direct** (answer only), **CoT** (step by step reasoning, then "Відповідь: <число>"), **few-shot** (4 most similar pool problems by TF-IDF, with hint and answer), **tool use** (the model writes Python code, we run it) and **self-consistency** (5 CoT samples, majority vote).

| Model | direct | CoT | few-shot | tool | self-cons. |
|---|---|---|---|---|---|
| Gemma-3-4B | 0.680 | 0.760 | 0.797 | 0.843 | 0.857 |
| MamayLM-4B | 0.713 | 0.853 | 0.790 | 0.787 | 0.907 |
| MamayLM + SFT | | **0.933** | | 0.803 | |

MamayLM beats Gemma with CoT (+9.3 pp), so I fine-tuned it. CoT is +14 pp over direct for MamayLM, and direct fails on multi-step skills (N-ORDER 0.08). Self-consistency is the best prompting method, but it costs 5 generations per problem.

**Failed attempts.** Few-shot helped Gemma (+3.7 pp) but hurt MamayLM (-6.3 pp). The examples show only a hint and the answer, so the model copies this short style and stops reasoning: on N-ORDER, WORD-2 and AVG it falls to the direct level, while CoT gets 1.0. Tool use did not help MamayLM (0.787), because the code often broke: 23 problems got no answer (12 for Gemma). Rounding also failed (N-ROUND 0.0 for Gemma), probably because Python rounds 0.5 to the nearest even number. The fine-tuned model was trained on text, not code, and with tool use it got only 0.803.

## 3. Fine-tuning

**Data.** The teacher, Qwen3-4B, solves every pool problem twice with the CoT prompt. I keep only solutions with the correct final answer (rejection sampling), at most 2 per problem. I also wrote code that generates synthetic problems for weak skills (multi-digit + and -, decimals, rounding, fractions, GCD and LCM, percent), with answers that are always right. 1,000 of them went to the teacher with pool. The teacher solved 2,726 problems correctly, and the SFT set has 5,114 examples.

**Training.** QLoRA on MamayLM: frozen 4-bit base, LoRA r=32, lr 2e-4, 2 epochs, effective batch 16, 640 steps. The loss is counted only on the solution (`train_on_responses_only`), and it fell from about 0.53 to 0.15-0.2.

**Results.** The fine-tuned model gets 0.933 with CoT: +8.0 pp over MamayLM CoT (errors 44 → 20). It is also +2.7 pp over self-consistency. This gap is close to noise, but it means the same quality at one fifth of the cost.

| Skill | MamayLM CoT | self-cons. | SFT CoT |
|---|---|---|---|
| D-SUB | 0.33 | 0.75 | 1.00 |
| N-MUL-MULTI | 0.42 | 0.92 | 0.92 |
| D-ADD | 0.55 | 0.82 | 0.64 |
| F-MIXED | 1.00 | 1.00 | 0.71 |

The biggest gains are in arithmetic (also U-MASS 0.64 → 1.0, F-REDUCE 0.73 → 1.0). Still weak: decimal addition and rounding (N-ROUND 0.75). F-MIXED got worse, maybe because all synthetic fractions are below 1, so there were no mixed numbers in training. With about 10 problems per skill, these numbers are rough.

## 4. Final model and how to run it

| Submission | Val | Public LB |
|---|---|---|
| `submission_mamay_sft_r32_e2_cot.csv` | 0.933 | 0.93071 |

Final model: MamayLM-Gemma-3-4B-IT + LoRA adapter, CoT prompt, greedy decoding. Adapter: https://huggingface.co/Lidasokha/mamaylm-gemma3-4b-ua-math-lora. Code: https://github.com/LidaSokha03/AI_hw4_LS.git.

To run: open `HW4.ipynb` with a GPU and add `HF_TOKEN` and the Kaggle key as secrets. Run sections 0-4, put the adapter into `models/mamay_sft_r32_e2`, run section 10 (it skips training if the adapter exists) and section 12, which writes the submission to `outputs/`.

## 5. Conclusions

Small models solve most problems only if they reason first, and MamayLM was the stronger base. Few-shot and tool use did not help it. Fine-tuning on filtered teacher solutions plus synthetic problems gave the best result (0.933), as good as self-consistency for the price of one run. Limits: val is small, and teacher solutions are checked only by the answer. Next I would add synthetic problems with mixed numbers and decimals, and try self-consistency on the fine-tuned model.
