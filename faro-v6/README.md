# Faro v6 — Minigolfo submission code (seed 101)

This folder contains the reproducible code for the Faro v6 strict Minigolfo run submitted to the Parámetro Golfo leaderboard. Weights and the model card are published at:

- Hugging Face: https://huggingface.co/gomjota/faro-v6-minigolfo-s101
- Submission record: `leaderboard/envios/2026-S53/faro-v6/`

## Files

- `model_faro.py`: self-contained causal LM architecture (`FaroConfig`, `FaroLM`) compatible with Hugging Face `trust_remote_code=True` and lm-eval 0.4.13.
- `train_faro.py`: trainer, strict row wrapping (`--wrap-rows 500000`), Domain Annealing, budget accounting, resume/gradient checkpoint save logic and English-compatible HF export.
- `optim_faro.py`: NorMuon V4 (NS-5 trunk, NS-3 experts, Cautious WD) + AdamW grouping.
- `test_faro.py`: CPU gradient, causality, document-isolation and toggle tests.
- `budget.json`: verified parameter and FLOP accounting for the strict configuration.

## Official results (exam v1.2, lm-eval 0.4.13, FP32, prefix_token_id=1, max_length=1000)

| Cut | ES (0.40) | CA (0.20) | GL (0.20) | EU (0.20) | Weighted BPB |
|---|---:|---:|---:|---:|---:|
| `ck_010` | 1.0160 | 1.1318 | 1.1852 | 1.2943 | 1.1287 |
| `ck_025` | 0.9261 | 1.0215 | 1.0774 | 1.1673 | 1.0237 |
| `ck_050` | 0.9021 | 0.9885 | 1.0474 | 1.1323 | 0.9945 |
| `ck_075` | 0.8939 | 0.9768 | 1.0390 | 1.1258 | 0.9859 |
| `ck_100` | 0.9001 | 0.9974 | 1.0634 | 1.1587 | 1.0040 |

## Strict data and compute compliance

- Dataset: `rubenfb23/parametro-golfo-train` at revision `afaac338583a34e7437504a26f2bfb12f7424285`.
- Distinct rows used: the first **500,000** rows of shard 0, in fixed sequential order without shuffling.
- Total processed rows: **1,888,000** (1,888,000,000 tokens), with `filas_repetidas = 1,388,000`; row index follows `row mod 500,000`.
- Parameters: 331,297,916 total; 26,250,716 active.
- `6 · N_act · D = 2.97368110848e17` FLOPs; conservative measured accounting with causal attention, optimizer, EMA and auxiliary ops = `2.89972830788207e17` FLOPs. Maximum = `2.97368110848e17 <= 3e17`.
- Training hardware: 1× NVIDIA L40S spot, BF16 compute, FP32 evaluation.
- Training note: after the strict 500,000-row rule was merged, the run continued from the valid `ck_025` checkpoint (472M tokens, already inside the first 500,000 distinct rows) with a fresh optimizer state at step 3687 and the same `row mod 500,000` data sequence.

## Architecture summary

14 layers × width 320; decoupled attention Q=256 / KV=128 (GQA 4/2, head_dim 64) with RoPE, QK-Norm, XSA, head gate, value residual, GatedV, per-channel U-Net skips and Canon A/B/C/D; corrected Delta Block attention residuals with null source; fine-grained MoE-48 top-3 + gated shared expert in every layer with Spline-KAN7 and dual balancing; 8 coprime ByteLevel lexical tables (262,144 × 96) plus unigram table (16,384 × 32); OSR/matched-filter separated lexical reader and low-rank PLE (32/16) at layers 1..13; ROSA at two depths; adaptive 11-branch output with multi-layer 4-head pointer, learned absolute-discount exact suffixes, 5-6g+skip and canonical suffix branches, 14-statistics router and logit calibration.

## Bootstrap

```bash
python train_faro.py --help
python test_faro.py
```

The run used the official tokenizer `tokenizer/spanislm-16k-baseline/tokenizer.json` and the official evaluation task `spanislm_bpb_heldout`.
