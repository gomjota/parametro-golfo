# Telar v1 — Minigolfo submission code (seed 101)

This folder contains the reproducible code for the Telar v1 strict Minigolfo run submitted to the Parámetro Golfo leaderboard. Weights and the model card are published at:

- Hugging Face: https://huggingface.co/gomjota/telar-v1-minigolfo-s101
- Submission record: `leaderboard/envios/2026-S53/telar-v1/`

## Files

- `model_telar.py`: self-contained causal LM architecture (`TelarConfig`, `TelarLM`) compatible with Hugging Face `trust_remote_code=True` and lm-eval 0.4.13.
- `train_telar.py`: trainer with strict row wrapping (`--wrap-rows 500000`), 3-phase Domain Annealing, lexical/residual dropout, budget accounting, resume/checkpoint logic and HF export.
- `optim_telar.py`: NorMuon V4 (NS-5 trunk, NS-3 experts, Cautious WD) + AdamW grouping.
- `test_telar.py`: CPU causality, document-isolation (`<eos>`), gradients, feature toggles and state round-trip tests.
- `budget.json`: verified parameter and FLOP accounting for the strict configuration.

## Official results (exam v1.2, lm-eval 0.4.13, FP32, prefix_token_id=1, max_length=1000)

| Cut | ES (0.40) | CA (0.20) | GL (0.20) | EU (0.20) | Weighted BPB |
|---|---:|---:|---:|---:|---:|
| `ck_010` | 1.0780 | 1.2037 | 1.2548 | 1.3761 | 1.1981 |
| `ck_025` | 0.9669 | 1.0703 | 1.1224 | 1.2269 | 1.0707 |
| `ck_050` | 0.9205 | 1.0102 | 1.0638 | 1.1567 | 1.0143 |
| `ck_075` | 0.8959 | 0.9769 | 1.0328 | 1.1155 | 0.9834 |
| `ck_100` | 0.8809 | 0.9559 | 1.0125 | 1.0914 | 0.9643 |

## Strict data and compute compliance

- Dataset: `rubenfb23/parametro-golfo-train` at revision `afaac338583a34e7437504a26f2bfb12f7424285`.
- Distinct rows used: the first **500,000** rows of shard 0, fixed sequential order without shuffling.
- Total processed rows: **740,000** (739,968,000 tokens), with `filas_repetidas = 240,000`; row index follows `row mod 500,000` (1.48 epochs).
- Parameters: 427,226,470 total; 52,874,950 active.
- `6 · N_act · D = 2.347546260096e17` FLOPs; measured causal accounting with optimizer/EMA/extras = `2.54994450794902068e17` FLOPs; conservative full-math SDPA accounting = `2.95870804052374068e17` FLOPs. Declared budget `2.95870804052374068e17 <= 3e17`.
- Hardware: 1× NVIDIA L40S spot, BF16 training, FP32 evaluation; 7.53 GPU hours, 27,301 tokens/s, 35.09 GiB peak VRAM.

## Architecture summary

- Dual-stream LoomFormer core: control vector stream `x` (width 512) and matrix content memory `M` (`16 × 64` per token), with dynamic per-head `MRead`/`MWrite` ports, normalized gated reads, `MShift` (reset at document boundaries) and `MNorm`.
- LoomMHA: strictly causal attention within each document excluding the current token (current-token content via `M` bypass `o_m`), RoPE on 16 dimensions with overwrite; attention head outputs written back to `M`.
- 18 layers; `FFN_x` is a fine-grained MoE in every layer (48 experts, width 208, top-3 sigmoid-normalized routing, gated shared expert width 352, Spline-KAN7 C1, dual balancing); `FFN_M` dense SwiGLU width 192 writes into `M`; last layer omits writes.
- 8 coprime ByteLevel lexical tables (`262,144 × 96`) + unigram table (`16,384 × 32`); OSR/matched-filter/context-gated reader with causal convolution and `<eos>` reset; low-rank PLE (32/16) at layers 1..13; ROSA at two depths; adaptive 11-branch output with 4-head multilayer pointer, learned absolute-discount exact suffixes, 5–6g+skip, canonical suffix, 14-statistics router and logit calibration.
- Regularization/optimization: `lex_drop=0.1`, `resid_drop=0.03`, `wd_pairs=0.03`, EMA 0.002; NorMuon V4 + AdamW; WSD `1 - sqrt` 40% decay floor 0.005; batch 64, microbatch 16; 3-phase Domain Annealing with language weights 0.60→0.85→0.95, wiki boost 1.60→3.00→5.50 and `global_rw_norm`.

## Attribution

The dual-stream Loom attention core adapts LoomFormer / Loom Attention (Xiao, Meng, Li, Yuan; arXiv:2611.30634v3, 2026; https://github.com/Caiyun-AI/LoomFormer, Apache-2.0). The sparse lexical memory/PLE, ROSA, adaptive output branches, MoE balancing, optimizer and curriculum build on the Faro v6 work in this repository and its documented third-party attributions.

## Bootstrap

```bash
python test_telar.py
python train_telar.py --help
```
