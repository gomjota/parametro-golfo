#!/bin/bash
set -euo pipefail
OUT=${OUT:-/mnt/persist/telar-v12-final}
MICRO=${MICRO:-8}
STOP_ARGS=${STOP_ARGS:-}
CACHE=${CACHE:-/home/ubuntu/pg_cache}
MAXROWS=${MAXROWS:-865000}
cd /home/ubuntu/telar-lex
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/opt/pytorch/bin/python train_telar.py \
 --out "$OUT" --cache-dir "$CACHE" --track minigolfo --seed 101 --batch 64 --micro "$MICRO" \
 --max-rows "$MAXROWS" --wrap-rows 500000 \
 --layers 18 --d 512 --attn-dim 0 --head-dim 64 --kv-heads 2 --ffn 1216 --ffn-act splinekan7 \
 --attn-res none --attn-res-block-layers 4 --depth-route-dim 80 --gated-v --rope-dim 16 \
 --canon-conv --canon-mode abcd --xsa --gated --value-residual --intra-doc-mask --lag2 --no-esc-mix \
 --rosa-layer0 --rosa-max-order 6 --rosa-mid-canon \
 --moe-layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17 \
 --moe-experts 96 --moe-topk 6 --moe-shared --moe-shared-dim 352 --moe-shared-gate \
 --moe-expert-dim 104 --moe-bias-balance --moe-aux-weight 0.005 --moe-router-gamma 0.005 \
 --router-warmup-steps 300 --router-warmup-mult 4.0 \
 --ple-sites 13 --ple-input --ple-conv --ple-separate --ple-mf --ple-mf-dim 32 --ple-ctx-gate --ple-ctx-rank 16 \
 --unet-skips --telar-ffn-m-dim 192 --telar-slots 16 --telar-dr 64 --telar-rope-overwrite \
 --lex-drop 0.1 --resid-drop 0.03 \
 --lr-muon 0.016 --lr-tokens 0.009 --lr-pairs 0.0085 --lr-head 0.0018 --lr-scalar 0.006 \
 --wd-muon 0.02 --wd-tokens 0.0 --wd-pairs 0.03 --wd-head 0.02 \
 --ns-iters 5 --expert-ns-iters 5 --normuon-v4 --normuon-power 0.25 --beta2-base 0.96 --beta2-ref-batch 100.0 \
 --expert-opt muon --cautious-wd --decay-frac 0.4 --decay-shape sqrt --lr-floor 0.005 --ema-rate 0.002 --ema-mode ema \
 --lang-alpha 0.6 --byte-lang-beta 0.5 --lang-ramp-frac 0.55 --wiki-boost 1.6 --domain-anneal \
 --anneal-phase1-frac 0.6 --anneal-phase2-frac 0.8 --lang-alpha-cool 0.85 --byte-lang-beta-cool 0.7 \
 --wiki-boost-cool 3.0 --lang-alpha-cool3 0.95 --byte-lang-beta-cool3 0.85 --z-loss-cool-scale 0.5 --global-rw-norm \
 --lex-tables 8 --lex-buckets 524288 --lex-dim 96 --lex-bytelevel --uni-dim 32 --ple-rank-h 32 --ple-rank-u 16 \
 --pointer 128 --pointer-heads 4 --pointer-scale 1.65 --pointer-dist-buckets 32 --pointer-null-key \
 --pointer-freq-bias --pointer-lex-bias --adaptive-output --suffix-branch --suffix-discount-v5 \
 --canon-suffix-branch --pointer-multilayer --suffix-recency-decay 0.5 --z-loss 0.0001 --logit-calib \
 --loom-value-res --loom-x0-res --antimem --antimem-lex-max 0.22 --antimem-resid-max 0.055 --wd-pairs-repeat 0.045 \
 --cuts 10,25,50,75,100 --save-raw-ck100 --resume-every-min 10 $STOP_ARGS
