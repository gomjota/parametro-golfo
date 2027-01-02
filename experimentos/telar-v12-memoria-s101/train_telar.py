"""Production Frontier Trainer (Minigolfo 3e17 & Golfo 1.2e18) with shared mmap cache & 75% cooldown branching."""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import model_telar as model_telar_mod
from model_telar import TelarConfig, TelarLM, alloc_counts_from_freq
from optim_telar import FrontierOptim

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
    1: "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
}
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
T = 1000
TRACK_CAPS = {
    "minigolfo": 300_000_000_000_000_000,
    "golfo": 1_200_000_000_000_000_000,
}

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    lock_p = cache_dir / "tokenizer.lock"
    with open(lock_p, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
            return tok_path
        tmp = tok_path.with_name("tokenizer.json.tmp")
        urllib.request.urlretrieve(TOKENIZER_URL, tmp)
        got = sha256_file(tmp)
        if got != TOKENIZER_SHA256:
            raise ValueError(f"Tokenizer SHA mismatch: {got}")
        os.replace(tmp, tok_path)
        return tok_path


def compute_token_byte_lengths(tok_path: Path) -> np.ndarray:
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    u2b = _gpt2_unicode_to_bytes()
    lengths = np.zeros(len(vocab), dtype=np.float32)
    for tok_str, tid in vocab.items():
        if tid <= 1:
            lengths[tid] = 0.0
        else:
            try:
                lengths[tid] = float(len(bytes(u2b[ch] for ch in tok_str)))
            except KeyError:
                lengths[tid] = float(len(tok_str.encode("utf-8")))
    return lengths


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def compute_lex_order(tok_path: Path) -> list[int]:
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = raw["model"]["vocab"]
    items = sorted(vocab.items(), key=lambda kv: (kv[0], kv[1]))
    order = [int(tid) for _, tid in items]
    if sorted(order) != list(range(16384)):
        raise ValueError("tokenizer vocabulary is not exactly 0..16383")
    return order


def compute_lex_tables(tok_path: Path, bytelevel_utf8: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic canonical, 3-char suffix and 3-char prefix ID tables from tokenizer.json.

    With bytelevel_utf8=True, GPT-2 ByteLevel BPE bytes are decoded to strict UTF-8
    before NFKC + leading-space strip + casefold, recovering accented Iberian pairs
    while keeping incomplete UTF-8 fragments distinct.
    """
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    u2b = _gpt2_unicode_to_bytes() if bytelevel_utf8 else None
    canon_map: dict[str, int] = {}
    suf_map: dict[str, int] = {}
    pref_map: dict[str, int] = {}
    nxt_c, nxt_s, nxt_p = 2, 2, 2
    c_tbl = [0] * len(vocab)
    s_tbl = [0] * len(vocab)
    p_tbl = [0] * len(vocab)
    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            c_tbl[tid] = tid
            s_tbl[tid] = tid
            p_tbl[tid] = tid
            continue
        if bytelevel_utf8 and u2b is not None:
            try:
                raw_b = bytes(u2b[ch] for ch in tok_s)
                decoded = raw_b.decode("utf-8", errors="strict")
                c = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold().strip()
                if not c:
                    c = decoded.casefold()
                sf = c[-3:] if len(c) >= 3 else c
                pf = c[:3] if len(c) >= 3 else c
            except (KeyError, UnicodeDecodeError):
                c = f"__raw_frag_{tid}"
                sf = c
                pf = c
        else:
            c = unicodedata.normalize("NFKC", tok_s).replace("\u0120", "").replace("\u2581", "").lower().strip()
            if not c:
                c = tok_s
            sf = c[-3:] if len(c) >= 3 else c
            pf = c[:3] if len(c) >= 3 else c
        if c not in canon_map:
            canon_map[c] = nxt_c
            nxt_c += 1
        if sf not in suf_map:
            suf_map[sf] = nxt_s
            nxt_s += 1
        if pf not in pref_map:
            pref_map[pf] = nxt_p
            nxt_p += 1
        c_tbl[tid] = canon_map[c]
        s_tbl[tid] = suf_map[sf]
        p_tbl[tid] = pref_map[pf]
    return (
        torch.tensor(c_tbl, dtype=torch.long),
        torch.tensor(s_tbl, dtype=torch.long),
        torch.tensor(p_tbl, dtype=torch.long),
    )


class SharedMmapData:
    """Process-safe shared read-only mmap cache so 2-4 parallel workers share one OS page cache."""
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def ensure_shard(self, s: int) -> tuple[Path, Path, Path, int]:
        ready = self.cache_dir / f"shard_{s}.json"
        tok_f = self.cache_dir / f"shard_{s}_tokens.uint16"
        lang_f = self.cache_dir / f"shard_{s}_lang.int8"
        wiki_f = self.cache_dir / f"shard_{s}_wiki.uint8"
        if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
            meta = json.loads(ready.read_text())
            return tok_f, lang_f, wiki_f, int(meta["num_rows"])

        lock_p = self.cache_dir / f"shard_{s}.lock"
        with open(lock_p, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if ready.is_file():
                meta = json.loads(ready.read_text())
                return tok_f, lang_f, wiki_f, int(meta["num_rows"])
            fname = f"data/train-{s:05d}-of-00004.parquet"
            p = Path(hf_hub_download(DATA_REPO, fname, repo_type="dataset", revision=DATA_REV))
            if s in SHARD_SHAS and sha256_file(p) != SHARD_SHAS[s]:
                raise ValueError(f"Shard {s} SHA mismatch")
            avail = set(pq.ParquetFile(p).schema_arrow.names)
            cols = ["tokens"] + [c for c in ("lang", "source") if c in avail]
            tbl = pq.read_table(p, columns=cols)
            toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, T + 1).astype(np.uint16)
            n = toks.shape[0]
            lids = np.zeros(n, dtype=np.int8)
            is_w = np.zeros(n, dtype=np.uint8)
            lmap = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
            if "lang" in cols:
                for idx, l in enumerate(tbl.column("lang").combine_chunks().to_pylist()):
                    lids[idx] = lmap.get(str(l).lower(), 0)
            if "source" in cols:
                for idx, src in enumerate(tbl.column("source").combine_chunks().to_pylist()):
                    if "wiki" in str(src).lower():
                        is_w[idx] = 1

            t_tmp, l_tmp, w_tmp = tok_f.with_suffix(".tmp"), lang_f.with_suffix(".tmp"), wiki_f.with_suffix(".tmp")
            toks.tofile(t_tmp)
            lids.tofile(l_tmp)
            is_w.tofile(w_tmp)
            os.replace(t_tmp, tok_f)
            os.replace(l_tmp, lang_f)
            os.replace(w_tmp, wiki_f)
            r_tmp = ready.with_suffix(".tmp")
            r_tmp.write_text(json.dumps({"shard": s, "num_rows": n}) + "\n")
            os.replace(r_tmp, ready)
            return tok_f, lang_f, wiki_f, n

    def open_prefix(self, max_rows: int) -> tuple[list[tuple[np.memmap, int, int]], np.ndarray, np.ndarray]:
        """Returns mmap segments [(tok_mm, global_start, local_len), ...], lids[max_rows], is_w[max_rows]."""
        n_shards = (max_rows + 499_999) // 500_000
        segs = []
        l_parts, w_parts = [], []
        rem = max_rows
        g_off = 0
        for s in range(n_shards):
            tok_f, lang_f, wiki_f, n = self.ensure_shard(s)
            take = min(n, rem)
            tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, T + 1))
            l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
            w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
            segs.append((tok_mm, g_off, take))
            l_parts.append(np.array(l_mm[:take], dtype=np.int8))
            w_parts.append(np.array(w_mm[:take], dtype=np.bool_))
            g_off += take
            rem -= take
        return segs, np.concatenate(l_parts), np.concatenate(w_parts)

    def load_val_proxy(self, tok_path: Path, per_lang_wiki: int = 400, per_lang_web: int = 100) -> dict:
        """Zero-contamination stratified val proxy from LAST 100k rows of shard 3 (cached)."""
        vp = self.cache_dir / "val_proxy_v1.npz"
        if not vp.is_file():
            tok_f, lang_f, wiki_f, n = self.ensure_shard(3)
            lock_p = self.cache_dir / "val_proxy.lock"
            with open(lock_p, "w") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                if not vp.is_file():
                    tok_mm = np.memmap(tok_f, dtype=np.uint16, mode="r", shape=(n, T + 1))
                    l_mm = np.memmap(lang_f, dtype=np.int8, mode="r", shape=(n,))
                    w_mm = np.memmap(wiki_f, dtype=np.uint8, mode="r", shape=(n,))
                    start = max(0, n - 100_000)
                    counts = {(li, wi): 0 for li in range(4) for wi in (0, 1)}
                    limits = {1: per_lang_wiki, 0: per_lang_web}
                    picked = []
                    for idx in range(start, n):
                        li, wi = int(l_mm[idx]), int(w_mm[idx])
                        if counts[(li, wi)] < limits[wi]:
                            counts[(li, wi)] += 1
                            picked.append(idx)
                            if all(counts[(a, b)] >= limits[b] for a in range(4) for b in (0, 1)):
                                break
                    sel = np.array(picked, dtype=np.int64)
                    val_toks = np.array(tok_mm[sel], dtype=np.int32)
                    val_lids = np.array(l_mm[sel], dtype=np.int8)
                    val_is_w = np.array(w_mm[sel], dtype=np.int8)
                    raw = json.loads(tok_path.read_text(encoding="utf-8"))
                    vocab = raw["model"]["vocab"]
                    blen = np.zeros(len(vocab), dtype=np.float32)
                    for tok_str, tid in vocab.items():
                        blen[tid] = 0.0 if tid <= 1 else float(len(tok_str))
                    row_bytes = blen[val_toks[:, 1:]].sum(axis=1).astype(np.float64)
                    tmp = vp.with_name("val_proxy_v1.tmp.npz")
                    np.savez(tmp, tokens=val_toks, lids=val_lids, is_wiki=val_is_w, row_bytes=row_bytes)
                    os.replace(tmp, vp)
        z = np.load(vp)
        return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


def slice_mmap_rows(segs: list[tuple[np.memmap, int, int]], start: int, end: int) -> np.ndarray:
    """Zero-copy slice across 1 or 2 shard memmaps."""
    if len(segs) == 1:
        return np.asarray(segs[0][0][start:end], dtype=np.int64)
    out = []
    for mm, g0, length in segs:
        g1 = g0 + length
        a, b = max(start, g0), min(end, g1)
        if a < b:
            out.append(np.asarray(mm[a - g0 : b - g0], dtype=np.int64))
    return out[0] if len(out) == 1 else np.concatenate(out, axis=0)


def slice_wrapped_rows(segs, start: int, end: int, wrap_rows: int) -> np.ndarray:
    """Sequential rows with wrap-around at wrap_rows (repeated epochs in order)."""
    n = end - start
    if wrap_rows <= 0:
        return slice_mmap_rows(segs, start, end)
    a = start % wrap_rows
    first = min(n, wrap_rows - a)
    out = slice_mmap_rows(segs, a, a + first)
    if first < n:
        rest = slice_mmap_rows(segs, 0, n - first)
        out = np.concatenate([out, rest], axis=0)
    return out


def compute_row_weights_mmap(
    segs: list[tuple[np.memmap, int, int]],
    lids: np.ndarray,
    is_w: np.ndarray,
    lang_alpha: float,
    byte_lang_beta: float,
    wiki_boost: float,
    row_byte_norm: bool,
    byte_lut: np.ndarray | None,
) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array([
        ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
        for l in idx_to_lang
    ], dtype=np.float32)
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w, np.float32(wiki_boost), np.float32(1.0))
    if row_byte_norm and byte_lut is not None:
        # Compute mean bytes per token chunkwise over mmap without copying all tokens
        chunk = 50_000
        total = len(rw)
        for pos in range(0, total, chunk):
            end = min(total, pos + chunk)
            t_blk = slice_mmap_rows(segs, pos, end)[:, 1:]
            mean_b = byte_lut[t_blk].mean(axis=1)
            rw[pos:end] *= np.clip(4.0 / np.maximum(mean_b, 1.0), 0.5, 2.0).astype(np.float32)
    rw /= max(1e-8, float(rw.mean()))
    return rw


@torch.no_grad()
def eval_val_proxy(net: TelarLM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 8) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    toks, lids, is_w, row_bytes = val_bundle["tokens"], val_bundle["lids"], val_bundle["is_wiki"], val_bundle["row_bytes"]
    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
            _, tok_nll = net.objective(ids_in, y_tg)
        nll_sums[pos:end] = (tok_nll * (y_tg > 1).float()).sum(dim=-1).cpu().numpy().astype(np.float64)
    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    langs = ("es", "ca", "gl", "eu")
    out: dict = {"wiki": {}, "web": {}, "exam_mix": {}}
    for li, lang in enumerate(langs):
        for dom_name, dom_val in (("wiki", 1), ("web", 0)):
            m = (lids == li) & (is_w == dom_val)
            out[dom_name][lang] = round(float(nll_sums[m].sum()) / (ln2 * max(1.0, float(row_bytes[m].sum()))), 6)
        out["exam_mix"][lang] = round(0.824 * out["wiki"][lang] + 0.176 * out["web"][lang], 6)
    for grp in ("wiki", "web", "exam_mix"):
        dg = out[grp]
        out[f"weighted_{grp}"] = round(0.40 * dg["es"] + 0.20 * dg["ca"] + 0.20 * dg["gl"] + 0.20 * dg["eu"], 6)
    out["proxy_bpb_exam"] = out["weighted_exam_mix"]
    return out


def check_spark_thermal(threshold_c: float = 95.0):
    zones = sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))
    if not zones:
        return
    while True:
        max_c = 0.0
        for z in zones:
            try:
                val = int(z.read_text().strip()) / 1000.0
                if val > max_c:
                    max_c = val
            except OSError:
                pass
        if max_c < threshold_c:
            return
        print(f"Thermal guard pause: {max_c:.1f}C >= {threshold_c}C", flush=True)
        time.sleep(5.0)


def save_hf_checkpoint(net: TelarLM, state_dict: dict, tok_path: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    # Copy to CPU: transformers' save_pretrained pops from the dict; CPU copy avoids GPU OOM spikes.
    cpu_sd = {k: v.detach().to("cpu", copy=True) for k, v in state_dict.items()}
    net.save_pretrained(tmp, state_dict=cpu_sd, safe_serialization=True)
    shutil.copyfile(tok_path, tmp / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (tmp / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    # register_for_auto_class() makes save_pretrained copy the module itself.
    # Keep the exported file name explicit and self-contained for trust_remote_code.
    shutil.copyfile(SCRIPT_DIR / "model_telar.py", tmp / "model_telar.py")
    if (tmp / "modeling_faro.py").exists():
        (tmp / "modeling_faro.py").unlink()
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "model_telar.TelarConfig",
        "AutoModelForCausalLM": "model_telar.TelarLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def save_state_snapshot(dst_file: Path, step: int, elapsed_s: float, net: TelarLM, ema: dict, opt: FrontierOptim, swa_n: int = 0):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "swa_n": int(swa_n),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": {k: v.detach().cpu() for k, v in ema.items()},
        "opt": opt.state_dict(),
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_state_snapshot(src_file: Path, net: TelarLM, ema: dict, opt: FrontierOptim, device: str):
    payload = torch.load(src_file, map_location=device, weights_only=False)
    missing, unexpected = net.load_state_dict(payload["model"], strict=False)
    allowed_missing = {"cos", "sin", "tri", "log_dist_mat", "dist_buckets", "router_bias_init"}
    bad_missing = [k for k in missing if not (k in allowed_missing or k.endswith(".slot_arange"))]
    if bad_missing or unexpected:
        raise RuntimeError(f"snapshot key mismatch: missing={bad_missing} unexpected={unexpected}")
    if missing:
        print(f"WARNING: old snapshot missing {len(missing)} derived buffers; using fresh values", flush=True)
    if payload.get("ema"):
        for k, v in payload["ema"].items():
            ema[k].copy_(v.to(device))
    else:
        # Snapshot saved before the save_pretrained mutation fix: rebuild EMA from the model state.
        print("WARNING: empty ema in snapshot; initializing EMA from current model weights", flush=True)
        for k, v in payload["model"].items():
            ema[k].copy_(v.to(device))
    opt.load_state_dict(payload["opt"], device=device)
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0)), int(payload.get("swa_n", 0))

def _depth_source_sum(c: TelarConfig) -> int:
    if c.attn_res != "delta_block":
        return 0
    blocks = 1
    partial_exists = False
    total = 0
    for idx in range(c.num_hidden_layers):
        total += blocks + (1 if partial_exists else 0)  # attention sublayer
        total += blocks + 1                            # MLP sublayer after attention
        partial_exists = True
        if (idx + 1) % c.attn_res_block_layers == 0 or idx == c.num_hidden_layers - 1:
            blocks += 1
            partial_exists = False
    total += blocks                                     # final readout
    return total


def compute_budget(net: TelarLM, opt: FrontierOptim, batch: int, steps: int, seq_len: int, device: str) -> dict:
    c = net.config
    n_tot = sum(p.numel() for p in net.parameters())
    inactive = 0
    for layer in net.layers:
        if layer.router is not None:
            inactive += (c.moe_experts - c.moe_topk) * (
                layer.expand[0].weight.numel() + layer.reduce[0].weight.numel()
            )
    if getattr(net, "lex_embs", None) is not None:
        for tbl in net.lex_embs:
            inactive += (tbl.num_embeddings - 1) * tbl.embedding_dim
        if getattr(net, "uni_emb", None) is not None:
            inactive += (net.uni_emb.num_embeddings - 1) * net.uni_emb.embedding_dim
    if getattr(net, "lex_head", None) is not None and getattr(c, "lex_head", False):
        # hierarchical binary head: exactly depth=14 node rows are active per token
        inactive += max(0, (c.vocab_size - 1 - 14)) * c.hidden_size
    if getattr(net, "l3", None) is not None:
        for l3m in net.l3.values():
            # static token lookup: worst-case kmax rows active per token
            inactive += max(0, l3m.total_slots - l3m.kmax) * (l3m.d_in + l3m.d_emb)
    n_act = n_tot - inactive
    tokens = batch * seq_len * steps

    was_training = net.training
    net.train()
    ids = torch.randint(2, c.vocab_size, (1, seq_len), device=device)
    y = torch.randint(2, c.vocab_size, (1, seq_len), device=device)
    net.zero_grad(set_to_none=True)
    prev_force_exact = model_telar_mod._FORCE_EXACT_MOE
    model_telar_mod._FORCE_EXACT_MOE = True
    try:
        with sdpa_kernel(SDPBackend.MATH):
            with FlopCounterMode(display=False) as fc:
                loss, _ = net.objective(ids, y)
                loss.backward()
    finally:
        model_telar_mod._FORCE_EXACT_MOE = prev_force_exact
    net.zero_grad(set_to_none=True)
    if not was_training:
        net.eval()
    row_flops_math = int(fc.get_total_flops())
    eff_attn_d = c.telar_heads * (c.head_dim if c.telar_rope_overwrite else c.head_dim + c.rope_dim)
    upper_tri_sdpa = 6 * c.num_hidden_layers * eff_attn_d * seq_len * (seq_len - 1)
    row_flops_causal = max(0, row_flops_math - upper_tri_sdpa)

    # Conservative explicit elementwise / lookup / convolution accounting.
    attn_res_row = 0
    if c.attn_res == "delta_block":
        attn_res_row = 19 * c.hidden_size * _depth_source_sum(c) * seq_len
    canon_params = sum(p.numel() for name, p in net.named_parameters() if ".canon_" in name)
    canon_flops = 6 * canon_params * tokens
    spline_units = 0
    for layer in net.layers:
        if layer.ffn is not None and layer.ffn.spline_coeff is not None:
            spline_units += c.intermediate_size
        if layer.shared_ffn is not None and layer.shared_ffn.spline_coeff is not None:
            spline_units += c.moe_shared_dim
        if layer.router is not None and layer.moe_spline_coeff is not None:
            spline_units += c.moe_topk * c.moe_expert_dim
    spline_flops = 60 * spline_units * tokens
    gatedv_flops = 4 * c.telar_heads * c.head_dim * c.num_hidden_layers * tokens if getattr(c, "gated_v", False) else 0
    parglu_flops = 8 * c.telar_ffn_m_dim * c.num_hidden_layers * tokens if getattr(c, "parglu_m", False) else 0
    l3_flops = 0
    if getattr(net, "l3", None) is not None and len(net.l3):
        l3_flops = 16 * len(net.l3) * c.l3_kmax * (c.hidden_size + c.l3_demb) * tokens
    ctrl_flops = 0
    if getattr(net, "demand_ctrl", False):
        ctrl_flops = (24 * c.hidden_size + 8 * c.ctrl_du + 16 * c.telar_heads) * c.num_hidden_layers * tokens
    rosa_mult = (2 if getattr(c, "rosa_mid_canon", False) else 1) if c.rosa_layer0 else 0
    rosa_flops = 64 * rosa_mult * seq_len * tokens
    telar_m_flops = 8 * c.telar_heads * c.telar_slots * c.head_dim * c.num_hidden_layers * tokens
    extra_flops = (
        attn_res_row * batch * steps + canon_flops + spline_flops + gatedv_flops
        + parglu_flops + l3_flops + ctrl_flops + rosa_flops + telar_m_flops
    )
    ple_flops = 0
    if getattr(net, "lex_embs", None) is not None:
        ple_dim = c.lex_tables * c.lex_dim + c.uni_dim
        n_ple_sites = len(getattr(net, "ple_layers", ()))
        # Conservative pointwise accounting for sigmoid gates, products and RMSNorm
        # at every PLE site; dense matmuls are counted by FlopCounterMode.
        ple_flops = (12 * c.hidden_size + 8 * ple_dim) * n_ple_sites * tokens
        if getattr(net, "ple_split", False):
            ple_flops += (8 * c.hidden_size + 8 * ple_dim) * tokens
        if getattr(net, "ple_conv_h", None) is not None:
            ple_flops += 64 * ple_dim * tokens
        if getattr(net, "ple_in_h", None) is not None:
            ple_flops += (8 * c.hidden_size + 8 * ple_dim) * tokens
        if getattr(net, "ple_mf_q", None) is not None:
            n_mf = len(net.ple_mf_q)
            ple_flops += 32 * c.ple_mf_dim * n_mf * tokens
        if getattr(net, "ple_ctx_up", None) is not None:
            ple_flops += 16 * ple_dim * tokens
    extra_flops += ple_flops
    # Production CUDA path (SM80+) uses F.grouped_mm with exact active expert
    # assignments; CPU/old-GPU fallback uses the exact sorted loop.  No padding
    # reserve is needed for the declared run.
    moe_pad_reserve = 0
    unet_flops = 0
    if c.unet_skips:
        unet_flops = 12 * c.hidden_size * (c.num_hidden_layers // 2) * tokens
    extra_flops += unet_flops
    count_flops = 0
    if getattr(c, "count_embed", False):
        # conservative fwd+bwd weighted gather/reduce over J*K unembedding rows
        count_flops = 6 * int(c.count_num_orders) * int(c.count_k) * c.hidden_size * tokens
        extra_flops += count_flops
    if getattr(c, "lex_head", False):
        lex_head_flops = 6 * 14 * c.hidden_size * tokens
        extra_flops += lex_head_flops
    model_flops = row_flops_causal * batch * steps
    opt_flops = opt.total_flops(steps)
    adamw_flops = 10 * opt.n_adamw_params * steps if hasattr(opt, "n_adamw_params") else 0
    ema_flops = 3 * n_tot * steps
    n_tables = c.lex_tables if getattr(net, "lex_embs", None) is not None else 0
    if getattr(net, "lex_embs", None) is not None and c.uni_dim > 0:
        n_tables += 1
    idx_flops = 16 * tokens * n_tables
    total_flops_causal = model_flops + extra_flops + opt_flops + adamw_flops + ema_flops + idx_flops
    return dict(
        parametros=n_tot,
        activos=n_act,
        tokens=tokens,
        steps=steps,
        batch=batch,
        flops_6nd_active=6 * n_act * tokens,
        flops_measured=total_flops_causal,
        flops_measured_math_sdpa=row_flops_math * batch * steps + extra_flops + opt_flops + adamw_flops + ema_flops + idx_flops,
        breakdown=dict(
            row_flops_causal=row_flops_causal,
            model_and_attn=model_flops,
            attn_res_extra=attn_res_row * batch * steps,
            canon_conv=canon_flops,
            spline_kan=spline_flops,
            gatedv=gatedv_flops,
            parglu=parglu_flops,
            l3=l3_flops,
            ctrl=ctrl_flops,
            rosa=rosa_flops,
            telar_m=telar_m_flops,
            plector=ple_flops,
            unet=unet_flops,
            lex_head=(lex_head_flops if getattr(c, "lex_head", False) else 0),
            count_embed=count_flops,
            optimizer=opt_flops,
            adamw_optimizer=adamw_flops,
            ema=ema_flops,
            indices=idx_flops,
        ),
    )

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/pg_mmap_cache"))
    ap.add_argument("--track", choices=("minigolfo", "golfo"), default="minigolfo")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=1_888_000)
    ap.add_argument("--stop", type=int, default=None)
    # Architecture
    ap.add_argument("--layers", type=int, default=14)
    ap.add_argument("--d", type=int, default=320)
    ap.add_argument("--attn-dim", type=int, default=256)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=1216)
    ap.add_argument("--ffn-act", choices=("splinekan7", "splinekan5", "splinekan", "relu2"), default="splinekan7")
    ap.add_argument("--attn-res", choices=("delta_block", "none"), default="none")
    ap.add_argument("--attn-res-block-layers", type=int, default=4)
    ap.add_argument("--depth-route-dim", type=int, default=80)
    ap.add_argument("--gated-v", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rope-dim", type=int, default=64)
    ap.add_argument("--canon-conv", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--canon-mode", choices=("ac", "abcd"), default="abcd")
    ap.add_argument("--xsa", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gated", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--value-residual", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--intra-doc-mask", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lag2", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--esc-mix", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--rosa-layer0", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rosa-max-order", type=int, default=6)
    ap.add_argument("--rosa-mid-canon", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--moe-layers", type=str, default="0,1,2,3,4,5,6,7,8,9,10,11,12,13")
    ap.add_argument("--moe-experts", type=int, default=48)
    ap.add_argument("--moe-topk", type=int, default=3)
    ap.add_argument("--moe-shared", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--moe-shared-dim", type=int, default=448)
    ap.add_argument("--moe-shared-gate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--moe-expert-dim", type=int, default=256)
    ap.add_argument("--moe-bias-balance", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--moe-aux-weight", type=float, default=0.005)
    ap.add_argument("--moe-router-gamma", type=float, default=0.005)
    ap.add_argument("--router-warmup-steps", type=int, default=300)
    ap.add_argument("--router-warmup-mult", type=float, default=4.0)
    ap.add_argument("--ple-sites", type=int, default=13)
    ap.add_argument("--ple-input", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ple-conv", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ple-separate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ple-mf", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ple-mf-dim", type=int, default=32)
    ap.add_argument("--ple-ctx-gate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ple-ctx-rank", type=int, default=16)
    ap.add_argument("--unet-skips", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--telar-ffn-m-dim", type=int, default=256)
    ap.add_argument("--telar-slots", type=int, default=0)
    ap.add_argument("--telar-dr", type=int, default=0)
    ap.add_argument("--telar-rope-overwrite", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--loom-value-res", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--loom-x0-res", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--loom-gated-attn", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--loom-gated-attn-heads", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--loom-qk-norm", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--loom-hires-blocks", type=int, default=0)
    ap.add_argument("--loom-hires-n", type=int, default=2)
    ap.add_argument("--disp-loss", type=float, default=0.0)
    ap.add_argument("--disp-temp", type=float, default=1.0)
    ap.add_argument("--disp-samples", type=int, default=128)
    ap.add_argument("--disp-thr", type=float, default=1e-4)
    ap.add_argument("--lex-drop", type=float, default=0.1)
    ap.add_argument("--resid-drop", type=float, default=0.03)
    ap.add_argument("--parglu-m", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--l3-layers", type=str, default="")
    ap.add_argument("--l3-kmax", type=int, default=16)
    ap.add_argument("--l3-avg", type=float, default=8.0)
    ap.add_argument("--l3-alpha", type=float, default=0.5)
    ap.add_argument("--l3-demb", type=int, default=128)
    ap.add_argument("--l3-dup", type=int, default=1024)
    ap.add_argument("--l3-drop", type=float, default=0.0)
    ap.add_argument("--demand-ctrl", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--ctrl-source", choices=("lex", "conv", "both"), default="both")
    ap.add_argument("--ctrl-alpha-max", type=float, default=0.3)
    ap.add_argument("--ctrl-g-min", type=float, default=0.05)
    ap.add_argument("--ctrl-beta-init", type=float, default=-1.0)
    ap.add_argument("--ctrl-du", type=int, default=64)
    ap.add_argument("--lex-tables", type=int, default=8)
    ap.add_argument("--lex-buckets", type=int, default=262144)
    ap.add_argument("--lex-dim", type=int, default=96)
    ap.add_argument("--lex-bytelevel", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--uni-dim", type=int, default=32)
    ap.add_argument("--ple-rank-h", type=int, default=32)
    ap.add_argument("--ple-rank-u", type=int, default=16)
    ap.add_argument("--pointer", type=int, default=128)
    ap.add_argument("--pointer-heads", type=int, default=4)
    ap.add_argument("--pointer-scale", type=float, default=1.65)
    ap.add_argument("--pointer-dist-buckets", type=int, default=32)
    ap.add_argument("--pointer-null-key", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pointer-freq-bias", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pointer-lex-bias", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--adaptive-output", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--suffix-branch", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--suffix-discount-v5", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--canon-suffix-branch", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pointer-multilayer", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--suffix-recency-decay", type=float, default=0.5)
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--logit-calib", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lex-head", action="store_true")
    ap.add_argument("--count-table-dir", type=Path, default=None)
    ap.add_argument("--count-num-orders", type=int, default=4)
    ap.add_argument("--count-k", type=int, default=8)
    ap.add_argument("--count-max-order", type=int, default=4)
    ap.add_argument("--count-amp", action="store_true")
    # Optimizer & schedule (Pícaro-v2 best practices, adapted to Faro)
    ap.add_argument("--lr-muon", type=float, default=0.016)
    ap.add_argument("--lr-tokens", type=float, default=0.009)
    ap.add_argument("--lr-pairs", type=float, default=0.008)
    ap.add_argument("--lr-l3", type=float, default=0.0)
    ap.add_argument("--antimem", action="store_true")
    ap.add_argument("--antimem-lex-max", type=float, default=0.22)
    ap.add_argument("--antimem-resid-max", type=float, default=0.055)
    ap.add_argument("--wd-pairs-repeat", type=float, default=0.0)
    ap.add_argument("--l3-adamw", action="store_true")
    ap.add_argument("--lr-head", type=float, default=0.0018)
    ap.add_argument("--lr-scalar", type=float, default=0.006)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--wd-tokens", type=float, default=0.0)
    ap.add_argument("--wd-pairs", type=float, default=0.0)
    ap.add_argument("--wd-head", type=float, default=0.02)
    ap.add_argument("--ns-iters", type=int, default=5)
    ap.add_argument("--expert-ns-iters", type=int, default=3)
    ap.add_argument("--polar-express", action="store_true")
    ap.add_argument("--normuon", action="store_true")
    ap.add_argument("--normuon-v4", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--normuon-power", type=float, default=0.25)
    ap.add_argument("--beta2-base", type=float, default=0.96)
    ap.add_argument("--beta2-ref-batch", type=float, default=100.0)
    ap.add_argument("--expert-opt", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--cautious-wd", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--decay-frac", type=float, default=0.40)
    ap.add_argument("--decay-shape", choices=("linear", "sqrt", "cosine"), default="sqrt")
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=0.002)
    ap.add_argument("--ema-mode", choices=("ema", "swa_tail"), default="ema")
    # Objective weighting
    ap.add_argument("--lang-alpha", type=float, default=0.60)
    ap.add_argument("--byte-lang-beta", type=float, default=0.50)
    ap.add_argument("--lang-ramp-frac", type=float, default=0.55)
    ap.add_argument("--wiki-boost", type=float, default=1.60)
    ap.add_argument("--domain-anneal", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--anneal-phase1-frac", type=float, default=0.60)
    ap.add_argument("--anneal-phase2-frac", type=float, default=0.80)
    ap.add_argument("--lang-alpha-cool", type=float, default=0.85)
    ap.add_argument("--byte-lang-beta-cool", type=float, default=0.70)
    ap.add_argument("--wiki-boost-cool", type=float, default=3.00)
    ap.add_argument("--lang-alpha-cool3", type=float, default=0.95)
    ap.add_argument("--byte-lang-beta-cool3", type=float, default=0.85)
    ap.add_argument("--wiki-boost-cool3", type=float, default=5.50)
    ap.add_argument("--z-loss-cool-scale", type=float, default=0.5)
    ap.add_argument("--wiki-tail-boost", type=float, default=1.0)
    ap.add_argument("--tail-only-obj", action="store_true")
    ap.add_argument("--row-byte-norm", action="store_true")
    ap.add_argument("--global-rw-norm", action=argparse.BooleanOptionalAction, default=True)
    # Runtime
    ap.add_argument("--save-branch-pct", type=int, default=0)
    ap.add_argument("--branch-from", type=Path, default=None)
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--save-raw-ck100", action="store_true")
    ap.add_argument("--resume-every-min", type=float, default=10.0)
    ap.add_argument("--wrap-rows", type=int, default=0)
    ap.add_argument("--init-hf", type=Path, default=None)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--commit-trigger", type=Path, default=None)
    ap.add_argument("--deadline-epoch", type=float, default=0.0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--byte-weight", action="store_true")
    ap.add_argument("--tok-noise", type=float, default=0.0)
    ap.add_argument("--tok-noise-repeat", action="store_true")
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--thermal-guard", action="store_true")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.0)
    ap.add_argument("--allow-over-cap", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    return ap

def run_training(args: argparse.Namespace) -> dict:
    if args.device != "auto":
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.gpu_mem_frac > 0.0:
            torch.cuda.set_per_process_memory_fraction(float(args.gpu_mem_frac), 0)
    args.out.mkdir(parents=True, exist_ok=True)
    cap_flops = TRACK_CAPS[args.track]

    if args.smoke:
        seq_len = 32
        steps = 8
        batch, micro = 4, 2
        cfg = TelarConfig(
            vocab_size=256, hidden_size=64, num_hidden_layers=2,
            intermediate_size=96, attn_dim=64, head_dim=16, num_kv_heads=2,
            ffn_act=args.ffn_act, attn_res=args.attn_res, attn_res_block_layers=args.attn_res_block_layers,
            depth_route_dim=min(args.depth_route_dim, 64), gated_v=args.gated_v, rope_dim=8,
            canon_conv=args.canon_conv, canon_mode=args.canon_mode,
            xsa=args.xsa, gated=args.gated, value_residual=args.value_residual,
            intra_doc_mask=args.intra_doc_mask, lag2=args.lag2, esc_mix=args.esc_mix,
            rosa_layer0=args.rosa_layer0, rosa_max_order=args.rosa_max_order, rosa_mid_canon=args.rosa_mid_canon,
            moe_layers=(0, 1), moe_experts=4, moe_topk=2, moe_shared=True,
            moe_shared_dim=32, moe_expert_dim=32, moe_shared_gate=args.moe_shared_gate,
            moe_bias_balance=True, moe_aux_weight=args.moe_aux_weight,
            lex_tables=2, lex_buckets=256, lex_dim=16, lex_bytelevel=False, uni_dim=8,
            ple_sites=min(1, args.layers), ple_input=args.ple_input, ple_conv=args.ple_conv,
            ple_separate=args.ple_separate, ple_mf=args.ple_mf, ple_mf_dim=min(8, args.ple_mf_dim),
            ple_ctx_gate=args.ple_ctx_gate, ple_ctx_rank=8, ple_rank_h=8, ple_rank_u=4,
            unet_skips=args.unet_skips,
            pointer=32, pointer_heads=2, pointer_multilayer=False, pointer_dist_buckets=8,
            pointer_null_key=args.pointer_null_key, pointer_freq_bias=args.pointer_freq_bias,
            pointer_lex_bias=args.pointer_lex_bias, adaptive_output=args.adaptive_output,
            suffix_branch=args.suffix_branch, suffix_discount_v5=args.suffix_discount_v5,
            canon_suffix_branch=False, suffix_recency_decay=args.suffix_recency_decay,
            z_loss_weight=args.z_loss, logit_calib=args.logit_calib,
            telar_ffn_m_dim=32, telar_slots=4, telar_dr=8,
            telar_rope_overwrite=args.telar_rope_overwrite,
            loom_value_res=args.loom_value_res,
            loom_x0_res=args.loom_x0_res,
            loom_gated_attn=args.loom_gated_attn,
            loom_gated_attn_heads=args.loom_gated_attn_heads,
            loom_qk_norm=args.loom_qk_norm,
            loom_hires_blocks=args.loom_hires_blocks,
            loom_hires_n=args.loom_hires_n,
            disp_loss_weight=args.disp_loss,
            disp_temp=args.disp_temp,
            disp_samples=args.disp_samples,
            disp_thr=args.disp_thr,
            lex_drop=args.lex_drop, resid_drop=args.resid_drop,
            parglu_m=args.parglu_m,
            l3_layers=tuple(int(x) for x in args.l3_layers.split(",") if x.strip()),
            l3_kmax=min(args.l3_kmax, 4), l3_demb=min(args.l3_demb, 16), l3_dup=min(args.l3_dup, 64),
            l3_counts=[2] * 256, l3_drop=args.l3_drop,
            demand_ctrl=args.demand_ctrl, ctrl_source=args.ctrl_source,
            ctrl_alpha_max=args.ctrl_alpha_max, ctrl_g_min=args.ctrl_g_min,
            ctrl_beta_init=args.ctrl_beta_init, ctrl_du=min(args.ctrl_du, 16),
            max_position_embeddings=seq_len,
        )
        rng = np.random.default_rng(args.seed)
        synth_toks = rng.integers(0, 256, size=(steps * batch, seq_len + 1), dtype=np.int64)
        segs = None
        row_weights = np.ones((steps * batch,), dtype=np.float32)
        row_weights_cool = None
        lang_ids = (np.arange(steps * batch) % 4).astype(np.int8)
        is_wiki = ((np.arange(steps * batch) % 5) == 0)
        tok_path = None
        val_bundle = {
            "tokens": rng.integers(2, 256, size=(32, seq_len + 1), dtype=np.int32),
            "lids": (np.arange(32) % 4).astype(np.int8),
            "is_wiki": ((np.arange(32) // 4) % 2).astype(np.int8),
            "row_bytes": np.full((32,), float(seq_len * 3.8), dtype=np.float64),
        }
    else:
        seq_len = T
        batch = args.batch
        micro = min(args.micro, batch)
        while batch % micro != 0 and micro > 1:
            micro -= 1
        steps = args.max_rows // batch
        tok_path = ensure_tokenizer(args.cache_dir)
        mmap_data = SharedMmapData(args.cache_dir)
        data_rows = args.wrap_rows if args.wrap_rows > 0 else steps * batch
        segs, lang_ids, is_wiki = mmap_data.open_prefix(data_rows)
        byte_lut = compute_token_byte_lengths(tok_path) if (args.row_byte_norm or args.byte_weight) else None
        byte_lut_t = torch.from_numpy(byte_lut.astype(np.float32)).to(device) if args.byte_weight else None
        row_weights = compute_row_weights_mmap(
            segs, lang_ids, is_wiki, args.lang_alpha, args.byte_lang_beta,
            args.wiki_boost, args.row_byte_norm, byte_lut,
        )
        row_weights_cool = None
        row_weights_cool3 = None
        if args.domain_anneal:
            row_weights_cool = compute_row_weights_mmap(
                segs, lang_ids, is_wiki, args.lang_alpha_cool, args.byte_lang_beta_cool,
                args.wiki_boost_cool, args.row_byte_norm, byte_lut,
            )
            row_weights_cool3 = compute_row_weights_mmap(
                segs, lang_ids, is_wiki, args.lang_alpha_cool3, args.byte_lang_beta_cool3,
                args.wiki_boost_cool3, args.row_byte_norm, byte_lut,
            )
        val_bundle = mmap_data.load_val_proxy(tok_path) if args.eval_proxy else None
        lex_order = compute_lex_order(tok_path) if args.lex_head else None
        synth_toks = None
        moe_layers = tuple(int(x) for x in args.moe_layers.split(",") if x.strip())
        l3_layers = tuple(int(x) for x in args.l3_layers.split(",") if x.strip())
        l3_counts = None
        if l3_layers:
            first_mm, _, first_take = segs[0]
            nrows_freq = min(int(first_take), 500_000)
            freq = np.bincount(np.asarray(first_mm[:nrows_freq]).ravel(), minlength=16384).astype(np.float64)
            l3_counts = alloc_counts_from_freq(
                freq, 16384, kmax=args.l3_kmax, avg_slots=args.l3_avg, alpha=args.l3_alpha
            )
            print(f"L3 allocation: layers={l3_layers} kmax={args.l3_kmax} total_slots={sum(l3_counts)}", flush=True)
        cfg = TelarConfig(
            vocab_size=16384, hidden_size=args.d, num_hidden_layers=args.layers,
            intermediate_size=args.ffn, attn_dim=args.attn_dim, head_dim=args.head_dim, num_kv_heads=args.kv_heads,
            ffn_act=args.ffn_act, attn_res=args.attn_res, attn_res_block_layers=args.attn_res_block_layers,
            depth_route_dim=args.depth_route_dim, gated_v=args.gated_v, rope_dim=args.rope_dim,
            canon_conv=args.canon_conv, canon_mode=args.canon_mode,
            xsa=args.xsa, gated=args.gated, value_residual=args.value_residual,
            intra_doc_mask=args.intra_doc_mask, lag2=args.lag2, esc_mix=args.esc_mix,
            rosa_layer0=args.rosa_layer0, rosa_max_order=args.rosa_max_order, rosa_mid_canon=args.rosa_mid_canon,
            moe_layers=moe_layers, moe_experts=args.moe_experts, moe_topk=args.moe_topk,
            moe_shared=args.moe_shared, moe_shared_dim=args.moe_shared_dim, moe_expert_dim=args.moe_expert_dim,
            moe_shared_gate=args.moe_shared_gate, moe_bias_balance=args.moe_bias_balance,
            moe_aux_weight=args.moe_aux_weight,
            lex_tables=args.lex_tables, lex_buckets=args.lex_buckets, lex_dim=args.lex_dim,
            lex_bytelevel=args.lex_bytelevel, uni_dim=args.uni_dim,
            ple_sites=args.ple_sites, ple_input=args.ple_input, ple_conv=args.ple_conv,
            ple_separate=args.ple_separate, ple_mf=args.ple_mf, ple_mf_dim=args.ple_mf_dim,
            ple_ctx_gate=args.ple_ctx_gate, ple_ctx_rank=args.ple_ctx_rank,
            ple_rank_h=args.ple_rank_h, ple_rank_u=args.ple_rank_u,
            unet_skips=args.unet_skips,
            pointer=args.pointer, pointer_heads=args.pointer_heads, pointer_scale=args.pointer_scale,
            pointer_dist_buckets=args.pointer_dist_buckets, pointer_null_key=args.pointer_null_key,
            pointer_freq_bias=args.pointer_freq_bias, pointer_lex_bias=args.pointer_lex_bias,
            pointer_multilayer=args.pointer_multilayer,
            adaptive_output=args.adaptive_output, suffix_branch=args.suffix_branch,
            suffix_discount_v5=args.suffix_discount_v5, canon_suffix_branch=args.canon_suffix_branch,
            suffix_recency_decay=args.suffix_recency_decay,
            z_loss_weight=args.z_loss, logit_calib=args.logit_calib,
            lex_head=args.lex_head, lex_order=lex_order,
            count_embed=args.count_table_dir is not None,
            count_num_orders=args.count_num_orders, count_k=args.count_k, count_amp=args.count_amp,
            telar_ffn_m_dim=args.telar_ffn_m_dim, telar_slots=args.telar_slots, telar_dr=args.telar_dr,
            telar_rope_overwrite=args.telar_rope_overwrite,
            loom_value_res=args.loom_value_res,
            loom_x0_res=args.loom_x0_res,
            loom_gated_attn=args.loom_gated_attn,
            loom_gated_attn_heads=args.loom_gated_attn_heads,
            loom_qk_norm=args.loom_qk_norm,
            loom_hires_blocks=args.loom_hires_blocks,
            loom_hires_n=args.loom_hires_n,
            disp_loss_weight=args.disp_loss,
            disp_temp=args.disp_temp,
            disp_samples=args.disp_samples,
            disp_thr=args.disp_thr,
            lex_drop=args.lex_drop, resid_drop=args.resid_drop,
            parglu_m=args.parglu_m,
            l3_layers=l3_layers, l3_kmax=args.l3_kmax, l3_demb=args.l3_demb,
            l3_dup=args.l3_dup, l3_counts=l3_counts, l3_drop=args.l3_drop,
            demand_ctrl=args.demand_ctrl, ctrl_source=args.ctrl_source,
            ctrl_alpha_max=args.ctrl_alpha_max, ctrl_g_min=args.ctrl_g_min,
            ctrl_beta_init=args.ctrl_beta_init, ctrl_du=args.ctrl_du,
            max_position_embeddings=T,
        )
    torch.manual_seed(args.seed)
    net = TelarLM(cfg).to(device).train()
    if cfg.lex_tables > 0 and tok_path is not None:
        c_tbl, s_tbl, p_tbl = compute_lex_tables(tok_path, bytelevel_utf8=cfg.lex_bytelevel)
        net.canon_table.copy_(c_tbl.to(device))
        net.suffix_table.copy_(s_tbl.to(device))
        net.prefix_table.copy_(p_tbl.to(device))
    initial_start = 0
    if args.init_hf is not None and tok_path is not None:
        from safetensors.torch import load_file
        init_sd = load_file(str(Path(args.init_hf) / "model.safetensors"))
        net.load_state_dict(init_sd, strict=True)
        initial_start = int(args.start_step)
        print(f"INIT_HF {args.init_hf} at start_step={initial_start}", flush=True)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    warmup = max(1, round(30 * (25.0 / batch))) if not args.smoke else 2
    ramp = max(1, round(1000 * (25.0 / batch))) if not args.smoke else 4
    opt = FrontierOptim(
        net, batch=batch, lr_muon=args.lr_muon, lr_tokens=args.lr_tokens, lr_pairs=args.lr_pairs,
        lr_head=args.lr_head, lr_scalar=args.lr_scalar, lr_l3=args.lr_l3,
        wd_muon=args.wd_muon, wd_tokens=args.wd_tokens, wd_pairs=args.wd_pairs, wd_head=args.wd_head,
        ns_iters=args.ns_iters, expert_ns_iters=args.expert_ns_iters, polar_express=args.polar_express,
        normuon=args.normuon, normuon_v4=args.normuon_v4, normuon_power=args.normuon_power,
        beta2_base=args.beta2_base, beta2_ref_batch=args.beta2_ref_batch,
        warmup=warmup, ramp=ramp, decay_frac=args.decay_frac, decay_shape=args.decay_shape,
        floor=args.lr_floor, expert_opt=args.expert_opt, cautious_wd=args.cautious_wd, l3_adamw=args.l3_adamw,
    )

    wd_pair_groups = [
        g for g in opt.adam.param_groups
        if args.wd_pairs_repeat > 0.0 and abs(g.get("peak", -1.0) - args.lr_pairs) < 1e-12
    ]
    budget = compute_budget(net, opt, batch, steps, seq_len, device)
    print("BUDGET:", json.dumps(budget), flush=True)
    if not args.smoke and not args.allow_over_cap and (
        budget["flops_measured"] > cap_flops or budget["flops_6nd_active"] > cap_flops
    ):
        raise ValueError(f"Over {args.track} cap: {budget['flops_measured']} / {budget['flops_6nd_active']} > {cap_flops}")

    # Load from local _resume/ first, else from --branch-from (75% plateau branch)
    start_step, elapsed_prev, swa_n = initial_start, 0.0, 0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev, swa_n = load_state_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED {args.out.name} from step {start_step}/{steps}", flush=True)
    elif args.branch_from is not None and args.branch_from.is_file():
        start_step, _, _ = load_state_snapshot(args.branch_from, net, ema, opt, device)
        # On cooldown branch, reset EMA/SWA accumulator cleanly to branch point if swa_tail
        if args.ema_mode == "swa_tail":
            for k, v in net.state_dict().items():
                ema[k].copy_(v)
            swa_n = 1
        print(f"BRANCHED {args.out.name} from {args.branch_from} at step {start_step}/{steps}", flush=True)

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    branch_step = max(1, steps * args.save_branch_pct // 100) if args.save_branch_pct > 0 else -1
    stop = args.stop if args.stop is not None else steps

    if not args.no_compile and device.startswith("cuda"):
        obj_fn = torch.compile(net.objective, dynamic=False)
    else:
        obj_fn = net.objective
    z_scale_t = torch.ones((), device=device, dtype=torch.float32)
    lex_drop_t = torch.zeros((), device=device, dtype=torch.float32)
    resid_drop_t = torch.zeros((), device=device, dtype=torch.float32)

    meta = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, budget=budget)
    tmp_r = args.out / "receta.json.tmp"
    tmp_r.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp_r, args.out / "receta.json")

    sd_now = net.state_dict()
    fp_keys = [k for k, v in sd_now.items() if v.is_floating_point()]
    params = [sd_now[k] for k in fp_keys]
    ema_vals = [ema[k] for k in fp_keys]
    l3_drop_val = float(args.l3_drop)
    repeat_start_row = int(args.wrap_rows) if args.wrap_rows > 0 else 10**18
    count_lookup = None
    if args.count_table_dir is not None:
        from count_table import CountLookup
        count_lookup = CountLookup(
            args.count_table_dir, K=args.count_k, N_max=args.count_max_order,
            num_orders=args.count_num_orders,
        )
        print(f"COUNT lookup enabled: {args.count_table_dir} K={args.count_k} J={args.count_num_orders} Nmax={args.count_max_order}", flush=True)

    t0 = time.monotonic()
    last_therm = t0
    last_resume = t0
    resume_interval_s = max(0.0, float(args.resume_every_min) * 60.0)
    commit_trigger: Path | None = getattr(args, "commit_trigger", None)
    deadline_epoch = float(getattr(args, "deadline_epoch", 0.0))

    def _touch_commit():
        if commit_trigger is not None:
            try:
                commit_trigger.parent.mkdir(parents=True, exist_ok=True)
                commit_trigger.write_text(f"{time.time():.3f}\n", encoding="utf-8")
            except OSError:
                pass

    preempt_flag = [False]
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _on_preempt(signum, _frame):
        preempt_flag[0] = True
        print(f"PREEMPT SIGNAL {signum} received on {args.out.name}; will save _resume after current step", flush=True)

    signal.signal(signal.SIGTERM, _on_preempt)
    signal.signal(signal.SIGINT, _on_preempt)

    decay_start = int(steps * (1.0 - args.decay_frac))
    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]
    preempted_at = None

    try:
        with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1) as stream:
            for i in range(start_step, stop):
                step = i + 1
                if args.thermal_guard and (time.monotonic() - last_therm) >= 1.0:
                    check_spark_thermal(95.0)
                    last_therm = time.monotonic()
                net.zero_grad(set_to_none=True)
                loss_acc = torch.zeros((), device=device)
                unw_acc = 0.0

                s_idx, e_idx = i * batch, step * batch
                if args.wrap_rows > 0 and synth_toks is None:
                    row_idx = np.arange(s_idx, e_idx) % args.wrap_rows
                    tok_np = slice_wrapped_rows(segs, s_idx, e_idx, args.wrap_rows)
                else:
                    row_idx = None
                    tok_np = synth_toks[s_idx:e_idx] if synth_toks is not None else slice_mmap_rows(segs, s_idx, e_idx)
                def _rows(arr):
                    return arr[row_idx] if row_idx is not None else arr[s_idx:e_idx]
                frac_step = step / max(1.0, float(steps))
                z_scale = 1.0
                if args.domain_anneal and row_weights_cool is not None:
                    a = args.anneal_phase1_frac
                    b = max(a + 1e-6, min(args.anneal_phase2_frac, 1.0))
                    if frac_step <= a:
                        p1 = min(1.0, frac_step / max(1e-9, a))
                        rw_np = ((1.0 - p1) + p1 * _rows(row_weights)).astype(np.float32)
                    elif frac_step <= b:
                        p2 = (frac_step - a) / max(1e-9, b - a)
                        rw_np = ((1.0 - p2) * _rows(row_weights) + p2 * _rows(row_weights_cool)).astype(np.float32)
                    else:
                        p3 = (frac_step - b) / max(1e-9, 1.0 - b)
                        rw_np = ((1.0 - p3) * _rows(row_weights_cool) + p3 * _rows(row_weights_cool3)).astype(np.float32)
                    if frac_step > a:
                        pz = min(1.0, (frac_step - a) / max(1e-9, 1.0 - a))
                        z_scale = 1.0 - (1.0 - args.z_loss_cool_scale) * pz
                    if not args.global_rw_norm:
                        rw_np = (rw_np / max(1e-6, float(rw_np.mean()))).astype(np.float32)
                elif args.tail_only_obj and i < decay_start:
                    rw_np = np.ones((e_idx - s_idx,), dtype=np.float32)
                else:
                    rw_np = _rows(row_weights)
                    if args.lang_ramp_frac > 0.0 and not args.tail_only_obj:
                        # Progressive ramp 1.0 -> row_weights over first lang_ramp_frac of steps
                        ramp_p = min(1.0, (i + 1) / max(1.0, steps * args.lang_ramp_frac))
                        rw_np = ((1.0 - ramp_p) + ramp_p * rw_np).astype(np.float32)
                        if not args.global_rw_norm:
                            rw_np = (rw_np / max(1e-6, float(rw_np.mean()))).astype(np.float32)
                if (not args.domain_anneal or row_weights_cool is None) and args.wiki_tail_boost != 1.0 and i >= decay_start:
                    wk_np = _rows(is_wiki)
                    rw_np = rw_np * np.where(wk_np, np.float32(args.wiki_tail_boost), np.float32(1.0))
                    rw_np = rw_np / max(1e-6, float(rw_np.mean()))
                lid_np = _rows(lang_ids)
                count_np = None
                if count_lookup is not None:
                    ct_np, cs_np = count_lookup.lookup_tokens(tok_np[:, :-1])
                    count_np = (ct_np.astype(np.int64), cs_np.astype(np.float32))
                z_scale_t.fill_(z_scale)
                # AntiMem-style repeat-epoch dropout ramp (off in first epoch; peak mid repeat epoch; anneal to 0)
                cur_wd_pairs = args.wd_pairs
                if args.antimem and i * batch >= repeat_start_row and args.max_rows > repeat_start_row:
                    rp = min(1.0, max(0.0, (i * batch - repeat_start_row) / float(args.max_rows - repeat_start_row)))
                    if rp <= 0.35:
                        fac = rp / 0.35
                        cur_lex = args.lex_drop * (1.0 - fac) + args.antimem_lex_max * fac
                        cur_res = args.resid_drop * (1.0 - fac) + args.antimem_resid_max * fac
                    elif rp <= 0.75:
                        cur_lex = args.antimem_lex_max
                        cur_res = args.antimem_resid_max
                    else:
                        fac = max(0.0, (1.0 - rp) / 0.25)
                        cur_lex = args.antimem_lex_max * fac
                        cur_res = args.antimem_resid_max * fac
                    if args.wd_pairs_repeat > 0.0:
                        if rp <= 0.35:
                            cur_wd_pairs = args.wd_pairs + (args.wd_pairs_repeat - args.wd_pairs) * (rp / 0.35)
                        elif rp <= 0.75:
                            cur_wd_pairs = args.wd_pairs_repeat
                        else:
                            cur_wd_pairs = args.wd_pairs_repeat + (args.wd_pairs - args.wd_pairs_repeat) * ((rp - 0.75) / 0.25)
                else:
                    cur_lex = args.lex_drop
                    cur_res = args.resid_drop
                lex_drop_t.fill_(float(cur_lex))
                resid_drop_t.fill_(float(cur_res))
                if args.antimem and args.wd_pairs_repeat > 0.0:
                    for g in wd_pair_groups:
                        g["weight_decay"] = float(cur_wd_pairs)
                if getattr(net, "l3", None) is not None and l3_drop_val > 0.0:
                    dnow = l3_drop_val if (i * batch >= repeat_start_row) else 0.0
                    for l3m in net.l3.values():
                        l3m.drop = dnow

                for m0 in range(0, batch, micro):
                    m1 = m0 + micro
                    b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                    b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                    b_in = b_tok[:, :-1]
                    if args.tok_noise > 0.0 and (not args.tok_noise_repeat or i * batch >= repeat_start_row):
                        nm = torch.rand(b_in.shape, device=device) < args.tok_noise
                        nm &= (b_in != net.config.eos_token_id)
                        rnd = torch.randint(2, net.config.vocab_size, b_in.shape, device=device, dtype=b_in.dtype)
                        b_in = torch.where(nm, rnd, b_in)
                    if count_np is not None:
                        cnt_tok = torch.from_numpy(count_np[0][m0:m1]).to(device, non_blocking=True)
                        cnt_sc = torch.from_numpy(count_np[1][m0:m1]).to(device, non_blocking=True)
                    else:
                        cnt_tok = None
                        cnt_sc = None
                    with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                        b_tw = byte_lut_t[b_tok[:, 1:]] if byte_lut_t is not None else None
                        part, tok_nll = obj_fn(
                            b_in, b_tok[:, 1:], row_weights=b_rw,
                            global_rw_norm=args.global_rw_norm, z_loss_scale=z_scale_t,
                            tok_weights=b_tw, lex_drop_t=lex_drop_t, resid_drop_t=resid_drop_t,
                            count_tokens=cnt_tok, count_scores=cnt_sc,
                        )
                        scaled = part * (micro / batch)
                    scaled.backward()
                    loss_acc += scaled.detach()
                    rn = tok_nll.mean(dim=-1).cpu().numpy()
                    unw_acc += float(rn.mean()) * (micro / batch)
                    for lv, nv in zip(lid_np[m0:m1], rn):
                        lang_sum[int(lv)] += float(nv)
                        lang_cnt[int(lv)] += 1

                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                lr = opt.step(i, steps)
                frac_i = i / max(1, steps - 1)
                f_end, f_start = 0.90, 0.85
                base_gamma = args.moe_router_gamma * (args.router_warmup_mult if i < args.router_warmup_steps else 1.0)
                if frac_i < f_start:
                    gamma = base_gamma
                elif frac_i < f_end:
                    gamma = base_gamma * (f_end - frac_i) / max(1e-6, f_end - f_start)
                else:
                    gamma = 0.0
                net.update_router_biases(gamma)
                if args.ema_mode == "swa_tail" and i >= decay_start:
                    swa_n += 1
                    alpha = 1.0 / swa_n
                else:
                    alpha = max(1.0 / step, args.ema_rate)
                torch._foreach_lerp_(ema_vals, params, alpha)

                if step == branch_step:
                    b_path = args.out / f"branch_{args.save_branch_pct}" / "state.pt"
                    save_state_snapshot(b_path, step, elapsed_prev + (time.monotonic() - t0), net, ema, opt, swa_n)
                    _touch_commit()
                    print(f"Saved cooldown branch snapshot at step {step}/{steps} -> {b_path}", flush=True)

                if step <= 3 or step % 100 == 0 or step in cuts or step == stop:
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    elapsed = elapsed_prev + (time.monotonic() - t0)
                    rec = dict(
                        step=step, tokens=step * batch * seq_len,
                        loss=round(float(loss_acc), 5), unw_nll=round(unw_acc, 5),
                        lang_nll={l: round(lang_sum[k] / max(1, lang_cnt[k]), 5) for k, l in enumerate(("es", "ca", "gl", "eu"))},
                        grad=round(float(grad), 4), lr=round(lr, 7), sec=round(elapsed, 2),
                        vram_gib=round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2),
                    )
                    lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                    line = json.dumps(rec)
                    print(line, file=stream)
                    print(line, flush=True)
                    if resume_interval_s > 0.0 and step < stop and (time.monotonic() - last_resume) >= resume_interval_s:
                        save_state_snapshot(resume_file, step, elapsed, net, ema, opt, swa_n)
                        _touch_commit()
                        last_resume = time.monotonic()

                if not args.smoke and step in cuts:
                    ck_name = f"ck_{cuts[step]:03d}"
                    save_hf_checkpoint(net, ema, tok_path, args.out / ck_name)
                    if args.save_raw_ck100 and cuts[step] == 100:
                        save_hf_checkpoint(net, net.state_dict(), tok_path, args.out / "ck_100_raw")
                    _touch_commit()
                    print(f"Saved HF checkpoint {ck_name}", flush=True)

                if step < stop and (preempt_flag[0] or (deadline_epoch > 0.0 and time.time() >= deadline_epoch)):
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    elapsed = elapsed_prev + (time.monotonic() - t0)
                    save_state_snapshot(resume_file, step, elapsed, net, ema, opt, swa_n)
                    stream.flush()
                    _touch_commit()
                    preempted_at = step
                    print(f"GRACEFUL PREEMPT/DEADLINE SAVE {args.out.name} at step {step}/{steps}", flush=True)
                    break
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    elapsed = elapsed_prev + (time.monotonic() - t0)
    if preempted_at is not None:
        del net, ema, opt
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        return dict(**meta, preempted=True, step=preempted_at, elapsed_s=round(elapsed, 2))
    proxy_res = None
    if val_bundle is not None and (args.eval_proxy or args.smoke):
        t_ev = time.monotonic()
        proxy_ema = eval_val_proxy(net, ema, val_bundle, device, batch_size=8)
        proxy_res = {"ema": proxy_ema, "eval_s": round(time.monotonic() - t_ev, 2)}
        if args.save_raw_ck100:
            proxy_res["raw"] = eval_val_proxy(net, net.state_dict(), val_bundle, device, batch_size=8)
        ptmp = args.out / "proxy_eval.json.tmp"
        ptmp.write_text(json.dumps(proxy_res, indent=2) + "\n")
        os.replace(ptmp, args.out / "proxy_eval.json")
        print("PROXY EVAL:", json.dumps(proxy_ema), flush=True)

    if stop == steps:
        rdir = args.out / "_resume"
        if rdir.exists():
            shutil.rmtree(rdir)
    else:
        save_state_snapshot(resume_file, stop, elapsed, net, ema, opt, swa_n)

    summary = dict(
        **meta,
        elapsed_s=round(elapsed, 2),
        tok_per_s=round(((stop - start_step) * batch * seq_len) / max(1e-6, time.monotonic() - t0), 1),
        proxy_eval=proxy_res,
    )
    stmp = args.out / "resumen.json.tmp"
    stmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(stmp, args.out / "resumen.json")
    _touch_commit()
    del net, ema, opt
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


def main():
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
