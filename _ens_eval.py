"""_ens_eval.py — 多 checkpoint 集成解码（logits 平均），不改 nmt_v3.py / transformer_clean.py。

两种模式：
  1) ensemble（默认）：N 个模型各自 encode，每步把各自的 log_softmax 相加取平均，
     再做 beam search。等价于「概率几何平均」，这是 fairseq / 论文里最常用的集成方式。
  2) soup（--soup）：先把 N 个 state_dict 按元素平均成一个权重，再单模型解码。
     成本只有 1 倍解码时间，可以先跑这个看收益。

用法：
  # 双模型集成（推荐先跑这个）
  python _ens_eval.py --ckpts ~/dt/ckpt3/avg.pt ~/dt/ckpt3/best.pt \
      --data data/wmt14en-de --split test --beam 4 --lp 0.6

  # 三模型集成
  python _ens_eval.py --ckpts ~/dt/ckpt3/avg.pt ~/dt/ckpt3/best.pt ~/dt/ckpt3/last.pt \
      --data data/wmt14en-de --split test --beam 4

  # 权重插值（1 倍成本）
  python _ens_eval.py --ckpts ~/dt/ckpt3/avg.pt ~/dt/ckpt3/best.pt \
      --data data/wmt14en-de --split test --soup --beam 4

注意 --lp 的长度惩罚沿用 nmt_v3.py 的写法 sc / len**alpha（对负分是"奖励长句"），
为了能和单模型的 25.00 / 25.45 直接对比，这里保持完全一致的实现。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import nmt_v3 as N  # noqa: E402


# ------------------------------------------------------------------------------
# 集成 beam search
# ------------------------------------------------------------------------------
@torch.no_grad()
def beam_ens(models: List[torch.nn.Module], src: torch.Tensor, max_len: int,
             beam: int = 4, alpha: float = 0.6, naive: bool = False) -> List[int]:
    """多模型 logits 平均 + beam search。

    与 nmt_v3.beam_search 的差别只有一处：每个位置的 log-prob 是 N 个模型
    log_softmax 的算术平均（几何平均概率再归一化），其余打分、剪枝、EOS 收集、
    长度归一化逻辑逐行照搬，保证和单模型结果可比。
    """
    for m in models:
        m.eval()
    src_pad = src.eq(N.PAD)
    mems = [m.encode(src, src_key_padding_mask=src_pad) for m in models]
    dev = src.device
    n_models = len(models)

    beams = [([N.BOS], 0.0)]
    done = []
    for _ in range(max_len - 1):
        cand = []
        if naive:
            # 与 nmt_v3.beam_search 完全相同的逐条前向（最慢，但零改动风险）
            for toks, sc in beams:
                ys = torch.tensor([toks], dtype=torch.long, device=dev)
                acc = None
                for m, mem in zip(models, mems):
                    lg = m.decode(ys, mem, memory_key_padding_mask=src_pad)[0, -1].float()
                    lp = F.log_softmax(lg, dim=-1)
                    acc = lp if acc is None else acc + lp
                acc = acc / n_models
                topv, topi = acc.topk(beam)
                for v, i in zip(topv.tolist(), topi.tolist()):
                    cand.append((toks + [i], sc + v))
        else:
            # 把当前 beam 的全部前缀堆成一个 batch，一次前向拿下所有 logits
            ys = torch.tensor([t[0] for t in beams], dtype=torch.long, device=dev)
            B = ys.size(0)
            acc = None
            for m, mem in zip(models, mems):
                mem_b = mem.expand(B, -1, -1)
                pad_b = src_pad.expand(B, -1)
                lg = m.decode(ys, mem_b, memory_key_padding_mask=pad_b)[:, -1].float()
                lp = F.log_softmax(lg, dim=-1)
                acc = lp if acc is None else acc + lp
            acc = acc / n_models
            topv, topi = acc.topk(beam)          # [B, beam]
            for bi, (toks, sc) in enumerate(beams):
                for v, i in zip(topv[bi].tolist(), topi[bi].tolist()):
                    cand.append((toks + [i], sc + v))

        cand.sort(key=lambda t: t[1], reverse=True)
        new_beams = []
        for toks, sc in cand:
            if toks[-1] == N.EOS:
                done.append((toks, sc))
            elif len(new_beams) < beam:
                new_beams.append((toks, sc))
        beams = new_beams
        if not beams:
            break

    pool = done if done else beams
    best = max(pool, key=lambda t: t[1] / (len(t[0]) ** alpha))
    return best[0]


@torch.no_grad()
def evaluate_ens(models, bank: N.Bank, tok: N.Tokenizer, device, n: int = 200,
                 beam: int = 4, alpha: float = 0.6, max_len: int = 128,
                 show: int = 3, naive: bool = False):
    n = min(n, bank.n)
    hyps, refs = [], []
    t0 = time.time()
    for i in range(n):
        s, t = bank.get(i)
        s = s[:max_len]
        src = torch.full((1, len(s)), N.PAD, dtype=torch.long)
        src[0, :len(s)] = torch.from_numpy(np.asarray(s, dtype=np.int64)).to(torch.long)
        src = src.to(device)
        ml = min(len(s) + 50, max_len)
        out = beam_ens(models, src, ml, beam, alpha, naive=naive)
        hyps.append(tok.decode(out))
        refs.append(tok.decode(t))
        if (i + 1) % 250 == 0 or i + 1 == n:
            el = time.time() - t0
            print(f"  [{i+1}/{n}] {el:.0f}s  ({el/(i+1)*1000:.0f} ms/句, "
                  f"剩余约 {el/(i+1)*(n-i-1)/60:.1f} min)", flush=True)

    bleu = N.corpus_bleu(hyps, refs)
    hw = [len(h.split()) for h in hyps]
    rw = [max(len(r.split()), 1) for r in refs]
    over = sum(1 for a, b in zip(hw, rw) if a > 2.5 * b)
    if hw:
        print(f"[eval] HYP 词数 mean={sum(hw)/len(hw):.1f} max={max(hw)} "
              f"REF mean={sum(rw)/len(rw):.1f}  超长句(>2.5×REF)={over}/{len(hw)}", flush=True)
    for k in range(min(show, n)):
        print(f"    REF: {refs[k][:80]}\n    HYP: {hyps[k][:80]}")
    return bleu, hyps, refs


# ------------------------------------------------------------------------------
def load_models(paths, V, device):
    sds, models = [], []
    for p in paths:
        sd = N.load_ckpt(p)
        cfg = sd["cfg"]
        m = N.build_model(V, cfg).to(device)
        m.load_state_dict(sd["model"])
        m.eval()
        sds.append(sd)
        models.append(m)
        print(f"[load] {os.path.basename(p):14s} step={sd.get('step')} "
              f"avg={sd.get('avg')} dev_bleu={sd.get('bleu')}  "
              f"d_model={cfg['d_model']} layers={cfg['layers']} "
              f"pre_ln={cfg.get('norm_first')}", flush=True)
    # 配置必须一致，否则权重形状对不上（这里提前给出清晰报错）
    keys = ("d_model", "heads", "layers", "d_ff", "max_len", "norm_first")
    base = sds[0]["cfg"]
    for p, sd in zip(paths[1:], sds[1:]):
        diff = [k for k in keys if sd["cfg"].get(k) != base.get(k)]
        if diff:
            raise SystemExit(f"[error] {p} 的配置与第一个 ckpt 不一致：{diff}")
    return sds, models


def main():
    ap = argparse.ArgumentParser(description="_ens_eval：多 ckpt 集成 / 权重插值评测")
    ap.add_argument("--ckpts", nargs="+", required=True, help="2 个及以上 checkpoint 路径")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--lp", type=float, default=0.6, help="长度惩罚 alpha（与 nmt_v3 一致）")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="0=全部")
    ap.add_argument("--soup", action="store_true", help="改成权重平均（1 倍解码成本）")
    ap.add_argument("--naive", action="store_true", help="逐条前向（慢 2~3 倍，仅对拍用）")
    ap.add_argument("--out", default="", help="把 HYP 写到这个文件（每行一句）")
    args = ap.parse_args()

    if len(args.ckpts) < 2:
        raise SystemExit("[error] 至少给 2 个 ckpt，单模型请直接用 nmt_v3.py evaluate")
    device = N.get_device(args.device)
    tok = N.load_tokenizer(args.data)
    V = N.vocab_size_of(args.data)
    bank = N.Bank(args.data, args.split)
    n = min(args.limit or bank.n, bank.n)
    print(f"[cfg] split={args.split} n={n} beam={args.beam} lp={args.lp} "
          f"soup={args.soup} device={device}", flush=True)

    sds, models = load_models(args.ckpts, V, device)

    t0 = time.time()
    if args.soup:
        print("[mode] 权重插值（model soup）", flush=True)
        avg_sd = N.average_states([sd["model"] for sd in sds])
        cfg = sds[0]["cfg"]
        model = N.build_model(V, cfg).to(device)
        model.load_state_dict(avg_sd)
        model.eval()
        # 走同一套带进度的解码循环（beam_ens 对单模型与 nmt_v3.beam_search 逐句等价）
        bleu, hyps, _ = evaluate_ens([model], bank, tok, device, n=n, beam=args.beam,
                                     alpha=args.lp, max_len=args.max_len, show=3,
                                     naive=args.naive)
    else:
        print(f"[mode] logits 集成（{len(models)} 个模型）", flush=True)
        bleu, hyps, _ = evaluate_ens(models, bank, tok, device, n=n, beam=args.beam,
                                    alpha=args.lp, max_len=args.max_len, show=3,
                                    naive=args.naive)

    dt = time.time() - t0
    print(f"\n[result] BLEU = {bleu:.2f}  (n={n}, beam={args.beam}, "
          f"{'soup' if args.soup else f'ens{len(models)}'}, {dt/60:.1f} min)", flush=True)
    if args.out and hyps is not None:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(hyps) + "\n")
        print(f"[dump] HYP 已写入 {args.out}", flush=True)


if __name__ == "__main__":
    main()
