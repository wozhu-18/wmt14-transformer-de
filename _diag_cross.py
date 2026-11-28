

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nmt_v3 as M


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="prep_wmt14")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--greedy", type=int, default=3, help="前 k 句做贪心解码对比")
    return ap.parse_args()


@torch.no_grad()
def main():
    a = parse()
    dev = M.get_device(a.device)
    tok = M.load_tokenizer(a.data)
    V = M.vocab_size_of(a.data)
    sd = M.load_ckpt(a.ckpt)
    cfg = dict(sd.get("cfg") or dict(d_model=512, heads=8, layers=6, d_ff=2048,
                                     dropout=0.1, max_len=128))
    if "heads" not in cfg and "nhead" in cfg:          # 兼容早期 ckpt 的键名
        cfg["heads"] = cfg["nhead"]
    cfg.setdefault("dropout", 0.1)
    cfg.setdefault("max_len", 128)
    model = M.build_model(V, cfg).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()

    print("=" * 72)
    print("ckpt=%s  step=%s  参数量=%.2fM  词表=%d" %
          (a.ckpt, sd.get("step"), sum(p.numel() for p in model.parameters()) / 1e6, V))
    print("模型配置: d_model=%d layers=%d heads=%d d_ff=%d" %
          (cfg["d_model"], cfg["layers"], cfg["heads"], cfg["d_ff"]))

    bank = M.Bank(a.data, a.split)
    # 均匀取样，避开同一条新闻的连续句子
    stride = max(1, bank.n // (a.n * 97))
    idx = (np.arange(a.n) * stride) % bank.n
    pairs = [tuple(bank.get(int(i))) for i in idx]
    src, tin, tout, ntok = M.collate(pairs, dev)

    # ---------- [1] 源句 token 健康度 ----------
    print("\n[1] 源句 token 健康度（%s 集，随机 %d 句）" % (a.split, a.n))
    lens = [len(s) for s, _ in pairs]
    unk = sum(int((np.asarray(s) == M.UNK).sum()) for s, _ in pairs)
    tot = sum(lens)
    print("    长度 min/mean/max = %d / %.1f / %d   UNK 占比 = %.2f%%   总 token = %d" %
          (min(lens), float(np.mean(lens)), max(lens), 100.0 * unk / max(tot, 1), tot))
    for k in range(min(3, a.n)):
        s, t = pairs[k]
        ids = [int(x) for x in np.asarray(s)]
        print("    src[%d] ids前12=%s" % (k, ids[:12]))
        print("          解码=%r" % tok.decode(ids)[:90])
        print("          tgt解码=%r" % tok.decode(t)[:90])
    if unk / max(tot, 1) > 0.3:
        print("    !! UNK 占比过高，源句编码有问题（sp 模型与 bin 不匹配）")

    # ---------- [2] 编码器输出是否随源句变化 ----------
    with torch.no_grad():
        memory = model.encode(src, src_key_padding_mask=src.eq(M.PAD))
    m = memory.float()
    pooled = m.mean(1)                                   # [B, D]
    pooled = F.normalize(pooled, dim=-1)
    cos = pooled @ pooled.t()
    off = cos[~torch.eye(len(idx), dtype=torch.bool, device=dev)].mean().item()
    # 逐位置标准化后看句间差异（排除长度/pad 影响）
    spread = m.std(0).mean().item()                      # 各位置跨句标准差
    base = m.mean().abs().item()
    print("\n[2] 编码器输出")
    print("    memory 形状=%s  |mean|=%.4f  跨句位置标准差=%.4f  (比值 %.3f)" %
          (tuple(memory.shape), base, spread, spread / max(base, 1e-6)))
    print("    句向量两两余弦相似度均值 = %.4f  （1.0 = 所有源句编码成同一个向量）" % off)
    if off > 0.99:
        print("    !! 编码器输出塌缩：任何源句都得到同一个 memory")

    # ---------- [3] 源句敏感性：核心指标 Δ ----------
    def tok_loss(src_ids, tgt_ids_in, tgt_ids_out):
        logits = M.forward(model, src_ids, tgt_ids_in)
        return F.cross_entropy(logits.reshape(-1, V).float(), tgt_ids_out.reshape(-1),
                               ignore_index=M.PAD, reduction="sum").item() / max(ntok, 1)

    l_own = tok_loss(src, tin, tout)
    perm = torch.roll(torch.arange(a.n, device=dev), 1)
    l_shuf = tok_loss(src[perm], tin, tout)              # 每个目标配上「别的句子」的源
    # 全 unk 源 = 内容被清空但形状合法（全 pad 会让编码器自注意力全屏蔽而 NaN）
    l_blank = tok_loss(torch.full_like(src, M.UNK), tin, tout)
    print("\n[3] 源句敏感性（teacher forcing，每 token CE，无 label smoothing）")
    print("    loss(真源)   = %.4f" % l_own)
    print("    loss(打乱源) = %.4f" % l_shuf)
    print("    loss(全UNK源)= %.4f" % l_blank)
    print("    Δ = 打乱 - 真源 = %+.4f    （>0.5 正常；≈0 说明完全不看源句）" % (l_shuf - l_own))
    verdict = "正常（依赖源句）" if (l_shuf - l_own) > 0.5 else \
              ("可疑" if (l_shuf - l_own) > 0.05 else "确诊：跨注意力已死，等价于纯语言模型")
    print("    判定: %s" % verdict)

    # ---------- [4] 各层跨注意力健康度 ----------
    stats = {}

    def mk_hook(tag):
        def h(mod, inp, out):
            x = inp[0].detach().float()
            o = out.detach().float()
            stats[tag] = (o.norm(dim=-1).mean().item() / max(x.norm(dim=-1).mean().item(), 1e-9),
                          x.norm(dim=-1).mean().item())
        return h

    hooks = [ly.cross_attn.register_forward_hook(mk_hook(i))
             for i, ly in enumerate(model.decoder.layers)]
    with torch.no_grad():
        _ = M.forward(model, src, tin)
    for h in hooks:
        h.remove()

    real = (~src.eq(M.PAD)).float()                      # [B, Ls]
    print("\n[4] 解码器各层跨注意力")
    print("    层  ‖cross输出‖/‖输入‖   注意力熵/最大熵   峰值权重均值")
    for i, ly in enumerate(model.decoder.layers):
        ratio, xnorm = stats.get(i, (float("nan"), float("nan")))
        attn = ly.cross_attn.last_attn                   # [B,H,Lt,Ls]，pad 位置已被 softmax 置 0
        if attn is None:
            print("    %-3d %-18.4f %-16s %s" % (i, ratio, "-", "无记录"))
            continue
        p = attn.float().clamp_min(1e-12)
        ent = -(p * p.log()).sum(-1)                     # [B,H,Lt]
        nkeys = real.sum(-1).clamp_min(1.0)              # [B]
        max_ent = nkeys.log().view(-1, 1, 1)             # 均匀分布的熵
        ent_n = (ent / max_ent).mean().item()
        peak = p.max(-1).values.mean().item()
        print("    %-3d %-18.4f %-16.3f %.4f" % (i, ratio, ent_n, peak))
    print("    判读：比值 <0.005 或 熵≈1.0 且峰值≈1/Ls → 该层跨注意力没在工作")

    # ---------- [6] 编码器健康度：是否退化成「位置编码直通」 ----------
    print("\n[6] 编码器健康度（解释 memory 为什么与源句无关）")
    with torch.no_grad():
        _ = model.encode(src, src_key_padding_mask=src.eq(M.PAD))
    ents = []
    for i, ly in enumerate(model.encoder.layers):
        att = ly.self_attn.last_attn
        if att is None:
            continue
        p = att.float().clamp_min(1e-12)
        e = (-(p * p.log()).sum(-1) / real.sum(-1).clamp_min(1.0).log().view(-1, 1, 1)).mean().item()
        ents.append("%d:%.3f" % (i, e))
    print("    编码器各层自注意力熵/最大熵  %s   （1.0 = 均匀，等于不做选择）" % "  ".join(ents))

    pe = getattr(getattr(model.encoder, "pos", None), "pe", None)
    if pe is not None:
        c = F.cosine_similarity(memory.float().mean(0), pe[0, :src.size(1)].float(), dim=-1)
        print("    memory 与纯位置编码的逐位置余弦 = %.4f   （≈1.0 说明 encoder 只输出位置、不带内容）"
              % c.mean().item())

    torch.manual_seed(1234)
    fresh = M.build_model(V, cfg)
    cur, ref = dict(model.named_parameters()), dict(fresh.named_parameters())
    names = ["src_tok_emb.emb.weight",
             "encoder.layers.0.self_attn.q_proj.weight",
             "encoder.layers.%d.ffn.fc1.weight" % (len(model.encoder.layers) - 1),
             "decoder.layers.0.cross_attn.q_proj.weight",
             "decoder.layers.%d.ffn.fc1.weight" % (len(model.decoder.layers) - 1)]
    print("    参数相对初始化的位移 ‖θ-θ0‖/‖θ0‖（≈0 说明这一块基本没被训练）")
    for n in names:
        if n in cur and n in ref:
            c_t = cur[n].detach().float().cpu()
            r_t = ref[n].detach().float().cpu()
            d = (c_t - r_t).norm().item() / max(r_t.norm().item(), 1e-9)
            print("      %-44s %.3f" % (n, d))

    # ---------- 解码对比：不同源句是否给出不同译文 ----------
    n_g = min(a.greedy, a.n)
    if n_g:
        print("\n[5] 贪心解码（beam=1）：%d 个不同源句" % n_g)
        outs = []
        for k in range(n_g):
            s = np.asarray(pairs[k][0])[:cfg["max_len"]]
            ids = torch.full((1, len(s)), M.PAD, dtype=torch.long, device=dev)
            ids[0, :len(s)] = torch.from_numpy(np.asarray(s, dtype=np.int64)).to(dev)
            ys = M.greedy(model, ids, min(len(s) + 50, cfg["max_len"]))
            txt = tok.decode(ys)
            outs.append(txt)
            print("    SRC: %r" % tok.decode([int(x) for x in s])[:80])
            print("    HYP: %r  (长度 %d)" % (txt[:80], len(ys) - 1))
        uniq = len(set(outs))
        print("    去重后不同译文数 = %d / %d %s" %
              (uniq, n_g, "" if uniq > 1 else "  !! 所有源句输出完全相同"))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())

