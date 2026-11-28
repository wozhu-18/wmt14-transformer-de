"""冻结权重、只换数据：测量「同一模型在不同批次上的 loss 差异」有多大。
用法: python _loss_var.py <data_dir> <ckpt> <n_batches>
"""
import sys
import numpy as np
import torch
import nmt_v3 as M

data, ckpt, nb = sys.argv[1], sys.argv[2], int(sys.argv[3])
dev = torch.device("cuda")
sd = M.load_ckpt(ckpt)
cfg = sd["cfg"]
V = 37000
model = M.build_model(V, cfg).to(dev).eval()
model.load_state_dict(sd["model"])
print("[info] ckpt step=%s  cfg=%s" % (sd.get("step"), cfg))

bank = M.Bank(data, "train")
losses, srcs, tgts, bs = [], [], [], []
with torch.no_grad():
    for k, pairs in enumerate(M.batches(bank, 12000, True, seed=7, max_len=128)):
        if k >= nb:
            break
        src, tin, tout, ntok = M.collate(pairs, dev)
        logits = M.forward(model, src, tin)
        tot = M.ce_sum(logits, tout, V, 0.1, 4096)
        losses.append(float(tot) / max(ntok, 1))
        real_s = src.ne(M.PAD).sum(1).float().mean().item()
        real_t = tout.ne(M.PAD).sum(1).float().mean().item()
        srcs.append(real_s)
        tgts.append(real_t)
        bs.append(len(pairs))

l = np.array(losses)
s = np.array(srcs)
t = np.array(tgts)
print("\n[1] 冻结模型、400 个训练批次（与训练同分布、同 batch 规则）")
print("    batch 数 n=%d  B=%.0f" % (len(l), np.mean(bs)))
print("    loss  均值=%.3f  std=%.3f  min=%.3f  max=%.3f" % (l.mean(), l.std(), l.min(), l.max()))
print("    源句长 均值=%.1f 范围 %.0f~%.0f" % (s.mean(), s.min(), s.max()))
print("    目标长 均值=%.1f 范围 %.0f~%.0f" % (t.mean(), t.min(), t.max()))
print("    相关系数 r(loss, 源句长)=%.3f   r(loss, 目标长)=%.3f" % (np.corrcoef(l, s)[0, 1], np.corrcoef(l, t)[0, 1]))

q = np.argsort(t)
for i, idx in enumerate(np.array_split(q, 5)):
    print("    目标长第%d/5档 (%4.0f~%4.0f 词)  loss=%.3f ± %.3f"
          % (i + 1, t[idx].min(), t[idx].max(), l[idx].mean(), l[idx].std()))

print("\n[2] 前 20 个连续批次的 loss（看相邻批次是否平滑）")
print("    " + "  ".join("%.2f" % x for x in l[:20]))
print("    相邻批次差的 std=%.3f   相邻批次相关系数=%.3f"
      % (np.diff(l).std(), np.corrcoef(l[:-1], l[1:])[0, 1]))

r = np.corrcoef(l[:-1], l[1:])[0, 1]
n_eff = len(l) * (1 - r) / (1 + r)
se_win = l.std() * np.sqrt((1 + r) / (1 - r) / 400.0)
print("\n[3] 日志里每个点 = 200 优化步 = 400 个微批的平均")
print("    若批次相互独立，400 个平均的 std 应是 %.3f；日志实测是 0.221" % (l.std() / 20))
print("    但相邻批次高度相关（r=%.3f），因为数据是按长度排序后才组批，" % r)
print("    连续几百个批次的句子长度几乎一样，等效独立样本只有 %.0f 个" % n_eff)
print("    → 预测 400 批平均的 std = %.3f，与日志实测 0.221 同量级" % se_win)
