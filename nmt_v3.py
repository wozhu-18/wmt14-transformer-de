
from __future__ import annotations

import argparse
import array
import json
import math
import os
import random
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from transformer_clean import make_model  # 你的手写模型（不修改该文件）

PAD, BOS, EOS, UNK = 0, 1, 2, 3


# ==============================================================================
# 设备 / 精度
# ==============================================================================
def get_device(kind: str = "auto") -> torch.device:
    if kind == "cuda" or (kind == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


# ==============================================================================
# 分词（仅 decode 需要；encode 只在 prepare 用）
# ==============================================================================
class Tokenizer:
    def __init__(self, kind: str, data_dir: str):
        self.kind = kind
        self.sp = None
        self.itos: List[str] = []
        if kind == "sp":
            import sentencepiece as spm
            self.sp = spm.SentencePieceProcessor(model_file=os.path.join(data_dir, "sp.model"))
        else:
            self.itos = json.load(open(os.path.join(data_dir, "vocab.json"), encoding="utf-8"))
            self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, text: str) -> List[int]:
        if self.kind == "sp":
            return self.sp.encode(text, out_type=int)
        return [self.stoi.get(t, UNK) for t in text.lower().split()]

    def decode(self, ids) -> str:
        ids = [int(i) for i in ids if int(i) > UNK]  # 去掉 PAD/BOS/EOS/UNK
        if self.kind == "sp":
            return self.sp.decode(ids)
        return " ".join(self.itos[i] for i in ids if 0 <= i < len(self.itos))


def load_tokenizer(data_dir: str) -> Tokenizer:
    meta = json.load(open(os.path.join(data_dir, "meta.json"), encoding="utf-8"))
    return Tokenizer(meta["tokenizer"], data_dir)


def vocab_size_of(data_dir: str) -> int:
    return json.load(open(os.path.join(data_dir, "meta.json"), encoding="utf-8"))["vocab_size"]


# ==============================================================================
# 数据：兼容旧 bin+off 格式
# ==============================================================================
class Bank:
    def __init__(self, data_dir: str, split: str):
        self.src = np.memmap(os.path.join(data_dir, f"{split}.src.bin"), dtype=np.int32, mode="r")
        self.tgt = np.memmap(os.path.join(data_dir, f"{split}.tgt.bin"), dtype=np.int32, mode="r")
        self.so = np.load(os.path.join(data_dir, f"{split}.src.off.npy"))
        self.to = np.load(os.path.join(data_dir, f"{split}.tgt.off.npy"))
        self.n = len(self.so)
        self.lens = np.maximum(self.so[:, 1], self.to[:, 1])

    def get(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        s0, sl = self.so[i]
        t0, tl = self.to[i]
        return self.src[s0:s0 + sl], self.tgt[t0:t0 + tl]


def collate(pairs, device):
    """pairs: list of (src_ids 含EOS, tgt_ids 含EOS)。返回 src, tgt_in, tgt_out, ntok。"""
    B = len(pairs)
    Ls = max(len(s) for s, _ in pairs)
    Lt = max(len(t) for _, t in pairs)
    src = np.full((B, Ls), PAD, dtype=np.int64)
    tin = np.full((B, Lt), PAD, dtype=np.int64)
    tout = np.full((B, Lt), PAD, dtype=np.int64)
    for k, (s, t) in enumerate(pairs):
        s = np.asarray(s, dtype=np.int64)
        t = np.asarray(t, dtype=np.int64)
        src[k, :len(s)] = s
        dec_in = np.concatenate(([BOS], t[:-1]))  # [BOS, t0..t_{n-1}]
        tin[k, :len(dec_in)] = dec_in
        tout[k, :len(t)] = t                        # [t0..t_{n-1}, EOS]
    ntok = int((tout != PAD).sum())
    return (torch.from_numpy(src).to(device), torch.from_numpy(tin).to(device),
            torch.from_numpy(tout).to(device), ntok)


def batches(bank: Bank, token_budget: int, shuffle: bool, seed: int = 0,
            max_len: int = 128, indices: Optional[np.ndarray] = None):
    order = indices if indices is not None else np.arange(bank.n)
    order = order[np.argsort(bank.lens[order], kind="stable")]
    group = 100_000
    groups = [order[i:i + group] for i in range(0, len(order), group)]
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(groups)
    for g in groups:
        pos = 0
        while pos < len(g):
            idx = []
            cur_max = 0
            while pos < len(g):
                L = int(bank.lens[g[pos]])
                new_max = max(cur_max, L)
                if idx and new_max * (len(idx) + 1) > token_budget:
                    break
                idx.append(g[pos]); cur_max = new_max; pos += 1
            pairs = []
            for i in idx:
                s, t = bank.get(int(i))
                pairs.append((s[:max_len], t[:max_len]))
            yield pairs


# ==============================================================================
# 模型：手写 transformer_clean.make_model（三层权重共享 + 正弦PE + Xavier 初始化）
# ==============================================================================
def model_cfg_from_args(args) -> dict:
    return dict(d_model=args.d_model, heads=args.heads, layers=args.layers,
                d_ff=args.d_ff, dropout=args.dropout, max_len=args.max_len,
                norm_first=bool(getattr(args, "norm_first", False)),
                emb_init=getattr(args, "emb_init", "paper"))


def build_model(vocab: int, cfg: dict):
    """norm_first=True -> Pre-LN（每层先 LN 再进子层，残差直通）；False -> 论文的 Post-LN。

    emb_init：
      paper  -> 词向量 N(0, 1/d_model)，乘 sqrt(d) 后残差流 std=1（论文 3.4 / fairseq）
      xavier -> 沿用 initialize_parameters 对 37000x512 做 xavier_uniform_
                （fan_out=37000 会把 std 压到 1/6，初始 logits 只有 0.17 而不是 1.0）
    """
    m = make_model(
        vocab, vocab,
        num_layers=cfg["layers"], d_model=cfg["d_model"], d_ff=cfg["d_ff"],
        num_heads=cfg["heads"], dropout=cfg["dropout"], max_len=cfg["max_len"],
        activation="relu", scale_emb=True, share_all_embeddings=True, init=True,
        norm_first=cfg.get("norm_first", False),
    )
    if cfg.get("emb_init", "paper") == "paper":
        with torch.no_grad():
            # 三层共享同一个 weight，改一次即可
            m.src_tok_emb.emb.weight.normal_(0.0, cfg["d_model"] ** -0.5)
    return m


def forward(model, src, tin):
    """手写模型前向（teacher forcing），返回 raw logits [B, Lt, V]。"""
    return model(src, tin,
                 src_key_padding_mask=src.eq(PAD),
                 tgt_key_padding_mask=tin.eq(PAD))  # tgt_causal_mask 由模型内部自动生成


# ==============================================================================
# 学习率：Noam（论文 5.3）
# ==============================================================================
def noam(step: int, d_model: int, factor: float, warmup: int) -> float:
    step = max(step, 1)
    return factor * d_model ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))


# ==============================================================================
# 解码（自己写循环，显式 BOS=1/EOS=2，避开手写模型 cfg 里不同的默认 id）
# ==============================================================================
@torch.no_grad()
def greedy(model, src: torch.Tensor, max_len: int) -> List[int]:
    model.eval()
    src_pad = src.eq(PAD)
    memory = model.encode(src, src_key_padding_mask=src_pad)
    ys = torch.full((1, 1), BOS, dtype=torch.long, device=src.device)
    for _ in range(max_len - 1):
        logits = model.decode(ys, memory, memory_key_padding_mask=src_pad)
        nxt = int(logits[0, -1].argmax(-1))
        ys = torch.cat([ys, torch.tensor([[nxt]], device=src.device)], dim=1)
        if nxt == EOS:
            break
    return ys[0].tolist()


@torch.no_grad()
def beam_search(model, src: torch.Tensor, max_len: int, beam: int = 4, alpha: float = 0.6) -> List[int]:
    model.eval()
    src_pad = src.eq(PAD)
    memory = model.encode(src, src_key_padding_mask=src_pad)
    dev = src.device
    beams = [([BOS], 0.0)]
    done: List[Tuple[List[int], float]] = []
    for _ in range(max_len - 1):
        cand = []
        for toks, sc in beams:
            ys = torch.tensor([toks], dtype=torch.long, device=dev)
            logp = F.log_softmax(model.decode(ys, memory, memory_key_padding_mask=src_pad)[0, -1].float(), dim=-1)
            topv, topi = logp.topk(beam)
            for v, i in zip(topv.tolist(), topi.tolist()):
                cand.append((toks + [i], sc + v))
        cand.sort(key=lambda t: t[1], reverse=True)
        new_beams = []
        for toks, sc in cand:
            if toks[-1] == EOS:
                done.append((toks, sc))
            elif len(new_beams) < beam:
                new_beams.append((toks, sc))
        beams = new_beams
        if not beams:
            break
    pool = done if done else beams
    best = max(pool, key=lambda t: t[1] / (len(t[0]) ** alpha))
    return best[0]


# ==============================================================================
# BLEU
# ==============================================================================
def corpus_bleu(hyps: List[str], refs: List[str]) -> float:
    try:
        import sacrebleu
        return sacrebleu.corpus_bleu(hyps, [refs], tokenize="13a").score
    except Exception:
        pass
    from collections import Counter

    def ng(t, n):
        return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))

    m, tot, hl, rl = [0] * 4, [0] * 4, 0, 0
    for h, r in zip(hyps, refs):
        h, r = h.split(), r.split()
        hl, rl = hl + len(h), rl + len(r)
        for n in range(1, 5):
            hc, rc = ng(h, n), ng(r, n)
            m[n - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            tot[n - 1] += max(len(h) - n + 1, 0)
    bp = 1.0 if hl >= rl else math.exp(1 - rl / max(hl, 1))
    log_sum = sum(math.log(m[i] / tot[i]) if m[i] else -99 for i in range(4))
    return bp * math.exp(log_sum / 4) * 100


@torch.no_grad()
def source_sensitivity(model, bank: "Bank", device, V: int, n: int = 16,
                       max_len: int = 128, indices=None) -> Optional[Tuple[float, float, float]]:
    """坍缩报警：把每条目标配上「别的句子」的源句，看 loss 涨多少。

    Δ = loss(打乱源) - loss(真源)。健康模型 Δ 可达 3~5；一旦解码器退化成纯德语
    语言模型（完全不看源句），Δ 会掉到 0.0x —— 这比 BLEU 早得多，BLEU 还在 0
    附近抖动时它就已经归零了，可以在 1000 步内发现坍缩，不必等 2 万步。
    """
    if n <= 0 or bank.n < 2:
        return None
    if indices is not None and len(indices) >= 2:
        pool = np.asarray(indices)
        idx = pool[np.linspace(0, len(pool) - 1, num=min(n, len(pool))).astype(np.int64)]
    else:
        idx = np.linspace(0, bank.n - 1, num=min(n, bank.n)).astype(np.int64)
    pairs = []
    for i in idx:
        s, t = bank.get(int(i))
        pairs.append((s[:max_len], t[:max_len]))
    src, tin, tout, ntok = collate(pairs, device)

    def tok_loss(s):
        logits = forward(model, s, tin)
        return F.cross_entropy(logits.reshape(-1, V).float(), tout.reshape(-1),
                               ignore_index=PAD, reduction="sum").item() / max(ntok, 1)

    own = tok_loss(src)
    perm = torch.roll(torch.arange(len(pairs), device=device), 1)
    shuf = tok_loss(src[perm])
    # 全 UNK 源：内容被清空但形状合法。健康模型这里 loss 必然明显更差；
    # 若三种源句 loss 完全相同（差值 <1e-3），说明编码器输出已与源句无关。
    blank = tok_loss(torch.full_like(src, UNK))
    return own, shuf, blank


def _norm_entropy(attn: Optional[torch.Tensor], lmax: torch.Tensor) -> float:
    """归一化注意力熵：1.0 = 对所有位置均匀平均（等于不做选择），越低越有指向性。"""
    if attn is None:
        return float("nan")
    p = attn.float().clamp_min(1e-12)
    ent = -(p * p.log()).sum(-1)            # [B,H,Lq]
    return float((ent / lmax).mean())


@torch.no_grad()
def attention_stats(model, bank: "Bank", device, n: int = 8, max_len: int = 128,
                    indices=None) -> Optional[Tuple[list, list]]:
    """过平滑报警：编码器自注意力 / 解码器跨注意力 的逐层归一化熵。

    Post-LN 深层在 lr 偏大时会把注意力压成「均匀平均」：编码器各位置输出趋同，
    解码器跨注意力峰值恰好等于 1/句长、熵恰好 1.000，于是源句完全失效。
    这个指标比 BLEU 和 Δ 都早：Δ 要等到语言模型项让位之后才涨，熵则一开始就能看。
    """
    if n <= 0 or bank.n < 2:
        return None
    if indices is not None and len(indices) >= 2:
        pool = np.asarray(indices)
        idx = pool[np.linspace(0, len(pool) - 1, num=min(n, len(pool))).astype(np.int64)]
    else:
        idx = np.linspace(0, bank.n - 1, num=min(n, bank.n)).astype(np.int64)
    pairs = [tuple(bank.get(int(i))) for i in idx]
    src, tin, tout, ntok = collate(pairs, device)
    real = (~src.eq(PAD)).float()
    lmax = real.sum(-1).clamp_min(1.0).log().clamp_min(1e-6).view(-1, 1, 1)

    was_training = model.training
    model.eval()
    forward(model, src, tin)
    enc = [_norm_entropy(ly.self_attn.last_attn, lmax) for ly in model.encoder.layers]
    dec = [_norm_entropy(ly.cross_attn.last_attn, lmax) for ly in model.decoder.layers]
    if was_training:
        model.train()
    return enc, dec


@torch.no_grad()
def evaluate(model, bank: Bank, tok: Tokenizer, device, n: int = 200,
             beam: int = 1, alpha: float = 0.6, max_len: int = 128, show: int = 2) -> float:
    n = min(n, bank.n)
    hyps, refs = [], []
    for i in range(n):
        s, t = bank.get(i)
        s = s[:max_len]     # 位置编码上限保护：数据句长可能超过模型 max_len
        src = torch.full((1, len(s)), PAD, dtype=torch.long)
        src[0, :len(s)] = torch.from_numpy(np.asarray(s, dtype=np.int64))
        src = src.to(device)
        ml = min(len(s) + 50, max_len)
        out = beam_search(model, src, ml, beam, alpha) if beam > 1 else greedy(model, src, ml)
        hyps.append(tok.decode(out))
        refs.append(tok.decode(t))
    bleu = corpus_bleu(hyps, refs)
    # 长度分布：超长 HYP（>2.5×REF）多半是解码复读，会单方面拉垮 corpus BLEU
    hw = [len(h.split()) for h in hyps]
    rw = [max(len(r.split()), 1) for r in refs]
    over = sum(1 for a, b in zip(hw, rw) if a > 2.5 * b)
    if hw:
        print(f"[eval] HYP 词数 mean={sum(hw)/len(hw):.1f} max={max(hw)} "
              f"REF mean={sum(rw)/len(rw):.1f}  超长句(>2.5×REF)={over}/{len(hw)}", flush=True)
    for k in range(min(show, n)):
        print(f"    REF: {refs[k][:80]}\n    HYP: {hyps[k][:80]}")
    return bleu


# ==============================================================================
# checkpoint
# ==============================================================================
def save_ckpt(state: dict, path: str):
    def cpu(o):
        if torch.is_tensor(o):
            return o.detach().cpu()
        if isinstance(o, dict):
            return {k: cpu(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return type(o)(cpu(v) for v in o)
        return o
    torch.save(cpu(state), path)


def load_ckpt(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def average_states(states: List[dict]) -> dict:
    avg = {}
    for k, v in states[0].items():
        if v.is_floating_point():
            acc = v.clone().float()
            for sd in states[1:]:
                acc += sd[k].float()
            avg[k] = acc / len(states)
        else:
            avg[k] = v.clone()
    return avg


# ==============================================================================
# prepare（与旧格式一致；已有旧产物可不用）
# ==============================================================================
def iter_tsv(path: str, limit: int = 0):
    """流式读 TSV：逐句 yield，不把全量句子留在内存。

    全量 WMT14 有 459 万对，英文+德文的 Python str 本身就要 2GB 以上；
    在 16G 内存的机器上再叠加 array 缓冲会直接 OOM，所以预处理全程走流式。
    """
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) < 2 or not c[0] or not c[1]:
                continue
            yield c[0], c[1]
            n += 1
            if limit and n >= limit:
                return


def read_tsv(path: str, limit: int = 0):
    """小数据/调试用的整读接口（全量请用 iter_tsv）。"""
    src, tgt = [], []
    for a, b in iter_tsv(path, limit):
        src.append(a); tgt.append(b)
    return src, tgt


def dump_split(tok: Tokenizer, pairs, out_dir: str, split: str, max_len: int,
               chunk_tokens: int = 4_000_000):
    """逐句编码 -> 分块落盘。

    pairs 可以是生成器（推荐，全量流式）或 (src, tgt) 两组列表。
    内存只保留一个 chunk 的 array（约 16MB）；写盘用 array.tofile，
    避开 np.array(array) 的整份复制（全量时那是 1.2GB 额外峰值）。
    """
    if array.array("i").itemsize != 4:
        raise RuntimeError("array('i') 不是 4 字节，无法直写 int32")
    src_bin = os.path.join(out_dir, f"{split}.src.bin")
    tgt_bin = os.path.join(out_dir, f"{split}.tgt.bin")
    s_off = array.array("q")      # (offset, length) 交错追加，最后 reshape 成 [N,2]
    t_off = array.array("q")
    n = 0
    s_base = t_base = 0
    sbuf, tbuf = array.array("i"), array.array("i")
    with open(src_bin, "wb") as fs, open(tgt_bin, "wb") as ft:
        for a, b in pairs:
            ia = tok.encode(a)[:max_len - 1] + [EOS]
            ib = tok.encode(b)[:max_len - 1] + [EOS]
            s_off.append(s_base + len(sbuf)); s_off.append(len(ia))
            t_off.append(t_base + len(tbuf)); t_off.append(len(ib))
            sbuf.extend(ia); tbuf.extend(ib)
            n += 1
            if len(sbuf) >= chunk_tokens:
                s_base += len(sbuf); sbuf.tofile(fs); sbuf = array.array("i")
            if len(tbuf) >= chunk_tokens:
                t_base += len(tbuf); tbuf.tofile(ft); tbuf = array.array("i")
        if len(sbuf):
            sbuf.tofile(fs)
        if len(tbuf):
            tbuf.tofile(ft)
    if n == 0:
        print(f"[prepare] {split}: 0 句，跳过", flush=True)
        return
    np.save(os.path.join(out_dir, f"{split}.src.off.npy"),
            np.frombuffer(s_off, dtype=np.int64).reshape(-1, 2).copy())
    np.save(os.path.join(out_dir, f"{split}.tgt.off.npy"),
            np.frombuffer(t_off, dtype=np.int64).reshape(-1, 2).copy())
    print(f"[prepare] {split}: {n} 句", flush=True)


def cmd_prepare(args):
    os.makedirs(args.out_dir, exist_ok=True)
    if args.tokenizer == "sp":
        import sentencepiece as spm
        sp_model = os.path.join(args.out_dir, "sp.model")
        if args.reuse_sp and os.path.exists(sp_model):
            # 内存盘重启被清空后重做预处理时，必须复用同一个 BPE 模型：
            # 否则词表 id 顺序变了，磁盘上的旧 ckpt 与新的 token id 不再对应
            # （形状能对上、加载不报错，但权重等于随机初始化 —— 正是要避免的那类静默错误）。
            print(f"[prepare] 复用已有分词模型 {sp_model}，跳过 BPE 训练")
        else:
            corpus = os.path.join(args.out_dir, "sp_corpus.txt")
            n_corpus = 0
            with open(corpus, "w", encoding="utf-8") as f:
                for a, b in iter_tsv(args.train_tsv, args.limit):
                    f.write(a + "\n"); f.write(b + "\n")
                    n_corpus += 2
            print(f"[prepare] BPE 语料 {n_corpus} 行 -> {corpus}", flush=True)
            # input_sentence_size 控制 sentencepiece 真正读入的句数：全量有 900 万行，
            # 整份喂进去 sp 自身要吃几 GB（本机可用内存只有 4G，必须采样）。
            spm.SentencePieceTrainer.train(
                input=corpus, model_prefix=os.path.join(args.out_dir, "sp"),
                vocab_size=args.vocab_size, model_type="bpe", character_coverage=1.0,
                pad_id=PAD, bos_id=BOS, eos_id=EOS, unk_id=UNK,
                pad_piece="<pad>", bos_piece="<bos>", eos_piece="<eos>", unk_piece="<unk>",
                num_threads=max(1, (os.cpu_count() or 2) - 1),
                input_sentence_size=min(max(n_corpus, 1), args.sp_sentences),
                shuffle_input_sentence=True)
            try:
                os.remove(corpus)   # 1GB 级中间文件，留在内存盘只会白占空间
            except OSError:
                pass
        tok = Tokenizer("sp", args.out_dir)
        meta = {"vocab_size": tok.sp.get_piece_size(), "tokenizer": "sp"}
    else:
        from collections import Counter
        cnt = Counter()
        for a, b in iter_tsv(args.train_tsv, args.limit):
            cnt.update(a.lower().split())
            cnt.update(b.lower().split())
        itos = ["<pad>", "<bos>", "<eos>", "<unk>"] + [w for w, c in cnt.most_common() if c >= 2]
        itos = itos[:args.vocab_size]
        json.dump(itos, open(os.path.join(args.out_dir, "vocab.json"), "w", encoding="utf-8"))
        tok = Tokenizer("word", args.out_dir)
        meta = {"vocab_size": len(itos), "tokenizer": "word"}
    # 再扫一遍 TSV 做编码：多读一次磁盘（1~2 分钟）换内存恒定，
    # 比把 459 万对句子全留在内存里安全（本机 16G 内存，可用只有 4G）。
    dump_split(tok, iter_tsv(args.train_tsv, args.limit), args.out_dir, "train", args.max_len)
    if args.test_tsv:
        dump_split(tok, iter_tsv(args.test_tsv), args.out_dir, "test", args.max_len)
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8"))
    print(f"[prepare] 完成，词表 {meta['vocab_size']}")


def ce_sum(logits: torch.Tensor, target: torch.Tensor, V: int,
           smoothing: float = 0.0, chunk: int = 4096) -> torch.Tensor:
    """分块计算交叉熵之和（与整批一次算数值等价，但显存只跟 chunk 有关）。

    整批算时，[B*L, 37000] 的 fp32 logits 副本本身就要 25k×37000×4 ≈ 3.4GB；
    autocast 下 cross_entropy 内部还要再生成一份 log_softmax，backward 再一份梯度，
    单个 batch 就能吃掉 10GB+ —— 24G 卡在 token-budget 25000 时会直接 OOM。
    按 4096 行切块后，临时张量固定为 4096×37000×4 ≈ 0.6GB，峰值降一个数量级。
    """
    flat_l = logits.reshape(-1, V)
    flat_t = target.reshape(-1)
    total = None
    for i in range(0, flat_l.size(0), chunk):
        piece = F.cross_entropy(flat_l[i:i + chunk], flat_t[i:i + chunk],
                                ignore_index=PAD, label_smoothing=smoothing,
                                reduction="sum")
        total = piece if total is None else total + piece
    return total


# ==============================================================================
# 训练主循环（train 与 overfit 共用）
# ==============================================================================
def run_training(args, overfit: bool):
    os.makedirs(args.out, exist_ok=True)
    device = get_device(args.device)
    V = vocab_size_of(args.data)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_bank = Bank(args.data, "train")
    tok = load_tokenizer(args.data)

    subset = None
    if overfit:
        subset = np.arange(min(args.overfit_n, train_bank.n))
        eval_bank = train_bank
        print(f"[overfit] 用前 {len(subset)} 句做过拟合冒烟测试（训练集=评测集）")
    else:
        eval_bank = Bank(args.data, "test")

    cfg = model_cfg_from_args(args)
    model = build_model(V, cfg).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[train] device={device} 参数量={n_par/1e6:.2f}M 词表={V} 训练句={train_bank.n if subset is None else len(subset)}")
    peak_lr = args.lr_factor * args.d_model ** -0.5 * args.warmup ** -0.5
    print(f"[train] Noam 峰值 lr={peak_lr:.2e} @step={args.warmup}（论文 base ≈7e-4）")
    if peak_lr > 1.5e-3:
        print("[train] !! 峰值 lr 偏大：37000 词表下模型易坍缩成『只输出高频词』、BLEU 长期为 0。")
        print("[train]    建议 --lr-factor 调到 0.15 左右，或把 --warmup 加大到 1000+。")

    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[args.dtype]
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = make_scaler(use_amp and amp_dtype is torch.float16)
    print(f"[train] dtype={args.dtype} amp={use_amp} grad_scaler={scaler.is_enabled()}")

    step = 0
    best_bleu = -1.0
    last_path = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last_path):
        sd = load_ckpt(last_path)
        model.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"]); step = sd["step"]
        print(f"[train] 从 step {step} 续训")
        # 继承 best.pt 的成绩，否则续训后第一个 eval 会无条件覆盖掉此前更好的 best.pt
        bp = os.path.join(args.out, "best.pt")
        if os.path.exists(bp):
            b = load_ckpt(bp).get("bleu")
            if b is not None:
                best_bleu = float(b)
                print(f"[train] 继承 best BLEU={best_bleu:.2f}（更差的评测不会覆盖 best.pt）")

    snapshots: List[dict] = []
    t0 = time.time()
    run_loss, run_tok = 0.0, 0
    run_gnorm, gnorm_n = 0.0, 0
    epoch = 0

    accum = max(1, args.grad_accum)
    micro = 0
    while step < args.steps:
        epoch += 1
        for pairs in batches(train_bank, args.token_budget, True, seed=args.seed + epoch,
                             max_len=args.max_len, indices=subset):
            src, tin, tout, ntok = collate(pairs, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                enabled=use_amp):
                logits = forward(model, src, tin)
                loss = ce_sum(logits, tout, V, args.label_smoothing, args.ce_chunk) \
                    / max(ntok, 1) / accum

            lv = float(loss.detach()) * accum  # 每 token loss（显示 / NaN 检查）
            if math.isnan(lv) or math.isinf(lv):
                print(f"[step {step}] !! loss={lv}，出现 NaN/Inf，已停止。请把 --dtype 改为 fp32 重试以定位。")
                save_ckpt({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg}, last_path)
                return

            if micro == 0:
                opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += lv * ntok; run_tok += ntok
            micro += 1
            if micro < accum:
                continue
            micro = 0

            if scaler.is_enabled():
                scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            run_gnorm += gnorm; gnorm_n += 1

            step += 1
            for g in opt.param_groups:
                g["lr"] = noam(step, args.d_model, args.lr_factor, args.warmup)
            if scaler.is_enabled():
                scaler.step(opt); scaler.update()
            else:
                opt.step()

            if step % args.log_every == 0:
                el = time.time() - t0
                lr = opt.param_groups[0]["lr"]
                mem = f" 峰值显存={torch.cuda.max_memory_allocated()/2**30:.1f}GB" if device.type == "cuda" else ""
                # gnorm 是裁剪前的总梯度范数：长期贴着 1.00 说明每步都被裁，等效步长比 lr 小很多
                print(f"[step {step}] loss={run_loss/max(run_tok,1):.4f} lr={lr:.2e} "
                      f"gnorm={run_gnorm/max(gnorm_n,1):.2f} "
                      f"tok/s={run_tok/max(el,1e-9):.0f} 已用{el/60:.1f}min{mem}", flush=True)
                run_loss, run_tok = 0.0, 0
                run_gnorm, gnorm_n = 0.0, 0

            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                bleu = evaluate(model, eval_bank, tok, device, n=args.eval_n,
                                beam=getattr(args, "eval_beam", 1), max_len=args.max_len, show=2)
                print(f"[step {step}] >>> eval BLEU={bleu:.2f} (n={min(args.eval_n, eval_bank.n)})", flush=True)
                probe = source_sensitivity(model, train_bank, device, V, args.probe_n,
                                           args.max_len, subset)
                if probe is not None:
                    own, shuf, blank = probe
                    gap = shuf - own
                    flat = max(abs(gap), abs(blank - own)) < 1e-3
                    flag = ""
                    if flat:
                        flag = ("  !! 真源/打乱源/全UNK 三种 loss 完全相同：编码器已不携带源句信息，"
                                "继续训不会恢复，必须换更小的 lr 重开")
                    elif gap < 0.05:
                        flag = "  !  源句影响偏弱（早期正常，2000 步后仍 <0.05 才要警惕）"
                    print(f"[step {step}] [probe] loss(真源)={own:.3f} loss(打乱源)={shuf:.3f} "
                          f"loss(全UNK源)={blank:.3f} Δ={gap:+.3f}{flag}", flush=True)
                ast = attention_stats(model, train_bank, device, args.probe_n,
                                      args.max_len, subset)
                if ast is not None:
                    enc, dec = ast
                    worst = enc[-1] if enc else float("nan")
                    flag = ""
                    if worst > 0.98:
                        flag = "  !! 编码器末层注意力已均匀：过平滑开始，源句信息正在被抹平"
                    print(f"[step {step}] [attn] enc={'/'.join('%.2f' % x for x in enc)} "
                          f"dec={'/'.join('%.2f' % x for x in dec)}"
                          f"  （1.00=均匀平均，>0.95 危险）{flag}", flush=True)
                if bleu > best_bleu:
                    best_bleu = bleu
                    save_ckpt({"model": model.state_dict(), "step": step, "bleu": bleu, "cfg": cfg},
                              os.path.join(args.out, "best.pt"))
                model.train()

            if step % args.save_every == 0:
                save_ckpt({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg}, last_path)
                snapshots.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                snapshots = snapshots[-args.avg_k:]

            if step >= args.steps:
                break
        # 小数据 + 大步数时靠多 epoch 补足

    save_ckpt({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg}, last_path)
    if snapshots:
        avg = average_states(snapshots)
        save_ckpt({"model": avg, "step": step, "avg": len(snapshots), "cfg": cfg}, os.path.join(args.out, "avg.pt"))
        print(f"[train] 已保存最后 {len(snapshots)} 个 checkpoint 的平均权重 avg.pt")
    print(f"[train] 完成。best BLEU={best_bleu:.2f}（best.pt）")


def cmd_train(args):
    run_training(args, overfit=False)


def cmd_overfit(args):
    run_training(args, overfit=True)


# ==============================================================================
# eval
# ==============================================================================
@torch.no_grad()
def cmd_eval(args):
    device = get_device(args.device)
    tok = load_tokenizer(args.data)
    V = vocab_size_of(args.data)
    sd = load_ckpt(args.ckpt)
    cfg = sd.get("cfg") or model_cfg_from_args(args)  # 优先用 ckpt 保存的配置
    model = build_model(V, cfg).to(device)
    model.load_state_dict(sd["model"])
    model.eval()
    print(f"[eval] ckpt step={sd.get('step')} avg={sd.get('avg')} bleu={sd.get('bleu')}")
    bank = Bank(args.data, args.split)
    bleu = evaluate(model, bank, tok, device, n=args.limit or bank.n,
                    beam=args.beam, alpha=args.lp, max_len=args.max_len, show=3)
    print(f"[eval] BLEU = {bleu:.2f} (n={min(args.limit or bank.n, bank.n)}, beam={args.beam})")


# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="nmt_v3：手写 transformer_clean 模型 + 可靠管线")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--train-tsv", required=True)
    p.add_argument("--test-tsv", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tokenizer", default="word", choices=["sp", "word"])
    p.add_argument("--vocab-size", type=int, default=3000)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--reuse-sp", action="store_true",
                   help="out-dir 里已有 sp.model 时直接复用，不重新训练 BPE（内存盘重建后保持词表一致）")
    p.add_argument("--sp-sentences", type=int, default=2000000,
                   help="训练 BPE 时最多采样多少行语料（默认 200 万行；全量 900 万行会吃光内存）")
    p.set_defaults(func=cmd_prepare)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", required=True)
    common.add_argument("--device", default="auto")
    common.add_argument("--dropout", type=float, default=0.1)
    common.add_argument("--max-len", type=int, default=128)
    common.add_argument("--seed", type=int, default=1)

    def add_model(p, d_model, d_ff, heads, layers):
        p.add_argument("--d-model", type=int, default=d_model)
        p.add_argument("--d-ff", type=int, default=d_ff)
        p.add_argument("--heads", type=int, default=heads)
        p.add_argument("--layers", type=int, default=layers)
        p.add_argument("--norm-first", action="store_true",
                       help="用 Pre-LN（每层先 LN 再进子层，残差直通）。论文是 Post-LN，"
                            "但在 6 层 + 单卡 + 37k 词表下 Post-LN 会过平滑：编码器各层注意力"
                            "熵迅速变成 1.0（均匀平均），自动退化成一个只带句级信息的编码器")
        p.add_argument("--emb-init", choices=["paper", "xavier"], default="paper",
                       help="paper=N(0,1/d_model) 词向量（论文 3.4，残差流 std=1、初始 logits≈1）；"
                            "xavier=对 dim>1 全部 xavier_uniform_（37000 行会把 std 压到 1/6）")

    t = sub.add_parser("train", parents=[common])
    add_model(t, 512, 2048, 8, 6)
    t.add_argument("--steps", type=int, default=100000)
    t.add_argument("--token-budget", type=int, default=25000)
    t.add_argument("--grad-accum", type=int, default=1,
                   help="梯度累积步数；等效 batch = token_budget × grad_accum")
    t.add_argument("--warmup", type=int, default=8000)
    # 论文 base 是 warmup=4000/factor=1.0（峰值 7e-4）。但在单卡 25k token/step 上，
    # Post-LN + fp16 + 37k 词表 + 三层权重共享的组合常在 1~3k 步内坍缩成「只输出高频德语句」，
    # 表现就是 loss 卡 4.9、任何源句都给同一句译文。默认改成 8000/0.6（峰值 4.3e-4），
    # 复现论文再传 --warmup 4000 --lr-factor 1.0。
    t.add_argument("--lr-factor", type=float, default=0.6)
    t.add_argument("--label-smoothing", type=float, default=0.1)
    t.add_argument("--ce-chunk", type=int, default=4096,
                   help="loss 分块行数；只影响显存，不影响结果。显存不够可调到 2048")
    t.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    t.add_argument("--out", required=True)
    t.add_argument("--log-every", type=int, default=100)
    t.add_argument("--save-every", type=int, default=2000)
    t.add_argument("--avg-k", type=int, default=5)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--eval-n", type=int, default=200)
    t.add_argument("--eval-beam", type=int, default=2,
                   help="训练中评测用几路 beam；1=贪心（快但爱复读，BLEU 会大幅波动）")
    t.add_argument("--probe-n", type=int, default=16,
                   help="每次 eval 顺带测「源句敏感性 Δ」，0 表示关闭")
    t.add_argument("--resume", action="store_true")
    t.set_defaults(func=cmd_train)

    o = sub.add_parser("overfit", parents=[common])
    add_model(o, 256, 1024, 4, 2)
    o.add_argument("--steps", type=int, default=1500)
    o.add_argument("--token-budget", type=int, default=4096)
    o.add_argument("--grad-accum", type=int, default=1)
    o.add_argument("--warmup", type=int, default=200)
    # d_model=256 时 Noam 的 lr 会被放大 sqrt(2) 倍；warmup=200 又放大 sqrt(20) 倍，
    # 峰值 4.4e-3 是论文(≈7e-4)的 6 倍 —— 37000 词表下几百步就坍缩成"只输出高频词"。
    # 0.15 把峰值拉回 ≈6.6e-4，实测 400 步即可把 128 句 overfit 到 BLEU=100。
    o.add_argument("--lr-factor", type=float, default=0.15)
    o.add_argument("--label-smoothing", type=float, default=0.0)
    o.add_argument("--ce-chunk", type=int, default=4096)
    o.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    o.add_argument("--out", required=True)
    o.add_argument("--overfit-n", type=int, default=64)
    o.add_argument("--log-every", type=int, default=100)
    o.add_argument("--save-every", type=int, default=100000)
    o.add_argument("--avg-k", type=int, default=5)
    o.add_argument("--eval-every", type=int, default=250)
    o.add_argument("--eval-n", type=int, default=50)
    o.add_argument("--probe-n", type=int, default=16, help="同 train，0 关闭")
    o.add_argument("--resume", action="store_true")
    o.set_defaults(func=cmd_overfit)

    e = sub.add_parser("eval", parents=[common])
    add_model(e, 512, 2048, 8, 6)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--split", default="test")
    e.add_argument("--limit", type=int, default=3000)
    e.add_argument("--beam", type=int, default=4)
    e.add_argument("--lp", type=float, default=0.6)
    e.set_defaults(func=cmd_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

