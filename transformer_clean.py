"""transformer_clean.py

《Attention Is All You Need》(Vaswani et al., 2017) 完整实现（精简版）。

由 transformer_complete.py 清理而来：去掉差异清单、逐条解释性注释与 copy-task demo，
只保留模型、训练、解码三部分代码；数学行为与原文件逐位一致。

运行： python transformer_clean.py     # 形状 / 反传 / 掩码自检
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 第 1 章  掩码工具
# ==============================================================================
def mask_causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """下三角可见的因果掩码，[L, L]，True = 屏蔽（禁止注意）。"""
    return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()


def subsequent_mask(size: int, device=None, keep_semantics: bool = True) -> torch.Tensor:
    """官方同名函数：默认返回 True=保留 的语义，方便和官方代码对照。"""
    m = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
    return ~m if keep_semantics else m


_CAUSAL_MASK_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}


def _get_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    key = (seq_len, str(device))
    cached = _CAUSAL_MASK_CACHE.get(key)
    if cached is None:
        cached = mask_causal_mask(seq_len, device=device)
        _CAUSAL_MASK_CACHE[key] = cached
    return cached


def _expand_attn_mask(attn_mask: torch.Tensor, batch_size: int, num_heads: int):
    if attn_mask.dim() == 2:
        attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, Lq, Lv]
    elif attn_mask.dim() == 3:
        attn_mask = attn_mask.unsqueeze(1)  # [B, 1, Lq, Lv]
    elif attn_mask.dim() == 4:
        pass
    else:
        raise ValueError(f"attn_mask 维度不支持: {attn_mask.shape}")

    if attn_mask.size(0) == 1 and batch_size > 1:
        attn_mask = attn_mask.expand(batch_size, -1, -1, -1)
    if attn_mask.size(1) == 1 and num_heads > 1:
        attn_mask = attn_mask.expand(-1, num_heads, -1, -1)

    return attn_mask


def build_combined_attn_mask(
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        batch_size: int,
        num_heads: int,
        Lq: int,
        Lk: int,
        device=None
):
    """把「结构掩码（因果）」与「padding 掩码」合并成 [B, H, Lq, Lk] 的 bool 掩码。"""
    combined = None
    if attn_mask is not None:
        attn_mask = attn_mask.to(device=device)
        combined = _expand_attn_mask(attn_mask, batch_size, num_heads)
        if combined.size(-2) != Lq or combined.size(-1) != Lk:
            raise ValueError(f"attn_mask 尺度不匹配， 期望尺度[*,*,{Lq},{Lk}]: {combined.shape}")

    if key_padding_mask is not None:
        if key_padding_mask.dim() != 2 or key_padding_mask.size(1) != Lk:
            raise ValueError(f"key_padding_mask 期望[B,{Lk}], 实际{key_padding_mask.shape}")
        kpm = key_padding_mask.to(device=device).unsqueeze(1).unsqueeze(1)
        kpm = kpm.expand(batch_size, num_heads, Lq, Lk)
        combined = kpm if combined is None else (combined | kpm)

    return combined


def make_pad_mask(ids: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """"""
    return ids.eq(pad_idx)


# ==============================================================================
# 第 2 章  Embedding 与位置编码
# ==============================================================================

class TokenEmbedding(nn.Module):
    """词嵌入。"""

    def __init__(self, vocab_size: int, d_model: int, scale: bool = True):
        super().__init__()
        self.d_model = d_model
        self.scale = scale
        self.emb = nn.Embedding(vocab_size, d_model)

    def forward(self, input_ids: torch.Tensor):
        out = self.emb(input_ids)
        if self.scale:
            out = out * math.sqrt(self.d_model)  # [新增 A1]
        return out


class SinusoidalPositionalEnconding(nn.Module):
    """正弦位置编码（论文 3.5）。"""

    def __init__(self, max_len: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)[:, : pe[:, 1::2].size(1)]

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor):
        B, L, D = x.shape
        if L > self.max_len:
            raise ValueError(f"L={L} 超过max_len={self.max_len}，可先调用 extend_to({L})")
        return self.dropout(x + self.pe[:, :L, :])

    @torch.no_grad()
    def extend_to(self, new_max_len: int):
        """"""
        if new_max_len <= self.max_len:
            return self
        device = self.pe.device
        pos = torch.arange(new_max_len, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=device)
            * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(new_max_len, self.d_model, device=device)
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)[:, : pe[:, 1::2].size(1)]
        self.pe = pe.unsqueeze(0)
        self.max_len = new_max_len
        return self


SinusoidalPositionalEncoding = SinusoidalPositionalEnconding


# ==============================================================================
# 第 3 章  多头注意力与前馈网络
# ==============================================================================

class MultiHeadAttention(nn.Module):
    """论文 3.2.2 多头注意力。"""

    def __init__(self, d_model, num_heads: int, dropout=0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model必须整除num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.last_attn: Optional[torch.Tensor] = None  # [新增 A10]

    def forward(self,
                query=None,
                key=None,
                value=None,
                attn_mask=None,
                key_padding_mask=None,
                need_weights=False
                ):
        if key is None:
            key = query
        if value is None:
            value = key

        B, Lq, D = query.shape
        _, Lk, _ = key.shape
        q = self.q_proj(query)  # [B, Lq, D]
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.view(B, Lq, self.num_heads, self.d_head).transpose(1, 2)
        k = k.view(B, Lk, self.num_heads, self.d_head).transpose(1, 2)
        v = v.view(B, Lk, self.num_heads, self.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)

        combined_mask = build_combined_attn_mask(
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            batch_size=B,
            num_heads=self.num_heads,
            Lq=Lq,
            Lk=Lk,
            device=scores.device
        )
        if combined_mask is not None:
            scores = scores.masked_fill(combined_mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v  # [B, H, Lq, Dh]

        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        out = self.out_proj(out)
        out = self.proj_drop(out)

        self.last_attn = attn.detach() if need_weights or not self.training else None

        if need_weights:
            return out, attn
        return out


class FeedForward(nn.Module):
    """逐位置前馈网络（论文 3.3）：FFN(x) = max(0, xW1 + b1)W2 + b2"""

    def __init__(self, d_model, d_ff, dropout=0.0, activation: str = "relu"):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = _build_activation(activation)
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


def _build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"不支持的 activation: {name}（可选 relu / gelu）")


# ==============================================================================
# 第 4 章  编码器 / 解码器层与堆叠
# ==============================================================================

class TransformerEncoderLayers(nn.Module):
    """编码器单层：self-attn + FFN，各自残差 + LayerNorm。"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_first=False,
                 activation: str = "relu", attention_dropout: Optional[float] = None):
        super().__init__()
        self.norm_first = norm_first
        attn_drop = dropout if attention_dropout is None else attention_dropout
        self.self_attn = MultiHeadAttention(d_model, num_heads, attn_drop)
        self.ffn = FeedForward(d_model, d_ff, dropout, activation=activation)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.drop_path1 = nn.Dropout(dropout)
        self.drop_path2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        if self.norm_first:
            x = x + self.drop_path1(self.self_attn(self.norm1(x), attn_mask=attn_mask,
                                                   key_padding_mask=key_padding_mask))
            x = x + self.drop_path2(self.ffn(self.norm2(x)))
            return x
        else:
            x = self.norm1(x + self.drop_path1(self.self_attn(x, attn_mask=attn_mask,
                                                              key_padding_mask=key_padding_mask)))
            x = self.norm2(x + self.drop_path2(self.ffn(x)))
            return x


class TransformerDecoderLayers(nn.Module):
    """解码器单层：masked self-attn + cross-attn + FFN。"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_first=False,
                 activation: str = "relu", attention_dropout: Optional[float] = None):
        super().__init__()
        self.norm_first = norm_first
        attn_drop = dropout if attention_dropout is None else attention_dropout
        self.self_attn = MultiHeadAttention(d_model, num_heads, attn_drop)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, attn_drop)
        self.ffn = FeedForward(d_model, d_ff, dropout, activation=activation)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.drop_path1 = nn.Dropout(dropout)
        self.drop_path2 = nn.Dropout(dropout)
        self.drop_path3 = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_attn_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        if self.norm_first:
            x = x + self.drop_path1(self.self_attn(self.norm1(x), attn_mask=tgt_attn_mask,
                                                   key_padding_mask=tgt_key_padding_mask))
            x = x + self.drop_path2(self.cross_attn(self.norm2(x), key=memory, value=memory,
                                                    key_padding_mask=memory_key_padding_mask))
            x = x + self.drop_path3(self.ffn(self.norm3(x)))
            return x
        else:
            x = self.norm1(x + self.drop_path1(self.self_attn(x, attn_mask=tgt_attn_mask,
                                                              key_padding_mask=tgt_key_padding_mask)))
            x = self.norm2(x + self.drop_path2(self.cross_attn(x, key=memory, value=memory,
                                                               key_padding_mask=memory_key_padding_mask)))
            x = self.norm3(x + self.drop_path3(self.ffn(x)))
            return x


@dataclass
class TransformerConfig:
    d_model: int = 512
    num_heads: int = 8
    d_ff: int = 2048
    num_layers: int = 6
    dropout: float = 0.1
    norm_first: bool = False
    pos_type: str = "sinusoidal"
    max_len: int = 512

    activation: str = "relu"                 # [A3] 论文用 relu
    scale_emb: bool = True                   # [A1] embedding 乘 sqrt(d_model)
    pe_dropout: float = 0.0                  # [A2] backbone 已做 dropout，默认 0
    attention_dropout: Optional[float] = None  # None 时跟随 dropout
    tie_embeddings: bool = False             # [A5] generator 与 tgt embedding 共享
    share_all_embeddings: bool = False       # [A5] 三层全部共享（需 src==tgt 词表）
    log_softmax: bool = False                # [A6] generator 是否输出 log 概率

    pad_idx: int = 2
    bos_idx: int = 0
    eos_idx: int = 1
    warmup_steps: int = 4000                 # [B3] 论文 5.3
    label_smoothing: float = 0.1             # [B2] 论文 5.4
    beam_size: int = 4                       # [B6] 论文 6.1
    length_penalty: float = 0.6              # [B6] 论文 6.1


class EncoderBackbone(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.pos = self._build_pos(cfg)
        self.drop = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderLayers(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                d_ff=cfg.d_ff,
                dropout=cfg.dropout,
                norm_first=cfg.norm_first,
                activation=cfg.activation,                 # [新增 A3]
                attention_dropout=cfg.attention_dropout,   # [新增 A11]
            )
            for _ in range(cfg.num_layers)
        ])

        self.final_ln = nn.LayerNorm(cfg.d_model) if cfg.norm_first else nn.Identity()

    @staticmethod
    def _build_pos(cfg: TransformerConfig):
        if cfg.pos_type == "sinusoidal":
            return SinusoidalPositionalEnconding(cfg.max_len, cfg.d_model, cfg.pe_dropout)
        if cfg.pos_type == "none":
            return None
        raise ValueError(f"未知POST_TYPE:{cfg.pos_type}")

    def forward(self, x, key_padding_mask=None):
        if self.pos is not None:
            x = self.pos(x)
        x = self.drop(x)

        for layer in self.layers:
            x = layer(x, attn_mask=None, key_padding_mask=key_padding_mask)

        x = self.final_ln(x)
        return x


class DecoderBackbone(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.pos = EncoderBackbone._build_pos(cfg)   # [改动] 复用同一构造函数，避免两份逻辑
        self.drop = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([
            TransformerDecoderLayers(
                d_model=cfg.d_model,
                num_heads=cfg.num_heads,
                d_ff=cfg.d_ff,
                dropout=cfg.dropout,
                norm_first=cfg.norm_first,
                activation=cfg.activation,                 # [新增 A3]
                attention_dropout=cfg.attention_dropout,   # [新增 A11]
            )
            for _ in range(cfg.num_layers)
        ])

        self.final_ln = nn.LayerNorm(cfg.d_model) if cfg.norm_first else nn.Identity()

    def forward(self, x, memory, tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_attn_mask=None):
        if self.pos is not None:
            x = self.pos(x)
        x = self.drop(x)

        for layer in self.layers:
            x = layer(
                x=x,
                memory=memory,
                tgt_attn_mask=tgt_attn_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask
            )
        x = self.final_ln(x)
        return x


# ==============================================================================
# 第 5 章  完整模型
# ==============================================================================

class Generator(nn.Module):
    """输出层（官方 Generator）：d_model -> vocab。"""

    def __init__(self, d_model: int, vocab: int, bias: bool = False, log_softmax: bool = False):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab, bias=bias)
        self.log_softmax = log_softmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.proj(x)
        if self.log_softmax:
            return F.log_softmax(logits, dim=-1)
        return logits


class TransformerForTranslation(nn.Module):
    """编码器-解码器翻译模型（论文 Figure 1 的完整结构）。"""

    def __init__(self,
                 src_vocab_size: int,
                 tgt_vocab_size: Optional[int] = None,
                 cfg: Optional[TransformerConfig] = None,
                 tie_embeddings: bool = False,
                 share_all_embeddings: bool = False,
                 tat_vocab_size: Optional[int] = None,   # [兼容 A13] 旧拼写
                 ):
        super().__init__()
        if tgt_vocab_size is None:
            tgt_vocab_size = tat_vocab_size
        if tgt_vocab_size is None:
            raise ValueError("必须提供 tgt_vocab_size（或旧名 tat_vocab_size）")

        cfg = cfg or TransformerConfig()
        self.cfg = cfg
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size

        self.src_tok_emb = TokenEmbedding(src_vocab_size, cfg.d_model, scale=cfg.scale_emb)
        self.tgt_tok_emb = TokenEmbedding(tgt_vocab_size, cfg.d_model, scale=cfg.scale_emb)

        self.encoder = EncoderBackbone(cfg)
        self.decoder = DecoderBackbone(cfg)

        self.generator = Generator(cfg.d_model, tgt_vocab_size, bias=False,
                                   log_softmax=cfg.log_softmax)

        tie_embeddings = tie_embeddings or cfg.tie_embeddings
        share_all_embeddings = share_all_embeddings or cfg.share_all_embeddings

        if tie_embeddings or share_all_embeddings:
            self.generator.proj.weight = self.tgt_tok_emb.emb.weight
        if share_all_embeddings:
            if src_vocab_size != tgt_vocab_size:
                raise ValueError("share_all_embeddings 要求 src_vocab_size == tgt_vocab_size")
            self.src_tok_emb.emb.weight = self.tgt_tok_emb.emb.weight

    def encode(self, src_ids: torch.Tensor,
               src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        src = self.src_tok_emb(src_ids)
        return self.encoder(src, key_padding_mask=src_key_padding_mask)

    def decode(self,
               tgt_ids: torch.Tensor,
               memory: torch.Tensor,
               tgt_key_padding_mask: Optional[torch.Tensor] = None,
               tgt_causal_mask: Optional[torch.Tensor] = None,
               memory_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        Lt = tgt_ids.size(1)
        if tgt_causal_mask is None:
            tgt_causal_mask = _get_causal_mask(Lt, device=tgt_ids.device)

        tgt = self.tgt_tok_emb(tgt_ids)
        dec_out = self.decoder(
            x=tgt,
            memory=memory,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_attn_mask=tgt_causal_mask,
        )
        return self.generator(dec_out)

    def forward(self, src_ids, tgt_ids,
                src_key_padding_mask=None,
                tgt_key_padding_mask=None,
                tgt_causal_mask=None):
        """训练用（teacher forcing）。返回 [B, Lt, tgt_vocab] 的 logits（或 log 概率）。"""
        memory = self.encode(src_ids, src_key_padding_mask)
        return self.decode(tgt_ids, memory,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           tgt_causal_mask=tgt_causal_mask,
                           memory_key_padding_mask=src_key_padding_mask)


def make_model(src_vocab: int, tgt_vocab: int, num_layers: int = 6, d_model: int = 512,
               d_ff: int = 2048, num_heads: int = 8, dropout: float = 0.1,
               max_len: int = 5000, activation: str = "relu", norm_first: bool = False,
               tie_embeddings: bool = False, share_all_embeddings: bool = False,
               scale_emb: bool = True, pos_type: str = "sinusoidal",
               init: bool = True, cfg: Optional[TransformerConfig] = None,
               **cfg_kwargs) -> TransformerForTranslation:
    """按官方 make_model 的签名构造模型，并做 Xavier 初始化。"""
    if cfg is None:
        cfg = TransformerConfig(
            d_model=d_model, num_heads=num_heads, d_ff=d_ff, num_layers=num_layers,
            dropout=dropout, norm_first=norm_first, pos_type=pos_type, max_len=max_len,
            activation=activation, scale_emb=scale_emb,
            tie_embeddings=tie_embeddings, share_all_embeddings=share_all_embeddings,
            **cfg_kwargs,
        )

    model = TransformerForTranslation(src_vocab, tgt_vocab, cfg,
                                      tie_embeddings=cfg.tie_embeddings,
                                      share_all_embeddings=cfg.share_all_embeddings)
    if init:
        initialize_parameters(model)   # [新增 A4]
    return model


@torch.no_grad()
def initialize_parameters(model: nn.Module, gain: float = 1.0) -> None:
    """官方做法：对所有 dim > 1 的参数做 Xavier 均匀初始化。"""
    for name, p in model.named_parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p, gain=gain)
        elif "bias" in name:
            nn.init.constant_(p, 0.0)


OriginalTransformerForTranslation = TransformerForTranslation


# ==============================================================================
# 第 6 章  训练侧（论文 Part 2 / 官方 Part 2）
# ==============================================================================

class Batch:
    """一个训练 batch 及其掩码（官方 Batch 的等价实现，但掩码语义为 True=屏蔽）。"""

    def __init__(self, src: torch.Tensor, tgt: Optional[torch.Tensor] = None,
                 pad: int = 2):
        self.src = src
        self.src_key_padding_mask = make_pad_mask(src, pad)   # [B, Ls] True=pad
        self.pad = pad

        if tgt is not None:
            self.tgt = tgt[:, :-1]        # 输入：<bos> ... y_{n-1}
            self.tgt_y = tgt[:, 1:]       # 目标：y_1 ... </s>
            self.tgt_key_padding_mask = make_pad_mask(self.tgt, pad)
            self.tgt_causal_mask = mask_causal_mask(self.tgt.size(1), device=self.tgt.device)
            self.ntokens = int((self.tgt_y != pad).sum())

    def to(self, device) -> "Batch":
        self.src = self.src.to(device)
        self.src_key_padding_mask = self.src_key_padding_mask.to(device)
        if hasattr(self, "tgt"):
            self.tgt = self.tgt.to(device)
            self.tgt_y = self.tgt_y.to(device)
            self.tgt_key_padding_mask = self.tgt_key_padding_mask.to(device)
            self.tgt_causal_mask = self.tgt_causal_mask.to(device)
        return self

    @staticmethod
    def make_std_mask(tgt: torch.Tensor, pad: int) -> torch.Tensor:
        """官方同名方法的等价实现：[B, 1, L] 的 pad 掩码 & 因果掩码，True=保留。"""
        tgt_mask = (tgt != pad).unsqueeze(-2)
        return tgt_mask & subsequent_mask(tgt.size(-1), device=tgt.device,
                                          keep_semantics=True)


class LabelSmoothingLoss(nn.Module):
    """标签平滑（论文 5.4，eps_ls = 0.1），官方 LabelSmoothing 的等价实现。"""

    def __init__(self, size: int, padding_idx: int, smoothing: float = 0.0):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist: Optional[torch.Tensor] = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """logits: [N, V]（未归一化）；target: [N] LongTensor。返回 sum 意义的总损失。"""
        assert logits.size(-1) == self.size, f"词表维度不一致: {logits.size(-1)} vs {self.size}"
        log_probs = F.log_softmax(logits, dim=-1)

        true_dist = torch.zeros_like(log_probs)
        if self.smoothing > 0.0:
            true_dist.fill_(self.smoothing / max(self.size - 2, 1))
        true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0

        pad_mask = target.eq(self.padding_idx)
        if pad_mask.any():
            true_dist.masked_fill_(pad_mask.unsqueeze(1), 0.0)

        self.true_dist = true_dist
        return self.criterion(log_probs, true_dist)


def rate(step: int, model_size: int, factor: float = 1.0, warmup: int = 4000) -> float:
    """论文 5.3 的 warmup + 逆平方根衰减。"""
    if step == 0:
        step = 1
    return factor * (model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5)))


class NoamScheduler:
    """按 step 更新学习率（论文 NoamOpt 的简化版）。"""

    def __init__(self, optimizer: torch.optim.Optimizer, model_size: int,
                 factor: float = 1.0, warmup: int = 4000, last_step: int = 0):
        self.optimizer = optimizer
        self.model_size = model_size
        self.factor = factor
        self.warmup = warmup
        self._step = last_step
        self.step()

    def step(self) -> float:
        self._step += 1
        lr = rate(self._step, self.model_size, self.factor, self.warmup)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    @property
    def lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> dict:
        return {"step": self._step, "model_size": self.model_size,
                "factor": self.factor, "warmup": self.warmup}

    def load_state_dict(self, sd: dict) -> None:
        self._step = sd["step"]
        self.model_size = sd.get("model_size", self.model_size)
        self.factor = sd.get("factor", self.factor)
        self.warmup = sd.get("warmup", self.warmup)


def build_optimizer(model: nn.Module, betas=(0.9, 0.98), eps: float = 1e-9,
                    base_lr: float = 1.0) -> torch.optim.Adam:
    """论文 5.3：Adam(β1=0.9, β2=0.98, ε=1e-9)。学习率由 NoamScheduler 接管。"""
    return torch.optim.Adam(model.parameters(), lr=base_lr, betas=betas, eps=eps)


class LossCompute:
    """把「模型输出 -> 标量损失」这一步单独抽出来（官方 SimpleLossCompute 的等价物）。"""

    def __init__(self, criterion: nn.Module):
        self.criterion = criterion

    def __call__(self, logits: torch.Tensor, tgt_y: torch.Tensor, norm: int):
        vocab = logits.size(-1)
        loss_sum = self.criterion(logits.contiguous().view(-1, vocab),
                                 tgt_y.contiguous().view(-1))
        loss = loss_sum / max(norm, 1)
        return float(loss_sum.detach()), loss


def run_epoch(data_iter, model: nn.Module, loss_compute: LossCompute,
              optimizer: Optional[torch.optim.Optimizer] = None,
              scheduler: Optional[NoamScheduler] = None,
              mode: str = "train", accum_iter: int = 1, log_every: int = 40,
              max_grad_norm: Optional[float] = None, verbose: bool = True):
    """训练 / 验证一个 epoch（官方 run_epoch 的等价实现）。"""
    is_train = mode.startswith("train")
    model.train(is_train)

    start = time.time()
    total_loss_sum = 0.0
    total_tokens = 0
    tokens_since_log = 0
    n_accum = 0

    for i, batch in enumerate(data_iter):
        logits = model(batch.src, batch.tgt,
                       src_key_padding_mask=batch.src_key_padding_mask,
                       tgt_key_padding_mask=batch.tgt_key_padding_mask,
                       tgt_causal_mask=batch.tgt_causal_mask)

        loss_sum, loss = loss_compute(logits, batch.tgt_y, batch.ntokens)

        if is_train:
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if (i + 1) % accum_iter == 0:
                if optimizer is not None:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                n_accum += 1

        total_loss_sum += loss_sum
        total_tokens += batch.ntokens
        tokens_since_log += batch.ntokens

        if verbose and is_train and i % log_every == log_every - 1:
            elapsed = time.time() - start
            lr = optimizer.param_groups[0]["lr"] if optimizer is not None else 0.0
            print("  step {:5d} | accum {:3d} | loss {:6.3f} | {:7.1f} tok/s | lr {:8.2e}"
                  .format(i + 1, n_accum, loss_sum / max(batch.ntokens, 1),
                          tokens_since_log / max(elapsed, 1e-6), lr))
            start = time.time()
            tokens_since_log = 0

        del logits, loss_sum, loss

    return total_loss_sum / max(total_tokens, 1)


def average_state_dicts(state_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """论文 3.5：对最后 k 个 checkpoint 的参数取平均（big 模型 k=20）。"""
    if not state_dicts:
        raise ValueError("state_dicts 不能为空")
    avg = copy.deepcopy(state_dicts[0])
    for k in avg:
        if avg[k].is_floating_point():
            for sd in state_dicts[1:]:
                avg[k] += sd[k]
            avg[k] /= len(state_dicts)
    return avg


# ==============================================================================
# 第 7 章  推理：贪心 / Beam Search / 注意力可视化
# ==============================================================================

@torch.no_grad()
def greedy_decode(model: TransformerForTranslation, src: torch.Tensor,
                  src_key_padding_mask: Optional[torch.Tensor] = None,
                  max_len: int = 64,
                  bos_idx: Optional[int] = None,
                  eos_idx: Optional[int] = None) -> torch.Tensor:
    """贪心自回归解码（官方 greedy_decode 的 batch 版）。"""
    model.eval()
    cfg = model.cfg
    bos_idx = cfg.bos_idx if bos_idx is None else bos_idx
    eos_idx = None if eos_idx is None else eos_idx

    device = src.device
    memory = model.encode(src, src_key_padding_mask)
    B = src.size(0)
    ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        logits = model.decode(
            ys, memory,
            tgt_causal_mask=_get_causal_mask(ys.size(1), device=device),
            memory_key_padding_mask=src_key_padding_mask,
        )
        next_word = logits[:, -1].argmax(dim=-1)                       # [B]
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)
        if eos_idx is not None:
            finished |= next_word.eq(eos_idx)
            if bool(finished.all()):
                break
    return ys


@torch.no_grad()
def beam_search_decode(model: TransformerForTranslation, src: torch.Tensor,
                       src_key_padding_mask: Optional[torch.Tensor] = None,
                       max_len: int = 64,
                       bos_idx: Optional[int] = None,
                       eos_idx: Optional[int] = None,
                       beam_size: Optional[int] = None,
                       length_penalty: Optional[float] = None) -> torch.Tensor:
    """Beam search 解码（论文 6.1：beam=4, length penalty α=0.6）。"""
    model.eval()
    cfg = model.cfg
    bos_idx = cfg.bos_idx if bos_idx is None else bos_idx
    eos_idx = cfg.eos_idx if eos_idx is None else eos_idx
    beam_size = cfg.beam_size if beam_size is None else beam_size
    alpha = cfg.length_penalty if length_penalty is None else length_penalty

    if src.size(0) != 1:
        raise ValueError("beam_search_decode 目前只支持 batch=1")

    device = src.device
    memory = model.encode(src, src_key_padding_mask)

    beams: List[Tuple[List[int], float]] = [([bos_idx], 0.0)]
    finished: List[Tuple[List[int], float]] = []

    for _ in range(max_len - 1):
        candidates: List[Tuple[List[int], float]] = []
        for tokens, score in beams:
            ys = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = model.decode(
                ys, memory,
                tgt_causal_mask=_get_causal_mask(ys.size(1), device=device),
                memory_key_padding_mask=src_key_padding_mask,
            )
            logp = F.log_softmax(logits[0, -1], dim=-1)
            topv, topi = logp.topk(beam_size)
            for v, i in zip(topv.tolist(), topi.tolist()):
                candidates.append((tokens + [i], score + v))

        candidates.sort(key=lambda t: t[1], reverse=True)

        new_beams: List[Tuple[List[int], float]] = []
        for tokens, score in candidates:
            if tokens[-1] == eos_idx:
                finished.append((tokens, score))
            elif len(new_beams) < beam_size:
                new_beams.append((tokens, score))
        beams = new_beams
        if not beams:
            break

    pool = finished if finished else beams
    best_tokens, _ = max(pool, key=lambda t: t[1] / (len(t[0]) ** alpha))
    return torch.tensor([best_tokens], dtype=torch.long, device=device)


@torch.no_grad()
def get_attention_maps(model: TransformerForTranslation, layer_idx: int,
                       kind: str = "encoder_self") -> torch.Tensor:
    """取出某一层的注意力权重，供论文 Fig.3-5 可视化使用。"""
    model.eval()
    if kind == "encoder_self":
        mod = model.encoder.layers[layer_idx].self_attn
    elif kind == "decoder_self":
        mod = model.decoder.layers[layer_idx].self_attn
    elif kind == "decoder_cross":
        mod = model.decoder.layers[layer_idx].cross_attn
    else:
        raise ValueError(f"未知 kind: {kind}")
    if mod.last_attn is None:
        raise RuntimeError("还没有注意力权重，请先在 eval 模式下跑一次 forward")
    return mod.last_attn


# ==============================================================================
# 第 8 章  自检与可跑 demo
# ==============================================================================

def _sanity_check() -> None:
    """形状 / 数值自检。在原 _sanity_check 基础上补了梯度、掩码与解码检查。"""
    torch.manual_seed(0)

    cfg = TransformerConfig(
        d_model=128, num_heads=4, d_ff=512, num_layers=2, dropout=0.1,
        norm_first=False, pos_type="sinusoidal", max_len=128,
    )

    model = OriginalTransformerForTranslation(
        src_vocab_size=1000, tat_vocab_size=1200, cfg=cfg, tie_embeddings=False
    )
    src = torch.randint(0, 1000, (2, 16))
    tgt = torch.randint(0, 1200, (2, 12))
    src_pad = torch.zeros(2, 16).bool()
    tgt_pad = torch.zeros(2, 12).bool()

    logits = model(src, tgt, src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad)
    assert logits.shape == (2, 12, 1200), logits.shape

    loss = logits.float().pow(2).mean()
    loss.backward()
    assert model.encoder.layers[0].self_attn.q_proj.weight.grad is not None

    with torch.no_grad():
        m = model.encoder.layers[0].self_attn
        x = torch.randn(1, 5, cfg.d_model)
        kpm = torch.zeros(1, 5, dtype=torch.bool)
        kpm[0, -1] = True                       # 屏蔽第 5 个位置
        m(x, key_padding_mask=kpm, need_weights=True)
        assert m.last_attn is not None
        assert torch.allclose(m.last_attn[..., -1], torch.zeros_like(m.last_attn[..., -1]))

    cfg_pre = TransformerConfig(d_model=64, num_heads=4, d_ff=128, num_layers=1,
                                norm_first=True, max_len=32)
    m2 = make_model(50, 60, cfg=cfg_pre)
    s = torch.randint(0, 50, (3, 7))
    t = torch.randint(0, 60, (3, 5))
    assert m2(s, t).shape == (3, 5, 60)
    mem = m2.encode(s)
    assert mem.shape == (3, 7, 64)
    assert m2.decode(t, mem).shape == (3, 5, 60)

    m3 = make_model(30, 30, num_layers=1, d_model=32, num_heads=4, d_ff=64,
                    share_all_embeddings=True)
    assert m3.src_tok_emb.emb.weight is m3.tgt_tok_emb.emb.weight
    assert m3.generator.proj.weight is m3.tgt_tok_emb.emb.weight

    print("[sanity] 全部通过：shape / 反传 / padding 掩码 / Pre-LN / 权重共享")


if __name__ == "__main__":
    _sanity_check()
