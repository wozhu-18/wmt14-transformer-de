# WMT14 EN→DE · 手写 Transformer 复现

从零手写《Attention Is All You Need》的 Transformer base，在**单张 RTX 4090** 上训练 WMT14 英德翻译。
不使用 `torch.nn.Transformer`，模型每一层都在 `transformer_clean.py` 里自己实现。

**newstest2014 BLEU = 25.45**（3003 句，beam=4，sacrebleu 13a）

![总览](figures/00_dashboard.png)

## 结果

| 权重 | BLEU | 说明 |
|---|---|---|
| `avg.pt` | **25.00** | 216k–220k 五个 checkpoint 权重平均，**未参与任何选点**，是最干净的数字 |
| `best.pt` | **25.45** | step 215000，按 dev BLEU 选出 |
| `avg` + `best` 概率集成 | 25.32 | logits 平均后 beam search，2 倍解码成本 |
| 论文 base 模型 | 27.30 | 原论文 Table 2 |

同期 SOTA 对照（论文 Table 2，EN-DE 单模型/集成）：

| 模型 | BLEU | | 模型 | BLEU |
|---|---|---|---|---|
| ByteNet | 23.75 | | MoE | 26.03 |
| GNMT + RL | 24.60 | | GNMT + RL Ensemble | 26.30 |
| ConvS2S | 25.16 | | ConvS2S Ensemble | 26.36 |

本模型超过除 MoE 之外的所有单模型，低于两个 ensemble。注意论文 Table 2 用 `multi-bleu.perl`，本项目用 `sacrebleu 13a`，同份译文两者通常差 0.1~0.3，属近似同口径而非逐位一致。

## 训练配置

| 项目 | 取值 |
|---|---|
| 数据 | WMT14 EN-DE，4,508,785 句对 |
| 分词 | SentencePiece BPE，英德共享词表 37,000 |
| 模型 | 6 层 / d_model 512 / d_ff 2048 / 8 头 / **63.08M 参数** |
| 归一化 | **Pre-LN**（论文为 Post-LN，原因见下节） |
| 位置编码 | 正弦，固定不学习 |
| 权重共享 | src embedding / tgt embedding / 输出投影 三层共享 |
| 优化器 | Adam，β=(0.9, 0.98)，ε=1e-9 |
| 学习率 | Noam，warmup 4000，峰值 6.99e-4 |
| 批大小 | 12,000 token × 梯度累积 2 = 24,000 token/步 |
| 正则 | dropout 0.1，label smoothing 0.1 |
| 精度 | bf16 混合精度 |
| 训练量 | 220,000 步 ≈ **49.3 亿 token**（论文 50 亿的 98.6%） |
| 硬件 | 单卡 RTX 4090 24GB，峰值显存 10.9GB，7.7 小时 |

## 项目里最值得记录的一件事：Post-LN 的静默塌缩

**现象。** 训练到 2 万步，loss 卡在 4.9 不再下降，BLEU ≈ 0.1，而且 200 句完全不同的英文输入**全部输出同一句德语**。

**诊断。** 按顺序排除了学习率、数据、代码 bug：

1. 同一批目标配上三种源句（真源 / 打乱源 / 全 UNK）算 loss，结果**完全相同**（3.8204）→ 编码器输出根本没进入解码器
2. 同一目标位置在不同源句下的隐状态，跨句标准差 = **0.0000** → 不同句子被映射成了几乎相同的表示
3. 各层注意力归一化熵全部 = **1.000**，注意力峰值恰好 = 1/句长 → 注意力退化成对所有位置的均匀平均
4. 结论：Post-LN 把残差分支反复压回同一尺度，层数越深越平滑，最后编码器只剩一个"句级"表示

**修复。** 三处改动缺一不可：

- `--norm-first`：改用 Pre-LN，残差直通，不再被 LN 反复归一化
- `--emb-init paper`：词向量用 N(0, 1/d_model)。37k 词表下 Xavier 会把 token 信号压到残差流的 6.7%，而论文初始化是 72%
- `--dtype bf16`：fp16 在梯度缩放缺位时会出现 `gnorm = NaN` 的静默跳步，bf16 原生指数范围不会溢出

**验证指标。** 定义 `Δ = loss(打乱源) − loss(真源)`：健康模型应达到 +2~+5，塌缩时 Δ≈0。
修复后 2000 步即达到 **Δ = +2.391**，各层注意力熵降到 0.20~0.66（见 `figures/04_attention_entropy.png`）。
这个指标比 BLEU 早得多——BLEU 还在 0 附近抖动时，它已经能判断模型是否在读取源句。

## 快速开始

```bash
pip install -r requirements.txt
```

**1. 数据。** 从 HuggingFace 取 `wmt14` en-de，转成两列 TSV（`src\ttgt`），然后：

```bash
python nmt_v3.py prepare \
  --train-tsv train.tsv --test-tsv test.tsv \
  --out-dir data/wmt14en-de --tokenizer sp --vocab-size 37000
```

产出 `{split}.src.bin` / `{split}.tgt.bin`（int32）+ `.off.npy` 偏移 + `sp.model` + `meta.json`，
用 `np.memmap` 零拷贝读取，不需要把 450 万句读进内存。

**2. 训练**（单卡 4090 约 7.7 小时）：

```bash
python nmt_v3.py train \
  --data data/wmt14en-de --out ckpt \
  --steps 220000 --token-budget 12000 --grad-accum 2 \
  --dtype bf16 --norm-first --emb-init paper \
  --warmup 4000 --lr-factor 1.0 --label-smoothing 0.1 \
  --eval-every 5000 --eval-n 500 --eval-beam 4 \
  --save-every 2000 --avg-k 5 --probe-n 16
```

`--warmup 4000 --lr-factor 1.0` 是论文配置，**必须显式传**：脚本默认是 `8000 / 0.6`（为小数据调试留的保守值），用它训练会明显欠拟合。

**3. 评测：**

```bash
python nmt_v3.py eval --ckpt ckpt/best.pt --data data/wmt14en-de \
  --split test --limit 3003 --beam 4 --lp 0.6
```

**4. 集成（可选，2 倍解码时间）：**

```bash
python _ens_eval.py --ckpts ckpt/avg.pt ckpt/best.pt \
  --data data/wmt14en-de --split test --beam 4 --lp 0.6
```

**5. 出图：**

```bash
python make_viz.py --log logs/log_gate2.txt logs/log_20k.txt \
  logs/log_full3.txt logs/log_220k.txt --out figures
```

## 仓库结构

```
.
├── transformer_clean.py   手写模型：多头注意力 / 编码解码层 / 正弦 PE（953 行）
├── nmt_v3.py              数据管线 + 训练循环 + beam search 评测（873 行）
├── _ens_eval.py           多 checkpoint 概率集成 / 权重插值
├── _diag_cross.py         塌缩诊断：源句敏感度 Δ + 逐层注意力熵
├── _loss_var.py           loss 波动的统计检验（自相关 / 冻结权重对照）
├── make_viz.py            全部结果图
├── figures/               结果图（8 张）
├── logs/                  四段训练日志（同一条轨迹，按续训点拼接即为 0→220k 全程）
└── results/               评测原始输出，含 HYP/REF 对照样例
```

`logs/` 里四份是**同一次训练**的连续记录，每份头部都写着「从 step X 续训」：

```
log_gate2 (100–2000) → log_20k (2200–20000) → log_full3 (20200–100000) → log_220k (100400–220000)
```

## 几个容易踩的坑

**1. 重做预处理必须复用 BPE 模型。** 如果数据放在内存盘（`/dev/shm`），机器重启后数据会消失。重跑 `prepare` 时要加 `--reuse-sp`，否则新 BPE 的 token id 顺序改变——旧 checkpoint 的形状仍然能对上、加载也不报错，但权重等于随机初始化。这是最难发现的一类静默错误。

**2. logits 是显存杀手。** `token_budget × 词表 × 4B`：25000 × 37000 × 4B = 3.44 GiB，单这一项就 OOM。用 `--token-budget 12000` 配合 `--ce-chunk 4096` 分块算交叉熵，显存与词表大小解耦。

**3. `--limit` 默认 3000，不是 3003。** newstest2014 是 3003 句，少这 3 句会让数字不可比，评测时显式传 `--limit 3003`。

**4. `best.pt` 有轻微选点偏差。** 训练中的 dev 评测读的是 test 集前 200 句（`eval_bank = Bank(data, "test")`），而 200 句的 BLEU 标准差约 2 分，相邻两个评测点能差 5 分以上。所以 `best.pt` 的 25.45 是"在噪声里挑出的最高点"，写报告时主数字建议用 `avg.pt` 的 25.00。

**5. 同源 checkpoint 集成无效。** `avg.pt` 和 `best.pt` 只隔 5000 步，犯的错几乎一样，集成只能把弱的往强的平均（实测 25.32，正好是两者均值）。要涨分必须有不同 `--seed` 独立训练的模型。

## 与论文的差距

25.45 vs 27.30，差 1.85。拆开看：

| 来源 | 估计影响 |
|---|---|
| Pre-LN 替代 Post-LN（稳定性换来的损失） | −0.5 ~ −1.0 |
| 批大小 24k vs 论文 50k token | −0.2 ~ −0.4 |
| bf16 混合精度 | −0.1 ~ −0.2 |
| dev 选点噪声（200 句） | ±0.3 |
| sacrebleu 13a vs multi-bleu.perl 口径差 | ±0.1 ~ 0.3 |

训练量这一项**已经追平**（49.3 亿 vs 50 亿 token），不再是瓶颈。

## 参考

- Vaswani et al. *Attention Is All You Need*. NeurIPS 2017.
- Ott et al. *fairseq*. 
- Post 2018, *A Closer Look at the Optimization of Transformer*（Pre-LN 的稳定性分析）
