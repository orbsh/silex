# 嵌入器候选：核实记录与档位梯级

**用途**：放两类东西——核实过一手来源、但尚未采纳或未进配方的候选数据；未采纳路线的思路留档，避免下次从零重查。
**边界**：层间判据（什么时候根本不该上编码器）进 `../matrix.md`；档内选型、微调配方、导出量化进 `encoder-route.md`。本文件只做数据与判断留档，不是任何实现的规格来源。
**为什么在仓库里**：Silex 是类 SKILL 项目，要能整包迁移，核实记录跟着仓库走，不放 agent 的 skill 目录。

## 一、梯级：从语料拟合到长上下文，逐档一个数量级

| 档 | 形态 | 语义能力 | 资产（fp32 → int8） | 在线量级 | 状态 |
|---|---|---|---|---|---|
| 0 | 语料拟合 TF-IDF→SVD 256 维 | 只认字面共现 | <1MB | <50µs | 现行，已实现 |
| 0.5 | 静态蒸馏查表（Model2Vec） | 预训练语义，无上下文 | 7–130MB（英）／512MB（多语） | 亚毫秒，内存带宽受限 | 参考，未采纳 |
| 1 | `BAAI/bge-small-zh-v1.5`（24M，512 维，512 token） | 上下文语义，中文短文本 | 95MB → 24MB | 毫秒级（第三方口径 2~5ms，未实测） | 候选，中文短文本首选 |
| 1.5 | `BAAI/bge-base-zh-v1.5`（102M，768 维，512 token） | 同上，更强 | 407MB → 102MB | 数毫秒（未实测） | 候选，small 精度不够时退一步 |
| 2 | `ModernBERT-base`（149M，8192）／`NeoBERT`（250M，4096） | 长文、跨段 | 596MB → 149MB | ~10ms | 编码器路线主候选（见 `encoder-route.md`） |
| 2.5 | `BAAI/bge-m3`（567M，1024 维，8192，100+ 语） | 长文 + 多语 + 稠密/稀疏/多向量 | 2.27GB | 数十毫秒 | 出在线预算，仅长文多语档 |

「→」后的 int8 体积按参数量 × 1 字节估算，没实测。本仓资产预算口径是现行 50MB 级（见 `../matrix.md`「预训练编码器路线」），所以档 1 是第一个落进预算的编码器。

## 二、bge 家族（候选，2026-11-16 核实）

核实方式：HF `config.json` 的结构参数（层数／hidden／词表／max_pos）＋ 一手 C-MTEB 表（`bge-small-zh-v1.5` 卡片 Eval 节，31 个数据集），参数量与 HF API 的 safetensors 报数或结构推算对照，不取二手博客。

- `BAAI/bge-small-zh-v1.5`：4 层，hidden 512，词表 21128，max_pos 512；23.95M 参数（HF API 报数），fp32 95MB，int8 约 24MB；MIT。C-MTEB 均分 57.82，检索 61.77。
- `BAAI/bge-base-zh-v1.5`：12 层，768，21128，512；结构估算 102M 参数，fp32 407MB；C-MTEB 均分 63.13，检索 69.49（检索已接近 large 的 70.46）。
- `BAAI/bge-m3`：24 层，1024，词表 250002，8192；结构估算 567M 参数，fp32 2.27GB；稠密 + 稀疏 + 多向量三合一，100+ 语言。
- 接入形态约束：三者都是**句子嵌入模型**，不是分类器。进 silex 只能走「形 B 冻结编码器当 L3 + 线性头 + `[dense | stats]`」；检索场景 query 侧要加官方指令前缀（`为这个句子生成表示以用于检索相关文章：`），分类／打分任务不加。
- 判断：`bge-small-zh-v1.5` 是第一个同时满足两条硬约束的中文候选——int8 24MB 落在 50MB 预算内、512 token 覆盖日报／工单这类短文本，所以在中文短文本任务上的候选顺序应排在 149M 编码器之前。代价是 512 token 硬截断、纯中文训练（英文标识符靠 subword 兜）。
- 未核实：CPU 延迟 2~5ms、比 bge-m3 快 10~20 倍都是第三方口径，本机没测；fastembed 是否带 INT8 版 `bge-small-zh-v1.5` 没核。

## 三、静态蒸馏（Model2Vec）：参考，未采纳

用户裁决：作为思路参考，不直接用，有机会可采用类似思路。所以本仓文档没有这条路线，此节只作留档。

**它是什么**：把任意 sentence transformer 蒸馏成静态查表——每个 token 单独过教师模型取表示（默认均值池化），PCA 截到 256 维输出，编码时按 SIF／Zipf 词频加权求平均。无上下文（模型卡「theoretically unlimited context」的实际含义是没有窗口）。也没有跨度头，只能做检索级相似度，不能定位实体边界。

**已核实事实**：模型族 potion-base-2M/4M/8M（1.8M/3.7M/7.5M 参数）、potion-base-32M、potion-retrieval-32M、potion-multilingual-128M（蒸馏自 bge-m3，101 语，256 维输出，MTEB 均分 47.31 ≈ LaBSE 的 90.9%）；体积按参数量 × 4 字节：8M 档约 30MB、32M 档约 129MB、多语 128M 约 512MB fp32／256MB fp16——**中文只有多语 128M 可用，比 int8 ModernBERT 还大**，「极小」只在英文小档成立；官方蒸馏 `pip install model2vec[distill]` 称 CPU 约 30 秒；装载时两个旋钮 `quantize_to`（降精度）与 `dimensionality`（截断维度）；**`model2vec-rs` 0.4.0（2026-10-30，MIT）依赖只有 tokenizers／safetensors／half，纯 Rust，不需要 ort**——这是目前唯一不挂 ONNX 运行时的嵌入档，Rust 侧 int8 支持未核对。

**三条容易写错的地方**：一，它不是 NeoBERT 的替代品，对手是现行 TF-IDF→SVD（同一档、换特征来源）；NeoBERT 的对手是 ModernBERT。二，它自身是 L3，永远不是 L2，接上拟合头才成为 L2 的一部分。三，NeoBERT 是 RefinedWeb 英文 only，对本仓「中文正文 + 英文标识符」语料连候选资格都不稳，4096 也只有 ModernBERT 的一半。

**分派假设（要用案例真值集验，别当结论）**：与 TF-IDF→SVD 的差别不是快慢，是词表来源——静态嵌入是预训练通用词表，TF-IDF→SVD 是语料拟合。同义改写多、黑话少的任务（口语化日报评分、客服意图路由）换静态嵌入是净收益；暗号／变体作弊类（`../matrix.md` 矩阵首行）反而退步，因为黑话在通用词表里被切成 subword 碎片。

**若将来采纳**：`encoder-route.md` 增 §0 梯级表（语料拟合 → 静态蒸馏 → 冻结编码器，判据仍是量级关系）；`../matrix.md` 硬件友好度梯度补「查表 + 加权平均」（无分支、无乘加链，瓶颈是内存带宽）；`../runtime/DESIGN.md` 的在线形态是 tokenizer.json → 查表加权平均（model2vec-rs）→ 同一条 `[dense | stats]` 拼接 → 现有 L2，需要 `manifest.embed.kind` 判别字段。恢复条件是出现「同义改写多、黑话少、且要求单机吞吐极高」的案例。

## 四、指针

- 长文／跨段选型的完整规格、微调配方、导出与量化：`encoder-route.md`。
- 定长结构化文本输出（如知识三元组 8 元组）的生成式小模型路线：`decoder-route.md`——它是梯级之上的第四条通道，资产与延迟各再高一个数量级。
- 决策模型（Jev / OpenJev / JEV-9B / Laya，输出空间由请求定）：`decision-models.md`——不是一层而是一个形态，层位由部署位置决定。
- 层间判据（任务是否值得上编码器）：`../matrix.md`「路由判据」与「选型偏好」。
- 本文件的数字只作候选评估用；写进案例或配方的数字必须来自本机实测或案例 NOTES。

## 五、来源

- `BAAI/bge-small-zh-v1.5` / `bge-base-zh-v1.5` / `bge-m3` 模型卡（C-MTEB 表、许可 MIT、Specs）与各自 `config.json`。
- Minish Lab：`model2vec` 仓库与文档、potion 模型卡、2025-02 蒸馏改进博客、`model2vec-rs` 仓库与 crates.io 0.4.0。
- `chandar-lab/NeoBERT` 模型卡（250M、28×768、4096、RefinedWeb、MIT）。