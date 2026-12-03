# Exploratory Decoding（探索式解码）

[![arXiv 2612.03587](https://img.shields.io/badge/arXiv-2612.03587-b31b1b)](https://arxiv.org/abs/2612.03587)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-2563eb)](https://aaai.org/conference/aaai/aaai-27/)
[![项目主页](https://img.shields.io/badge/Project-Page-2ea44f)](https://kaihuatang.github.io/ExploratoryDecoding/)
[![论文 PDF](https://img.shields.io/badge/Paper-PDF-888888)](assets/AAAI27_Exploratory_Decoding.pdf)

[English](README.md) · **简体中文**

**Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation** 的官方实现。论文已被 **AAAI 2027** 录用。

Kaihua Tang、Ziqing Xia、Ruijie Rao、Jinggang Zhuo、Xindong Ding、Ling Fan、Xian-Sheng Hua

开放式任务往往需要一组彼此有别、各自有效且具有实际价值的候选方案。大语言模型（LLM）在此类任务上容易生成同质化的回答，限制了其辅助创意探索的能力。对于给定任务，模型往往反复生成少数几类合理回答。实验表明，在本文评测的任务中，单独提高采样随机性或扩大模型规模，均难以稳定提升有效回答的多样性。

本文提出**探索式解码（Exploratory Decoding，ExpDecode）**，通过探索连续的行为概念空间实现多样化生成。该方法将冻结模型在不同概念条件下的生成行为蒸馏为软提示原型，再通过向量外推合成新的行为方向。对于无法直接注入软提示的闭源模型，**探索式增强（Exploratory Enhancement，ExpEnhance）** 将探索到的行为表述为文本代理，并通过上下文条件生成实现迁移。本文在产品设计、基于人物视角的问答和广告创作三个多语言基准上评估了这一框架。

![同一广告请求下的词元级解码轨迹、语义簇的规模分布，以及离散概念探索与连续空间探索的示意。](assets/figure-2.png)

**开放式生成中的模式坍缩。** 在为可口可乐“Cool Summer”夏季限定款创作一条非常规广告语的任务中，少数候选词元占据大部分概率质量，独立采样因而反复沿少数主导轨迹解码，例如以“This summer, the…”或“This summer, we…”开头的两条分支。在跨任务统计中，采样温度升至 2.0 时，每个任务独立生成 100 个回答，最大语义簇的平均占比仍达 **42.5%**。

## 环境配置

在仓库根目录运行以下命令。论文使用 Python 3.11、PyTorch 2.10.0（CUDA 12.8）、Transformers 5.10.2 和单张 NVIDIA A100 80 GB。命令以 Bash 为例。

```bash
conda create -n expdecode python=3.11 -y
conda activate expdecode
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

| 环境变量 | 默认值或用途 |
| --- | --- |
| `QWEN3_MODEL` | `Qwen/Qwen3-8B`，用于 Qwen 本地生成及 ExpEnhance 的探索阶段 |
| `LLAMA3_MODEL` | `meta-llama/Meta-Llama-3-8B-Instruct`，需具备模型权重的访问权限 |
| `EMBED_MODEL_PATH` | `Qwen/Qwen3-Embedding-4B`，用于文本候选选择和结果评测 |
| `EMBED_DEVICE` | 默认 `cuda:0`，可指定另一张 GPU 运行嵌入模型 |
| `GEMINI_API_KEY` | Gemini-3.5-Flash 评判答案的有效性和任务符合度；本地模型的生成实验也会调用该评判器 |
| `AZURE_OPENAI_ENDPOINT`、`AZURE_OPENAI_API_KEY` | 用 Azure OpenAI 调用 GPT-5.4 时需要。部署名与模型名不同时，可设置 `AZURE_OPENAI_DEPLOYMENT` |

三个模型变量也可填写本地权重目录。原型预处理和训练使用所选的本地骨干模型。生成并评判基准答案时需要 Gemini 凭据。GPT-5.4 使用 temperature 和 top-p，Azure Chat Completions 接口没有 top-k 参数。

## 运行实验

目录名指定骨干模型和基准，例如 `qwen3_persona` 表示用 Qwen3-8B 运行 PersonaQA。最终生成入口默认评测测试集，每个任务输出十个答案。

**在 PersonaQA 上运行 ExpDecode。** 先用仓库提供的教师回答训练软提示，再用学到的原型生成答案并评测。

```bash
python scripts/qwen3_persona/explore_training.py --device 0
python scripts/qwen3_persona/explore_sampling.py --devices 0 --output_folder paper_persona
python utils/util_eval.py _history_qwen3_persona/_test/paper_persona
```

最后一条命令会重新读取生成结果，并复用已缓存的嵌入相似度矩阵。训练后可在生成命令中加入 `--num_prompts 1`，并指定另一个 `--output_folder` 来试跑一道题。需要调参时使用 `--split val`，默认将每个验证任务独立运行十次。

**在同一批问题上运行 ExpEnhance。** 用训练好的 Qwen 原型构建一次文本代理库，各目标模型可以复用。下面的示例先用嵌入模型筛选概念，再由 Gemini 生成答案。

```bash
python -m scripts.build_surrogates --task persona --device 0
python scripts/gemini_persona/explore_sampling_pselect.py --output_folder paper_persona
```

将 `gemini_persona` 换成 `chatgpt_persona`、`qwen3_persona` 或 `llama3_persona` 即可切换目标模型。切换基准时，先训练对应任务的 Qwen 原型，再用 `--task design` 或 `--task poster` 构建该任务的文本代理库。

| 方法 | 对应模型与任务目录下的脚本 | 支持的骨干模型 |
| --- | --- | --- |
| 直接采样 | `baseline.py` | 全部四种 |
| Concept-First Diversification（CFD） | `baseprompt.py` | 全部四种 |
| Mixture of Concepts（MoC） | `promptplus.py` | 全部四种 |
| min-p / p-less 采样 | `minp_sampling.py` / `pless_sampling.py` | Qwen3、Llama3 |
| ExpDecode | `explore_sampling.py` | Qwen3、Llama3 |
| ExpEnhance | `explore_sampling_pselect.py` | 全部四种 |

## 基准与数据处理

仓库已包含整理好的评测数据。代码用随机种子 42 打乱任务索引，将任务总数的 10% 四舍五入后分给验证集，其余分给测试集。AdCreate 按各语言的单条请求划分。

| 基准 / 目录后缀 | `data/raw/` 下的评测输入 | 语言分布 | 验证 / 测试 |
| --- | --- | --- | ---: |
| ProDesign / `design` | `design_creative_prompts_full.json` 的 `rewritten_request` 字段 | 英语 597、中文 26、德语 4 | 63 / 564 |
| PersonaQA / `persona` | `persona-questions.json` 中的问题列表 | 英语 84、法语 37、中文 16 | 14 / 123 |
| AdCreate / `poster` | `poster_creative_prompts_bi.csv` 的 `user_prompt` 列 | 100 对中英文请求，覆盖 10 个产品类别 | 20 / 180 |

源数据包括产品设计请求、访谈与讨论记录，以及广告创作简报。[data/data_process](data/data_process) 下的脚本可提取研究问题与人物描述、扩充风格词表和翻译广告简报。PersonaQA 使用从访谈中提取的独立问题池生成教师回答。ProDesign 的教师回答使用设计集合中的 100 条简报，AdCreate 的教师回答使用双语广告集合中的简报。

**使用概念条件提示词生成教师回答**时，先运行对应模型和任务的预处理脚本，再训练原型。新生成的样本写入 `data/processed/`，训练优先读取该目录下的对应文件。Llama3 的 AdCreate 实验需要依次运行以下两步，以覆盖双语风格词表。

```bash
python scripts/llama3_poster/explore_preprocess.py --devices 0
python scripts/llama3_poster/explore_training.py --device 0
```

每个任务使用 100 个种子概念。当前配置从 AdCreate 词表中按顺序各取前 50 个中文和英文标签。每个概念准备 99 条普通教师回答和 1 条身份或风格探针样本。超过目标词元数上限的样本会被剔除。

## 方法与评测

![软提示原型学习、连续行为空间探索，以及通过文本代理向目标模型迁移生成行为。](assets/framework.png)

**原型学习与空间探索。** 对于每个种子概念，冻结的骨干模型在该概念的条件下采样生成回答，构成自蒸馏数据集。ExpDecode 为每个概念学习一个软提示原型，其中概念专属的词元块位于共享前缀和共享后缀之间。推理时，ExpDecode 将相邻原型之间的差向量施加到另一个锚点上，并将候选点到中心的距离校准为从原型中采样得到的半径。子空间筛选进一步剔除重构误差最大的候选点。随后通过最远点采样选取行为方向，冻结的骨干模型在每个选定方向的条件下生成一个回答。

**通过文本代理迁移生成行为。** ExpEnhance 使用固定的探针提示，将每个探索所得软提示诱导的生成行为表述为文本代理，再将文本代理与原始种子概念编码到同一概念空间中。算法从中选择相互距离较远的候选概念，目标模型以每条选定的文本为条件，分别生成一个回答。

| 阶段 | 默认设置 |
| --- | --- |
| 原型结构 | 由共享前缀、概念专属块、共享后缀构成。PersonaQA 的虚拟词元数为 2 / 8 / 2，ProDesign 和 AdCreate 为 1 / 4 / 1 |
| 训练 | 冻结骨干模型。首先联合训练 5 轮，再逐概念细调，最多 200 步并启用早停。AdamW，峰值学习率 0.005，随机种子 42。ProDesign 的批大小为 4，目标上限为 1,536 个词元，另两项任务分别为 8 和 768 |
| ExpDecode | 按原型到第 3 近邻的距离加权采样，将近邻差向量乘以从 [0, 1] 均匀采样的 γ 后加到锚点，并校准到采样得到的原型半径。生成 5k 个候选，按 PCA 重构误差去掉最大的 10%，再通过最远点采样选出 k 个。附录给出的 PCA 维数为 32 |
| ExpEnhance | Qwen3-8B 通过贪心解码生成文本代理，每条最多 128 个新词元。每个任务取 k 个文本代理和 k 个种子概念，在**答案生成之前**用最远点采样选出 k 个 |
| 生成 | k = 10，temperature = 1.0，top-p = 0.95，支持时 top-k = 100。min-p 和 p-less 基线使用 temperature = 2.0 |

评测使用 Qwen3-Embedding-4B 编码**回答正文**，各项指标按任务取平均。Gemini-3.5-Flash 分别判断语言是否通顺有效、内容是否符合任务要求。

- **MPCS ↓** 对所有回答两两计算余弦相似度并取均值，包括未通过评判的回答。
- **Distₖ ↑** 对同时通过两项评判的回答做完全链接聚类，以余弦相似度 0.75 为阈值，统计得到的簇数。
- **Utilₖ ↑** 按原始解码顺序读取回答，累计 Vendi 分数的非负边际增益。第 *i* 个回答按 0.9<sup>i−1</sup> 折扣，遇到第一个无效或跑题的回答即停止。

生成目录中的 `task_*.json` 保存按顺序排列的回答和评判结果，`_eval_cache/` 保存余弦相似度矩阵，`evaluation.json` 保存汇总指标。三项指标对应的 JSON 字段分别为 `avg_matrix_mean_similarity`、`distinct_10` 和 `utility_10`。

## 实验结果

![Llama3-8B、Qwen3-8B、GPT-5.4 和 Gemini-3.5-Flash 在三个基准上的 MPCS、Dist10 和 Util10。](assets/main-results.png)

**三个多语言基准上的多样性与效用。** 每个测试任务生成十个回答。与直接采样相比，ExpDecode 在两种开源骨干模型的三项指标上均取得改善。在 PersonaQA 上，Qwen3-8B 的 Dist₁₀ 从 1.83 提升至 3.41，Util₁₀ 从 1.70 提升至 2.01。ExpEnhance 将这一改进迁移至闭源模型。在 AdCreate 上，Gemini-3.5-Flash 的 Dist₁₀ 从 2.43 提升至 7.12，Util₁₀ 从 1.81 提升至 2.61。

### 模型规模的影响

<img src="assets/figure-1b.png" alt="GPT-5.4 的 nano、mini 和 full 三个规模在 AdCreate 上使用直接采样、MoC 和 ExpEnhance 的 Util10。" width="530">

**GPT-5.4 系列的模型规模敏感性。** 在 AdCreate 测试集上，GPT-5.4 的 nano、mini 和 full 三种规模采用直接采样时，Util₁₀ 均约为 1.50。随着模型规模增大，Mixture of Concepts 的 Util₁₀ 从约 1.95 降至 1.86。ExpEnhance 在三种规模上均取得最高效用，Util₁₀ 从 1.99 至 1.94，仅有小幅变化。在该实验设置下，单独扩大模型规模未能稳定提升生成效用。

## 代码目录

| 路径 | 内容 |
| --- | --- |
| [assets](assets) | 论文 PDF 和本文使用的图表 |
| [data/raw](data/raw) · [data/data_process](data/data_process) | 评测数据、种子词表、教师回答，以及数据构建工具 |
| [models](models) | 本地模型及 API 推理接口、软提示支持、模型路径和共享任务提示词 |
| [scripts](scripts) | 按模型与任务组织的实验入口、连续空间探索和文本代理库构建。模型目录前缀为 `qwen3`、`llama3`、`chatgpt`、`gemini` |
| [utils](utils) | 公共评测指标、重新评分及可选分析工具 |
| `_history_<backbone>_<task>/` | 生成的原型和实验输出 |

## 引用

```bibtex
@inproceedings{tang2027exploratory,
  title     = {Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation},
  author    = {Tang, Kaihua and Xia, Ziqing and Rao, Ruijie and Zhuo, Jinggang and Ding, Xindong and Fan, Ling and Hua, Xian-Sheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 关键词

- **研究问题** · 大语言模型（LLM）、开放式生成、多样化文本生成、创造性生成、创意探索、语义多样性、行为多样性、模式坍缩、输出冗余、质量与多样性的权衡、模型规模扩展
- **解码方法** · 探索式解码（ExpDecode）、探索式增强（ExpEnhance）、自回归解码、随机解码、温度采样、核采样（top-p）、top-k 采样、min-p 采样、p-less 采样、贪心解码、概念优先多样化（CFD）、概念混合（MoC）
- **原型学习与条件生成** · 行为原型、种子概念、概念条件生成、自蒸馏、提示微调、软提示、虚拟词元、冻结语言模型、参数高效微调、身份探针、风格探针、文本代理、上下文条件生成、跨模型迁移
- **空间探索与候选选择** · 连续行为空间、潜在空间探索、向量外推、密度感知采样、近邻搜索、半径校准、主成分分析（PCA）、重构误差、子空间筛选、最远点采样、输入条件筛选
- **评测指标与协议** · 有效性感知的多样性、任务符合度、大模型评判、文本嵌入、平均两两余弦相似度（MPCS）、完全链接聚类、语义簇数（Distₖ）、Vendi 分数、边际新颖性、用户耐心加权效用（Utilₖ）、解码顺序、输出数量预算、人工偏好评测
- **基准与应用** · 多语言基准、ProDesign、PersonaQA、AdCreate、产品设计构思、人物视角问答、观点多样性、广告文案生成、广告语生成、辅助创意写作
- **实验模型** · Qwen3-8B、Llama-3-8B-Instruct、GPT-5.4、Gemini-3.5-Flash、Qwen3-Embedding-4B
