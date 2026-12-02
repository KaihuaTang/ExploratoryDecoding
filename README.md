# Exploratory Decoding

**English** · [简体中文](README.zh-CN.md) · [Paper (PDF)](assets/AAAI27_Exploratory_Decoding.pdf)

Official implementation of **Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation**, accepted at **AAAI 2027**.

Kaihua Tang, Ziqing Xia, Ruijie Rao, Jinggang Zhuo, Xindong Ding, Ling Fan, and Xian-Sheng Hua

![Figure 2. Repeated sampling of an advertising brief follows a few common paths. The lower panels show the resulting cluster sizes and how continuous concept exploration works.](assets/figure-2.png)

**Figure 2.** Ask a model for a distinctive summer slogan and independent samples keep returning to openings such as “This summer…” and “Sip the…”. Even at temperature 2.0, the largest semantic cluster contains **42.5%** of the 100 outputs per task on average. Exploratory Decoding varies the behavioral concept that guides each answer.

## Installation

Run the commands from the repository root. The paper used Python 3.11, PyTorch 2.10.0 with CUDA 12.8, Transformers 5.10.2, and one NVIDIA A100 80 GB GPU. The example below uses Bash.

```bash
conda create -n expdecode python=3.11 -y
conda activate expdecode
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

| Setting | Default or purpose |
| --- | --- |
| `QWEN3_MODEL` | `Qwen/Qwen3-8B`, used for Qwen generation and for the ExpEnhance explorer |
| `LLAMA3_MODEL` | `meta-llama/Meta-Llama-3-8B-Instruct`, requires access to the model weights |
| `EMBED_MODEL_PATH` | `Qwen/Qwen3-Embedding-4B`, used for text selection and evaluation |
| `EMBED_DEVICE` | `cuda:0`. Set this to another device to put the embedder on a separate GPU |
| `GEMINI_API_KEY` | Required for the Gemini-3.5-Flash validity and compliance judge, including local-model experiments |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` | Required for GPT-5.4 generation through Azure OpenAI. Set `AZURE_OPENAI_DEPLOYMENT` if your deployment has a different name |

The three model variables also accept local checkpoint directories. Prototype preprocessing and training use the selected local backbone. Gemini credentials are needed when generating and judging benchmark responses. GPT-5.4 runs use temperature and top-p. The Azure Chat Completions interface has no top-k parameter.

## Run an experiment

The directory name selects the backbone and benchmark. For example, `qwen3_persona` runs Qwen3-8B on PersonaQA. The final generation entrypoints default to the test split and ten outputs per task.

**ExpDecode on PersonaQA.** First train the soft prompts. Then generate and score the benchmark responses. The training entrypoint can read the bundled teacher responses directly.

```bash
python scripts/qwen3_persona/explore_training.py --device 0
python scripts/qwen3_persona/explore_sampling.py --devices 0 --output_folder paper_persona
python utils/util_eval.py _history_qwen3_persona/_test/paper_persona
```

The last command re-reads the saved outputs and reuses their embedding cache. For a short generation run after training, add `--num_prompts 1` and use a separate `--output_folder`. Use `--split val` for validation. The default validation protocol repeats each selected task ten times.

**ExpEnhance on the same questions.** Use the trained Qwen prototypes to build the textual surrogate bank once. Each target can reuse that bank. The following example selects concepts with the embedder and generates answers with Gemini.

```bash
python -m scripts.build_surrogates --task persona --device 0
python scripts/gemini_persona/explore_sampling_pselect.py --output_folder paper_persona
```

Replace `gemini_persona` with `chatgpt_persona`, `qwen3_persona`, or `llama3_persona` to change the target. For another benchmark, train the corresponding Qwen prototypes and pass `--task design` or `--task poster` to the bank builder.

| Method | Script in the selected backbone/task directory | Backbones |
| --- | --- | --- |
| Direct sampling | `baseline.py` | All four |
| Concept-First Diversification (CFD) | `baseprompt.py` | All four |
| Mixture of Concepts (MoC) | `promptplus.py` | All four |
| min-p / p-less sampling | `minp_sampling.py` / `pless_sampling.py` | Qwen3, Llama3 |
| ExpDecode | `explore_sampling.py` | Qwen3, Llama3 |
| ExpEnhance | `explore_sampling_pselect.py` | All four |

## Benchmarks and data preparation

The curated inputs are ready to use. The split shuffles task indices with seed 42, takes the first rounded 10% for validation, and keeps the remaining 90% for testing. AdCreate splits individual language rows.

| Benchmark / directory suffix | Evaluation input under `data/raw/` | Languages | Validation / test |
| --- | --- | --- | ---: |
| ProDesign / `design` | `design_creative_prompts_full.json`, field `rewritten_request` | 597 English, 26 Chinese, 4 German | 63 / 564 |
| PersonaQA / `persona` | `persona-questions.json`, a list of questions | 84 English, 37 French, 16 Chinese | 14 / 123 |
| AdCreate / `poster` | `poster_creative_prompts_bi.csv`, column `user_prompt` | 100 Chinese–English pairs, 10 product categories | 20 / 180 |

The source materials include product-design requests, interview and discussion records, and advertising briefs. The optional scripts in [data/data_process](data/data_process) extract research questions and personas, expand style dictionaries, and translate ad briefs. For PersonaQA, the interview-derived teacher question pool is separate from the benchmark questions. ProDesign teachers use 100 briefs from the design collection. AdCreate teachers use briefs from the bilingual collection.

**To generate teacher responses with the Table 9 prompts**, run the backbone/task preprocessor before training. It writes concept-conditioned pairs under `data/processed/`, which training reads in preference to the bundled pairs. For Llama3 on AdCreate, run both commands to cover the bilingual dictionary.

```bash
python scripts/llama3_poster/explore_preprocess.py --devices 0
python scripts/llama3_poster/explore_training.py --device 0
```

Each task has 100 seed concepts. The released configuration takes the first 50 Chinese and first 50 English labels from the AdCreate dictionary. Per concept, training prepares 99 ordinary teacher responses and one identity or style probe. Targets exceeding the token limit are dropped.

## Method and evaluation

![Figure 4. Learning prototypes, exploring soft prompts with ExpDecode, and transferring their behaviors through text with ExpEnhance.](assets/framework.png)

**ExpDecode** learns what a frozen model does under a concept, such as a design philosophy or an interviewee’s perspective. It distills each behavior into a short soft prompt, explores new directions in the space of learned prompts, and generates an answer for each selected direction. **ExpEnhance** lets Qwen3 describe the explored directions in words. A target model can then use them through its text interface.

| Stage | Default |
| --- | --- |
| Prototype format | Shared prefix / concept block / shared suffix. PersonaQA uses 2 / 8 / 2 virtual tokens. ProDesign and AdCreate use 1 / 4 / 1 |
| Training | Frozen backbone, 5 pooled epochs, then up to 200 refinement steps per concept with early stopping. AdamW, peak learning rate 0.005, seed 42. Batch size 4 and target limit 1,536 tokens for ProDesign, 8 and 768 for the other tasks |
| ExpDecode | Sample anchors by distance to their third-nearest neighbor. Add a neighboring offset scaled by γ drawn uniformly from [0, 1], then match a sampled prototype radius. Generate 5k candidates, discard the 10% with the largest PCA reconstruction errors, and select k by farthest-point sampling. The appendix specifies PCA rank 32 |
| ExpEnhance | Greedily decode textual surrogates with Qwen3-8B (up to 128 new tokens). Per task, mix k surrogate texts with k seed concepts and select k by farthest-point sampling **before** generating answers |
| Generation | k = 10, temperature 1.0, top-p 0.95, top-k 100 where supported. The min-p and p-less baselines use temperature 2.0 |

The metrics embed **response text** with Qwen3-Embedding-4B and average over tasks. Gemini-3.5-Flash judges fluency and task compliance separately.

- **MPCS ↓** averages pairwise cosine similarity over all outputs, including those that fail the judge.
- **Distₖ ↑** counts complete-linkage clusters among outputs that pass both judgments, at cosine similarity 0.75.
- **Utilₖ ↑** reads the outputs in native decoding order. It credits the nonnegative marginal Vendi-score gain, discounts position *i* by 0.9<sup>i−1</sup>, and stops at the first invalid or off-task output.

A generation run writes `task_*.json` with ordered samples and judgments, `_eval_cache/` with cosine matrices, and `evaluation.json` with the aggregate metrics. The corresponding JSON keys are `avg_matrix_mean_similarity`, `distinct_10`, and `utility_10`.

## Results

**Table 1 of the paper** reports the following test results at ten outputs per task.

![Table 1. MPCS, Dist10 and Util10 on the three benchmarks for Llama3-8B, Qwen3-8B, GPT-5.4 and Gemini-3.5-Flash.](assets/main-results.png)

### Does a larger model produce more useful alternatives?

<img src="assets/figure-1b.png" alt="Figure 1(b). Util10 on AdCreate for Direct, MoC and ExpEnhance across GPT-5.4 nano, mini and full." width="530">

**Figure 1(b).** On the AdCreate test set, direct sampling stays near **1.50 Util₁₀** across GPT-5.4 nano, mini and full. Mixture of Concepts declines from about **1.95 to 1.86**, while ExpEnhance goes from about **1.99 to 1.94** and leads at every size. For this task, scaling the generator alone gives no consistent gain in the useful novelty of its first ten answers.

## Repository layout

| Path | Contents |
| --- | --- |
| [assets](assets) | Paper PDF and figures used here |
| [data/raw](data/raw) · [data/data_process](data/data_process) | Released benchmarks, seed dictionaries, teacher responses and data-construction utilities |
| [models](models) | Local and API inference engines, soft-prompt support, model paths and shared task prompts |
| [scripts](scripts) | Per-backbone and per-task experiment entrypoints, exploration and surrogate-bank construction. Directory prefixes are `qwen3`, `llama3`, `chatgpt` and `gemini` |
| [utils](utils) | Shared metrics, rescoring and optional analyses |
| `_history_<backbone>_<task>/` | Generated prototypes and run outputs |

## Citation

```bibtex
@inproceedings{tang2027exploratory,
  title     = {Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended {LLM} Generation},
  author    = {Tang, Kaihua and Xia, Ziqing and Rao, Ruijie and Zhuo, Jinggang and Ding, Xindong and Fan, Ling and Hua, Xian-Sheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
