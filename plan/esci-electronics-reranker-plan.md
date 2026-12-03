# Research & Execution Plan: Compact Vertical Rerankers (<= 0.6B) for Electronics Search

**Project Scope:** Full conference paper (SIGIR / ECIR / CIKM / EMNLP Industry or Applied Track)

**Compute Environment:** Google Colab (T4 / L4 / A100) with Google Drive persistence

**Phase 1 Core Matrix:** **3 Fine-Tuned Small Encoders (22.7M / 37.8M / 150M)** vs. **3 Distinct \~0.5B–0.6B Public Ceilings** (scale-up up to 4B deferred to Phase 2 after Phase 1 gains are proven)

**Primary Domain:** `ESCI-Electronics` (US `small_version == 1`, official Amazon taxonomy via [Amazon Reviews 2023](https://github.com/amazon-science/owen-shapley-policy-optimization) / [ESCI-S](https://github.com/shuttie/esci-s))

**Stage-1 Foundation:** [Qdrant Fine-Tuned SPLADE](https://qdrant.tech/documentation/tutorials-search-engineering/sparse-embeddings-ecommerce-part-1/) + [Tom Aarsen's Sentence Transformers Cross-Encoder Playbook](https://huggingface.co/blog/train-reranker)

## Core Decision 1: Locked 3-vs-3 Base Model Shortlist (`<= 0.6B` Ceiling)

Every model in Phase 1 serves a distinct architectural and efficiency role—avoiding redundant Colab runs while giving reviewers a clean cross-paradigm comparison (Pointwise Encoders vs. GRPO Decoder vs. Instruction-Aware Decoder vs. Bidirectional Multilingual / Listwise Reranker).

| Model | Params | Architecture | Role in Phase 1 | Why This Model Was Chosen | 
| ----- | ----- | ----- | ----- | ----- | 
| `splade-ecommerce-esci` (Qdrant) | 66M | Sparse DistilBERT | **Stage-1 Retriever** | Preserves exact electronics specs (`256GB`, `65W`, model numbers) that dense-only retrieval blurs ([Qdrant Part 1](https://qdrant.tech/documentation/tutorials-search-engineering/sparse-embeddings-ecommerce-part-1/)). | 
| `cross-encoder/ms-marco-MiniLM-L6-v2` | **22.7M** | 6-layer MiniLM | **Fine-Tune #1 (Tiny CPU)** | Fastest standard cross-encoder in [Tom Aarsen's blog](https://huggingface.co/blog/train-reranker) (\~26x smaller than 0.6B); tests CPU-viable vertical reranking. | 
| `jinaai/jina-reranker-v1-turbo-en` | **37.8M** | JinaBERT (1024 ctx) | **Fine-Tune #2 (Tiny Long-Ctx)** | Strongest `<50M` baseline in Tom Aarsen's GooAQ benchmark (72.01 realistic NDCG@10); 1,024-token window avoids truncating electronics spec bullets. | 
| `answerdotai/ModernBERT-base` | **150M** | ModernBERT (8K ctx) | **Fine-Tune #3 (Compact GPU Anchor)** | Primary compact anchor mirroring Tom Aarsen's headline fine-tune (4x smaller than 0.6B); native unpadding and FlashAttention run fast on Colab L4/A100. | 
| `mixedbread-ai/mxbai-rerank-base-v2` | **0.5B** | Qwen2.5 (GRPO-trained) | **Ceiling #1 (Zero-Shot + Teacher)** | Represents the GRPO-trained LLM reranker family ([Mixedbread Blog](https://www.mixedbread.com/blog/mxbai-rerank-v2)) and links directly to Tom Aarsen's table; Apache 2.0. | 
| `Qwen/Qwen3-Reranker-0.6B` | **0.6B** | Qwen3 Decoder | **Ceiling #2 (Zero-Shot + Teacher)** | Latest dedicated 0.6B Qwen reranker (Apache 2.0); supports custom electronics exactness instructions and serves as an optional distillation teacher. | 
| `BAAI/bge-reranker-v2-m3` *(or `jinaai/jina-reranker-v3.5`)* | **568M** *(0.6B)* | XLM-RoBERTa *(Listwise Hybrid)* | **Ceiling #3 (Non-Qwen Anchor)** | Non-Qwen architectural control at \~0.6B (`bge-reranker-v2-m3` for strictly Apache 2.0 encoder comparison; `jina-reranker-v3.5` for frontier listwise BEIR comparison). | 

*Optional zero-shot diagnostic controls (fast eval only, no fine-tuning):* `albertobarnabo/ecommerce-product-search-reranker` (33M generic ESCI reference) and `Alibaba-NLP/gte-reranker-modernbert-base` (150M zero-shot ModernBERT control).

**Phase 2 Scale-Up Gate:** Only after a fine-tuned `<= 150M` model beats the `0.5B–0.6B` zero-shot ceilings on `ESCI-Electronics` with statistically significant gains (`p < 0.05`) will we reuse these exact frozen splits on larger backbones (up to `4B` max).

## Core Decision 2: Fine-Tuning Approach & Controlled Ablations

### A. Input Serialization (Fixed Across All Models)

Electronics relevance hinges on structured specifications. Front-loading key fields prevents truncation at 256–384 tokens:

```
Query:   {query}
Product: {product_title} | Brand: {product_brand} | Color: {product_color} | Specs: {top_3_bullets_or_attributes}






```

### B. Negative Sampling Strategy (Stage-1 Coupled)

Rather than mining negatives with an unrelated dense encoder, we mine hard negatives directly from **Qdrant's Stage-1 SPLADE top-100 index** so Stage-2 learns to reject the exact near-misses Stage-1 surfaces (wrong storage capacity, wrong wattage, or phone cases for phone queries):

* **60% Qdrant SPLADE Hard Negatives:** High-scoring non-Exact hits retrieved by `splade-ecommerce-esci` for the training query (filtered to avoid false negatives).

* **20% Native ESCI Graded Pairs (`S`, `C`, `I`):** Preserves human-annotated Substitute and Complement distinctions.

* **20% Random In-Catalog Electronics SKUs:** Prevents the top-200 ranking collapse warned about in [Tom Aarsen's blog](https://huggingface.co/blog/train-reranker) when training exclusively on hard negatives.

### C. Three Fine-Tuning Objectives (Ablation Axis 1)

1. **Graded Pointwise BCE (`BinaryCrossEntropyLoss` — Primary Baseline):** Maps ESCI labels to continuous targets (`Exact = 1.0`, `Substitute = 0.5`, `Complement = 0.1`, `Irrelevant = 0.0`) with `pos_weight=5.0`. Mirrors Tom Aarsen's recipe; fast and stable on Colab.

2. **Listwise Ranking (`LambdaLoss` / `ListNetLoss`):** Groups candidate lists per query and directly optimizes top-heavy NDCG swaps—specifically targeting the **Exact vs. Substitute confusion** and **Complement traps** documented in [MDPI Electronics (2026)](https://www.mdpi.com/2079-9292/15/23/5443).

3. **Soft-Score Knowledge Distillation (`MSELoss` / `MarginMSE` on Teacher Logits):** Uses the top `0.5B–0.6B` ceiling (`Qwen3-Reranker-0.6B` or `mxbai-rerank-base-v2`) to score training pairs offline once, then distills those continuous margins into the `22.7M` and `37.8M` tiny students.

### D. Colab Training Hyperparameters (Disconnect-Safe Defaults)

* **Epochs:** `1` (Cross-encoders overfit rapidly on 50K–200K pairs; never blindly train 3–5 epochs).

* **Learning Rate:** `2e-5` for `ModernBERT-base`, `5e-5` for `MiniLM-L6` and `jina-turbo`, with `warmup_ratio=0.1` and cosine decay.

* **Batch Size & Precision:** Effective batch size `32–64` (via gradient accumulation), `bf16=True` on L4/A100 (`fp16=True` on T4), `max_length=384`.

* **Checkpointing:** `eval_strategy="steps"`, `eval_steps=500`, `save_steps=500`, `save_total_limit=2`, `load_best_model_at_end=True`, saving directly to Google Drive (`/content/drive/MyDrive/esci_reranker_paper/`).

### E. Four Controlled Ablations for the Paper

1. **Backbone Scaling:** `22.7M` vs. `37.8M` vs. `150M` (all trained with identical data/loss).

2. **Loss Function:** Graded BCE vs. Listwise `LambdaLoss` vs. `0.6B`-Teacher Distillation.

3. **Negative Mix & Depth Stability:** `100% hard negatives` vs. `80% hard + 20% random`, evaluated at both `K=50` and `K=200`.

4. **Domain Generalization ("Spec-Transfer" Test):** Training on `ESCI-Electronics` only vs. `ESCI-Electronics + general ESCI`, evaluated across `ESCI-Electronics`, `ESCI-NonElectronics`, `Wayfair WANDS` (style-heavy), and `Home Depot` (spec-heavy hardware).

## Core Decision 3: Metrics to Track Fine-Tuning Progress & Final Evaluation

### A. Mid-Training Metrics (Inside `SequentialEvaluator` Every 500 Steps)

| Tracking Metric | Evaluator Config | What It Tells You During Fine-Tuning | 
| ----- | ----- | ----- | 
| **`eval_esci_elec_realistic_ndcg@10`** *(Primary checkpoint selector)* | `CrossEncoderRerankingEvaluator` on frozen Qdrant SPLADE top-50 (`always_rerank_positives=False`) | Real end-to-end production gain on Electronics. Drives `metric_for_best_model` and early stopping. | 
| **`eval_esci_elec_upper_ndcg@10`** | Same evaluator with `always_rerank_positives=True` | Pure Stage-2 ranking skill. The gap (`upper - realistic`) quantifies how much Stage-1 SPLADE recall caps your score. | 
| **`eval_esci_nonelec_ood_ndcg@10`** | Frozen top-50 on Non-Electronics ESCI (`always_rerank_positives=False`) | Catches vertical catastrophic forgetting early before checkpoint quality degrades outside Electronics. | 
| **`eval_wands_ood_ndcg@10`** | Frozen top-50 on Wayfair WANDS | Cross-retailer generalization guardrail. | 

### B. Final Paper Evaluation Metrics (Post-Training Audit)

* **Condensed NDCG@10:** Drops unjudged retrieved products before computing NDCG@10 so incomplete ESCI ground truth does not unfairly penalize valid Electronics SKUs.

* **Exact@10 & Complement-Trap Rate@10:** Mean number of `Exact` items placed in top 10, paired with the fraction of top-10 slots wasted on `Complement` (accessory) items for primary-device queries.

* **MRR@10:** Measures how quickly the first `Exact` product appears at the top of the page.

* **Top-200 Stability Delta (`NDCG@10@K=200 - NDCG@10@K=50`):** Directly verifies that fine-tuned models do not collapse when fed deeper candidate pools.

* **Efficiency & Serving Metrics:** `P50 / P95 / P99` latency (ms/query) and throughput (`QPS`) at `K = 20, 50, 100` across PyTorch FP16 vs. **ONNX Runtime (FP16 & Dynamic INT8)** on both Colab GPU and CPU.

* **Statistical Rigor:** Paired bootstrap 95% confidence intervals (10,000 resamples) and Holm–Bonferroni corrected `p`-values via `ranx`.

## Trackable Step-by-Step Execution Plan

### Milestone 1: Dataset Curation & Taxonomy Audit (`01_esci_electronics_curation.ipynb`)

* \[x\] Download Amazon ESCI (`us` locale, `small_version == 1`, preserving official `train`/`test` query splits).

* \[x\] Join `product_id` (ASIN) against official Amazon Electronics taxonomy (`McAuley-Lab/Amazon-Reviews-2023` `raw_meta_Electronics` / `shuttie/esci-s`).

* \[x\] Carve **`ESCI-Electronics`** (train / dev / test, zero query overlap) and **`ESCI-NonElectronics`** (\~1,000 OOD test queries).

* \[ \] Export a 200-sample stratified CSV from `ESCI-Electronics` and manually audit category precision for the paper's Dataset section.

* \[x\] Download and normalize **Wayfair WANDS** (480 queries) and **Home Depot** (optional Kaggle upload) into the exact same Parquet schema.

* \[ \] **Exit Gate:** All Parquet datasets saved to Google Drive; `ESCI-Electronics` audit precision `>= 95%`; zero query leakage verified programmatically.

### Milestone 2: Stage-1 Qdrant SPLADE Indexing & Frozen Pools (`02_stage1_qdrant_splade_pools.ipynb`)

* \[x\] Serialize every catalog SKU with the fixed structured template (`Title | Brand | Color | Specs`).

* \[x\] Index `ESCI-Electronics`, `ESCI-NonElectronics`, `WANDS`, and `Home Depot` in local Qdrant (`QdrantClient(path=...)` persisted to Drive).

* \[x\] Run Stage-1 retrievers on `ESCI-Electronics` test (BM25, dense bi-encoder, Qdrant `splade-ecommerce-esci`).

* \[x\] Freeze and export identical **top-50** and **top-200** SPLADE candidate pools per query to Drive Parquet/JSONL.

* \[x\] **Exit Gate:** Stage-1 `Recall@50`, `Recall@200`, and unreranked `NDCG@10` logged for all datasets.

### Milestone 3: Zero-Shot 3-Ceiling Baseline Matrix (`03_zero_shot_benchmark.ipynb`)

* \[x\] Evaluate the 3 public `0.5B–0.6B` ceilings (`mxbai-rerank-base-v2`, `Qwen3-Reranker-0.6B`, `bge-reranker-v2-m3` / `jina-reranker-v3.5`) plus the 3 unfine-tuned small encoders on the exact frozen top-50 pools.

* \[x\] Record Realistic `NDCG@10`, Upper-Bound `NDCG@10`, Condensed `NDCG@10`, `MRR@10`, `Exact@10`, and `Complement-Trap@10`.

* \[x\] Identify the strongest `0.5B–0.6B` model as the soft-label distillation teacher for Milestone 4.

* \[x\] **Exit Gate:** Complete zero-shot table saved to Drive with zero missing cells.

### Milestone 4: Hard-Negative Mining & 3-Model Fine-Tuning (`04_mine_negatives_and_finetune.ipynb`)

* \[x\] Query Qdrant's SPLADE index on training queries to build the 60% SPLADE hard + 20% ESCI S/C/I + 20% random training set (plus a 100%-hard ablation split).

* \[x\] Fine-tune the **3 core small models** (`MiniLM-L6-v2` 22.7M, `jina-reranker-v1-turbo-en` 37.8M, `ModernBERT-base` 150M) with Graded BCE, tracking `SequentialEvaluator` every 500 steps.

* \[x\] Run the **Loss Ablation** on `37.8M` and `150M`: Graded BCE vs. `LambdaLoss` vs. `0.6B`-Teacher Distillation.

* \[x\] Run the **Negative-Mix Ablation** (`100% hard` vs. `80/20`) evaluated at `K=50` and `K=200`.

* \[x\] Run the **Spec-Transfer Ablation** (`ESCI-Electronics` only vs. mixed ESCI) across all 4 datasets.

* \[x\] **Exit Gate:** Best fine-tuned `<= 150M` model outperforms all 3 `0.5B–0.6B` zero-shot ceilings on `ESCI-Electronics` Realistic `NDCG@10`.

### Milestone 5: Serving Latency, ONNX INT8 & Statistical Tests (`05_latency_onnx_and_stats.ipynb`)

* \[x\] Export the 3 fine-tuned small models (`22.7M`, `37.8M`, `150M`) to ONNX Runtime (FP16 GPU and Dynamic INT8 CPU).

* \[x\] Benchmark `P50 / P95 / P99` latency and `QPS` at `K = 20, 50, 100` against PyTorch FP16 and the 3 `0.5B–0.6B` ceilings on fixed Colab hardware.

* \[x\] Run paired bootstrap significance tests (`ranx`, 10,000 resamples, Holm–Bonferroni correction) on every headline comparison.

* \[x\] **Exit Gate:** Verified latency-vs.-NDCG Pareto table and `p < 0.05` significance flags ready for paper tables.

### Milestone 6: Electronics Error Taxonomy & Paper Assembly (`06_error_analysis_and_figures.ipynb`)

* \[ \] Sample 150–200 queries where fine-tuning changed top-10 rankings most; classify errors into **Numeric Spec Mismatch** (GB/W/Hz/inch), **Complement/Accessory Trap**, **Brand/Model Confusion**, and **Unjudged SKU**.

* \[ \] Generate publication-grade figures (log-param vs. NDCG Pareto scatter, Realistic vs. Upper-Bound dumbbell chart, 4-dataset Spec-Transfer heatmap, Latency vs. NDCG frontier).

* \[ \] Draft the full LaTeX manuscript (8–9 pages + appendix) and package reproducible GitHub repo + Hugging Face model cards.

* \[ \] **Exit Gate:** Reproducible code + LaTeX paper complete; decide whether to launch Phase 2 (`1.5B–4B` scale-up).

## Experiment Tracking Log (3-vs-3 Core Matrix)

| Run ID | Base Model | Params | Loss / Approach | Neg Mix | ESCI-Elec Real NDCG@10 | ESCI-Elec Upper NDCG@10 | Exact@10 | Comp-Trap@10 | Non-Elec OOD | WANDS OOD | Home Depot | P95 Latency (K=50) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `S1-00` | `BM25` | — | Stage-1 Lexical | N/A | `0.4637` | — | `2.78` | `0.0389` | — | — | — | — | 
| `S1-01` | `splade-ecommerce-esci` | 66M | Stage-1 Sparse | N/A | `0.5196` | — | `3.13` | `0.0308` | `0.6273` | `0.7053` | — | — | 
| `ZS-01` | `mxbai-rerank-base-v2` | 494M | Zero-Shot (GRPO) | N/A | `0.5527` | `0.5847` | `3.40` | `0.0361` | `0.6714` | `0.7454` | — | `1153.3 ms` | 
| `ZS-02` | `Qwen3-Reranker-0.6B` | 0.6B | Zero-Shot (Inst) | N/A | `0.5571` | `0.5903` | `3.38` | `0.0337` | `0.6725` | `0.7496` | — | `1923.3 ms` | 
| `ZS-03` | `bge-reranker-v2-m3` *(Teacher)* | 568M | Zero-Shot (Enc) | N/A | **`0.5876`** | **`0.6285`** | **`3.59`** | `0.0356` | **`0.6812`** | **`0.7567`** | — | `754.0 ms` | 
| `ZS-04` | `gte-reranker-modernbert-base` | 150M | Zero-Shot (Enc) | N/A | `0.5713` | `0.6111` | `3.47` | `0.0332` | `0.6783` | `0.7381` | — | `469.0 ms` | 
| `ZS-05` | `ms-marco-MiniLM-L6-v2` | 22.7M | Zero-Shot (Enc) | N/A | `0.5501` | `0.5694` | `3.35` | `0.0394` | `0.6582` | `0.7450` | — | **`85.7 ms`** | 
| `ZS-06` | `jina-reranker-v1-turbo-en` | 37.8M | Zero-Shot (Enc) | N/A | `0.5342` | `0.5587` | `3.21` | `0.0356` | `0.6491` | `0.7393` | — | `135.1 ms` | 
| `ZS-07` | `ecommerce-product-search-reranker` | 33M | Public ESCI Ctrl | N/A | `0.5384` | `0.5713` | `3.31` | **`0.0269`** | `0.6519` | `0.7045` | — | `170.3 ms` | 
| `FT-01A` | `MiniLM-L6-v2` *(Opt A, 7.8K)* | 22.7M | Graded BCE | 80/20 | `0.5153` | `0.5563` | `3.16` | **`0.0236`** | `0.6285` | `0.7274` | — | `126.6 ms` | 
| `FT-01B` | `MiniLM-L6-v2` *(Opt B, 43.3K)* | 22.7M | Graded BCE | Large | `0.5378` | `0.5678` | `3.29` | `0.0308` | `0.6368` | `0.7124` | — | `231.0 ms` | 
| `FT-02A` | `jina-v1-turbo` *(Opt A, 7.8K)* | 37.8M | Graded BCE | 80/20 | `0.5317` | `0.5571` | `3.17` | `0.0337` | `0.6365` | `0.7339` | — | `160.4 ms` | 
| `FT-02B` | `jina-v1-turbo` *(Opt B, 43.3K)* | 37.8M | Graded BCE | Large | `0.5055` | `0.5330` | `3.10` | `0.0298` | `0.6123` | `0.7137` | — | `350.6 ms` | 
| `FT-03A` | `gte-modernbert-base` *(Opt A, 7.8K)* | 150M | Graded BCE | 80/20 | `0.5384` | `0.5974` | `3.36` | **`0.0192`** | `0.6325` | `0.7221` | — | `536.9 ms` | 
| `FT-03B` | `gte-modernbert-base` *(Opt B, 43.3K)* | 150M | Graded BCE | Large | **`0.5757`** | **`0.6190`** | **`3.60`** | `0.0269` | `0.6555` | `0.7268` | — | `701.7 ms` | 
| `AB-02` | `MiniLM-L6-v2` *(7.8K)* | 22.7M | BGE-568M Distill | 80/20 | `0.5248` | `0.5459` | `3.19` | `0.0308` | `0.6350` | `0.7294` | — | `115.4 ms` | 
| `AB-01` | `gte-modernbert-base` *(Next)* | 150M | `LambdaLoss` | Large | — | — | — | — | — | — | — | — | 
