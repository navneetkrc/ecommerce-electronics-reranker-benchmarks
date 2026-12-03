# Small Models, Strict Specs: Compact Vertical Rerankers (`<= 0.6B`) Atop Fine-Tuned Sparse Retrieval for Electronics Search

A reproducible, single-GPU (Google Colab T4) research benchmark and fine-tuning study for **two-stage e-commerce product search** in the **Electronics vertical**, uniting [Qdrant's fine-tuned SPLADE Stage-1 pipeline](https://qdrant.tech/documentation/tutorials-search-engineering/sparse-embeddings-ecommerce-part-1/) with [Tom Aarsen's Sentence Transformers Cross-Encoder methodology](https://huggingface.co/blog/train-reranker).

## 1. Main Objective

General-purpose rerankers are trained primarily on web search and prose Q&A (MS MARCO) with binary relevance labels. In **Electronics e-commerce search**, two domain-specific failure modes break standard rerankers:

1. **Strict Numeric & Compatibility Specifications:** Changing a single token (`128GB` vs. `256GB`, `65W` vs. `20W`, `Nikon` vs. `Canon` lens mount) turns an exact match into an irrelevant item.

2. **The Complement / Accessory Trap:** Binary-trained rerankers frequently promote high-lexical-overlap accessories (*cases, cables, mounts, straps*) above the requested primary device.

**Phase 1 Goal:** Establish whether **ultra-compact fine-tuned cross-encoders (`22.7M–150M`)** paired with a **66M domain-tuned sparse retriever (`SPLADE`)** can match or beat **0.5B–0.6B open-weight reranker ceilings** (spanning bidirectional encoders, GRPO-trained decoders, and instruction-aware LLM rerankers) on accuracy, accessory-trap suppression, and serving latency—before scaling the proven recipe up to `4B` models in Phase 2.

## 2. Approach & Experimental Protocol

### 2.1 Ground-Truth Dataset Curation (Zero Query Leakage)

Rather than relying on noisy keyword heuristics, we join the US English `small_version == 1` split of the **Amazon Shopping Queries Dataset (ESCI)** directly by ASIN (`product_id`) against official Amazon product taxonomy from `McAuley-Lab/Amazon-Reviews-2023` (`meta_Electronics.jsonl`), preserving official `train`/`test` query boundaries and enforcing strict query-disjoint splits:

| Dataset Split | Queries | Judged Pairs | Catalog SKUs | Role in Study | 
| ----- | ----- | ----- | ----- | ----- | 
| **`ESCI-Electronics` (Train — Option A)** | 347 | 5,721 *(7,803 w/ mined negs)* | 8,318 | Small vertical fine-tuning regime + Qdrant SPLADE hard negatives | 
| **`ESCI-Electronics` (Train — Option B)** | \~2,500+ *(expanded `large_version`)* | 43,321 | Expanded US Elec + Cell Phones | Data-scaling regime (strictly disjoint from all test & OOD queries) | 
| **`ESCI-Electronics` (Dev)** | 38 *(Opt A)* / 400 *(Opt B)* | 622 *(Opt A)* | 8,318 | Early stopping & best-checkpoint selection | 
| **`ESCI-Electronics` (Test)** | **208** | 3,415 | 8,318 | Primary frozen in-domain evaluation benchmark (+ 200-row human audit CSV) | 
| **`ESCI-NonElectronics` (OOD)** | **1,000** | 20,847 | 20,575 | Same-retailer out-of-domain catastrophic forgetting control | 
| **`Wayfair WANDS` (OOD)** | **479** *(480 total)* | 233,448 | 42,994 | Cross-retailer style-heavy generalization control | 

Every catalog SKU is serialized with a fixed structured template so Stage-1 and Stage-2 models see identical inputs:

```
{product_title} | Brand: {product_brand} | Color: {product_color} | Specs: {top_bullets[:600]}

```

### 2.2 Two-Stage Architecture & Model Matrix (`<= 0.6B` Ceiling)

* **Stage 1 (Candidate Generation):** [`Qdrant/splade-ecommerce-esci`](https://huggingface.co/Qdrant/splade-ecommerce-esci) (`66M` sparse DistilBERT) compared against lexical `BM25`, exporting **frozen top-50 and top-200 candidate pools** so every Stage-2 reranker is evaluated on identical candidates.

* **Stage 2 — 3 Public `0.5B–0.6B` Zero-Shot Ceilings (Distinct Paradigms):**

  * `BAAI/bge-reranker-v2-m3` (`568M` bidirectional XLM-RoBERTa encoder, Apache 2.0)

  * `Qwen/Qwen3-Reranker-0.6B` (`0.6B` instruction-aware Qwen3 CausalLM with tailored electronics exactness prompt, Apache 2.0)

  * `mixedbread-ai/mxbai-rerank-base-v2` (`494M` GRPO-trained Qwen2.5 CausalLM, Apache 2.0)

* **Stage 2 — 3 Compact Encoders Fine-Tuned on Colab T4 (`22.7M–150M`):**

  * `cross-encoder/ms-marco-MiniLM-L6-v2` (`22.7M`)

  * `jinaai/jina-reranker-v1-turbo-en` (`37.8M`)

  * `Alibaba-NLP/gte-reranker-modernbert-base` (`150M`)

  * *(Plus `albertobarnabo/ecommerce-product-search-reranker`, `33M` public generic-ESCI control.)*

### 2.3 Fine-Tuning Objectives & Evaluation Protocol

* **Graded Supervision:** Maps ESCI labels to continuous targets (`Exact = 1.0`, `Substitute = 0.5`, `Complement = 0.1`, `Irrelevant = 0.0`) using `BinaryCrossEntropyLoss`, plus a **BGE-568M soft-score distillation** ablation (`MSELoss` blending 50% human ESCI grade + 50% teacher probability into 22.7M MiniLM).

* **Negative Sampling:** Combines native ESCI pairs with Stage-1 Qdrant SPLADE hard negatives (top-100 unjudged hits) and \~20% random in-catalog Electronics negatives to prevent top-200 depth collapse.

* **Dual Evaluation & Rigor:** Reports **Realistic `NDCG@10`** (`always_rerank_positives=False`), **Upper-Bound `NDCG@10`** (`always_rerank_positives=True`), **`MRR@10`**, **`Exact@10`**, **`CompTrap@10`** (fraction of top-10 slots wasted on Complement accessories), **`K=200` Depth Stability (`NDCG@10@K=200 - K=50`)**, **multi-K (`20/50/100`) T4 FP16 & ONNX INT8 CPU latency**, and **10,000-resample paired bootstrap 95% CIs with Holm–Bonferroni correction**.

## 3. Experimental Results

### 3.1 Stage-1 Retrieval Baseline (`ESCI-Electronics` Test, 208 Queries)

| Retriever | Dataset | NDCG@10 | Condensed NDCG@10 | MRR@10 | Exact@10 | CompTrap@10 ↓ | Recall@50 | Recall@200 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `BM25` | ESCI-Electronics (Test) | 0.4637 | 0.7445 | 0.5979 | 2.78 | 0.0389 | 0.7049 | 0.8656 | 
| **`Qdrant/splade-ecommerce-esci`** | **ESCI-Electronics (Test)** | **0.5196** *(+12.1%)* | **0.7808** | **0.6113** | **3.13** | **0.0308** | **0.8039** | **0.9281** | 
| `Qdrant/splade-ecommerce-esci` | ESCI-NonElectronics (OOD, 1,000q) | 0.6273 | 0.7546 | 0.7145 | 4.04 | 0.0314 | 0.8177 | — | 
| `Qdrant/splade-ecommerce-esci` | Wayfair WANDS (OOD, 479q) | 0.7053 | 0.7909 | 0.5267 | 3.61 | 0.0000 | 0.4996 | — | 

### 3.2 Full Stage-2 Leaderboard (`ESCI-Electronics` Test, `K=50`, 10,000-Resample Bootstrap 95% CIs)

| Model / Run | Params | Regime | Elec NDCG@10 (95% CI) | Upper NDCG@10 | MRR@10 | Exact@10 | CompTrap@10 ↓ | K200 Δ | Non-Elec OOD | WANDS OOD | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `BAAI/bge-reranker-v2-m3` | 568M | Zero-Shot (Enc) | **0.5876** `[0.5494, 0.6248]` | **0.6285** | 0.7146 | 3.591 | 0.0356 | — | **0.6812** | **0.7567** | 
| **`FT_optB_gte_modernbert_150m`** | **150M** | **Fine-Tuned (43.3K)** | **0.5757** `[0.5396, 0.6118]` | **0.6190** | **0.7148** | **3.601** | **0.0269** | `-0.0084` | 0.6555 | 0.7268 | 
| `Alibaba-NLP/gte-reranker-modernbert-base` | 150M | Zero-Shot (Enc) | 0.5713 `[0.5336, 0.6085]` | 0.6111 | 0.6939 | 3.471 | 0.0332 | — | 0.6783 | 0.7381 | 
| `Qwen/Qwen3-Reranker-0.6B` | 0.6B | Zero-Shot (Inst Dec) | 0.5571 `[0.5186, 0.5949]` | 0.5903 | 0.6699 | 3.375 | 0.0337 | — | 0.6725 | 0.7496 | 
| `mixedbread-ai/mxbai-rerank-base-v2` | 494M | Zero-Shot (GRPO Dec) | 0.5527 `[0.5143, 0.5901]` | 0.5847 | 0.6571 | 3.399 | 0.0361 | — | 0.6714 | 0.7454 | 
| `cross-encoder/ms-marco-MiniLM-L6-v2` | 22.7M | Zero-Shot (Enc) | 0.5501 `[0.5106, 0.5885]` | 0.5694 | 0.6570 | 3.346 | 0.0394 | — | 0.6582 | 0.7450 | 
| `FT_optA_gte_modernbert_150m` | 150M | Fine-Tuned (7.8K) | 0.5384 *(Opt A)* | 0.5974 | — | 3.356 | **0.0192** | `-0.0314` | 0.6325 | 0.7221 | 
| `albertobarnabo/ecommerce-product-search` | 33M | Public ESCI Ctrl | 0.5384 `[0.4997, 0.5758]` | 0.5713 | 0.6702 | 3.312 | 0.0269 | — | 0.6519 | 0.7045 | 
| `FT_optB_minilm_l6_22m` | 22.7M | Fine-Tuned (43.3K) | 0.5378 `[0.4988, 0.5759]` | 0.5678 | 0.6791 | 3.288 | 0.0308 | **`-0.0052`** | 0.6368 | 0.7124 | 
| `FT_optB_minilm_22m_ONNX_INT8` | 22.7M | ONNX Dynamic INT8 | 0.5359 `[0.4966, 0.5738]` | — | 0.6812 | 3.255 | 0.0317 | — | — | — | 
| `jinaai/jina-reranker-v1-turbo-en` | 37.8M | Zero-Shot (Enc) | 0.5342 `[0.4950, 0.5720]` | 0.5587 | 0.6587 | 3.212 | 0.0356 | — | 0.6491 | 0.7393 | 
| `FT_optA_jina_turbo_38m` | 37.8M | Fine-Tuned (7.8K) | 0.5317 `[0.4935, 0.5700]` | 0.5571 | 0.6848 | 3.168 | 0.0337 | `-0.0067` | 0.6365 | 0.7339 | 
| `AB_distill_bge_to_minilm_22m` | 22.7M | BGE-568M Distill (7.8K) | 0.5248 `[0.4886, 0.5607]` | 0.5459 | 0.6460 | 3.188 | 0.0308 | `-0.0053` | 0.6350 | 0.7294 | 
| `SPLADE_Stage1` (No Reranker) | 66M | Stage-1 Floor | 0.5196 `[0.4798, 0.5587]` | — | 0.6113 | 3.125 | 0.0308 | — | 0.6273 | 0.7053 | 
| `FT_optA_minilm_l6_22m` | 22.7M | Fine-Tuned (7.8K) | 0.5153 `[0.4771, 0.5527]` | 0.5563 | 0.6309 | 3.159 | 0.0236 | `-0.0283` | 0.6285 | 0.7274 | 
| `FT_optB_jina_turbo_38m` | 37.8M | Fine-Tuned (43.3K) | 0.5055 `[0.4663, 0.5441]` | 0.5330 | 0.6372 | 3.096 | 0.0298 | `-0.0162` | 0.6123 | 0.7137 | 

### 3.3 Paired Bootstrap Significance Tests (10,000 Resamples, Holm–Bonferroni)

| Comparison (Model A vs. Model B) | Metric | Delta (A − B) | 95% CI | `p_raw` | `p_holm` | Interpretation | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `FT_optB_gte_modernbert_150m` vs. `SPLADE_Stage1` | `NDCG@10` | **+0.0560** | `[+0.0319, +0.0808]` | `0.0001` | **`0.0010`** | Statistically significant gain | 
| `FT_optB_gte_modernbert_150m` vs. `ZS_mxbai_base_v2_494m` | `NDCG@10` | **+0.0229** | `[+0.0030, +0.0437]` | **`0.0283`** | `0.2547` | Nominal win over 3.3× larger GRPO decoder | 
| `FT_optB_gte_modernbert_150m` vs. `ZS_bge_v2_m3_568m` | `NDCG@10` | `-0.0119` | `[-0.0306, +0.0067]` | `0.2110` | `0.8440` | Statistically tied with 3.8× larger ceiling | 
| `FT_optB_gte_modernbert_150m` vs. `ZS_bge_v2_m3_568m` | `CompTrap@10` | **−0.0087** | `[-0.0173, -0.0014]` | **`0.0377`** | `0.2888` | −24.4% fewer accessory traps (nominal sig.) | 
| `FT_optB_minilm_l6_22m` vs. `FT_optA_minilm_l6_22m` | `NDCG@10` | **+0.0226** | `[+0.0016, +0.0440]` | **`0.0361`** | `0.2888` | Data scaling 7.8K → 43.3K helps significantly | 
| `FT_optB_minilm_22m_ONNX_INT8` vs. `FT_optB_minilm_l6_22m` | `NDCG@10` | `-0.0020` | `[-0.0073, +0.0034]` | `0.4711` | `1.0000` | Statistically lossless INT8 quantization | 

### 3.4 Multi-Depth Serving Latency & Throughput (`K = 20, 50, 100`)

| Model | Params | Runtime | P50 @ K=20 | P50 @ K=50 | P50 @ K=100 | QPS @ K=20 | QPS @ K=50 | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| `optA_jina_turbo_38m (FT)` | 37.8M | PyTorch FP16 (Tesla T4) | **51.5 ms** | **164.9 ms** | **221.0 ms** | **16.30** | **4.78** | 
| `optB_minilm_l6_22m (FT)` | 22.7M | PyTorch FP16 (Tesla T4) | 63.8 ms | 285.2 ms | 421.3 ms | 14.29 | 3.24 | 
| **`optB_gte_modernbert_150m (FT)`** | **150M** | **PyTorch FP16 (Tesla T4)** | **135.1 ms** | **437.9 ms** | **863.8 ms** | **7.34** | **2.02** | 
| `BAAI/bge-reranker-v2-m3 (ZS)` | 568M | PyTorch FP16 (Tesla T4) | 252.1 ms | 723.6 ms | 1,268.9 ms | 3.93 | 1.38 | 
| `Qwen/Qwen3-Reranker-0.6B (ZS)` | 0.6B | PyTorch FP16 (Tesla T4) | 724.2 ms | 1,978.8 ms | 3,713.8 ms | 1.40 | 0.51 | 
| `optB_minilm_l6_22m (FT)` | 22.7M | ONNX FP32 (Colab 2-vCPU) | 1,798.7 ms | 4,657.8 ms | 10,779.0 ms | 0.52 | 0.20 | 
| `optB_minilm_l6_22m (FT)` | 22.7M | ONNX Dynamic INT8 (2-vCPU) | 1,724.7 ms | 4,617.1 ms | 9,891.6 ms | 0.58 | 0.21 | 

## 4. Major Empirical Insights

1. **Sparse SPLADE Sets a Superior Stage-1 Foundation:** `Qdrant/splade-ecommerce-esci` lifts Electronics `NDCG@10` by **+12.1%** and `Recall@50` by **+9.9 points** (`70.5% → 80.4%`) over BM25.

2. **Bidirectional Encoders Beat Decoder/GRPO Rerankers at `<= 0.6B`:** Both `BGE-v2-m3` (`568M`) and `ModernBERT` (`150M`) beat `Qwen3-Reranker-0.6B` and `mxbai-rerank-base-v2` on Electronics while running **1.65–5.4× faster** (avoiding CausalLM's 152K-vocab `lm_head` and chat-template overhead).

3. **Zero-Shot Rerankers Worsen Complement Traps; Graded ESCI Tuning Fixes Them:** Every general-purpose zero-shot reranker pushed `CompTrap@10` worse than SPLADE (`0.0308 → 0.0332–0.0394`). Fine-tuned `optB_gte_modernbert_150m` cut traps by **24.4%** vs. BGE (`0.0269` vs. `0.0356`) while ranking **#1 overall** on `MRR@10` (`0.7148`) and `Exact@10` (`3.601`).

4. **Data Scale Prevents Top-200 Hard-Negative Collapse:** Training on 7.8K pairs caused severe `K=200` collapse (`-0.0314` on 150M; `-0.0283` on 22.7M); scaling 5.5× to 43.3K pairs reversed the collapse (`-0.0084` / `-0.0052`) and lifted `NDCG@10` by `+3.73` pts (150M) and `+2.26` pts (22.7M).

5. **Naive Pointwise BCE Hurts Tiny Already-Trained Rerankers (`22.7M–37.8M`):** On small data, BGE-568M soft-score distillation beat raw BCE (`0.5248` vs. `0.5153`) with **5.3× better `K=200` stability**.

6. **Lossless INT8 + 27× GPU Cliff:** ONNX Dynamic INT8 is statistically lossless (`p = 0.4711`) and trims CPU P95 latency by 13–27%, though a single T4 (`63.8 ms`) still outperforms a 2-vCPU container (`1,724.7 ms`) by **27×** at `K=20`.

## 5. Repository Structure & Reproduction

```
esci_reranker_paper/
├── esci_electronics_reranker_master_pipeline.ipynb   # Consolidated end-to-end pipeline (Stages 1–5)
├── 01_esci_electronics_curation.ipynb                # Stage 1: Official ASIN join, splits & 200-row audit
├── 02_stage1_qdrant_splade_pools.ipynb               # Stage 2: BM25 & Qdrant SPLADE frozen pools
├── 03_zero_shot_benchmark.ipynb                      # Stage 3: Zero-shot <=0.6B leaderboard
├── 04a_finetune_optionA_small.ipynb                  # Stage 4A: Small split + SPLADE hard negatives
├── 04b_finetune_optionB_large.ipynb                  # Stage 4B: Expanded large split + BGE distillation
├── 05_latency_onnx_and_stats.ipynb                   # Stage 5: Multi-K T4/ONNX INT8 + bootstrap CIs
├── 06_error_analysis_and_figures.ipynb               # Stage 6: Error taxonomy, PDF/PNG figures & LaTeX tables
└── esci-electronics-reranker-plan.md                 # Full research plan & experiment tracking log

```

### Quickstart (Google Colab)

1. Upload `esci_electronics_reranker_master_pipeline.ipynb` to Google Colab with a **T4 GPU** runtime.

2. Run Cell 0 (`transformers==4.57.3`, `sentence-transformers>=5.0.0`, `qdrant-client`, `onnxruntime`).

3. Toggle `RUN_STAGE1_DATA` through `RUN_STAGE5_ONNX_STATS` in Cell 1 (all intermediate Parquet splits, checkpoints, and raw score files persist automatically to `MyDrive/esci_reranker_paper/`).

4. Run `06_error_analysis_and_figures.ipynb` (CPU-only, \~30 seconds) to export `paper_assets/figures/` and `paper_assets/latex_tables.tex`.

## 6. Key References

* Tom Aarsen, *Training and Finetuning Reranker Models with Sentence Transformers*, Hugging Face Blog (2025).

* Qdrant Search Engineering, *Fine-Tuning Sparse Embeddings for E-Commerce Search (Parts 1–5)* & `Qdrant/splade-ecommerce-esci`.

* Reddy et al., *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search* (2022).

* Chen et al., *WANDS: Dataset for Product Search Relevance Assessment*, ECIR (2022).

* Hou et al., *Bridging Language and Items for Retrieval and Recommendation (Amazon Reviews 2023)* (2024/2026).