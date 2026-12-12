# Quantized Hybrid-RAG & Tool-Calling Agent

A modular, local-first Retrieval-Augmented Generation (RAG) and structured tool-calling pipeline built around quantized open-weight Small Language Models (`Qwen2.5-3B-Instruct`), combining **BM25 lexical search**, **FAISS dense vector search**, and **Reciprocal Rank Fusion (RRF)**.

Includes a reproducible Google Colab T4 benchmark comparing **FP16**, **INT8 (`LLM.int8()`)**, and **4-bit NF4** quantization across peak VRAM, token throughput, JSON schema adherence, and tool-routing/abstention accuracy.

---

## Architecture

```text
User Query
   │
   ├──► Sparse Retriever (BM25Okapi) ──┐
   │                                   ├──► Reciprocal Rank Fusion (k=60) ──► Top-K Chunks
   └──► Dense Retriever (BGE-small +   ┘
        FAISS IndexFlatIP)
                                                                                   │
                                                                                   ▼
                                                           Quantized SLM (Qwen2.5-3B: FP16/INT8/NF4)
                                                                                   │
                                                           Pydantic Schema Validation (+ Retry Loop)
                                                                                   │
                                           ┌──────────────────────────┬───────────┴──────────────┐
                                           ▼                          ▼                          ▼
                                answer_from_context          safe AST calculator       insufficient_context
                                  (with doc IDs)                                          (abstention)
```

---

## Benchmark Results (NVIDIA T4 16GB)

Evaluated on `Qwen/Qwen2.5-3B-Instruct` (`do_sample=False`, `max_new_tokens=220`) across 15 structured queries covering grounded QA, arithmetic tool invocation, and unanswerable abstention cases.

### 1. Quantization Trade-Offs

| Precision | Peak VRAM (GB) | Avg Latency (s) | Throughput (tok/s) | 1st-Pass JSON (%) | Tool Routing Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FP16 | 5.93 | 5.06 | 21.9 | 100.0% | 93.3% |
| INT8 (`LLM.int8()`) | 3.44 | 22.51 | 4.6 | 93.3% | 100.0% |
| 4-bit NF4 | 2.14 | 9.70 | 11.3 | 100.0% | 80.0% |

### 2. Retrieval Ablation (Recall@3)
* **BM25 Only:** 100.0%
* **Dense Only (`BAAI/bge-small-en-v1.5`):** 100.0%
* **Hybrid (BM25 + Dense via RRF):** 100.0%

*(Note: On the 15-document baseline corpus, all three retrievers saturate at Recall@3 = 100%. Hybrid RRF is included to prevent rank degradation as corpus size scales and distractor chunks introduce exact-acronym vs. semantic mismatches.)*

### Visualizations

![Peak VRAM by Precision](assets/vram_vs_precision.png)
![Reliability and Latency](assets/latency_and_validity.png)

---

## Key Engineering Observations

* **Memory vs. Decision Accuracy (NF4):** 4-bit NF4 cut peak GPU VRAM by **63.9%** (`5.93 GB → 2.14 GB`) while maintaining **100% first-pass JSON schema validity**. However, tool-routing accuracy dropped from **93.3% to 80.0%**, showing that aggressive 4-bit compression preserves surface syntax better than subtle routing/abstention decisions.
* **Why INT8 Was Slower Than NF4 at Batch Size 1:** `bitsandbytes` `LLM.int8()` isolates activation outlier channels in FP16 and executes mixed-precision decomposition per matmul. On a T4 at batch size 1, this overhead dropped throughput to **4.6 tok/s** (4.4× slower than FP16 and 2.5× slower than NF4), making NF4 strictly better for single-stream VRAM-constrained inference—and motivating fused kernels (`AWQ + vLLM` or `GGUF + llama.cpp`) for production serving.
* **Structured Output Reliability:** Pairing Pydantic validation with a 1-step feedback retry loop catches schema drift at runtime (recovering the INT8 first-pass miss); the next production upgrade is logit-level constrained decoding (GBNF grammars / Outlines).

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Server
On a GPU machine (default 4-bit NF4):
```bash
PRECISION=nf4 uvicorn app:app --reload
```

To test the Hybrid Retriever locally on CPU without loading LLM weights:
```bash
LOAD_LLM=0 uvicorn app:app --reload
```

### 3. Example Request
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does AWQ decide which weight channels to protect?", "top_k": 3, "retrieval_mode": "hybrid"}'
```
