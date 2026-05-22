# RAG vs Long-Context Prompting: Comparative Analysis for Long Document Question Answering

## Project Overview

This project presents a comparative analysis of two advanced approaches for question answering over long documents: **Retrieval-Augmented Generation (RAG)** and **Long-Context Prompting**. The primary objective is to evaluate their performance in terms of answer quality, retrieval effectiveness, position sensitivity, computational efficiency, and deployment suitability.

A quantized **Mistral-7B-Instruct-v0.2** model with **4-bit quantization** was used to enable efficient execution on limited GPU resources. The experiments were conducted using the **NarrativeQA** dataset.

---

## Objectives

- Build a complete Retrieval-Augmented Generation pipeline
- Implement Long-Context Prompting
- Compare answer quality using multiple evaluation metrics
- Analyze the "Lost in the Middle" phenomenon
- Benchmark latency, throughput, and memory usage
- Provide deployment recommendations

---

## Project Structure

```text
project/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── README.md
│
├── src/
│   ├── rag_pipeline.py
│   ├── long_context_pipeline.py
│   ├── evaluation.py
│   ├── benchmark.py
│   └── position_analysis.py
│
├── results/
│   ├── rag_answers.json
│   ├── long_context_answers.json
│   ├── evaluation_scores.json
│   ├── position_sensitivity_analysis.json
│   ├── performance_metrics.json
│   └── position_sensitivity_chart.png
```

---

## Technologies Used

- Python
- Transformers
- Mistral-7B-Instruct-v0.2
- BitsAndBytes (4-bit Quantization)
- Sentence Transformers
- FAISS
- LangChain
- Ragas
- BERTScore
- ROUGE
- Docker
- Docker Compose

---

## Methodology

### Dataset Preparation

The **NarrativeQA** test dataset was used for evaluation. The first **200 examples** were selected.

Each example contains:

- Document text
- Question
- Reference answer

---

## RAG Pipeline

The Retrieval-Augmented Generation pipeline includes:

1. Document chunking
2. Embedding generation
3. FAISS vector indexing
4. Top-K retrieval
5. Prompt construction
6. Answer generation using Mistral

Configuration:

- Chunk Size: **512**
- Chunk Overlap: **50**
- Top-K: **5**

---

## Long-Context Prompting

For Long-Context Prompting:

- Full document content was used
- Context was truncated to approximately **6000 tokens**
- Question and context were passed directly into the prompt

---

## Evaluation Metrics

### Traditional Metrics

- ROUGE-1
- ROUGE-L
- BERTScore F1

### RAG-Specific Metrics

- Faithfulness
- Answer Relevancy
- Context Recall

### Performance Metrics

- Query Latency
- Tokens per Second
- GPU Memory Usage

---

## Position Sensitivity Analysis

To study the **Lost in the Middle** effect:

Questions were divided into:

- Beginning (0–25%)
- Middle (25–75%)
- End (75–100%)

Average BERTScore values were calculated across each bucket.

### Key Findings

- Long-context prompting showed reduced performance for middle-position information
- RAG maintained more consistent retrieval performance
- Long-context methods exhibited position sensitivity

---

## Chunk Size Ablation Study

| Chunk Size | Observation |
|------------|-------------|
| 256 | Context information loss |
| 512 | Balanced retrieval and context preservation |
| 1024 | Increased retrieval noise |

Chunk size **512** with overlap **50** produced the best results.

---

## Performance Summary

| Metric | RAG | Long Context |
|----------|------|-------------|
| ROUGE-L | Higher | Moderate |
| BERTScore | Higher | Moderate |
| Faithfulness | Higher | N/A |
| Latency | Lower | Higher |
| Throughput | Faster | Slower |
| Memory Usage | Lower | Higher |

---

## Deployment Decision Guide

Choose **RAG** when:

- Knowledge bases are large
- Data updates occur frequently
- Low latency is required
- Multi-document search is needed

Choose **Long-Context Prompting** when:

- Dataset size is smaller
- Global context understanding is important
- Simpler implementation is preferred
- Single-document analysis is sufficient

---

## Docker Setup

Build and start:

```bash
docker-compose up --build
```

Stop containers:

```bash
docker-compose down
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Conclusion

The experiments demonstrate that RAG offers superior scalability, retrieval efficiency, and performance for large knowledge systems. Long-Context Prompting provides implementation simplicity but suffers from computational overhead and position sensitivity.

Based on the experimental findings, RAG is recommended for production environments involving dynamic and large-scale document collections.
