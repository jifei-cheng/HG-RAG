### HG-RAG: Hierarchical Graph-Based Retrieval-Augmented Generation for Metabolomics

## Project Overview

![alt text](./fig/fig-framework.png)

HG-RAG is a hierarchical graph-based retrieval-augmented generation system specifically designed for **Metabolomics**. The system builds a three-tiered tree structure based on **disease-metabolite-concentration data**, combining vector search and hierarchical knowledge expansion to address the retrieval inaccuracy problem commonly faced by traditional RAG systems when processing high-dimensional, highly correlated specialized data.

---

## Project Structure

### 1. Core Services

* **HG-RAG.py**: The main entry point of the system, supporting command-line interaction, single queries, and knowledge base reconstruction.

* **build_tree.py**: Core logic script responsible for constructing the multi-layered metabolite tree structure.

* **service/rag_service.py**: The RAG scheduler, integrating the knowledge base, retriever, and LLM interface.

* **service/tree_retriever.py**: Implements the hierarchical retrieval algorithm based on the tree structure.

* **service/llm_service.py**: Encapsulates LLM interaction logic, responsible for entity recognition and final answer generation.

### 2. Data Processing

* **data/extract_metabolites.py**: XML raw data parser.

* **data/xml_to_json_converter.py**: Format conversion tool to ensure structured data.

* **data/build_txt.py**: Prepares corpus texts for the vector database.

* **utils/vector_store_utils.py**: Utility class for general vector storage operations.

### 3. Evaluation System

* **eva_model**: Baseline model implementation for evaluation.

* **eva_data/question_generator.py**: Tool for automatically generating metabolomics question-answer pairs.

* **eva_data/generated_questions.json**: Gold dataset used for evaluation.

---

## Environment Setup

### System Requirements

* Python 3.10 or higher

* CUDA environment (optional, recommended for accelerating embedding computation)

### Dependency Installation

```bash
pip install -r requirements.txt
```

---

## Configuration Guide

The system is configured through the `.env` file.

---

## Quick Start

### Step 1: Build Basic Data

Extract information from raw XML/JSON files and generate the hierarchical tree structure:

```bash
python build_tree.py
```

### Step 2: Initialize Knowledge Base

Build the semantic hypergraph and node vector storage (must be run the first time):

```bash
python HG-RAG.py --rebuild --batch-size 2048
```

### Step 3: Start Q&A

* **Interactive Mode**:

```bash
python HG-RAG.py --interactive
```

* **Single Query**:

```bash
python HG-RAG.py --query "Which diseases show increased concentration of 1-Methylhistidine?"
```

---

## Data Description

| Directory           | Description                   | Key Files                                                  |
| ------------------- | ----------------------------- | ---------------------------------------------------------- |
| data/ori_data/      | Raw metabolomics data           | sweat_metabolites.xml                                      |
| data/ms-tree/       | Processed tree structure data | tree_structure.json, synonyms_mapping.json                 |
| data/vector_stores/ | Vector database index         | node_store (node-level), semantic_hypergraph (graph-level) |

Additional data can be obtained from [HMDB Downloads](https://www.hmdb.ca/downloads).

---
