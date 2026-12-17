# Electro Pi — Machine Learning & LLM Internship Projects

Hands-on **Generative AI, LLM Safety Evaluation, and Arabic RAG** projects developed during my Machine Learning Internship at **Electro Pi**.

This repository contains two end-to-end applied AI tracks:
1. **Evaluating Language Models for Harmful Prompt Detection** — Benchmarking **Llama 3 (Groq)** vs. **Google Gemini** on adversarial/harmful prompt classification.
2. **Arabic Question Answering with a RAG-Powered AI Assistant** — End-to-end Arabic Retrieval-Augmented Generation pipeline over the **SANAD** dataset with **GATE-AraBERT**, **ChromaDB**, **LangChain**, and a **Gradio** web UI.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Track 1: LLM Safety Evaluation
        D1[(Harmful Prompts Dataset)] --> EDA[EDA & Preprocessing<br/>pandas, seaborn]
        EDA --> L3[Llama 3 via Groq API]
        EDA --> GM[Google Gemini via LangChain]
        L3 & GM --> MET[Evaluation Metrics<br/>Accuracy, Precision, Recall, F1, Confusion Matrix]
    end

    subgraph Track 2: Arabic RAG QA Assistant
        D2[(SANAD Arabic Dataset)] --> SPL[RecursiveCharacterTextSplitter]
        SPL --> EMB[Embeddings Comparison<br/>GATE-AraBert-v1 vs all-MiniLM-L6-v2]
        EMB --> VDB[(ChromaDB Vector Store<br/>Top-5 Similarity Retrieval)]
        VDB --> RAG[LangChain RAG Pipeline]
        RAG --> UI[Gradio Arabic Q&A Interface]
    end
```

---

## Projects Included

### 1. Evaluating Language Models for Harmful Prompt Detection
- **Notebooks:**
  - `Evaluating Language Models for Harmful Prompt Detection/LLM-evaluation-using-llama3.ipynb`
  - `Evaluating Language Models for Harmful Prompt Detection/LLM_evaluation_using_Gemini.ipynb`
- **What It Does:**
  - Performs exploratory data analysis on a labeled harmful-prompt dataset (`Text`, `Categorical_Meaning`, `Correct_Response`).
  - Prompts **Llama 3** (via the `groq` SDK) and **Google Gemini** (via `langchain-google-genai`) with structured safety-classification prompts.
  - Quantitatively evaluates model safety performance using `scikit-learn` (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, and `confusion_matrix`).

### 2. Arabic Question Answering with RAG-Powered AI Assistant
- **Notebook:**
  - `Question Answering with RAG-Powered AI Assistant/QuestionAnswering0000.ipynb`
- **What It Does:**
  - Ingests the **SANAD Arabic News Dataset** (`haithemhermessi/sanad-dataset`) from Kaggle and merges multi-folder corpora.
  - Chunks Arabic documents with LangChain's `RecursiveCharacterTextSplitter`.
  - Benchmarks two Hugging Face embedding models in **ChromaDB** (Top-`k=5` similarity retriever):
    - `Omartificial-Intelligence-Space/GATE-AraBert-v1` (Arabic-specialized dense embeddings)
    - `sentence-transformers/all-MiniLM-L6-v2` (general-purpose lightweight embeddings)
  - Exposes an interactive **Gradio** interface (`gr.Interface`) that accepts Arabic questions and returns both the retrieved supporting context and the generated answer.

---

## Tech Stack

| Category | Tools & Libraries |
| :--- | :--- |
| **LLMs & Inference** | Llama 3 (`groq`), Google Gemini (`langchain-google-genai`), Hugging Face `transformers` |
| **RAG & Embeddings** | LangChain (`langchain`, `langchain-community`, `langchain-huggingface`, `langchain-chroma`), `sentence-transformers`, `GATE-AraBert-v1`, `all-MiniLM-L6-v2` |
| **Vector Store** | ChromaDB |
| **Evaluation & EDA** | `scikit-learn`, `pandas`, `matplotlib`, `seaborn` |
| **Interactive UI** | Gradio |

---

## Project Structure

```text
Electro-pi/
├── Evaluating Language Models for Harmful Prompt Detection/
│   ├── LLM-evaluation-using-llama3.ipynb
│   └── LLM_evaluation_using_Gemini.ipynb
├── Question Answering with RAG-Powered AI Assistant/
│   └── QuestionAnswering0000.ipynb
└── README.md
```

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/ZiadAdelKhalifa/Electro-pi.git
cd Electro-pi
```

### 2. Install Dependencies

```bash
pip install groq langchain langchain-community langchain-google-genai langchain-huggingface langchain-chroma chromadb sentence-transformers transformers gradio scikit-learn pandas matplotlib seaborn
```

### 3. Configure API Keys & Run

1. Open any notebook in **Google Colab**, **Kaggle**, or **Jupyter Lab**.
2. Set your `GROQ_API_KEY` (for Llama 3 evaluation) or `GOOGLE_API_KEY` (for Gemini) via environment variables / Colab Secrets — never hardcode keys in committed notebooks.
3. For the Arabic RAG notebook, configure your Kaggle credentials to download `haithemhermessi/sanad-dataset`, then run all cells to launch the Gradio Q&A UI.
