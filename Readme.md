# ResearchGPT 🔬🤖

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-green)
![Gemini](https://img.shields.io/badge/Google%20Gemini-2.0%20Flash-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)

ResearchGPT is an advanced **Retrieval-Augmented Generation (RAG)** pipeline designed to ingest, process, and query dense academic literature and scientific papers. Built natively on the **Google Generative AI ecosystem**, it provides high-speed, factually grounded answers with complete transparency into its contextual retrieval process.

---

## 🚀 Key Engineering Features

### 1. Resilient API Quota Management

Handling large PDFs often results in `429 RESOURCE_EXHAUSTED` errors when utilizing free-tier cloud APIs. ResearchGPT implements a custom batch-processing architecture:

* Documents are split using `RecursiveCharacterTextSplitter`.
* Chunks are fed to the vector database in managed batches (`N = 5`).
* Strategic API cooldowns (`time.sleep`) are injected between batches.
* Real-time progress tracking is displayed in the Streamlit interface.

**Result:** 100% successful embedding generation without exceeding Google's free-tier limit of **100 requests per minute**.

---

### 2. Modern LCEL Architecture

This project bypasses legacy LangChain wrapper chains in favor of **LangChain Expression Language (LCEL)**.

The RAG pipeline is constructed using declarative runnables such as:

* `RunnablePassthrough`
* `StrOutputParser`

This approach makes the data flow:

* ⚡ Highly optimized
* 📖 Easier to understand
* 🔧 More extensible for future multi-agent systems

---

### 3. Absolute Factual Grounding

To minimize hallucinations, the application provides an integrated **Factual Grounding** inspection panel.

Every generated answer is accompanied by the **exact text chunks retrieved from ChromaDB**, allowing users to independently verify:

* Mathematical equations
* Medical findings
* Technical specifications
* Scientific claims

against the original source material.

---

## 🏗️ System Architecture

```text
PDF Upload
     ↓
PyPDFLoader
     ↓
RecursiveCharacterTextSplitter
     ↓
Gemini Embeddings
(gemini-embedding-2-preview)
     ↓
ChromaDB Vector Store
     ↓
Similarity Search (Top-k Retrieval)
     ↓
LCEL RAG Pipeline
     ↓
Gemini Response Generation
(gemini-1.5-pro)
```

### Pipeline Overview

1. **Ingestion:** `PyPDFLoader` extracts text from uploaded research papers.

2. **Processing:** Text is chunked using:

   * Chunk size: `5000`
   * Chunk overlap: `500`

   This preserves semantic continuity across sections.

3. **Embedding:** `gemini-embedding-2-preview` converts text chunks into dense vector representations.

4. **Storage:** Embeddings are indexed within a local `ChromaDB` vector store.

5. **Retrieval:** User queries trigger similarity searches to retrieve the most relevant context chunks.

6. **Generation:** `gemini-1.5-pro` synthesizes retrieved evidence with the user's question to generate a final answer.

---

## 📦 Installation & Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Ashu-Shukla-1309/ResearchGPT.git
cd ResearchGPT
```

### 2. Create a Virtual Environment (Recommended)

**Linux/macOS**

```bash
python -m venv venv
source venv/bin/activate
```

**Windows**

```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install streamlit langchain langchain-google-genai langchain-chroma pypdf python-dotenv
```

Alternatively, if a `requirements.txt` file is available:

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY="your_google_api_key_here"
```

### 5. Launch the Application

```bash
streamlit run app.py
```

---

## 💡 Usage Example

1. Launch the Streamlit application.

2. Open the local interface:

```text
http://localhost:8501
```

3. Upload a dense technical document, such as:

   * *Attention Is All You Need*
   * A medical imaging study
   * A machine learning conference paper

4. Wait for the batch embedding process to complete.

5. Ask highly specific questions, for example:

```text
What is the exact equation used to define the Riemannian cross-covariance at point p?
```

6. Expand the **"View Retrieved Context"** section to inspect the exact text passages used to generate the answer.

---

## 🛠️ Tech Stack

| Component              | Technology                 |
| ---------------------- | -------------------------- |
| Frontend               | Streamlit                  |
| LLM                    | Gemini 1.5 Pro             |
| Embeddings             | Gemini Embedding 2 Preview |
| Framework              | LangChain (LCEL)           |
| Vector Database        | ChromaDB                   |
| PDF Parsing            | PyPDF                      |
| Environment Management | python-dotenv              |

---

## 🗺️ Future Roadmap

### 🔄 Multi-Model Failover

Integrate `langchain-groq` to automatically switch to **Llama 3.3 70B** whenever Google chat quotas are exhausted.

---

### 📚 Multi-Document RAG

Enable simultaneous indexing and querying across multiple uploaded PDFs, allowing cross-document reasoning and synthesis.

---

### 💾 Persistent Vector Storage

Implement persistent Chroma directories so users do not need to regenerate embeddings for previously processed papers.

---

### 📑 Source Citation Enhancements

Provide page-level references and citation metadata alongside generated responses.

---

## 🎯 Motivation

ResearchGPT was developed to bridge the gap between **powerful language models** and **trustworthy scientific inquiry**.

Rather than acting as a black-box chatbot, the system emphasizes:

* Transparency
* Reproducibility
* Evidence-based reasoning
* User verification of retrieved knowledge

---

## 📄 License

This project is developed for **research, educational, and evaluation purposes**.

Please ensure compliance with the licensing terms of all third-party libraries and APIs used.

---

<div align="center">

**ResearchGPT — Bringing transparency and factual grounding to AI-assisted scientific exploration.**

</div>
