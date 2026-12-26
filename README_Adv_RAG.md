# Advanced RAG Retrieval Notebook

This README describes [JHU_W14_Adv_RAG_Rec_Notebook_08_May.ipynb](JHU_W14_Adv_RAG_Rec_Notebook_08_May.ipynb), a hands-on notebook exploring retrieval strategies for Retrieval-Augmented Generation (RAG). It uses a small, hard-coded set of renewable-energy documents to compare approaches; it does not require a PDF corpus.

## What the Notebook Covers

- **Vector retrieval with ChromaDB** — create a vector store from documents and retrieve semantically similar passages.
- **Metadata-aware retrieval** — compare documents without metadata to documents labeled with fields such as `year`, `topics`, and `subtopic`.
- **Self-querying retrieval** — use an LLM to interpret a natural-language question and derive a search query and metadata filters.
- **Hypothetical questions** — generate possible questions for each source document, index those questions, and keep parent-document information to look up the original passage.
- **Ensemble retrieval** — combine BM25 keyword search with vector search. The example weights both retrievers equally (`[0.5, 0.5]`).
- **Context compression** — shorten retrieved passages based on the user's question before passing them on.
- **Query expansion** — generate alternative phrasings of a question to support retrieval.

The notebook focuses on retrieval demonstrations and comparisons; its example queries retrieve passages rather than building a complete final-answer RAG chain for every technique.

## Advanced RAG Techniques

| # | Category | Technique | How it works | Key benefit |
|---|---|---|---|---|
| 1.1 | **Enhancing the Data** | Metadata Enrichment | Attach attributes to document chunks. The notebook examples use `year`, `topics`, and `subtopic`; other useful attributes can include source, date, version, or category. | Improved filtering and relevance |
| 1.2 | **Enhancing the Data** | Hypothetical Question Generation | Generate potential questions from each chunk, embed and index them, and retain a reference to the original chunk. | Improved question-to-document matching |
| 2.1 | **Advanced Retrieval** | BM25 | Rank documents using keyword matching, term frequency, and term rarity. | Exact terminology matching |
| 2.2 | **Advanced Retrieval** | Ensemble Retriever (BM25 + Vanilla) | Combine BM25 keyword search with vanilla semantic vector search using Reciprocal Rank Fusion (RRF). The notebook gives both retrievers equal weights. | Improved retrieval coverage |
| 2.3 | **Advanced Retrieval** | Reranking | Re-score the initially retrieved documents against the query with a Cross-Encoder model, then reorder them by relevance. | Improved retrieval precision |
| 2.4 | **Advanced Retrieval** | Contextual Compression | Use an LLM to retain only the parts of retrieved documents relevant to the query. | Improved token and context efficiency |
| 3.1 | **Query Expansion / Prompt Enhancement** | Query Transformation | Use an LLM to expand or reformulate the original query before retrieval. | Improved understanding of user intent and retrieval coverage |

## Technologies

- **Python and Jupyter/Google Colab** for running the notebook.
- **LangChain Core, Community, OpenAI, and Experimental** for document abstractions, vector-store/retriever integrations, prompts, and model clients.
- **ChromaDB** for vector storage and similarity search.
- **OpenAI-compatible API** for embeddings (`text-embedding-ada-002`) and chat/query processing (`gpt-4o-mini`).
- **rank_bm25** for BM25 keyword retrieval.
- **Sentence Transformers, Transformers, and PyTorch** for embedding/model-related components in the environment.
- **NumPy, SciPy, scikit-learn, Hugging Face Hub, and Lark** as supporting dependencies.

## Setup

The notebook's first installation cell pins package versions, including:

```text
langchain-core==1.2.0
langchain-community==0.4.1
langchain-openai==1.1.3
langchain_experimental==0.4.1
chromadb==1.3.7
rank_bm25==0.2.2
sentence-transformers==2.7.0
```

Run that cell in the notebook environment. The cell uses the PyTorch CPU package index. As the notebook instructs, restart the runtime/kernel after installation, then run the remaining cells from the top.

Create a `config.json` file in the notebook's working directory:

```json
{
  "API_KEY": "your-api-key",
  "OPENAI_API_BASE": "https://your-openai-compatible-api-endpoint/v1"
}
```

The setup cell reads these values and sets `OPENAI_API_KEY` and `OPENAI_BASE_URL` for the LangChain model clients. Use credentials for an API endpoint that supports the configured embedding and chat models. Do not commit `config.json` or put real credentials in notebook cells.

## Run

1. Open `JHU_W14_Adv_RAG_Rec_Notebook_08_May.ipynb` in Jupyter or Google Colab.
2. Run the dependency installation cell and restart the runtime/kernel.
3. Confirm `config.json` is in the notebook's working directory.
4. Run cells in order to create the sample documents, vector stores, and retrievers.
5. Try the example questions or edit them to compare retrieval results.

## Retrieval Flow

### Indexing

```mermaid
flowchart TD
    DOCS["Sample renewable-energy documents"] --> PREP["LangChain documents"]
    META["Optional metadata<br/>year, topics, subtopic"] --> PREP
    PREP -->|"Text to embed"| EMB["OpenAI-compatible<br/>embedding API"]
    PREP -->|"Document text + metadata"| DB[("Local ChromaDB")]
    EMB -->|"Vectors"| DB

    PREP --> HYP_LLM["Chat model generates<br/>hypothetical questions"]
    HYP_LLM --> HYP_DOCS["Question documents<br/>linked to parent text"]
    HYP_DOCS --> HYP_EMB["Embedding API"]
    HYP_EMB --> HYP_DB[("ChromaDB<br/>hypothetical_questions collection")]
```

### Query and retrieval

```mermaid
flowchart LR
    Q["User question"] --> ROUTE["Selected retrieval approach"]
    ROUTE --> VECTOR["Vector / metadata search"]
    ROUTE --> BM25["BM25 keyword search"]
    VECTOR --> DB[("ChromaDB")]
    BM25 --> ENSEMBLE["EnsembleRetriever<br/>weights: 0.5 / 0.5"]
    DB --> ENSEMBLE
    ENSEMBLE --> DOCS["Retrieved documents"]
    DOCS --> COMPRESS["Optional question-focused<br/>compression"]
    Q --> COMPRESS
    COMPRESS --> RESULT["Relevant passages"]
    Q --> LLM["Chat model may also expand<br/>or interpret the query"]
    LLM --> ROUTE
```

The sample documents and ChromaDB vector stores are created in the notebook runtime. Embedding and chat requests go to the API configured in `config.json`; BM25 ranking runs locally.

## Important Notes

- The sample corpus is intentionally small, so retrieval results illustrate behavior and are not a production-quality knowledge base.
- Metadata filtering depends on valid filter syntax and matching metadata fields. Inspect generated filters and retrieved results when a self-query example falls back to unfiltered similarity search.
- The notebook includes custom retriever wrappers for metadata-based search and question-focused compression; these are demonstration code.
- The pinned versions are specific to this notebook. Installing them in an existing environment may change or conflict with other package versions, so a dedicated virtual environment or Colab runtime is recommended.
