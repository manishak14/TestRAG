# PDF Folder RAG Demo

This project demonstrates a Retrieval-Augmented Generation (RAG) workflow for a folder of PDF documents. The [testRAG_PDFFolder_21_05.ipynb](testRAG_PDFFolder_21_05.ipynb) notebook:

1. Loads PDF documents with `PyPDFLoader`.
2. Splits the extracted text into overlapping chunks.
3. Creates embeddings with an OpenAI-compatible embedding model.
4. Stores the chunks in a local Chroma vector database.
5. Retrieves the most relevant chunks for a user query.
6. Sends the retrieved context and query to `gpt-4o-mini`.
7. Prints an answer that is constrained to the retrieved context.

The example documents concern gravitational-wave and gravitational-lensing research, and the notebook asks:

```text
Can you use gravitational lensing to study gravitational waves?
```

## Prerequisites

- Python 3
- Jupyter Notebook or Google Colab
- An OpenAI-compatible API key and base URL
- Internet access for package installation and API calls

## Installation

Install the required packages:

```bash
pip install langchain_community langchain chromadb pypdf tiktoken langchain_openai
```

Or run the notebook's initial installation cell.

## Frameworks and Libraries

- **LangChain** — coordinates PDF loading, text splitting, embeddings, vector storage, retrieval, prompt templates, and chat-model invocation.
- **LangChain Community** — provides integrations such as `PyPDFLoader` and `Chroma`.
- **LangChain OpenAI** — provides `OpenAIEmbeddings` and `ChatOpenAI`.
- **ChromaDB** — stores document embeddings locally for similarity search.
- **PyPDF** — reads PDF files through LangChain's `PyPDFLoader`.
- **OpenAI-compatible API** — provides embedding and chat-completion models.
- **Tiktoken** — supports tokenization used by the installed LangChain/OpenAI ecosystem.
- **Python Standard Libraries** — `glob`, `json`, `os`, and `requests` support file discovery and configuration.

## RAG Flow

The notebook and ChromaDB run in your local Jupyter/Colab environment. LangChain coordinates the workflow and calls the configured OpenAI-compatible API for embeddings and chat completions.

### 1. Index PDF documents

```mermaid
flowchart LR
    subgraph LOCAL1["Your local environment"]
        ARCHIVE["PDF archive"] -->|"Extract PDFs"| FILES["PDF folder"]
        FILES -->|"PyPDFLoader reads files;<br/>split into chunks"| CHUNKS["Text chunks"]
        CHROMA1[("ChromaDB<br/>alphabet_db_name")]
    end
    subgraph API1["OpenAI-compatible API"]
        EMBED1["Embedding model"]
    end
    CHUNKS -->|"LangChain sends text"| EMBED1
    EMBED1 -->|"Embeddings returned"| CHROMA1
```

### 2. Ask a question

```mermaid
flowchart LR
    QUESTION["Your question"]
    subgraph LOCAL2["Your local environment"]
        LC["LangChain in notebook"]
        CHROMA2[("ChromaDB<br/>alphabet_db_name")]
        PROMPT["Prompt: question<br/>+ retrieved text"]
    end
    subgraph API2["OpenAI-compatible API"]
        EMBED2["Embedding model"]
        CHAT["Chat model<br/>gpt-4o-mini"]
    end
    ANSWER["Generated answer"]

    QUESTION --> LC
    LC -->|"Request query embedding"| EMBED2
    EMBED2 -->|"Query vector"| LC
    LC -->|"Similarity search (top 10)"| CHROMA2
    CHROMA2 -->|"Relevant chunks"| PROMPT
    QUESTION --> PROMPT
    PROMPT -->|"Chat completion request"| CHAT
    CHAT -->|"Response"| ANSWER
```

`config.json` supplies the API key and base URL used by the notebook's embedding and chat clients. PDF content, chunks, and the ChromaDB store are handled in the notebook's local runtime; embedding and answer-generation requests go to the configured API.

## Required Files and Configuration

Place the following files in the notebook working directory:

- `testRAG_PDFFolder_21_05.ipynb`
- `gravitationalwavefolder-20250404T114250Z-001.zip`
- `config.json`

Create `config.json` with your API credentials:

```json
{
  "API_KEY": "your-api-key",
  "OPENAI_API_BASE": "https://your-openai-compatible-api-endpoint/v1"
}
```

Do not commit `config.json` or expose API keys in notebooks or source control.

## Running the Notebook

1. Open `testRAG_PDFFolder_21_05.ipynb` in Jupyter or Colab.
2. Install the dependencies.
3. Ensure `config.json` is available in the working directory.
4. Run the notebook cells from top to bottom.
5. The notebook extracts the PDF archive into `gravitationalwavefolder/`.
6. All `*.pdf` files in that folder are indexed into the `alphabet_db_name` Chroma directory.
7. Review the retrieved context and generated answer in the final cells.

## How It Works

### PDF Loading

The notebook unzips the PDF archive and uses `glob` to find every PDF in `gravitationalwavefolder/`. `PyPDFLoader` reads each PDF and returns its pages as LangChain documents.

### Text Chunking

`RecursiveCharacterTextSplitter` divides the documents into chunks of 1,000 characters with 150 characters of overlap. Overlap helps preserve context across chunk boundaries.

### Embeddings and Storage

`OpenAIEmbeddings` converts each chunk into a vector, and `Chroma` stores those vectors locally in `alphabet_db_name`.

## ChromaDB Vector Database

The notebook uses **ChromaDB** as its local vector database. Install the required package with:

```bash
pip install chromadb
```

The database is configured in the notebook with:

```python
CHROMA_PATH = "alphabet_db_name"
db_chroma = Chroma.from_documents(
    chunks,
    embeddings,
    persist_directory=CHROMA_PATH,
)
```

ChromaDB persists the embedded PDF chunks and their metadata in the `alphabet_db_name` directory. On later runs, generated embeddings should be reused carefully because they depend on the selected embedding model.

### Retrieval

The example query is converted into an embedding and compared with the stored vectors. The notebook retrieves the 10 highest-ranked chunks using cosine similarity.

### Answer Generation

The retrieved text is inserted into a prompt template that:

- Answers only from the retrieved context.
- Requests a detailed answer.
- Avoids unsupported information.
- Uses `ChatOpenAI` with `gpt-4o-mini`.

## Example Output

The current example query is answered from the retrieved research text, with discussion of:

- Gravitational lensing and gravitational-wave propagation.
- Lensed electromagnetic counterparts.
- Speed-of-light and general-relativity tests.
- Cosmic acceleration and modified gravity.
- Lensing false positives.
- Magnification and redshift information.

Results can vary with the embedding provider, API model, PDF extraction, chunking, and retrieval ranking.

## Notes

- Run the notebook in the directory containing the PDF archive and `config.json`.
- Remove or regenerate the local Chroma directory if the source PDFs or embeddings change significantly.
- The notebook includes an initial single-PDF example in addition to the folder-based implementation.
- The RAG prompt is designed for grounded answers, but generated text should still be reviewed for accuracy.
