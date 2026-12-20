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
