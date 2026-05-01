# Humanized Research Paper Generator
This agentic + RAG application generates research papers with a humanized tone, in order to reduce AI detection scores. You only need to provide a set of documents and a research topic, and the agent will plan the paper, retrieve relevant context from your documents, draft the paper, and rewrite it in a more natural, human-like style.

## Features

* **Document uploading**: ingest your own knowledge base from local files. Supported formats are PDF, DOC, DOCX, and TXT.
* **Automatic research planning**: given a topic, the agent generates a list of focused queries that drive retrieval from the vector database.
* **Paper generation**: produces a formal academic draft (abstract, introduction, literature review, methodology, results, discussion, conclusion, references) grounded on the retrieved context.
* **Humanized writing style**: rewrites the draft in a more natural tone to reduce typical AI patterns and lower AI-detector scores.
* **Side-by-side output**: the Gradio UI shows both the AI-style draft and the humanized version so you can compare them.

![alt text](assets/demo.png)

## Project layout

```
humanized-research-paper-generator/
├── pyproject.toml          # uv-managed project + dependencies
├── .env.example            # template for required environment variables
├── src/humanized_research_paper_generator/
│   ├── config.py           # LLM + env configuration (Groq)
│   ├── embeddings.py       # HuggingFace embeddings (cached)
│   ├── loaders.py          # PDF / TXT / DOC / DOCX document loaders
│   ├── vector_db.py        # Chroma vector DB + retriever helpers
│   ├── planner.py          # Research-plan generator (JSON queries)
│   ├── writer.py           # Paper drafter + end-to-end orchestration
│   ├── humanizer.py        # AI-to-human style rewriter
│   ├── ui.py               # Gradio interface
│   └── __main__.py         # `python -m humanized_research_paper_generator` entry point
```

## Requirements

* Python 3.11+
* [uv](https://docs.astral.sh/uv/) for dependency management
* A Groq API key
* First run will download the `BAAI/bge-m3` embedding model from Hugging Face (a few hundred MB)

## Setup

```bash
# 1. Install dependencies into a uv-managed virtualenv
uv sync

# 2. Configure secrets
cp .env.example .env
# then edit .env and set GROQ_API_KEY
```

## Usage

Launch the Gradio UI:

```bash
uv run humanized-research-paper-generator
```

or equivalently:

```bash
uv run python -m humanized_research_paper_generator
```

Gradio will print a local URL. Open it, then:

1. Upload one or more PDF / DOC / DOCX / TXT files and click **Upload documents**. Wait for the status box to confirm the vector database has been initialized.
2. Type a research topic (e.g. "Flutter performance for multiplatform apps") and click **Create paper**.
3. Inspect the **AI-written style paper** and **Humanized paper** tabs once generation finishes.

### Configuration

Environment variables (read from `.env`):

| Variable                 | Default                    | Description                                                       |
|--------------------------|----------------------------|-------------------------------------------------------------------|
| `GROQ_API_KEY`           | *(required)*               | API key for Groq                                                  |
| `LLM_MODEL_NAME`         | `llama-3.3-70b-versatile`  | Any chat model supported by Groq                                  |
| `LLM_TEMPERATURE`        | `0.1`                      | Sampling temperature for planning + drafting                      |
| `HUMANIZER_TEMPERATURE`  | `0.9`                      | Sampling temperature for the humanization pass                    |
| `EMBEDDING_MODEL_NAME`   | `BAAI/bge-m3`              | Sentence-transformers model for document embeddings               |
| `CHROMA_PERSIST_PATH`    | `./chroma_db`              | Local path where the Chroma collection is persisted               |
| `CHROMA_COLLECTION_NAME` | `research_papers`          | Chroma collection name                                            |
| `CHUNK_SIZE`             | `512`                      | Recursive splitter chunk size                                     |
| `CHUNK_OVERLAP`          | `50`                       | Recursive splitter chunk overlap                                  |
| `RETRIEVER_TOP_K`        | `2`                        | Number of chunks retrieved per planner query                      |

## Implementation details

### Pipeline design
The application follows a linear pipeline that combines a RAG system for information retrieval with a language model for paper drafting and a second pass for humanization. The pipeline consists of the following stages:

![alt text](assets/pipeline-design.png)

1. **Document ingestion** (`loaders.py` + `vector_db.py`): user-uploaded files are loaded into LangChain `Document`s, split with a `RecursiveCharacterTextSplitter`, embedded with `BAAI/bge-m3`, and persisted into a Chroma vector store.
2. **Research planning** (`planner.py`): the topic is sent to the LLM with a planner prompt that returns a JSON list of 5 focused retrieval queries.
3. **Context retrieval** (`vector_db.seek_information_in_documents`): each planner query is run against the Chroma retriever (`k = 2` by default) to assemble a single combined context string.
4. **Paper drafting** (`writer.py`): the combined context and topic are passed to the LLM with an academic-writing prompt that produces a formal draft following the abstract → references structure.
5. **Humanization** (`humanizer.py`): the draft is rewritten by a second LLM call with a higher temperature and a prompt explicitly trained to break common AI patterns and vary sentence structure.
6. **Presentation** (`ui.py`): both the formal draft and the humanized version are displayed side-by-side in the Gradio UI.

### Tech stack

* **Python 3.11+**: the primary programming language used for developing the application.
* **uv**: project and dependency manager.
* **LangChain**: orchestrates prompts, chains, retrievers, and document loaders.
* **Groq + LangChain Groq**: serves the chat model used for planning, drafting, and humanizing.
* **Chroma + langchain-chroma**: persistent local vector database for the RAG layer.
* **HuggingFace Sentence Transformers (`BAAI/bge-m3`)**: produces the document embeddings.
* **PyPDF / docx2txt / Unstructured**: parse PDF, DOCX, and DOC files into LangChain `Document`s.
* **Gradio**: interactive front-end for uploading files and triggering paper generation.
