
# AI Engineering Projects

A collection of modular Python scripts exploring Retrieval-Augmented Generation (RAG), semantic embeddings, zero-shot sentiment classification, and conversational LLM state/token management using Groq's OpenAI-compatible API and HuggingFace/SentenceTransformers models.

## Repository Structure

```text
AI_Engineering_Projects-main/
├── chat_bot.py           # Streaming CLI assistant (neon_bot) with token gating, cost tracking & history summarization
├── embedding.py          # Sentence embedding & cosine similarity / semantic search utilities
├── physics_concepts.pdf  # Physics reference document ingested by the RAG pipeline
├── rag.py                # Physics-grounded RAG CLI using ChromaDB, HuggingFace embeddings & Groq
├── sentiment_analysis.py # Zero-shot sentiment classifier using DistilBERT MNLI
├── Pipfile               # Pipenv package specifications
├── Pipfile.lock          # Locked dependency versions
└── README.md
```

## Modules Overview

### 1. `rag.py` — Physics Concepts RAG Assistant
- **Ingestion & Chunking:** Loads `physics_concepts.pdf` page-by-page via `pypdf` and splits text with `RecursiveCharacterTextSplitter.from_tiktoken_encoder` (`chunk_size=110`, `chunk_overlap=10`).
- **Vector Store:** Embeds chunks using `sentence-transformers/all-MiniLM-L6-v2` (`normalize_embeddings=True`) and persists them in `./chroma` under the `physics_data` collection with cosine space (`hnsw:space: cosine`), assigning deterministic MD5 chunk IDs.
- **Grounded Generation:** Retrieves top-`k` (`k=3`) chunks with similarity scores and queries `openai/gpt-oss-20b` (`temperature=0.5`) via Groq with strict rules to answer only from retrieved sources, cite `[Source N]`, avoid speculation, and abstain when context is insufficient.

### 2. `chat_bot.py` — Streaming Conversational Agent (`neon_bot`)
- **Streaming & Pacing:** Streams responses from `openai/gpt-oss-20b` (`temperature=0.7`) through Groq's API with character/chunk pacing (`time.sleep(0.05)`).
- **Token & Budget Controls:** Uses `AutoTokenizer` (`meta-llama/Llama-3.1-8B`) to cap user input at `10` tokens per turn and tracks cumulative `input_tokens`, `output_tokens`, and `total_tokens` against a `10,000`-token session cap.
- **Memory Management:** Includes `trim_messeages()` and triggers `summarize_messages()` every 5th iteration (`self.iteration % 5 == 0`) to condense early turns into a system summary.
- **Session Report:** Prints message history, total consumed tokens, and an estimated cost calculation in `report()`.

### 3. `sentiment_analysis.py` — Zero-Shot Sentiment Analyzer
- **Classifier:** Wraps HuggingFace's `pipeline('zero-shot-classification', model='typeform/distilbert-base-uncased-mnli')` inside an `Analyzer` class to score input text against `['positive', 'negative', 'neutral']` in an interactive CLI loop.
- **Few-Shot Prompt Reference:** Defines example `positive`, `negative`, and `neutral` dialogue turns in `Analyzer.messages`.

### 4. `embedding.py` — Embeddings & Semantic Similarity
- **Model:** Uses `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` to encode queries and sentences.
- **Similarity & Search:** Provides `find_closest(query, sentences)` using pairwise `util.cos_sim` and runs `util.semantic_search(query_embedding, embeddings, top_k=2)` in `main()`.

## Setup & Installation

1. **Enter the project directory**
   ```bash
   cd AI_Engineering_Projects-main
   ```

2. **Install dependencies with Pipenv**
   ```bash
   pipenv install
   pipenv shell
   ```
   *(Alternatively, install the required packages directly into your Python environment with `pip install`.)*

3. **Configure environment variables**
   Create a `.env` file in the project directory:
   ```env
   GROQ_APIT_KEY=your_groq_api_key_here
   ```
   *(Note: `rag.py` and `chat_bot.py` currently read `os.getenv('GROQ_APIT_KEY')`—make sure your `.env` key name matches what your scripts expect.)*

## Usage

Run any script from the project root (type `q` to exit interactive loops where supported):

```bash
python3 rag.py
python3 chat_bot.py
python3 sentiment_analysis.py
python3 embedding.py
```

## Notes & Recommended Improvements

- **`.gitignore`:** Exclude `.env`, `chroma/`, and `__pycache__/` before pushing changes to Git.
- **Known Code Quirks:** `trim_messeages()` in `chat_bot.py` is defined as a helper method but not currently called inside `chat()` or `bot()`, and `sentiment_analysis.py` initializes `self.messages` without passing them to the zero-shot pipeline.
````[cite: 26]

Would you like to refine any specific section—such as adding sample CLI output, tightening the setup instructions, or updating the repo layout if you reorganize the scripts?
