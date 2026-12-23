# Retrieval-Augmented Generation (RAG): Theory, Working, Failures and Code

## Contents

## 1. Introduction

A **Large Language Model (LLM)** is a model trained on a large amount of text to understand and write language.

**Retrieval-Augmented Generation (RAG)** is a method where relevant information is first searched from a set of documents and then given to the LLM to write the answer.

In simple words, RAG is like an **open-book exam**: the model looks up the right page before answering.

## 2. Why RAG is Needed

An LLM on its own has these problems:

| Problem | How RAG helps |
|---|---|
| Its knowledge stops at a training date | It can read newer documents |
| It does not know private company data | It can search that data |
| It may make up facts | It answers from retrieved text, which reduces this |
| Its answers are hard to verify | It can show the source |

RAG reduces these problems but does not remove them completely.

## 3. How RAG Works

### System architecture

```mermaid
flowchart TB
    subgraph IDX["Indexing pipeline (prepare data)"]
        D["Documents: PDF, Word, web"] --> X["Text extraction"] --> C["Chunking"] --> E1["Embedding model"]
    end
    E1 --> DB[("Vector database")]
    subgraph QRY["Query pipeline (answer questions)"]
        U["User"] --> APP["Application / API"] --> E2["Embedding model"] --> RET["Retriever"] --> RR["Reranker (optional)"] --> PB["Prompt builder"] --> LLM["LLM"]
    end
    DB --> RET
    LLM --> OUT["Answer with source"] --> U
```

The indexing pipeline prepares the data. The query pipeline runs for every question. Both must use the same embedding model.

RAG has two stages.

### Stage 1: Indexing (preparing the data)

This is done before users ask questions, and repeated when documents change.

```mermaid
flowchart LR
    A["Documents"] --> B["Extract text"] --> C["Split into chunks"] --> D["Create embeddings"] --> E[("Vector database")]
```

### Stage 2: Answering (for each question)

```mermaid
flowchart LR
    Q["Question"] --> R["Embed question"] --> S["Search database"] --> T["Top chunks"] --> P["Build prompt"] --> L["LLM"] --> A["Answer"]
```

**Example**

| Step | What happens |
|---|---|
| Question | "How many days can I work from home?" |
| Retrieval | Finds the work from home policy |
| Prompt | The policy text and the question are combined |
| Answer | "You can work from home 2 days a week." |

## 4. Main Components

### 4.1 Document loader
Reads files such as PDFs, web pages and Word documents, and extracts the text.

### 4.2 Chunking
Splits long documents into smaller pieces.

| Method | Meaning |
|---|---|
| Fixed size | Cut after a set number of words or tokens |
| Overlapping | Neighbouring chunks share some text |
| Structure based | Cut at headings or paragraphs |
| Semantic | Cut where the topic changes |

Very small chunks lose context. Very large chunks add unrelated text and cost more.

### 4.3 Embeddings
An embedding is a list of numbers that represents the meaning of text. Texts with similar meaning have similar numbers, so "holiday" can match "leave".

### 4.4 Vector database
Stores embeddings and finds the closest ones quickly. Examples include FAISS (a search library), Chroma, Pinecone, Weaviate and pgvector (a PostgreSQL extension).

Closeness is often measured with **cosine similarity**:

$$\text{similarity}(A, B) = \frac{A \cdot B}{\lVert A \rVert \, \lVert B \rVert}$$

A higher value means the two vectors point in a more similar direction.

### 4.5 Retriever

| Search type | How it works | Good for |
|---|---|---|
| Keyword (such as BM25) | Matches words | Names, codes, IDs |
| Vector | Matches meaning | Questions worded differently |
| Hybrid | Combines both | Most mixed collections |

A **reranker** can then reorder the results so the most useful chunks come first.

### 4.6 Generator (LLM)
Receives the question and the retrieved chunks, then writes the answer. A typical instruction is:

```text
Answer only from the context below and name the source.
If the answer is not there, say "I don't know".
```

## 5. Types of RAG

| Type | Description |
|---|---|
| Naive RAG | Basic retrieve and answer |
| Advanced RAG | Adds query rewriting, hybrid search or reranking |
| Modular RAG | Parts can be swapped or rearranged |
| Graph RAG | Uses a graph of entities and their relationships |
| Agentic RAG | The model decides what to search and may search several times |

## 6. RAG Compared with Other Methods

| Method | What it does | Best for |
|---|---|---|
| Prompting | Gives instructions to the model | Simple tasks |
| RAG | Gives relevant documents at question time | Large or changing knowledge |
| Fine-tuning | Trains the model further | A particular style, format or task |
| Long context | Sends whole documents to the model | A small set of documents |

These methods can be combined.

## 7. Common Failures

### 7.1 Data and retrieval

| Failure | What happens | Fix |
|---|---|---|
| Bad parsing | Tables or scans are read wrongly | Use better parsers and OCR |
| Bad chunking | An answer is split into pieces | Split by headings and overlap chunks |
| Old data | Outdated files are used | Update the index and remove old files |
| Missed text | The right text is not found | Use hybrid search |
| Wrong text | Similar but incorrect text is found | Use filters and reranking |

### 7.2 LLM

| Failure | What happens | Fix |
|---|---|---|
| Hallucination | The model makes up facts | Allow it to say "I don't know" |
| Ignores context | It answers from training knowledge | Instruct it to use only the given text |
| Misreading | Numbers or dates are wrong | Test these cases |
| Incomplete answer | Important points are missed | Check the retrieved text and prompt |
| Lost in the middle | Details in the middle of long text are overlooked | Send fewer, better ordered chunks |
| Wrong citation | The source does not support the claim | Verify citations |

## 8. Evaluation

Test retrieval and generation separately.

| Measure | Question it answers |
|---|---|
| Context precision | How much of the retrieved text is relevant? |
| Context recall | Was all the needed text retrieved? |
| Faithfulness | Is the answer supported by the retrieved text? |
| Answer relevance | Does the answer address the question? |
| Correctness | Does it match the expected answer? |

**Steps:** prepare real questions with correct answers, run them, check the results, and repeat after every change.

## 9. Deployment

| Issue | What happens | Fix |
|---|---|---|
| Slow replies | Users wait too long | Cache answers and stream responses |
| High cost | Too much text is sent | Send fewer chunks |
| Rate limits and timeouts | Requests fail | Add timeouts and retries |
| Embedding mismatch | Search returns poor results | Use the same embedding model for documents and questions |
| Data leak | Users see restricted content | Check permissions during retrieval |
| Prompt injection | Hidden text in a document changes behaviour | Treat documents as untrusted and limit model actions |

## 10. Code Demo

The file [`rag_demo.py`](rag_demo.py) shows the RAG steps in Python. The full code is also included below.

| Function | Purpose |
|---|---|
| `chunk()` | Splits documents |
| `embed()` | Turns text into word counts |
| `similarity()` | Calculates cosine similarity |
| `retrieve()` | Finds the best chunks |
| `build_prompt()` | Combines chunks and question |
| `ask_llm()` | Sends the prompt to the LLM |

For simplicity, the demo counts words instead of using a real embedding model or vector database.

```bash
ollama pull llama3.2
python rag_demo.py
```

The answers come from **llama3.2**, run locally with [Ollama](https://ollama.com).

**Retrieval results:**

| Question | Retrieved |
|---|---|
| What is the leave policy for 2026? | 2026 policy (0.70) and 2024 policy (0.52) |
| How many days can I work from home? | Work from home policy (0.85) |
| What is the travel budget? | Nothing, so it replies "I don't know" |

The first result shows how outdated documents can reach the LLM.

### Full code

```python
"""
Simple RAG (Retrieval-Augmented Generation) demo.

Flow:  Documents -> Chunk -> Embed -> Retrieve -> Prompt -> LLM

Run:
    python rag_demo.py

For LLM answers (runs on your computer, no API key):
    install Ollama from https://ollama.com
    ollama pull llama3.2
"""

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/chat"
CHUNK_SIZE = 40      # words per chunk
TOP_K = 2            # maximum chunks to retrieve
MIN_SCORE = 0.2      # ignore weak matches

SYSTEM_PROMPT = (
    "Answer only from the context and name the source. "
    "If the answer is not there, say 'I don't know'."
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "of", "for", "to", "in",
    "what", "how", "many", "do", "i", "can", "get", "per",
}

DOCUMENTS = {
    "leave_2026.txt": "Leave policy 2026. Employees get 18 days of paid leave per year.",
    "leave_2024.txt": "Leave policy 2024. Employees get 15 days of paid leave per year.",
    "wfh.txt": "Work from home policy. Employees can work from home 2 days a week.",
}

QUESTIONS = [
    "What is the leave policy for 2026?",
    "How many days can I work from home?",
    "What is the travel budget?",
]


# ---------------------------------------------------------------------------
# 1. Chunking: split documents into small pieces
# ---------------------------------------------------------------------------
def chunk(documents):
    chunks = []
    for source, text in documents.items():
        words = text.split()
        for start in range(0, len(words), CHUNK_SIZE):
            piece = " ".join(words[start:start + CHUNK_SIZE])
            chunks.append({"source": source, "text": piece})
    return chunks


# ---------------------------------------------------------------------------
# 2. Embedding: turn text into numbers
#    (word counts here; real systems use an embedding model)
# ---------------------------------------------------------------------------
def embed(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return Counter(word for word in words if word not in STOPWORDS)


def similarity(a, b):
    """Cosine similarity between two word-count vectors."""
    dot = sum(a[word] * b[word] for word in a)
    size_a = math.sqrt(sum(v * v for v in a.values()))
    size_b = math.sqrt(sum(v * v for v in b.values()))
    if not size_a or not size_b:
        return 0.0
    return dot / (size_a * size_b)


# ---------------------------------------------------------------------------
# 3. Retrieval: find the best matching chunks
# ---------------------------------------------------------------------------
def retrieve(question, index):
    query = embed(question)
    scored = [(similarity(query, vector), item) for item, vector in index]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [(score, item) for score, item in scored[:TOP_K] if score >= MIN_SCORE]


# ---------------------------------------------------------------------------
# 4. Prompt: combine retrieved text with the question
# ---------------------------------------------------------------------------
def build_prompt(question, results):
    context = "\n".join(f"[{item['source']}] {item['text']}" for _, item in results)
    return f"Context:\n{context}\n\nQuestion: {question}"


# ---------------------------------------------------------------------------
# 5. Generation: the LLM writes the answer
# ---------------------------------------------------------------------------
def ask_llm(prompt):
    body = {
        "model": MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            return json.load(reply)["message"]["content"]
    except urllib.error.HTTPError as error:
        return f"(Ollama error {error.code}: {error.read().decode()})"
    except urllib.error.URLError as error:
        return f"(Could not reach Ollama. Is it running? {error.reason})"


# ---------------------------------------------------------------------------
# Run the pipeline
# ---------------------------------------------------------------------------
def main():
    index = [(item, embed(item["text"])) for item in chunk(DOCUMENTS)]

    for question in QUESTIONS:
        print(f"\nQUESTION: {question}")
        results = retrieve(question, index)

        if not results:
            print("ANSWER: I don't know. Nothing relevant was found.")
            continue

        for score, item in results:
            print(f"  Found: {item['source']} (score {score:.2f})")

        print(f"ANSWER: {ask_llm(build_prompt(question, results))}")


if __name__ == "__main__":
    main()
```

In this demo, a Python list is the database, word counts are the embeddings, and there is no reranker.

## 11. Applications

- Customer support chatbots
- Company knowledge assistants
- Study and research helpers
- Legal and policy search
- Healthcare reference tools, with expert review

## 12. Advantages and Limitations

| Advantages | Limitations |
|---|---|
| Uses up-to-date information | Depends on document quality |
| No model retraining needed to add knowledge | Adds search time and setup work |
| Can show sources | Can still give wrong answers |
| Works with private data | Needs careful access control |

## 13. Conclusion

RAG connects an LLM to external documents, which helps it give more current and verifiable answers. Its quality depends on the data, the retrieval, the model and the deployment, so each part should be tested.
