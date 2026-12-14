# MediCare AI

MediCare is a Flask application for medical information retrieval and summarization. It uses LangGraph to route requests, Pinecone for document retrieval, and Groq for language-model responses.

> MediCare provides educational information only. It is not a substitute for professional medical advice, diagnosis, or treatment.

## Live Demo

[medicare-xfig.onrender.com](https://medicare-xfig.onrender.com/)

## Features

- Conversational, retrieval-grounded medical Q&A
- Evidence-grounded advice and text summarization
- Claim grounding and medical-safety checks
- Session memory, health checks, and request metrics
- JSON API and Docker deployment

## How chat works

The `/get` endpoint routes requests by intent:

```text
Request → Router → RAG | Advice | Summarize
                         RAG and Advice → Grounding + Safety Checks
```

RAG and advice responses are checked against retrieved evidence and evaluated for medical communication safety. Responses that do not pass both checks are marked `review_required`. Summaries are returned without those checks.

## Stack

- Python 3.10, Flask, LangChain, LangGraph
- Groq model: `openai/gpt-oss-20b`
- Pinecone vector database
- FastEmbed ONNX embeddings (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions)
- Docker and Render

## Run locally

```bash
git clone https://github.com/Eva13-sys/MediCare.git
cd MediCare

conda create -n medicare python=3.10 -y
conda activate medicare
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```ini
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_HOST=your_pinecone_index_host
```

Start the app:

```bash
python app.py
```

Open `http://localhost:8080`. The app uses the `PORT` environment variable when provided.

### Index documents

Place PDF files in `data/`, then run:

```bash
python store_index.py
```

**Warning:** indexing clears existing vectors from the configured Pinecone index before uploading the PDFs.

## API

| Method | Endpoint | Input |
|---|---|---|
| `GET` | `/health` | — |
| `GET` | `/metrics` | — |
| `POST` | `/get` | Form field `msg` |
| `POST` | `/ask-doc` | JSON: `{"query":"..."}` |
| `POST` | `/summarize` | JSON: `{"text":"..."}` |
| `POST` | `/validate` | JSON: `{"answer":"...","context":[...]}` |
| `POST` | `/advice` | JSON: `{"symptoms":"..."}` |
| `POST` | `/clear` | — |

`/get` returns the answer, confidence, validation and safety results, workflow status, task type, and latency. `/clear` clears memory for the current browser session.

## Tests

```bash
python -m unittest discover -s tests -p "test*.py"
```

## Docker

```bash
docker build -t medicare .
docker run --rm -p 8080:8080 --env-file .env medicare
```

## Deploy on Render

1. Connect the GitHub repository and create a **Web Service** using its Dockerfile.
2. Set `GROQ_API_KEY`, `PINECONE_API_KEY`, and `PINECONE_HOST` in the service's environment settings.
3. Set the health check path to `/health` and deploy.

Render provides the `PORT` environment variable. Free services may sleep when idle and have limited memory. Never commit `.env` or expose API keys.

## License

Apache-2.0
