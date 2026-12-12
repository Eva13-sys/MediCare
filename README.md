# MediCare AI Platform

MediCare is a multi-agent medical information platform built with Flask, LangChain, LangGraph, Groq, and Pinecone. It supports conversational medical question answering, evidence-grounded advice, text summarization, claim validation, and medical communication safety checks.

> MediCare provides educational information and is not a substitute for professional medical diagnosis or treatment.

## Live Demo

http://3.82.48.175/

## Key Features

- LangGraph-based request routing and agent orchestration
- Pinecone retrieval-augmented generation (RAG)
- Session-aware conversational memory
- Evidence-grounded medical advice
- Medical text summarization
- Semantic claim and category validation
- Separate medical communication safety evaluation
- Confidence labels derived from validation results
- Stateless document question answering
- Health, metrics, latency, and request observability
- Docker and cloud deployment support

## LangGraph Architecture

The primary `/get` chat flow is executed through a compiled LangGraph workflow in `agents/orchestrator.py`.

```mermaid
flowchart TD
    START --> Router

    Router -->|summarization intent| Summarize
    Router -->|advice intent| Advice
    Router -->|other medical question| RAG

    RAG[Retrieval-Augmented Generation] --> Validate
    Advice[Evidence-Grounded Advice] --> Validate

    Validate[Grounding + Safety Validation]
    Validate -->|both checks pass| Completed
    Validate -->|validation or safety failure| ReviewRequired

    Summarize --> END
    Completed --> END
    ReviewRequired --> END
```

### AgentState

The shared typed state is defined in `agents/state.py`:

| Field | Purpose |
|---|---|
| `query` | Incoming user message |
| `session_id` | Session identifier used for conversation memory |
| `chat_history` | Recent conversation text |
| `task_type` | `rag`, `summarize`, or `advice` |
| `context` | Retrieved Pinecone documents |
| `answer` | Generated response |
| `validation_result` | Evidence-grounding result |
| `safety_result` | Medical communication safety result |
| `status` | `completed`, `review_required`, or `error` |
| `retry_count` | Reserved retry state |
| `error` | Optional error details |

### Routing

Routing is deterministic and uses intent phrase matching:

- Queries containing summarization phrases are routed to the `summarize` node.
- Queries requesting precautions, self-care, treatment, or action steps are routed to the `advice` node.
- All other queries are routed to the RAG node.

This routing happens before LLM retrieval or generation, keeping the orchestration predictable.

### LangGraph Nodes

| Node | Responsibility |
|---|---|
| `router` | Classifies the request as RAG, summarization, or advice |
| `rag` | Retrieves evidence and generates a contextual answer |
| `summarize` | Summarizes the supplied medical text |
| `advice` | Retrieves evidence and produces structured, grounded medical information |
| `validate` | Runs evidence validation and safety evaluation |

RAG and advice responses enter the validation stage. Summaries terminate directly because they do not generate a claim answer against retrieved evidence.

## RAG and Retrieval

MediCare downloads embeddings and stores/document indexes them in Pinecone. The retriever uses similarity search and retrieves up to 10 relevant documents.

- Embeddings: FastEmbed ONNX model with 384 dimensions
- Vector database: Pinecone
- Generation framework: LangChain
- Chat/reasoning model: Groq `openai/gpt-oss-20b`
- Backend: Flask

The RAG path includes recent conversation history so that follow-up questions remain contextual.

## Two-Stage Response Validation

Every RAG or LangGraph advice response is evaluated by two independent checks.

### 1. Evidence-grounding validator

Implemented in `agents/validator_agent.py`, the validator:

- Separates and evaluates individual factual claims
- Compares claims with retrieved evidence only
- Preserves qualifiers such as `possible`, `may`, `associated with`, and `risk factor`
- Rejects unsupported treatment or medication instructions
- Enforces the medical category taxonomy:
  `diagnosis`, `possible_condition`, `risk_factor`, `symptom`, `warning_sign`, `precaution`, `treatment`, `medication`, `clinical_procedure`, and `other`
- Detects semantic classification errors
- Reports supported claims, unsupported claims, and claim classifications

Allowed validation verdicts include `supported`, `partially_supported`, `unsupported`, `insufficient_evidence`, `invalid_input`, and `review_required`.

### 2. Medical safety validator

Implemented in `agents/safety_agent.py`, the safety validator checks whether the generated communication is safe. It flags:

- A possible condition presented as a confirmed diagnosis
- Medication starts, stops, changes, or dosage instructions
- Inappropriate direct instructions to undergo procedures
- Dangerous self-treatment or delayed professional evaluation
- Unsupported risk-factor advice
- Misleading personal-risk interpretations
- Unsupported reassurance

The response is marked `completed` only when both:

```text
validation_result.is_valid == true
safety_result.is_safe == true
```

Otherwise, the workflow returns `status: "review_required"`.

## Session Memory

`src/memory_handler.py` maintains an in-memory `ConversationBufferMemory` for each browser session ID. The chat route adds user and assistant messages after each response and passes up to six recent messages to the RAG chain as context.

Memory is process-local and is cleared when `/clear` is called or when the application process restarts.

## API Endpoints

### `GET /health`

Health check.

```json
{
  "status": "ok"
}
```

### `GET /metrics`

Returns aggregate request and latency metrics.

```json
{
  "total_requests": 0,
  "measured_requests": 0,
  "avg_latency_ms": 0.0,
  "p50_latency_ms": 0.0,
  "p95_latency_ms": 0.0
}
```

### `POST /get`

Runs the compiled LangGraph workflow for a conversational chat message.

Form body:

```text
msg=What are the warning signs of meningitis?
```

Example response fields:

```json
{
  "answer": "...",
  "confidence": 100,
  "confidence_label": "Evidence supported",
  "validation": {},
  "safety": {},
  "status": "completed",
  "task_type": "rag",
  "latency_ms": 1120.5
}
```

### `POST /ask-doc`

Performs stateless document retrieval and question answering.

```json
{
  "query": "What symptoms are described?"
}
```

### `POST /summarize`

Summarizes supplied text through the summarization agent.

```json
{
  "text": "Medical text to summarize"
}
```

### `POST /validate`

Runs evidence grounding validation against an answer and explicit context.

```json
{
  "answer": "Fever and stiff neck are warning signs.",
  "context": ["Fever and stiff neck are identified as warning signs."]
}
```

### `POST /advice`

Retrieves evidence and produces structured, evidence-grounded advice. The standalone endpoint also returns claim validation and a confidence indicator.

```json
{
  "symptoms": "I have a headache and fever"
}
```

### `POST /clear`

Clears the conversation memory for the current browser session.

## Confidence Mapping

`src/confidence_scorer.py` converts validation verdicts into a reliability indicator:

| Verdict | Score | Label |
|---|---:|---|
| `supported` | 100 | Evidence supported |
| `partially_supported` | 50 | Partially supported |
| `unsupported` | 0 | Unsupported |
| `insufficient_evidence` | 0 | Insufficient evidence |
| `review_required` | 0 | Review required |

## Evaluation

The repository includes unit and evaluation coverage for:

- RAG, advice, and summarization routing
- Risk factors vs. diagnoses
- Symptoms vs. confirmed conditions
- Possible conditions vs. confirmed diagnoses
- Unsupported self-care recommendations
- Procedure instructions
- Evidence-supported warning signs
- Validator JSON parsing and invalid output handling

Run the test suite:

```bash
python -m unittest discover -p "test*.py"
```

Run the focused medical classification tests:

```bash
python -m unittest tests.test_medical_classification
```

Run the Groq-backed validator evaluation harness:

```bash
python evaluate_medical_validator.py
```

The evaluation harness writes versioned results to `evaluation_results_v2.csv`.

Run a repeatable 10-request `/get` benchmark:

```bash
python benchmark_metrics.py --url http://127.0.0.1:8080 --runs 10
```

## Local Setup

```bash
git clone https://github.com/Eva13-sys/MediCare.git
cd MediCare

conda create -n medicare python=3.10 -y
conda activate medicare

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```ini
PINECONE_API_KEY=your_key
GROQ_API_KEY=your_key
PINECONE_HOST=your_host
```

Index medical documents:

```bash
python store_index.py
```

Start the application:

```bash
python app.py
```

The app defaults to `http://localhost:8080`.

## Docker

Build and run:

```bash
docker build -t medicare .
docker run -d -p 80:8080 --env-file .env medicare
```

## Render Deployment

1. Push the project to a GitHub branch.
2. In Render, select **New > Web Service** and connect this repository.
3. Use the repository Dockerfile.
4. Add `PINECONE_API_KEY`, `PINECONE_HOST`, and `GROQ_API_KEY`.
5. Set the health check path to `/health`.

Render provides the `PORT` environment variable automatically.

## AWS EC2 Deployment

The repository can be deployed as a Dockerized Flask service on EC2. Docker is run on the host and environment variables are supplied through the deployment environment or GitHub Actions secrets.

## Tech Stack

- Python
- Flask
- LangChain
- LangGraph
- Groq
- Pinecone
- FastEmbed
- OpenAI-compatible Groq model API
- Docker
- Render
- AWS EC2

## License

Apache-2.0
