
from flask import Flask, render_template, request, jsonify, session
from src.helper import download_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

from src.prompt import system_prompt
from src.memory_handler import memory_manager
from src.confidence_scorer import get_validation_confidence

from agents.validator_agent import validate
from agents.advisor_agent import get_advice
from agents.summarizer_agent import summarize
from agents.orchestrator import build_agent_graph, run_agent

from metrics import get_metrics, log_request

import os
import uuid
import time

from pinecone import Pinecone


# --------------------------------------------------
# Flask application setup
# --------------------------------------------------

app = Flask(__name__)
app.secret_key = os.urandom(24)

load_dotenv()


# --------------------------------------------------
# Environment variables
# --------------------------------------------------

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
PINECONE_HOST = os.environ.get("PINECONE_HOST")

if not PINECONE_API_KEY:
    raise ValueError("Missing PINECONE_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY")

if not PINECONE_HOST:
    raise ValueError("Missing PINECONE_HOST")


# --------------------------------------------------
# Pinecone setup
# --------------------------------------------------

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)

embeddings = download_embeddings()

docsearch = PineconeVectorStore(
    index=index,
    embedding=embeddings
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 10}
)


# --------------------------------------------------
# LLM setup
# --------------------------------------------------

chatModel = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY
)


# --------------------------------------------------
# RAG chain setup
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

qa_chain = create_stuff_documents_chain(
    chatModel,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    qa_chain
)


# --------------------------------------------------
# LangGraph agent setup
# --------------------------------------------------

agent_graph = build_agent_graph(
    chat_model=chatModel,
    rag_chain=rag_chain,
    validator=validate,
    memory_manager=memory_manager,
    advisor=get_advice
)


# --------------------------------------------------
# Home route
# --------------------------------------------------

@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())

    return render_template("chat.html")


# --------------------------------------------------
# Main chat route
# --------------------------------------------------

@app.route("/get", methods=["POST"])
def chat():

    start_time = time.perf_counter()

    msg = request.form.get("msg", "").strip()

    if not msg:
        return jsonify({
            "error": "Message is required."
        }), 400

    session_id = session.get(
        "session_id",
        str(uuid.uuid4())
    )

    session["session_id"] = session_id

    # Retrieve conversation history
    chat_history = memory_manager.get_conversation_history(
        session_id
    )

    history_text = ""

    for message in chat_history[-6:]:

        role = (
            "User"
            if message.type == "human"
            else "Assistant"
        )

        history_text += f"{role}: {message.content}\n"

    # Execute LangGraph
    agent_result = run_agent(
        agent_graph=agent_graph,
        query=msg,
        session_id=session_id,
        chat_history=history_text
    )

    answer = agent_result.get("answer", "")

    # Save conversation
    memory = memory_manager.get_or_create_memory(
        session_id
    )

    memory.chat_memory.add_user_message(msg)
    memory.chat_memory.add_ai_message(answer)

    # Extract validation result
    validation_result = agent_result.get(
        "validation_result",
        {}
    )

    # Validation-based reliability indicator
    confidence_score, confidence_label = (
        get_validation_confidence(validation_result)
    )

    clean_answer = answer.strip()

    # Calculate latency
    latency = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    log_request(latency, "/get")

    return jsonify({
        "answer": clean_answer,
        "confidence": confidence_score,
        "confidence_label": confidence_label,
        "validation": validation_result,
        "status": agent_result.get(
            "status",
            "completed"
        ),
        "task_type": agent_result.get(
            "task_type"
        ),
        "latency_ms": latency
    })


# --------------------------------------------------
# Direct RAG route
# --------------------------------------------------

@app.route("/ask-doc", methods=["POST"])
def ask_doc():

    payload = request.get_json(silent=True) or {}

    query = payload.get("query", "").strip()

    if not query:
        return jsonify({
            "error": "Query is required."
        }), 400

    start_time = time.perf_counter()

    response = rag_chain.invoke({
        "input": query,
        "chat_history": ""
    })

    latency = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    log_request(latency, "/ask-doc")

    return jsonify({
        "answer": response.get("answer", ""),
        "latency_ms": latency
    })


# --------------------------------------------------
# Summarization route
# --------------------------------------------------

@app.route("/summarize", methods=["POST"])
def summarize_route():

    payload = request.get_json(silent=True) or {}

    input_text = payload.get("text", "").strip()

    if not input_text:
        return jsonify({
            "error": "Text is required."
        }), 400

    start_time = time.perf_counter()

    summary = summarize(
        chatModel,
        input_text
    )

    latency = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    log_request(latency, "/summarize")

    return jsonify({
        "summary": summary,
        "latency_ms": latency
    })


# --------------------------------------------------
# Evidence validation route
# --------------------------------------------------

@app.route("/validate", methods=["POST"])
def validate_route():

    payload = request.get_json(silent=True) or {}

    answer = payload.get("answer")
    context = payload.get("context")

    if not answer or not context:
        return jsonify({
            "error": "Both answer and context are required."
        }), 400

    start_time = time.perf_counter()

    validation_result = validate(
        answer=answer,
        context=context,
        llm=chatModel
    )

    latency = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    log_request(latency, "/validate")

    return jsonify({
        **validation_result,
        "latency_ms": latency
    })


# --------------------------------------------------
# Medical advice route
# --------------------------------------------------

@app.route("/advice", methods=["POST"])
def advice():

    payload = request.get_json(silent=True) or {}

    symptoms = payload.get("symptoms", "").strip()

    if not symptoms:
        return jsonify({
            "error": "Symptoms or question are required."
        }), 400

    start_time = time.perf_counter()

    # Retrieve medical evidence
    context = retriever.invoke(symptoms)

    if not context:
        return jsonify({
            "error": "Insufficient medical evidence available.",
            "status": "review_required"
        }), 200

    # Generate evidence-grounded advice
    advice_answer = get_advice(
        chatModel,
        symptoms,
        context
    )

    # Validate generated advice
    validation_result = validate(
        answer=advice_answer,
        context=context,
        llm=chatModel
    )

    # Determine validation status
    status = (
        "completed"
        if validation_result.get("is_valid", False)
        else "review_required"
    )

    # Validation-based reliability indicator
    confidence_score, confidence_label = (
        get_validation_confidence(validation_result)
    )

    latency = round(
        (time.perf_counter() - start_time) * 1000,
        2
    )

    log_request(latency, "/advice")

    return jsonify({
        "advice": advice_answer,
        "confidence": confidence_score,
        "confidence_label": confidence_label,
        "validation": validation_result,
        "status": status,
        "latency_ms": latency
    })


# --------------------------------------------------
# Metrics route
# --------------------------------------------------

@app.route("/metrics", methods=["GET"])
def metrics():

    return jsonify(get_metrics())


# --------------------------------------------------
# Health check route
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok"
    })


# --------------------------------------------------
# Clear conversation route
# --------------------------------------------------

@app.route("/clear", methods=["POST"])
def clear_chat():

    session_id = session.get("session_id")

    if session_id:
        memory_manager.clear_session(session_id)

    return jsonify({
        "status": "cleared"
    })


# --------------------------------------------------
# Run application
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8080))
    )
