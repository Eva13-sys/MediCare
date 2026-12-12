
import json
import re

from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from agents.summarizer_agent import summarize


ALLOWED_TASKS = {"rag", "summarize", "advice"}


def build_agent_graph(
    chat_model,
    rag_chain,
    validator,
    memory_manager,
    advisor
):

    def route_request(state: AgentState):
        """Classify requests conservatively."""

        prompt = f"""
Classify the user's request into exactly one category.

Categories:

- summarize:
  The user explicitly asks to summarize, shorten,
  condense, or provide a summary of supplied text.

- advice:
  The user explicitly asks for recommendations,
  precautions, self-care guidance, or what action
  they should take for symptoms.

- rag:
  General medical questions, definitions, causes,
  symptoms, conditions, explanations, and factual
  questions requiring document retrieval.

Rules:
1. Prefer rag when the intent is unclear.
2. A question about symptoms is not automatically advice.
3. Do not classify a factual medical question as advice.

Return only JSON:
{{"task": "rag"}}

User request:
{state["query"]}
"""

        response = chat_model.invoke(prompt)
        raw = response.content.strip()

        raw = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw,
            flags=re.IGNORECASE
        )

        try:
            task = json.loads(raw).get("task", "rag")
        except (json.JSONDecodeError, AttributeError):
            task = "rag"

        if task not in ALLOWED_TASKS:
            task = "rag"

        return {"task_type": task}

    def rag_node(state: AgentState):
        """Retrieve documents and generate a contextual answer."""

        response = rag_chain.invoke({
            "input": state["query"],
            "chat_history": state.get("chat_history", "")
        })

        return {
            "answer": response.get("answer", ""),
            "context": response.get("context", [])
        }

    def summarize_node(state: AgentState):
        """Summarize the supplied text."""

        result = summarize(
            chat_model,
            state["query"]
        )

        return {
            "answer": result,
            "context": []
        }

    def advice_node(state: AgentState):
        """Provide general, non-diagnostic health information."""

        result = advisor(
            chat_model,
            state["query"]
        )

        return {
            "answer": result,
            "context": []
        }

    def validate_node(state: AgentState):
        """Validate generated answers against retrieved evidence."""

        context = state.get("context", [])

        if not context:
            return {
                "validation_result": {
                    "is_valid": False,
                    "verdict": "insufficient_evidence"
                },
                "status": "review_required"
            }

        result = validator(
            answer=state["answer"],
            context=context,
            llm=chat_model
        )

        return {
            "validation_result": result,
            "status": (
                "completed"
                if result.get("is_valid")
                else "review_required"
            )
        }

    def select_task(state: AgentState):
        return state["task_type"]

    graph = StateGraph(AgentState)

    graph.add_node("router", route_request)
    graph.add_node("rag", rag_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("advice", advice_node)
    graph.add_node("validate", validate_node)

    graph.add_edge(START, "router")

    graph.add_conditional_edges(
        "router",
        select_task,
        {
            "rag": "rag",
            "summarize": "summarize",
            "advice": "advice"
        }
    )

    graph.add_edge("rag", "validate")
    graph.add_edge("validate", END)

    graph.add_edge("summarize", END)
    graph.add_edge("advice", END)

    return graph.compile()


def run_agent(
    agent_graph,
    query,
    session_id,
    chat_history=""
):

    initial_state = {
        "query": query,
        "session_id": session_id,
        "chat_history": chat_history,
        "retry_count": 0
    }

    return agent_graph.invoke(initial_state)
