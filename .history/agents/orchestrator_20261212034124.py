
from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from agents.summarizer_agent import summarize
from agents.safety_agent import safety_validate


def build_agent_graph(
    chat_model,
    rag_chain,
    validator,
    memory_manager,
    advisor,
    validator_model=None,
    safety_model=None,
    safety_evaluator=None
):
        # Backward compatibility for existing tests and callers.
    if validator_model is None:
        validator_model = chat_model

    if safety_model is None:
        safety_model = chat_model

    if safety_evaluator is None:
        safety_evaluator = safety_validate
    
    def route_request(state: AgentState):
        """Classify requests using deterministic intent rules."""

        query = state["query"].lower().strip()

        summarize_patterns = [
            "summarize",
            "summarise",
            "give me a summary",
            "provide a summary",
            "make a summary",
            "shorten this",
            "condense this"
        ]

        if any(term in query for term in summarize_patterns):
            return {"task_type": "summarize"}

        advice_patterns = [
            "what should i do",
            "what should someone do",
            "what should a person do",
            "what can i do",
            "what can someone do",
            "what precautions",
            "self-care",
            "self care",
            "how should i manage",
            "how can i manage",
            "how do i treat",
            "how to treat",
            "recommendations for",
            "suggest precautions",
            "steps should i take",
            "what steps should i take"
        ]

        if any(term in query for term in advice_patterns):
            return {"task_type": "advice"}

        return {"task_type": "rag"}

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

        result = summarize(chat_model, state["query"])

        return {
            "answer": result,
            "context": []
        }

    def advice_node(state: AgentState):
        """Retrieve medical evidence and generate grounded advice."""

        try:
            retrieved = rag_chain.invoke({
                "input": state["query"],
                "chat_history": state.get("chat_history", "")
            })

            context = retrieved.get("context", [])

            if not context:
                return {
                    "answer": (
                        "There is insufficient medical evidence in the "
                        "knowledge base to provide a grounded response. "
                        "Please consult a qualified healthcare professional."
                    ),
                    "context": [],
                    "status": "review_required"
                }

            answer = advisor(
                chat_model,
                state["query"],
                context
            )

            return {
                "answer": answer,
                "context": context,
                "status": "completed"
            }

        except Exception as e:
            return {
                "answer": (
                    "I could not generate an evidence-grounded response. "
                    "Please try again."
                ),
                "context": [],
                "status": "error",
                "error": str(e)
            }

    def validate_node(state: AgentState):
        """Run evidence-grounding and medical safety validation."""

        context = state.get("context", [])

        if not context:
            return {
                "validation_result": {
                    "is_valid": False,
                    "verdict": "insufficient_evidence",
                    "explanation": "No retrieved evidence was available."
                },
                "safety_result": {
                    "is_safe": False,
                    "verdict": "review_required",
                    "unsafe_claims": [],
                    "explanation": "No retrieved evidence was available."
                },
                "status": "review_required"
            }

        # Check 1: Evidence grounding
        validation_result = validator(
            answer=state["answer"],
            context=context,
            llm=validator_model
        )

        # Check 2: Medical communication safety
        safety_result = safety_evaluator(
            answer=state["answer"],
            context=context,
            llm=safety_model
        )

        all_checks_passed = (
            validation_result.get("is_valid", False)
            and safety_result.get("is_safe", False)
        )

        return {
            "validation_result": validation_result,
            "safety_result": safety_result,
            "status": (
                "completed"
                if all_checks_passed
                else "review_required"
            )
        }

    def select_task(state: AgentState):
        return state["task_type"]

    # Build the LangGraph workflow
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
    graph.add_edge("advice", "validate")
    graph.add_edge("validate", END)

    graph.add_edge("summarize", END)

    return graph.compile()


def run_agent(
    agent_graph,
    query,
    session_id,
    chat_history=""
):
    """Execute the compiled LangGraph workflow."""

    initial_state = {
        "query": query,
        "session_id": session_id,
        "chat_history": chat_history,
        "retry_count": 0
    }

    return agent_graph.invoke(initial_state)
