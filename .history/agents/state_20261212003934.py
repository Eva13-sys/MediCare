
from typing import TypedDict, List, Any, Optional


class AgentState(TypedDict, total=False):
    # User input
    query: str
    session_id: str
    task_type: str

    # Conversation
    chat_history: str

    # Retrieved information
    context: List[Any]

    # Agent output
    answer: str

    # Validation
    validation_result: dict
    retry_count: int

    # Workflow control
    status: str
    error: Optional[str]
