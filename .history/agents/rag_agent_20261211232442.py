# def get_rag_response(msg, session_id, memory_manager, rag_chain):
#     memory = memory_manager.get_or_create_memory(session_id)
#     chat_history = memory_manager.get_conversation_history(session_id)

#     history_text = ""
#     for i, message in enumerate(chat_history[-6:]):
#         role = "User" if i % 2 == 0 else "Assistant"
#         history_text += f"{role}: {message.content}\n"

#     response = rag_chain.invoke({
#         "input": msg,
#         "chat_history": history_text
#     })

#     return response

def get_rag_response(msg, session_id, memory_manager, rag_chain):
    """
    Execute conversational RAG and persist the interaction
    in the session's conversation memory.
    """

    # 1. Get or create session memory
    memory = memory_manager.get_or_create_memory(session_id)

    # 2. Retrieve previous conversation messages
    chat_history = memory_manager.get_conversation_history(session_id)

    # 3. Format history using actual message types
    history_text = ""

    for message in chat_history[-6:]:
        if message.type == "human":
            role = "User"
        elif message.type == "ai":
            role = "Assistant"
        else:
            continue

        history_text += f"{role}: {message.content}\n"

    # 4. Execute the RAG chain
    response = rag_chain.invoke({
        "input": msg,
        "chat_history": history_text
    })

    # 5. Extract generated answer
    answer = response.get("answer", "")

    # 6. Save the interaction only after successful execution
    memory.chat_memory.add_user_message(msg)
    memory.chat_memory.add_ai_message(answer)

    return response
