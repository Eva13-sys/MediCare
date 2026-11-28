from langchain_groq import ChatGroq
import os

def get_llm():
    return ChatGroq(
        # model="llama-3.3-70b-versatile",
        model="openai/gpt-oss-20b",
        api_key=os.environ.get("GROQ_API_KEY")
    )