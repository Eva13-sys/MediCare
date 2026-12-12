
import unittest

from agents.rag_agent import get_rag_response
from src.memory_handler import SessionMemoryManager


class FakeRAGChain:
    def __init__(self):
        self.calls = []

    def invoke(self, inputs):
        self.calls.append(inputs)

        return {
            "answer": f"Response to: {inputs['input']}",
            "context": []
        }


class TestRAGMemory(unittest.TestCase):

    def test_conversation_is_saved_and_reused(self):
        memory_manager = SessionMemoryManager()
        rag_chain = FakeRAGChain()

        session_id = "test-session"

        # First interaction
        get_rag_response(
            "What is dehydration?",
            session_id,
            memory_manager,
            rag_chain
        )

        # Second interaction
        get_rag_response(
            "What are its symptoms?",
            session_id,
            memory_manager,
            rag_chain
        )

        # Verify history was passed to the second request
        second_history = rag_chain.calls[1]["chat_history"]

        self.assertIn("What is dehydration?", second_history)
        self.assertIn("Response to: What is dehydration?", second_history)

        # Verify both interactions were saved
        history = memory_manager.get_conversation_history(session_id)

        self.assertEqual(len(history), 4)

        print("Conversation memory test passed!")


if __name__ == "__main__":
    unittest.main()
