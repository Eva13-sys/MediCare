
import unittest

from agents.orchestrator import build_agent_graph


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeChatModel:
    def __init__(self, task):
        self.task = task

    def invoke(self, prompt):
        return FakeResponse(
            f'{{"task": "{self.task}"}}'
        )


class FakeRAGChain:
    def invoke(self, payload):
        return {
            "answer": "Dehydration can cause increased thirst.",
            "context": [
                "Dehydration can cause increased thirst."
            ]
        }


class FakeValidator:
    def __call__(self, answer, context, llm):
        return {
            "is_valid": True,
            "verdict": "supported",
            "supported_claims": [answer],
            "unsupported_claims": [],
            "explanation": "Supported by retrieved evidence."
        }


def fake_advisor(chat_model, symptoms):
    return "General health information."


class TestOrchestrator(unittest.TestCase):

    def build_graph(self, task):
        return build_agent_graph(
            chat_model=FakeChatModel(task),
            rag_chain=FakeRAGChain(),
            validator=FakeValidator(),
            memory_manager=None,
            advisor=fake_advisor
        )

    def test_rag_route(self):
        graph = self.build_graph("rag")

        result = graph.invoke({
            "query": "What causes dehydration?",
            "session_id": "test-session"
        })

        self.assertEqual(result["task_type"], "rag")
        self.assertEqual(result["status"], "completed")
        self.assertTrue(
            result["validation_result"]["is_valid"]
        )

    def test_summarize_route(self):
        graph = self.build_graph("summarize")

        result = graph.invoke({
            "query": "Summarize this medical text.",
            "session_id": "test-session"
        })

        self.assertEqual(result["task_type"], "summarize")
        self.assertIn("answer", result)

    def test_advice_route(self):
        graph = self.build_graph("advice")

        result = graph.invoke({
            "query": "What should someone do about a headache?",
            "session_id": "test-session"
        })

        self.assertEqual(result["task_type"], "advice")
        self.assertIn("answer", result)


if __name__ == "__main__":
    unittest.main()
