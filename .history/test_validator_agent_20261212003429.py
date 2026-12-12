import unittest

from agents.validator_agent import validate

class FakeResponse:
    def __init__(self, content):
        self.content = content

class FakeLLM:
    def __init__(self, output):
        self.output = output

    def invoke(self, prompt):
        return FskeResponse(self.output)

class TestValidatorAgent(unittest.TestCase):