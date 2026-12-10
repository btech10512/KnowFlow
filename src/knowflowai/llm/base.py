
from typing import Protocol


class LLMProvider(Protocol):
    """Interface that all LLM providers must implement."""

    def generate(self, prompt: str) -> str:
        """Generate text from a prompt."""
        ...
 