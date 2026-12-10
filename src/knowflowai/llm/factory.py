
from knowflowai.core.config import settings
from knowflowai.llm.base import LLMProvider
from knowflowai.llm.ollama_provider import OllamaProvider



def get_llm_provider() -> LLMProvider:
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        return OllamaProvider(
            model_name=settings.llm_model,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            retry_initial_delay_seconds=(
                settings.llm_retry_initial_delay_seconds
            ),
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")