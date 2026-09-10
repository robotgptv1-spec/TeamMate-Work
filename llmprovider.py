from quotaexceed import QuotaExceededError
class LLMProvider:
    """Base class for a single LLM provider."""

    name = "base"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def call(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError

    def _check_quota_error(self, e: Exception):
        """Fallback: detect quota/rate-limit errors by message content."""
        msg = str(e).lower()
        if any(kw in msg for kw in ["quota", "rate limit", "429", "insufficient_quota", "resource_exhausted"]):
            raise QuotaExceededError(f"{self.name}: {e}") from e
        raise