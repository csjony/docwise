"""Chat model factory."""

import os
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

# Providers whose credentials come from environment variables we can check up
# front. Others (for example Vertex AI with application default credentials)
# are left to the provider SDK.
CREDENTIAL_ENV: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
}


class MissingCredentials(RuntimeError):
    """The chat model has no credentials, so the service is not ready."""


def check_credentials(provider: str) -> None:
    names = CREDENTIAL_ENV.get(provider)
    if names and not any(os.environ.get(n) for n in names):
        raise MissingCredentials(f"set {' or '.join(names)} to use the {provider} model")


def make_chat_model(spec: str) -> BaseChatModel:
    """spec is "provider:model", for example "anthropic:claude-opus-5-5".

    No temperature is set: current Claude models reject sampling parameters,
    and the agent's JSON parsing does not depend on them.
    """
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"chat model {spec!r} must look like 'provider:model'")
    check_credentials(provider)
    if provider == "ollama":
        # A local model (the demo records its sample answers this way): no key, and Ollama
        # names the output limit num_predict. Every agent step asks for JSON, so JSON mode and
        # temperature 0 keep a small model's replies parseable.
        return init_chat_model(model, model_provider=provider, num_predict=2048, temperature=0, format="json")
    # A provider that hangs must not hold a request for the SDK's default of ten minutes.
    limits: dict[str, Any] = {"timeout": 60, "max_retries": 2} if provider in {"anthropic", "openai"} else {}
    chat: BaseChatModel = init_chat_model(model, model_provider=provider, max_tokens=2048, **limits)
    return chat
