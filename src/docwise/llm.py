"""Chat model factory."""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel


def make_chat_model(spec: str) -> BaseChatModel:
    """spec is "provider:model", for example "anthropic:claude-opus-5-5".

    No temperature is set: current Claude models reject sampling parameters,
    and the agent's JSON parsing does not depend on them.
    """
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"chat model {spec!r} must look like 'provider:model'")
    return init_chat_model(model, model_provider=provider, max_tokens=2048)
