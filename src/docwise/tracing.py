"""Langfuse tracing, switched on by LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY."""

import os
from typing import Any


def tracing_callbacks() -> list[Any]:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    from langfuse.langchain import CallbackHandler

    # Host comes from LANGFUSE_HOST (defaults to Langfuse Cloud).
    return [CallbackHandler()]
