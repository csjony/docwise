"""Docwise chat screen (Streamlit).

Talks to the Docwise API when DOCWISE_API_URL is set (Cloud Run), otherwise
runs the agent in-process (local demo).
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any

import streamlit as st

API_URL = os.getenv("DOCWISE_API_URL", "")
API_KEY = os.getenv("DOCWISE_UI_API_KEY", "")


def ask(question: str, conversation_id: str) -> dict[str, Any]:
    if API_URL:
        import httpx

        r = httpx.post(
            f"{API_URL.rstrip('/')}/v1/ask",
            json={"question": question, "conversation_id": conversation_id},
            headers={"x-api-key": API_KEY} if API_KEY else {},
            timeout=120,
        )
        r.raise_for_status()
        return dict(r.json())
    from docwise.service import default_agent
    from docwise.tracing import tracing_callbacks

    state = default_agent().ask(question, thread_id=conversation_id, callbacks=tracing_callbacks())
    return {
        "answer": state["answer"],
        "answered": state["outcome"] == "answered",
        "citations": state["citations"],
    }


st.set_page_config(page_title="Docwise", page_icon=":material/menu_book:")
st.title("Docwise")
st.caption("Ask about the team handbook. Every answer cites the passages it used.")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = uuid.uuid4().hex
    st.session_state.turns = []

with st.sidebar:
    if st.button("New conversation"):
        st.session_state.conversation_id = uuid.uuid4().hex
        st.session_state.turns = []
    st.markdown("Try: *Can I deploy on a Friday?* then *What about SEV2 fixes?*")


def show(turn: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        for c in turn.get("citations", []):
            with st.expander(f"[{c['n']}] {c['source']}"):
                st.text(c["text"])


for turn in st.session_state.turns:
    show(turn)

if question := st.chat_input("Ask a question about the docs"):
    with st.spinner("Searching the docs and checking the answer..."):
        try:
            result = ask(question, st.session_state.conversation_id)
        except Exception:  # the log has the details; they can name internal addresses
            logging.getLogger(__name__).exception("question failed")
            st.error("Docwise could not answer just now. Please try again in a minute.")
            st.stop()
    turn = {"question": question, **result}
    st.session_state.turns.append(turn)
    show(turn)
