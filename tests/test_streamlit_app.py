from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_app_renders_and_shows_answer_with_sources(monkeypatch):
    import httpx

    def fake_post(url, json, headers, timeout):
        assert url.endswith("/v1/ask")
        return httpx.Response(
            200,
            json={
                "answer": "No deploys on Fridays [1].",
                "answered": True,
                "citations": [{"n": 1, "source": "deploys.md", "text": "No deploys on Fridays."}],
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setenv("DOCWISE_API_URL", "http://api.test")
    monkeypatch.setattr(httpx, "post", fake_post)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.title[0].value == "Docwise"
    at.chat_input[0].set_value("Can I deploy on Friday?").run()
    assert not at.exception
    assert any("No deploys on Fridays" in m.value for m in at.markdown)
    assert at.expander[0].label == "[1] deploys.md"
