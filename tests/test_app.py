from streamlit.testing.v1 import AppTest


def test_app_starts_with_prompt_to_load_a_document() -> None:
    at = AppTest.from_file("../app.py").run(timeout=30)
    assert not at.exception
    assert any("Load a demo document" in i.value for i in at.info)
