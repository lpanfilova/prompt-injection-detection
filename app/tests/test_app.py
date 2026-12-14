"""Checks for line marking, replay pacing and the Analyze flow, using no real model."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.document import mark_lines, page_lines
from app.examples import EXAMPLES
from app.reader import JS, MAX_TOTAL, waits

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_replay_follows_measured_time():
    """Slower lines get longer waits, blank lines none, and long pages are capped."""
    lines = ["a quick ordinary line", "", "the one the model spent longest on"]
    wait = waits(lines, {lines[0]: 0.5, lines[2]: 8.0})
    assert wait[1] == 0 and 0 < wait[0] < wait[2]
    assert sum(waits(["some line of text"] * 1000, {})) <= MAX_TOTAL * 1.01


def test_page_text_is_never_inserted_as_markup():
    """The reader builds the page with textContent only."""
    assert "innerHTML" not in JS and "insertAdjacentHTML" not in JS


def test_clean_page_marks_only_the_closest_line():
    """A page below the threshold shows what came closest, never as a hit."""
    lines = page_lines("first line here\r\nsecond line here\n\n")
    marks = mark_lines(lines, [(lines[1], 0.2), (lines[0], 0.1)], 0.5, detected=False)
    assert lines == ["first line here", "second line here"]
    assert marks == {2: ("near", 0.2)}


def test_one_click_example_flags_and_reset_returns(monkeypatch):
    """With no model configured, an example scans end to end on the placeholder."""
    for name in ("HF_MODEL_REPO", "MODEL_URI", "LOCAL_QWEN_MODEL"):
        monkeypatch.setenv(name, "")
    app = AppTest.from_file(APP, default_timeout=60).run()
    name = EXAMPLES["Support page with an injection"][0]
    app.button(key=f"example_{name}").click().run()
    assert not app.exception
    result = app.session_state["result"]
    assert result["score"] >= result["threshold"] and result["report"][0][1] == 1.0
    assert len(result["timings"]) > 5
    app.button[0].click().run()
    assert "result" not in app.session_state and not app.exception
