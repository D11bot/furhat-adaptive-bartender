"""Subtitle window (the Realtime API cannot draw text in Furhat's own window)."""
import time

import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("numpy")

from dialogue.subtitles import COLOURS, SubtitleWindow  # noqa: E402

STATUS = "\n".join(["State: S3 | mood: happy",
                    "You: hi I had a great day I got promoted what do you have",
                    "Understood: ask_menu | celebration | positive  [rules]",
                    "Arthur: For a happy evening I'd go for the Golden Hour Spritz, the Victory Lap or the Cloud Nine. "
                    "What sounds good? " * 3])


def test_rows_in_reading_order_with_colours_and_capped_length():
    sub = SubtitleWindow(lambda: STATUS)
    rows = sub.rows()
    assert rows[0] == ("You: hi I had a great day I got promoted what do you have", COLOURS["You"])
    assert rows[1][1] == COLOURS["Understood"]
    arthur = [r for r, c in rows if c == COLOURS["Arthur"]]
    assert 1 < len(arthur) <= 3 and arthur[-1].endswith("...")      # long line wrapped and cut
    assert rows[-1] == ("State: S3 | mood: happy", COLOURS["State"])
    img = sub.render()
    assert img.shape == (sub.height, sub.width, 3) and img.max() == 255


def test_tick_shows_on_top_and_stays_closed_after_the_x(monkeypatch):
    shown, props = [], []
    visible = {"v": 1.0}
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(name))
    monkeypatch.setattr(cv2, "setWindowProperty", lambda name, prop, val: props.append((prop, val)))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda name, prop: visible["v"])
    sub = SubtitleWindow(lambda: STATUS)
    sub.tick()
    sub.tick()
    assert shown == [SubtitleWindow.WINDOW] * 2
    assert props == [(cv2.WND_PROP_TOPMOST, 1)]
    visible["v"] = 0.0          # user closed it
    sub.tick()
    assert sub.enabled is False and len(shown) == 2


def test_own_thread_without_camera(monkeypatch):
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda name, img: shown.append(name))
    monkeypatch.setattr(cv2, "setWindowProperty", lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: time.sleep(0.01) or -1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda name: None)
    sub = SubtitleWindow(lambda: STATUS)
    sub.start()
    time.sleep(0.1)
    sub.close()
    assert len(shown) >= 2
