import pytest

# NiceGUI's headless User fixture (no browser or driver); only tests that ask for `user` use it.
pytest_plugins = ["nicegui.testing.user_plugin"]


@pytest.fixture
def no_network(monkeypatch):
    """Gate R's tests never reach the network (NIST has been queried enough during the research): any socket or DNS
    call fails the test, whichever function makes it (review 2026-10-16: patching clock's helpers missed defaults)."""
    import socket

    def refuse(*a, **kw):
        raise AssertionError("a test tried to use the network")

    for name in ("socket", "getaddrinfo", "gethostbyname", "create_connection"):
        monkeypatch.setattr(socket, name, refuse)


def first_token_starts(model, words):
    """The audio start of each display word's FIRST official token, in page order, walked the way app.word_spans
    maps display words to tokens (shared by test_app.py and test_sync_js.py)."""
    import app

    out = []
    for t in model["turns"].itertuples():
        starts, k = words.loc[words.turn == t.turn, "t_audio_start"].tolist(), 0
        for w in t.text.split():
            n = len(app.align.normalize(w))
            if n:
                out.append(starts[k])
                k += n
    return out
