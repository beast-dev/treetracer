"""Security invariants for local HTTP, worker IPC, and tmpdir confinement."""

from __future__ import annotations

import socket
import sys
import types

from flask import Flask

from treetracer import app as app_mod
from treetracer import state
from treetracer.app import install_http_security
from treetracer.peartree_view import PeartreeJSApi
from treetracer.worker_protocol import (
    receive_message,
    send_auth_token,
    send_message,
    verify_auth_token,
)


def _secured_app(port: int = 51234, token: str = "secret-token-123") -> Flask:
    app = Flask(__name__)
    install_http_security(app, port=port, token=token)

    @app.route("/")
    def index():
        return "ok"

    @app.route("/_dash-update-component", methods=["POST"])
    def dash_update():
        return {"ok": True}

    @app.route("/peartree/<uid>")
    def peartree(uid):
        return uid

    return app


def test_http_security_requires_token_and_sets_port_scoped_cookie():
    port = 51234
    token = "session-secret-abc"
    app = _secured_app(port=port, token=token)
    client = app.test_client()
    host = f"127.0.0.1:{port}"

    assert client.get("/", headers={"Host": host}).status_code == 403
    assert client.get(f"/?token=wrong", headers={"Host": host}).status_code == 403
    assert (
        client.post(
            f"/_dash-update-component?token={token}",
            headers={"Host": host, "Origin": f"http://{host}"},
        ).status_code
        == 403
    )

    resp = client.get(f"/?token={token}", headers={"Host": host})
    assert resp.status_code == 302
    assert resp.headers["Location"] == "/"
    cookie_header = resp.headers["Set-Cookie"]
    assert f"_treetracer_session_{port}={token}" in cookie_header
    assert "HttpOnly" in cookie_header
    assert "SameSite=Lax" in cookie_header
    assert resp.headers["X-Frame-Options"] == "SAMEORIGIN"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"

    ok_get = client.get("/", headers={"Host": host})
    assert ok_get.status_code == 200
    assert ok_get.data == b"ok"

    ok_post = client.post(
        "/_dash-update-component",
        headers={"Host": host, "Origin": f"http://{host}"},
    )
    assert ok_post.status_code == 200


def test_http_security_blocks_dns_rebinding_and_csrf():
    port = 51235
    token = "session-secret-def"
    app = _secured_app(port=port, token=token)
    client = app.test_client()
    host = f"127.0.0.1:{port}"

    assert client.get(f"/?token={token}", headers={"Host": host}).status_code == 302

    # DNS rebinding: attacker Host header or mismatched port.
    assert client.get("/", headers={"Host": f"evil.example:{port}"}).status_code == 403
    assert client.get("/", headers={"Host": "127.0.0.1:9999"}).status_code == 403

    # Cross-origin / sandboxed-iframe / cross-site fetch CSRF.
    assert (
        client.post(
            "/_dash-update-component",
            headers={"Host": host, "Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/_dash-update-component",
            headers={"Host": host, "Origin": "null"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/",
            headers={"Host": host, "Sec-Fetch-Site": "cross-site"},
        ).status_code
        == 403
    )


def test_http_security_preserves_query_params_and_blocks_open_redirect():
    port = 51236
    token = "session-secret-ghi"
    app = _secured_app(port=port, token=token)
    client = app.test_client()
    host = f"127.0.0.1:{port}"

    resp = client.get(
        f"/peartree/abc?name=My+Tree&theme=dark&token={token}",
        headers={"Host": host},
    )
    assert resp.status_code == 302
    assert resp.headers["Location"] == "/peartree/abc?name=My+Tree&theme=dark"

    # Protocol-relative paths (// or /\) must never produce an external redirect.
    for raw_path in ("//evil.example/", "/\\evil.example/"):
        fresh_client = app.test_client()
        evil = fresh_client.get(
            f"/?token={token}",
            headers={"Host": host},
            environ_overrides={"PATH_INFO": raw_path},
        )
        assert evil.status_code == 302
        assert evil.headers["Location"] == "/evil.example/"


def test_peartree_api_uses_configured_port_and_token(monkeypatch):
    captured = {}

    class _FakeEvents:
        closing = []
        closed = []

        def __init__(self):
            self.closing = _FakeEvent()
            self.closed = _FakeEvent()

    class _FakeEvent:
        def __iadd__(self, _fn):
            return self

    class _FakeWindow:
        def __init__(self):
            self.events = _FakeEvents()

    fake_webview = types.SimpleNamespace(
        create_window=lambda title, url, **kwargs: (
            captured.update({"title": title, "url": url, "kwargs": kwargs})
            or _FakeWindow()
        )
    )
    monkeypatch.setitem(sys.modules, "webview", fake_webview)

    api = PeartreeJSApi()
    api.set_server_connection(54321, "tok+123")
    res = api.open_peartree("uid-1", name="tree A", theme="dark")

    assert res == {"ok": True, "uid": "uid-1"}
    assert captured["url"] == (
        "http://127.0.0.1:54321/peartree/uid-1?name=tree%20A&theme=dark&token=tok%2B123"
    )


def test_worker_auth_handshake_accepts_valid_and_rejects_invalid(monkeypatch):
    token = "a" * 64

    parent, worker = socket.socketpair()
    try:
        send_auth_token(worker, token)
        send_message(worker, {"type": "result", "ok": True})
        assert verify_auth_token(parent, token) is True
        assert receive_message(parent) == {"type": "result", "ok": True}
    finally:
        parent.close()
        worker.close()

    # Invalid token must be rejected without touching pickle.loads.
    import pickle

    def _forbid_unpickle(*_args, **_kwargs):
        raise AssertionError("pickle.loads must not run before auth succeeds")

    monkeypatch.setattr(pickle, "loads", _forbid_unpickle)
    parent, rogue = socket.socketpair()
    try:
        rogue.sendall(b"b" * 64)
        assert verify_auth_token(parent, token) is False
    finally:
        parent.close()
        rogue.close()

    # Truncated / immediate EOF is also rejected cleanly.
    parent, rogue = socket.socketpair()
    try:
        rogue.sendall(b"short")
        rogue.close()
        assert verify_auth_token(parent, token) is False
    finally:
        parent.close()


def test_is_session_tmp_path_confines_to_active_tmpdir(tmp_path, monkeypatch):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    outside = tmp_path / "outside.progress"
    outside.write_text("x", encoding="utf-8")

    monkeypatch.setattr(state, "_tmpdir", None)
    assert state.is_session_tmp_path(str(session_dir / "rf.progress")) is False

    monkeypatch.setattr(state, "_tmpdir", str(session_dir))
    assert state.is_session_tmp_path(str(session_dir / "rf.progress")) is True
    assert state.is_session_tmp_path(str(session_dir)) is False
    assert state.is_session_tmp_path(str(outside)) is False
    assert state.is_session_tmp_path(str(session_dir / ".." / "outside.progress")) is False

    link = session_dir / "escape.progress"
    link.symlink_to(outside)
    assert state.is_session_tmp_path(str(link)) is False


def test_new_window_command_handles_app_bundle_exe_and_venv(tmp_path):
    app_exe = tmp_path / "TreeTracer.app" / "Contents" / "MacOS" / "TreeTracer"
    app_exe.parent.mkdir(parents=True)
    app_exe.write_text("", encoding="utf-8")

    argv, wait = app_mod._new_window_command(str(app_exe), platform="darwin")
    assert wait is True
    assert argv == ["/usr/bin/open", "-n", str((tmp_path / "TreeTracer.app").resolve())]

    argv, wait = app_mod._new_window_command(
        "/opt/TreeTracer/TreeTracer.exe", platform="win32"
    )
    assert wait is False
    assert argv == ["/opt/TreeTracer/TreeTracer.exe"]

    # Virtualenv symlink must stay unresolved so the child keeps sys.prefix.
    real_py = tmp_path / "base_python"
    real_py.write_text("", encoding="utf-8")
    venv_py = tmp_path / ".venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.symlink_to(real_py)

    argv, wait = app_mod._new_window_command(str(venv_py), platform="darwin")
    assert wait is False
    assert argv == [str(venv_py), "-m", "treetracer"]


def test_launch_new_window_strips_transient_env_and_spares_detached_on_exit(
    monkeypatch,
):
    spawned = {}
    monkeypatch.setenv("TREETRACER_WORKER_TOKEN", "secret")
    monkeypatch.setenv("_TREETRACER_AUTH_TOKEN", "http-secret")
    monkeypatch.setenv("WERKZEUG_RUN_MAIN", "true")
    monkeypatch.setattr(app_mod, "_detached_window_pids", set())
    monkeypatch.setattr(
        app_mod,
        "_new_window_command",
        lambda: (["/venv/bin/python", "-m", "treetracer"], False),
    )

    class _FakePopen:
        def __init__(self, argv, **kwargs):
            spawned["argv"] = argv
            spawned["env"] = kwargs["env"]
            self.pid = 4242

    monkeypatch.setattr(app_mod.subprocess, "Popen", _FakePopen)
    pid = app_mod._launch_new_window()

    assert pid == 4242
    assert 4242 in app_mod._detached_window_pids
    assert "TREETRACER_WORKER_TOKEN" not in spawned["env"]
    assert "_TREETRACER_AUTH_TOKEN" not in spawned["env"]
    assert "WERKZEUG_RUN_MAIN" not in spawned["env"]

    # Closing the parent window must kill its worker tree, not the detached window.
    killed = []

    class _FakeProc:
        def __init__(self, proc_pid, kids=()):
            self.pid = proc_pid
            self._kids = list(kids)

        def children(self, recursive=False):
            if not recursive:
                return list(self._kids)
            out = []
            for k in self._kids:
                out.append(k)
                out.extend(k.children(recursive=True))
            return out

        def kill(self):
            killed.append(self.pid)

    worker_helper = _FakeProc(1002)
    worker = _FakeProc(1001, kids=[worker_helper])
    detached_worker = _FakeProc(4243)
    detached_win = _FakeProc(4242, kids=[detached_worker])
    parent = _FakeProc(1000, kids=[worker, detached_win])

    import psutil

    monkeypatch.setattr(psutil, "Process", lambda _pid: parent)
    app_mod._terminate_owned_children()

    assert killed == [1002, 1001]


def test_order_macos_menu_moves_file_after_app_and_binds_cmd_n():
    class _FakeMenu:
        def __init__(self, title, items):
            self._title = title
            self._items = list(items)

        def title(self):
            return self._title

        def itemArray(self):
            return list(self._items)

        def indexOfItem_(self, item):
            return self._items.index(item)

        def removeItem_(self, item):
            self._items.remove(item)

        def insertItem_atIndex_(self, item, index):
            self._items.insert(index, item)

    class _FakeMenuItem:
        def __init__(self, title, submenu=None):
            self._title = title
            self._submenu = submenu
            self.key = ""

        def title(self):
            return self._title

        def submenu(self):
            return self._submenu

        def setKeyEquivalent_(self, key):
            self.key = key

    new_win = _FakeMenuItem("New Window")
    file_sub = _FakeMenu("File", [new_win])
    main = _FakeMenu(
        "Main",
        [
            _FakeMenuItem("TreeTracer"),
            _FakeMenuItem("Edit"),
            _FakeMenuItem("View"),
            _FakeMenuItem("File", file_sub),
        ],
    )

    app_mod._order_macos_menu(main)

    assert [i.title() for i in main.itemArray()] == [
        "TreeTracer",
        "File",
        "Edit",
        "View",
    ]
    assert new_win.key == "n"

