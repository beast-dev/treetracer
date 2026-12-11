"""Security invariants for local HTTP, worker IPC, and tmpdir confinement."""

from __future__ import annotations

import pickle
import socket
import sys
import threading
import time
import types

from flask import Flask
import psutil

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
    app.add_url_rule("/", "index", lambda: "ok")
    app.add_url_rule(
        "/_dash-update-component",
        "dash_update",
        lambda: {"ok": True},
        methods=["POST"],
    )
    app.add_url_rule("/peartree/<uid>", "peartree", lambda uid: uid)
    return app


def test_http_security_requires_token_and_sets_port_scoped_cookie():
    port, token = 51234, "session-secret-abc"
    host = f"127.0.0.1:{port}"
    client = _secured_app(port=port, token=token).test_client()

    assert client.get("/", headers={"Host": host}).status_code == 403
    assert client.get("/?token=wrong", headers={"Host": host}).status_code == 403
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
    cookie = resp.headers["Set-Cookie"]
    assert f"_treetracer_session_{port}={token}" in cookie
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie
    assert resp.headers["X-Frame-Options"] == "SAMEORIGIN"
    assert resp.headers["X-Content-Type-Options"] == "nosniff"

    assert client.get("/", headers={"Host": host}).data == b"ok"
    assert (
        client.post(
            "/_dash-update-component",
            headers={"Host": host, "Origin": f"http://{host}"},
        ).status_code
        == 200
    )


def test_http_security_blocks_dns_rebinding_and_csrf():
    port, token = 51235, "session-secret-def"
    host = f"127.0.0.1:{port}"
    client = _secured_app(port=port, token=token).test_client()
    assert client.get(f"/?token={token}", headers={"Host": host}).status_code == 302

    assert client.get("/", headers={"Host": f"evil.example:{port}"}).status_code == 403
    assert client.get("/", headers={"Host": "127.0.0.1:9999"}).status_code == 403
    for bad_origin in ("https://evil.example", "null"):
        assert (
            client.post(
                "/_dash-update-component",
                headers={"Host": host, "Origin": bad_origin},
            ).status_code
            == 403
        )
    assert (
        client.get("/", headers={"Host": host, "Sec-Fetch-Site": "cross-site"}).status_code
        == 403
    )


def test_http_security_preserves_query_params_and_blocks_open_redirect():
    port, token = 51236, "session-secret-ghi"
    host = f"127.0.0.1:{port}"
    app = _secured_app(port=port, token=token)

    resp = app.test_client().get(
        f"/peartree/abc?name=My+Tree&theme=dark&token={token}",
        headers={"Host": host},
    )
    assert resp.status_code == 302
    assert resp.headers["Location"] == "/peartree/abc?name=My+Tree&theme=dark"

    # Protocol-relative paths (// or /\) must never produce an external redirect.
    for raw_path in ("//evil.example/", "/\\evil.example/"):
        evil = app.test_client().get(
            f"/?token={token}",
            headers={"Host": host},
            environ_overrides={"PATH_INFO": raw_path},
        )
        assert evil.status_code == 302
        assert evil.headers["Location"] == "/evil.example/"


def test_peartree_api_uses_configured_port_and_token(monkeypatch):
    captured = {}

    class _Hook:
        def __iadd__(self, _fn):
            return self

    def _create_window(title, url, **kwargs):
        captured["url"] = url
        return types.SimpleNamespace(
            events=types.SimpleNamespace(closing=_Hook(), closed=_Hook())
        )

    monkeypatch.setitem(
        sys.modules, "webview", types.SimpleNamespace(create_window=_create_window)
    )
    api = PeartreeJSApi()
    api.set_server_connection(54321, "tok+123")
    assert api.open_peartree("uid-1", name="tree A", theme="dark") == {
        "ok": True,
        "uid": "uid-1",
    }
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

    monkeypatch.setattr(
        pickle,
        "loads",
        lambda *_: (_ for _ in ()).throw(AssertionError("unpickle before auth")),
    )
    for payload in (b"b" * 64, b"short"):
        parent, rogue = socket.socketpair()
        try:
            rogue.sendall(payload)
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

    assert app_mod._new_window_command(str(app_exe), platform="darwin") == (
        ["/usr/bin/open", "-n", str((tmp_path / "TreeTracer.app").resolve())],
        True,
    )
    assert app_mod._new_window_command(
        "/opt/TreeTracer/TreeTracer.exe", platform="win32"
    ) == (["/opt/TreeTracer/TreeTracer.exe"], False)

    # Virtualenv symlink must stay unresolved so the child keeps sys.prefix.
    real_py = tmp_path / "base_python"
    real_py.write_text("", encoding="utf-8")
    venv_py = tmp_path / ".venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.symlink_to(real_py)
    assert app_mod._new_window_command(str(venv_py), platform="darwin") == (
        [str(venv_py), "-m", "treetracer"],
        False,
    )


def test_launch_new_window_strips_env_spares_detached_and_reaps(monkeypatch):
    spawned = {}
    release_child = threading.Event()
    reaped = threading.Event()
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
            spawned.update(argv=argv, env=kwargs["env"])
            self.pid = 4242

        def wait(self):
            release_child.wait(5)
            reaped.set()
            return 0

    monkeypatch.setattr(app_mod.subprocess, "Popen", _FakePopen)
    assert app_mod._launch_new_window() == 4242
    assert 4242 in app_mod._detached_window_pids
    assert {
        "TREETRACER_WORKER_TOKEN",
        "_TREETRACER_AUTH_TOKEN",
        "WERKZEUG_RUN_MAIN",
    }.isdisjoint(spawned["env"])

    killed = []

    def _proc(pid, kids=()):
        def _children(recursive=False):
            if not recursive:
                return list(kids)
            return [p for k in kids for p in (k, *k.children(recursive=True))]

        return types.SimpleNamespace(
            pid=pid, children=_children, kill=lambda: killed.append(pid)
        )

    parent = _proc(1000, [_proc(1001, [_proc(1002)]), _proc(4242, [_proc(4243)])])
    monkeypatch.setattr(psutil, "Process", lambda _pid: parent)
    app_mod._terminate_owned_children()
    assert killed == [1002, 1001]

    # Once the detached child exits, its PID is reaped from the tracking set.
    release_child.set()
    assert reaped.wait(2)
    for _ in range(100):
        if 4242 not in app_mod._detached_window_pids:
            break
        time.sleep(0.01)
    assert 4242 not in app_mod._detached_window_pids


def test_order_macos_menu_moves_file_after_app_and_binds_cmd_n():
    def _item(title, submenu=None):
        box = {"key": ""}
        obj = types.SimpleNamespace(
            title=lambda: title,
            submenu=lambda: submenu,
            setKeyEquivalent_=lambda k: box.__setitem__("key", k),
            key=lambda: box["key"],
        )
        return obj

    def _menu(title, items):
        items = list(items)
        return types.SimpleNamespace(
            title=lambda: title,
            itemArray=lambda: list(items),
            indexOfItem_=items.index,
            removeItem_=items.remove,
            insertItem_atIndex_=lambda it, idx: items.insert(idx, it),
        )

    new_win = _item("New Window")
    main = _menu(
        "Main",
        [
            _item("TreeTracer"),
            _item("Edit"),
            _item("View"),
            _item("File", _menu("File", [new_win])),
        ],
    )
    app_mod._order_macos_menu(main)

    assert [i.title() for i in main.itemArray()] == ["TreeTracer", "File", "Edit", "View"]
    assert new_win.key() == "n"
