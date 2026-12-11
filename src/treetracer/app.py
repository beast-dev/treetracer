import dash_mantine_components as dmc
from dash import Dash
from flask import abort, redirect, request
from .ui import add_header, add_navbar, add_main_body, add_footer
from .callbacks import register_callbacks
from . import peartree_view
import hmac
import logging
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
from urllib.parse import urlencode
from werkzeug.serving import make_server

_detached_window_pids: set[int] = set()
_TRANSIENT_CHILD_ENV = (
    "TREETRACER_WORKER_MODE",
    "TREETRACER_WORKER_PORT",
    "TREETRACER_WORKER_TOKEN",
    "_TREETRACER_PORT",
    "_TREETRACER_AUTH_TOKEN",
    "WERKZEUG_RUN_MAIN",
    "WERKZEUG_SERVER_FD",
)


def _new_window_command(
    executable: str | None = None,
    platform: str | None = None,
) -> tuple[list[str], bool]:
    """Return ``(argv, wait_for_launcher)`` to spawn an independent instance."""
    exe_str = executable or sys.executable
    plat = platform or sys.platform
    exe_path = Path(exe_str)

    if plat == "darwin":
        bundle_exe = exe_path.resolve()
        if (
            bundle_exe.parent.name == "MacOS"
            and bundle_exe.parent.parent.name == "Contents"
            and bundle_exe.parent.parent.parent.suffix == ".app"
        ):
            # Launch via LaunchServices so the new instance is owned by launchd
            # (PID 1) and gets normal macOS activation / Dock behaviour.
            return (
                ["/usr/bin/open", "-n", str(bundle_exe.parent.parent.parent)],
                True,
            )

    if exe_path.name in ("TreeTracer", "TreeTracer.exe"):
        return [exe_str], False
    # Keep sys.executable unresolved so virtualenv symlinks stay on sys.prefix.
    return [exe_str, "-m", "treetracer"], False


def _launch_new_window() -> int | None:
    """Spawn a detached TreeTracer instance that survives closing this window."""
    argv, wait_for_launcher = _new_window_command()
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _TRANSIENT_CHILD_ENV
    }
    try:
        if wait_for_launcher:
            subprocess.run(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return None
        kwargs: dict = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.DETACHED_PROCESS
            )
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs,
        )
        _detached_window_pids.add(proc.pid)
        return proc.pid
    except Exception as exc:
        print(f"Failed to open new TreeTracer window: {exc}", file=sys.stderr)
        return None


def _order_macos_menu(main_menu) -> None:
    """Place the custom File menu right after the app menu and bind Cmd+N."""
    if main_menu is None:
        return
    file_item = None
    for item in main_menu.itemArray():
        submenu = item.submenu()
        if item.title() == "File" or (submenu is not None and submenu.title() == "File"):
            file_item = item
            break
    if file_item is None:
        return
    if main_menu.indexOfItem_(file_item) != 1:
        main_menu.removeItem_(file_item)
        main_menu.insertItem_atIndex_(file_item, 1)
    submenu = file_item.submenu()
    if submenu is not None:
        for sub_item in submenu.itemArray():
            if sub_item.title() == "New Window":
                sub_item.setKeyEquivalent_("n")
                break


def _configure_macos_menu(window, app_menu) -> None:
    """Schedule macOS menu reordering on the Cocoa main thread after boot."""
    window.events.shown.wait(10)
    try:
        import AppKit
        from PyObjCTools import AppHelper
        from webview.platforms.cocoa import BrowserView
    except Exception:
        return

    def _apply():
        if BrowserView.current_menu is None:
            BrowserView.current_menu = app_menu
        _order_macos_menu(AppKit.NSApp.mainMenu())

    AppHelper.callAfter(_apply)


def _terminate_owned_children() -> None:
    """Kill worker/helper children without touching detached sibling windows."""
    import psutil

    try:
        parent = psutil.Process(os.getpid())
        for child in parent.children(recursive=False):
            if child.pid in _detached_window_pids:
                continue
            try:
                descendants = child.children(recursive=True)
            except psutil.NoSuchProcess:
                descendants = []
            for proc in (*descendants, child):
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
    except Exception:
        pass


def _pick_browser_port(preferred: int = 8050) -> int:
    """Return *preferred* if free on loopback, else an OS-assigned free port."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return int(probe.getsockname()[1])
    raise RuntimeError("unable to bind any local loopback port")


def install_http_security(server, *, port: int, token: str) -> None:
    """Enforce loopback Host/Origin checks and per-launch token auth on *server*.

    Uses a port-scoped ``HttpOnly; SameSite=Lax`` cookie so multiple concurrent
    TreeTracer windows on ``127.0.0.1`` never overwrite each other's session.
    """
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    cookie_name = f"_treetracer_session_{port}"

    @server.before_request
    def _enforce_local_security():
        if (request.host or "").lower() not in allowed_hosts:
            abort(403)

        origin = request.headers.get("Origin")
        if origin is not None and origin.lower() not in allowed_origins:
            abort(403)

        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)

        if (
            hmac.compare_digest(request.cookies.get(cookie_name, ""), token)
            and "token" not in request.args
        ):
            return None

        if request.method in ("GET", "HEAD") and hmac.compare_digest(
            request.args.get("token", ""), token
        ):
            clean_path = "/" + request.path.lstrip("/\\")
            remaining = [
                (k, v)
                for k, v in request.args.items(multi=True)
                if k != "token"
            ]
            target = (
                f"{clean_path}?{urlencode(remaining)}"
                if remaining
                else clean_path
            )
            resp = redirect(target, code=302)
            resp.set_cookie(
                cookie_name,
                token,
                httponly=True,
                samesite="Lax",
                path="/",
            )
            resp.headers["Cache-Control"] = "no-store"
            return resp

        abort(403)

    @server.after_request
    def _set_security_headers(response):
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response


def create_dash_app():
    app = Dash(
        __name__,
        external_stylesheets=dmc.styles.ALL,
        suppress_callback_exceptions=True,
        # peartree.bundle.min.js lives in assets/ so Dash auto-serves it
        # at /assets/peartree.bundle.min.js, but we don't want it injected
        # into the main page's <head> — it's only needed inside the
        # /peartree/<uid> windows opened by "View consensus tree". This regex stops
        # the auto-injection while leaving the file accessible.
        assets_ignore=r"peartree\.bundle\.min\.js",
        title="TreeTracer",
    )

    # Use the SVG logo as the browser tab favicon (PNG fallback for older browsers).
    # Dash's default {%favicon%} looks for assets/favicon.ico; we override it here.
    app.index_string = app.index_string.replace(
        "{%favicon%}",
        '<link rel="icon" type="image/svg+xml" href="/assets/treetracer-icon.svg">'
        '<link rel="alternate icon" type="image/png" href="/assets/treetracer-icon.png">',
    )

    layout = dmc.AppShell(
        [
            add_header(),
            add_navbar(),
            add_main_body(),
            add_footer(),
        ],
        header={"height": 60},
        footer={"height": 0},
        navbar={
            "width": 300,
            "breakpoint": "sm",
            "collapsed": {"mobile": True},
        },
        padding="md",
        id="appshell",
    )
    app.layout = dmc.MantineProvider(
        [
            dmc.NotificationProvider(position="top-right"),
            layout,
        ],
        id="mantine-provider",
        forceColorScheme="light",
    )
    return app


def main():
    """Main entry point for the TreeTracer application.

    Usage:
        uv run treetracer             # native desktop window (default)
        uv run treetracer --browser   # browser mode with debug for development
    """
    browser_mode = "--browser" in sys.argv

    try:
        from . import NUM_THREADS
        from .logger import add_log
        from .callbacks import persistent_worker
        cpu_total = os.cpu_count() or 0
        add_log(
            f"Compute threads capped at {NUM_THREADS} of {cpu_total} cores. "
            f"Override via TREETRACER_NUM_THREADS=<n>."
        )

        # Spawn the persistent compute subprocess in a background thread.
        # Popen returns ~immediately; the actual Python boot + heavy
        # imports happen inside the subprocess in parallel with our own
        # GUI assembly below. By the time the user clicks Compute RF or
        # View consensus tree, the worker is sitting in its read loop ready to go.
        threading.Thread(
            target=persistent_worker.start,
            name="treetracer-worker-bootstrap",
            daemon=True,
        ).start()

        app = create_dash_app()
        register_callbacks(app)
        peartree_view.register_routes(app.server)

        if browser_mode:
            import webbrowser
            if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
                port = int(os.environ["_TREETRACER_PORT"])
                auth_token = os.environ.pop("_TREETRACER_AUTH_TOKEN")
            else:
                port = _pick_browser_port(8050)
                auth_token = secrets.token_urlsafe(32)
                os.environ["_TREETRACER_PORT"] = str(port)
                os.environ["_TREETRACER_AUTH_TOKEN"] = auth_token
            install_http_security(app.server, port=port, token=auth_token)
            peartree_view.peartree_api.set_server_connection(port, auth_token)
            if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
                url = f"http://127.0.0.1:{port}/?token={auth_token}"
                print(f"TreeTracer browser URL: {url}", flush=True)
                threading.Timer(1.0, lambda: webbrowser.open_new(url)).start()
            app.run(debug=True, host="127.0.0.1", port=port)
        else:
            import webview

            # macOS: the system menu bar reads its app name from the
            # running bundle's ``CFBundleName``, which for a plain
            # ``python -m treetracer`` launch is just "python3". Patch
            # the in-process info dict before pywebview spins up Cocoa
            # so the menu shows "TreeTracer" in dev. A properly bundled
            # .app overrides this via its own Info.plist.
            if sys.platform == "darwin":
                try:
                    from Foundation import NSBundle
                    bundle = NSBundle.mainBundle()
                    info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
                    info["CFBundleName"] = "TreeTracer"
                except Exception:
                    pass

            # Suppress Flask's per-request logging
            logging.getLogger("werkzeug").setLevel(logging.WARNING)

            auth_token = secrets.token_urlsafe(32)
            # Bind atomically on port 0 so concurrent instances never collide
            # and no local process can race the port before Flask binds.
            httpd = make_server("127.0.0.1", 0, app.server, threaded=True)
            port = httpd.server_port
            install_http_security(app.server, port=port, token=auth_token)
            peartree_view.peartree_api.set_server_connection(port, auth_token)

            server_thread = threading.Thread(
                target=httpd.serve_forever,
                name="treetracer-http-server",
                daemon=True,
            )
            server_thread.start()

            def _kill_process_tree():
                """Kill owned child processes (workers, helpers) then exit.

                ``os._exit(0)`` below is a HARD exit that bypasses every
                Python finalizer — including ``atexit`` handlers. Anything
                that needs cleanup on close (the tmp distmat directory, in
                particular) must be torn down explicitly here.
                """
                # Wipe the on-disk distmat tmpdir before the hard exit;
                # the atexit handler registered in state._ensure_tmpdir
                # would otherwise never run.
                try:
                    from . import state
                    state._cleanup_tmpdir()
                except Exception:
                    pass
                _terminate_owned_children()
                os._exit(0)

            def _on_closed():
                _kill_process_tree()

            # Catch SIGTERM / SIGINT so the tmpdir is wiped on:
            #   * macOS "Force Quit" from the dock (sends SIGTERM)
            #   * Ctrl-C in dev mode (sends SIGINT)
            # The window-close event already routes through _on_closed
            # → _kill_process_tree above, but those signal paths bypass
            # pywebview's closed-event entirely. Without explicit
            # handlers they'd hard-exit and leak the tmpdir again.
            import signal
            def _on_signal(signum, _frame):
                _kill_process_tree()
            try:
                signal.signal(signal.SIGTERM, _on_signal)
                signal.signal(signal.SIGINT, _on_signal)
            except (ValueError, AttributeError):
                # signal.signal only works on the main thread; on some
                # platforms SIGTERM may not be supported. In either
                # case fall back to the existing _on_closed path.
                pass

            # Expose the peartree JS API on this window so the View-consensus-tree
            # clientside callback can spawn sibling pywebview windows via
            # ``window.pywebview.api.open_peartree(uid, name)`` instead of
            # bouncing out to the system browser.
            window = webview.create_window(
                "TreeTracer", f"http://127.0.0.1:{port}/?token={auth_token}",
                width=1600, height=900,
                # Floor the window size so the user can't shrink it to
                # the point the navbar + plots get squeezed/distorted.
                # The layout needs comfortably more than the navbar's
                # 300px + the "sm" (768px) collapse breakpoint.
                min_size=(1100, 720),
                js_api=peartree_view.peartree_api,
                text_select=True,
            )
            # The api needs a handle on this window so it can re-focus
            # it when a peartree sibling window closes (Cocoa otherwise
            # leaves the app with no key window).
            peartree_view.peartree_api.set_main_window(window)
            window.events.closed += _on_closed
            from webview.menu import Menu, MenuAction
            app_menu = [
                Menu("File", [MenuAction("New Window", _launch_new_window)]),
            ]
            if sys.platform == "darwin":
                webview.start(_configure_macos_menu, (window, app_menu), menu=app_menu)
            else:
                webview.start(menu=app_menu)

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)

    # Fallback (reached when the try block above falls through, e.g.
    # an unexpected exception during pywebview startup). Same tmpdir
    # cleanup rationale as ``_kill_process_tree`` — ``os._exit`` skips
    # atexit handlers.
    try:
        from . import state
        state._cleanup_tmpdir()
    except Exception:
        pass
    _terminate_owned_children()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
