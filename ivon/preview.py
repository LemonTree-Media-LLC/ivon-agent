"""Native static previews. Only the sandbox worker reads project files."""
import base64
from collections import deque
import http.client
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
from urllib.parse import quote, unquote, urljoin, urlsplit


def snapshot(folder):
    """Run inside the project sandbox. Keep the encoded reply below the MCP limit."""
    root = Path.cwd()
    site = root / folder
    if (not site.is_relative_to(root) or site == Path.home() or site != site.resolve(strict=True)
            or any(p.startswith(".") for p in site.relative_to(root).parts)):
        raise ValueError("select a site folder inside the workspace, never the home directory")
    if (site / "index.html").is_symlink() or not (site / "index.html").is_file():
        raise ValueError("site folder needs index.html")
    assets = {}
    remaining = 10 * 1024 * 1024
    for directory, children, files in os.walk(site):
        children[:] = [d for d in children if not d.startswith(".") and d != "node_modules"]
        for name in files:
            path = Path(directory) / name
            if name.startswith(".") or path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() not in {".html", ".css", ".js", ".mjs", ".svg", ".png", ".webp", ".jpg",
                                           ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".wasm", ".glb", ".gltf"}:
                continue
            with path.open("rb") as stream:
                data = stream.read(remaining + 1)
            remaining -= len(data)
            if remaining < 0 or len(assets) >= 512:
                raise ValueError("select a smaller site (up to 512 assets and 10 MiB)")
            assets[path.relative_to(site).as_posix()] = base64.b64encode(data).decode()
    return assets


def serve():
    """A short-lived, isolated Python process. Serve only the immutable bytes from stdin."""
    assets = json.load(sys.stdin)
    prefix = "/" + secrets.token_urlsafe(24) + "/"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            name = unquote(path[len(prefix):]) or "index.html"
            if not path.startswith(prefix) or name not in assets:
                return self.send_error(404)
            data = base64.b64decode(assets[name])
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Ivon-Preview", prefix)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self' data: blob: 'unsafe-inline'; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; worker-src 'none'")
            self.end_headers()
            self.wfile.write(data)

        def do_DELETE(self):
            if self.path != prefix:
                return self.send_error(404)
            self.send_response(204)
            self.end_headers()
            self.server.shutdown()

    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            print(json.dumps({"port": server.server_port, "path": prefix}), flush=True)
            timer = threading.Timer(1800, server.shutdown)
            timer.daemon = True
            timer.start()
            server.serve_forever(poll_interval=0.1)
    except OSError as error:
        print(json.dumps({"error": str(error)}), flush=True)


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and (source := dict(attrs).get("src")):
            self.sources.append(source)


def request(site, path, method="GET", *, host=None):
    connection = (http.client.HTTPSConnection(host, timeout=5) if host else
                  http.client.HTTPConnection("127.0.0.1", site["port"], timeout=3))
    try:
        connection.request(method, path)
        response = connection.getresponse()
        if response.status >= 300:
            raise ValueError(f"{method} {path} returned HTTP {response.status}")
        if method == "GET" and response.getheader("X-Ivon-Preview") != site["path"]:
            raise ValueError("this URL no longer serves the selected preview")
        return response.read(10 * 1024 * 1024)
    finally:
        connection.close()


def verify(site):
    # The deployment configures forwarding. Never accept a destination from tool arguments.
    origin = os.environ.get("IVON_PREVIEW_ORIGIN", "").replace("{port}", str(site["port"]))
    host = urlsplit(origin).netloc
    if origin and (not host or "@" in host or origin != "https://" + host):
        raise ValueError("IVON_PREVIEW_ORIGIN must be an HTTPS origin")
    page = Scripts()
    page.feed(request(site, site["path"], host=host).decode())
    if len(page.sources) > 512:
        raise ValueError("too many scripts in index.html")
    for src in dict.fromkeys(page.sources):
        path = urljoin(site["path"], src).split("#", 1)[0]
        if not path.startswith(site["path"]):
            raise ValueError(f"preview needs a site-relative script: {src}")
        request(site, quote(path, safe="/?%&="), host=host)
    site["url"] = (origin or f"http://127.0.0.1:{site['port']}") + site["path"]


def capture(url, click):
    from agent_loop.images import convert
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise ValueError("install ivon-agent[preview] and run playwright install chromium") from None
    errors = deque(maxlen=5)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(chromium_sandbox=True)
        page = browser.new_page(viewport={"width": 960, "height": 540}, service_workers="block", accept_downloads=False)
        page.set_default_timeout(5000)
        page.context.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url) else route.abort())
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("response", lambda resp: errors.append(f"{resp.url} HTTP {resp.status}") if resp.status >= 400 else None)
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.on("requestfailed", lambda req: errors.append(f"{req.url} {req.failure}"))
        page.goto(url, wait_until="load")
        if click:
            page.locator(click).click()
        frame = convert(page.screenshot(timeout=5000))
        browser.close()
    return frame, list(errors)


class Preview:
    def __init__(self, server, state):
        self.server, self.state = server, state
        self.resume = ""
        if site := state.get("preview"):
            try:
                verify(site)
                self.resume = f" At resume this preview loaded: {site['url']}"
            except (OSError, ValueError, http.client.HTTPException):
                state.pop("preview")
                self.resume = " At resume the old preview was stopped."

    def tool(self):
        from agent_loop.tools import Tool
        return Tool("preview_site", "Start or refresh a 30-minute static preview from a folder with index.html. "
                    "Check before and after edits for comparable screenshots, JS errors and optional control click. "
                    "Each refresh replaces the URL. Distinguish written, loaded and visually inspected. "
                    "Stop closes the link." + self.resume,
                    {"type": "object", "properties": {
                        "action": {"type": "string", "enum": ["start", "check", "stop"]},
                        "folder": {"type": "string"}, "click": {"type": "string", "description": "CSS selector"}},
                     "required": ["action"], "additionalProperties": False}, self.run)

    def stop(self):
        if site := self.state.get("preview"):
            try:
                request(site, site["path"], "DELETE")
            except ConnectionRefusedError:
                pass  # Already expired.
            self.state.pop("preview")

    def run(self, action, folder=None, click=None):
        from agent_loop.tools import ToolResult
        if action == "stop":
            self.stop()
            return "Preview stopped."
        old = self.state.get("preview", {})
        folder = folder or old.get("folder")
        if action not in ("start", "check") or not folder:
            raise ValueError("choose start or check and supply a site folder")
        assets = self.server.request("ivon/preview", {"folder": folder})
        self.stop()
        site = launch(assets)
        self.state["preview"] = site
        try:
            verify(site)
        except Exception:
            self.stop()
            raise
        url = f"http://127.0.0.1:{site['port']}" + site["path"]
        site["folder"] = folder
        message = f"Loaded index.html and local scripts. Preview for 30 minutes: {site['url']}"
        if old.get("folder") == folder and old.get("frame"):
            site["frame"] = old["frame"]
        if action == "start":
            return message + " No visual check yet."
        try:
            frame, errors = capture(url, click)
        except Exception as error:
            return ToolResult(False, f"{message} Browser check failed: {error}")
        parts = []
        if "frame" in site:
            parts.extend([{"type": "input_text", "text": "Previous check"}, *site["frame"]])
        site["frame"] = frame
        parts.extend([{"type": "input_text", "text": "Current check"}, *frame])
        report = "\n".join(errors) if errors else "No browser errors observed."
        return ToolResult(not errors, f"{message} Inspect attached frames. {report}", {"attachments": parts})


def launch(assets):
    # Print mode exits before the user can open the link. Let this snapshot outlive it.
    child = subprocess.Popen([sys.executable, "-I", "-S", __file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, start_new_session=True, text=True, env={})
    threading.Thread(target=child.wait, daemon=True).start()
    with child.stdout:
        with child.stdin:
            json.dump(assets, child.stdin)
        site = json.loads(child.stdout.readline())
    if "error" in site:
        raise ValueError(f"preview could not listen on loopback: {site['error']}")
    return site


if __name__ == "__main__":
    serve()
