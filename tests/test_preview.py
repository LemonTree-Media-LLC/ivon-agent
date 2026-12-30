# AI_OWNED
"""Native preview tests use temporary sites and no model credentials."""
from contextlib import ExitStack, closing
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from ivon.native import project_tools
from ivon.preview import Preview, request, snapshot


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.dict(os.environ, {"IVON_PREVIEW_ORIGIN": ""}))
        self.root = Path(temporary.name).resolve()
        self.site = self.root / "site"
        self.site.mkdir()
        (self.site / "index.html").write_text('<button>Change</button><script src="app.js"></script>')
        (self.site / "app.js").write_text("document.querySelector('button').onclick = () => document.body.style.background='red'")
        self.worker = Mock()
        self.worker.request.side_effect = lambda method, params: snapshot(params["folder"])
        contexts.enter_context(patch("ivon.preview.Path.cwd", return_value=self.root))
        self.preview = Preview(self.worker, {})
        self.addCleanup(self.preview.stop)

    def test_preview_is_scoped_verified_and_expires_on_close(self):
        (self.site / ".private.js").write_text("private")
        (self.root / "outside.js").write_text("outside")
        (self.site / "link.js").symlink_to(self.root / "outside.js")
        result = self.preview.run("start", "site")
        site = self.preview.state["preview"]
        self.assertIn(site["url"], result)
        self.assertIn(b"Change", request(site, site["path"]))
        for denied in ["../outside.js", "%2e%2e/outside.js", "link.js", ".private.js"]:
            with self.assertRaisesRegex(ValueError, "404"):
                request(site, site["path"] + denied)
        resumed = Preview(self.worker, self.preview.state.copy())
        self.assertIn("preview", resumed.state)
        self.preview.stop()
        self.assertNotIn("preview", Preview(self.worker, resumed.state).state)

    def test_forwarded_link_must_reach_the_right_site(self):
        with patch.dict(os.environ, {"IVON_PREVIEW_ORIGIN": "https://{port}.example.test"}), \
             patch("ivon.preview.http.client.HTTPSConnection") as connect:
            response = connect.return_value.getresponse.return_value
            response.status = 200
            response.getheader.return_value = None
            with self.assertRaisesRegex(ValueError, "no longer serves"):
                self.preview.run("start", "site")
            self.assertNotIn("preview", self.preview.state)

    def test_missing_script_or_escape_never_returns_a_link(self):
        with self.assertRaisesRegex(ValueError, "inside the workspace"):
            self.preview.run("start", "..")
        with patch("ivon.preview.Path.home", return_value=self.root), self.assertRaisesRegex(ValueError, "home"):
            self.preview.run("start", ".")
        (self.site / "app.js").unlink()
        with self.assertRaisesRegex(ValueError, "app.js returned HTTP 404"):
            self.preview.run("start", "site")
        self.assertNotIn("preview", self.preview.state)

    @unittest.skipUnless(os.getenv("IVON_TEST_BROWSER"), "install the preview extra and Chromium")
    def test_browser_checks_a_control_compares_frames_and_surfaces_errors(self):
        first = self.preview.run("check", "site")
        self.assertTrue(first.ok, first.output)
        second = self.preview.run("check", click="button")
        self.assertTrue(second.ok, second.output)
        frames = [part for part in second.metadata["attachments"] if part["type"] == "input_image"]
        self.assertEqual(len(frames), 2)
        self.assertNotEqual(*frames)
        (self.site / "app.js").write_text("throw new Error('broken scene')")
        failure = self.preview.run("check")
        self.assertFalse(failure.ok)
        self.assertIn("broken scene", failure.output)

    @unittest.skipUnless(os.getenv("IVON_TEST_NATIVE_ROOT"), "set IVON_TEST_NATIVE_ROOT for the packaged sandbox")
    def test_private_snapshot_rpc(self):
        with tempfile.TemporaryDirectory(dir=os.environ["IVON_TEST_NATIVE_ROOT"]) as tmp:
            root = Path(tmp)
            for folder in ("project", "scratch", "config"):
                (root / folder).mkdir()
            (root / "project/index.html").write_text("hello")
            with closing(project_tools(root / "project", root / "scratch", root / "config", [root / "config"])) as server:
                server.start()
                self.assertIn("index.html", server.request("ivon/preview", {"folder": "."}))
                self.assertNotIn("ivon/preview", [tool["name"] for tool in server.list_tools()])
