# AI_OWNED
"""The release command's refusals. Run with python -m unittest tests.test_release. Nothing here reaches a network."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)

    def artifacts(self, extra: dict[str, str]):
        files = {"ivon/cli.py": "main = None\n", "agent_loop/__init__.py": "", **dict.fromkeys(release.LEGAL, "terms\n"), **extra}
        with zipfile.ZipFile(self.out / "ivon_agent-9.9.9-py3-none-any.whl", "w") as wheel:
            for name, text in {**files, "ivon_agent-9.9.9.dist-info/METADATA": "Name: ivon-agent\n"}.items():
                wheel.writestr(name, text)
        with tarfile.open(self.out / "ivon_agent-9.9.9.tar.gz", "w:gz") as sdist:
            for name, text in {**files, "PKG-INFO": "Name: ivon-agent\n"}.items():
                info = tarfile.TarInfo("ivon_agent-9.9.9/" + name)
                info.size = len(text)
                sdist.addfile(info, io.BytesIO(text.encode()))
        return sorted(self.out.iterdir())

    def problems(self, extra, tracked=("ivon/cli.py", "agent_loop/__init__.py")):
        return release.problems(self.artifacts(extra), {*tracked, *release.LEGAL, *extra})

    def test_a_clean_package_has_no_problems(self):
        self.assertEqual(self.problems({}), [])

    def test_files_outside_the_package_are_refused(self):
        found = self.problems({"evals/README.md": "scores"})
        self.assertEqual(len(found), 2)
        self.assertIn("evals/README.md is not part of the package", found[0])

    def test_untracked_files_are_refused(self):
        found = release.problems(self.artifacts({"ivon/notes.py": ""}), {"ivon/cli.py", "agent_loop/__init__.py", *release.LEGAL})
        self.assertIn("ivon/notes.py is not in git", found[0])

    def test_the_licence_and_the_upstream_notices_travel_with_both_files(self):
        with patch.object(release, "LEGAL", release.LEGAL[1:]):  # built without the first of them
            files = self.artifacts({})
        found = release.problems(files, {"ivon/cli.py", "agent_loop/__init__.py", *release.LEGAL})
        self.assertEqual([line.partition(": ")[2] for line in found], ["LICENSE is missing"] * 2)

    def test_private_text_is_named_and_never_repeated(self):
        for secret in ("/home/" + "someone/project", "sk-" + "a1B2" * 8, "pypi-" + "AgEIcHlwaS5vcmc" * 3, "-----BEGIN RSA " + "PRIVATE KEY-----"):
            found = self.problems({"ivon/x.py": f"value = '{secret}'\n"})
            self.assertIn("ivon/x.py:1", found[0])
            self.assertNotIn(secret, " ".join(found))

    def test_a_published_version_is_never_replaced(self):
        files = self.artifacts({})
        served = [{"filename": f.name, "digests": {"sha256": hashlib.sha256(f.read_bytes()).hexdigest()}} for f in files]
        self.assertEqual(release.unpublished(files, None), files)
        self.assertEqual(release.unpublished(files, served), [])
        with self.assertRaisesRegex(ValueError, "other bytes"):
            release.unpublished(files, [{**row, "digests": {"sha256": "0"}} for row in served])

    def release(self, *argv, served=(), token="pypi-x"):
        """Run the command with the build, the network and every tool replaced. Returns its exit code and the tools it ran."""
        ran, answers = [], list(served)

        def run(*args, **_):
            ran.append(args)
            if args[:2] == ("uv", "build"):
                self.out = Path(args[args.index("--out-dir") + 1])
                self.built = self.artifacts({})
        with patch.object(release, "run", run), patch.object(release, "problems", return_value=[]), patch.object(release, "git", return_value=""), \
             patch.object(release, "served", side_effect=lambda _: answers.pop(0)(self.built)), patch.dict(os.environ, {"UV_PUBLISH_TOKEN": token}), \
             patch.object(release.time, "sleep"), patch("sys.argv", ["release.py", *argv]), redirect_stdout(io.TextIOWrapper(io.BytesIO())), \
             redirect_stderr(io.StringIO()) as err:
            try:
                code = release.main()
            except SystemExit as stop:
                code = stop.code
        self.err = err.getvalue()
        return code, ran

    @staticmethod
    def rows(files):
        return [{"filename": f.name, "digests": {"sha256": release.digest(f)}} for f in files]

    def test_a_half_finished_upload_sends_only_the_missing_file(self):
        code, ran = self.release("--upload", served=[lambda built: self.rows(built[:1]), self.rows])
        published = [args[2:] for args in ran if args[:2] == ("uv", "publish")]
        self.assertEqual((code, [[Path(name).suffix for name in names] for names in published]), (0, [[".gz"]]))

    def test_a_half_finished_upload_of_other_bytes_is_not_completed(self):
        code, ran = self.release("--upload", served=[lambda built: [{**row, "digests": {"sha256": "0"}} for row in self.rows(built[:1])]])
        self.assertEqual((code, [args for args in ran if args[:2] == ("uv", "publish")]), (1, []))
        self.assertIn("raise the version", self.err)

    def test_the_project_sandbox_is_checked_on_every_python(self):
        code, ran = self.release(served=[lambda _: None])
        verify = next(args for args in ran if "tests.verify_package" in args)
        self.assertIn("--sandbox", verify)
        self.assertEqual((code, [verify[i + 1] for i, arg in enumerate(verify) if arg == "--python"]), (0, [*release.PYTHONS, *release.SYSTEM_PYTHONS]))

    def test_an_upload_cannot_skip_a_python(self):
        code, ran = self.release("--upload", "--python", "3.12")
        self.assertEqual((code, ran), (2, []))
        self.assertIn("--python", self.err)

    def test_upload_needs_a_licence_main_and_a_token(self):
        with patch.dict(os.environ), patch.object(release, "git", return_value="abc"), patch.object(release, "ROOT", self.out):
            os.environ.pop("UV_PUBLISH_TOKEN", None)
            self.assertIn("LICENSE", release.upload_blocker())
            (self.out / "LICENSE").write_text("terms")
            self.assertIn("uncommitted", release.upload_blocker())
        states = {("status", "--porcelain"): "", ("rev-parse", "HEAD"): "a", ("rev-parse", "origin/main"): "b"}
        with patch.dict(os.environ), patch.object(release, "git", side_effect=lambda *a: states.get(a, "")), patch.object(release, "ROOT", self.out):
            os.environ.pop("UV_PUBLISH_TOKEN", None)
            self.assertIn("origin/main", release.upload_blocker())
            states["rev-parse", "HEAD"] = "b"
            self.assertIn("UV_PUBLISH_TOKEN", release.upload_blocker())
            os.environ["UV_PUBLISH_TOKEN"] = "pypi-x"
            self.assertIsNone(release.upload_blocker())


if __name__ == "__main__":
    unittest.main()
