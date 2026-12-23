# AI_OWNED
"""The release command's refusals. Run with python -m unittest tests.test_release. Nothing here reaches a network."""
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
        self.assertEqual(release.compare(files, None), "new")
        self.assertEqual(release.compare(files, served), "published")
        self.assertEqual(release.compare(files, served[:1]), "conflict")
        self.assertEqual(release.compare(files, [{**row, "digests": {"sha256": "0"}} for row in served]), "conflict")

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
