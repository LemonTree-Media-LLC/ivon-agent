# AI_OWNED
"""Release Ivon to PyPI: build, check the built files, install and drive them, and only then upload.

    python3 scripts/release.py            everything except the upload
    python3 scripts/release.py --upload   also upload, from a clean origin/main with a LICENSE file

Needs a uv recent enough to install the final release of every Python below. The upload reads
UV_PUBLISH_TOKEN, a PyPI token scoped to the ivon-agent project, from the environment and never prints it. A version PyPI already has is never replaced: raise `version` in
pyproject.toml instead. After an upload that stopped half way, running it again sends only the missing
file; after a successful one it changes nothing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
PROJECT = "ivon-agent"
TWINE = "twine==7.0.0"
PYTHONS = ("3.10", "3.11", "3.12", "3.13", "3.14")
# The system's own, where present: Debian's look into a package folder that all its versions share.
SYSTEM_PYTHONS = tuple(path for version in PYTHONS if os.access(path := f"/usr/bin/python{version}", os.X_OK))
CONTENTS = re.compile(r"(ivon|agent_loop)/|(README\.md|LICENSE|NOTICE|pyproject\.toml|\.gitignore|PKG-INFO)$|ivon_agent-[^/]+\.dist-info/")
GENERATED = re.compile(r"PKG-INFO$|ivon_agent-[^/]+\.dist-info/")
LEGAL = ("LICENSE", "NOTICE", *(f"agent_loop/licenses/codex/{name}" for name in ("LICENSE", "NOTICE", "CHANGES.md")))
PRIVATE = {
    "a personal path": re.compile(r"/(?:home|Users)/[a-z][\w.-]*/"),
    "a key": re.compile(r"\b(?:sk-[\w-]{20,}|pypi-[\w-]{20,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|AKIA[A-Z0-9]{16}|dp\.\w+\.\w{20,}|AIza[\w-]{30,})"),
    "a private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "an email address": re.compile(r"\b[\w.+-]+@(?:gmail|outlook|icloud|yahoo|hotmail)\.com\b"),
    "a secret store name": re.compile(r"\bdoppler\b", re.IGNORECASE),
    "a private address": re.compile(r"\b(?:100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b"),
}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def run(*args: str, **kwargs) -> None:
    subprocess.run(args, cwd=ROOT, check=True, **kwargs)


def members(artifact: Path) -> dict[str, bytes]:
    """The files of a wheel or sdist by their path in the repository."""
    if artifact.suffix == ".whl":
        with zipfile.ZipFile(artifact) as archive:
            return {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    with tarfile.open(artifact) as archive:
        return {member.name.split("/", 1)[1]: archive.extractfile(member).read() for member in archive if member.isfile()}


def problems(artifacts: list[Path], tracked: set[str]) -> list[str]:
    """Everything in the built files that must not be published. Names the place, never the text."""
    found = []
    for artifact in artifacts:
        files = members(artifact)
        shipped = {name.partition(".dist-info/licenses/")[2] or name for name in files}
        found += [f"{artifact.name}: {name} is missing" for name in LEGAL if name not in shipped]
        for name, data in files.items():
            where = f"{artifact.name}: {name}"
            if not CONTENTS.match(name):
                found.append(f"{where} is not part of the package")
            elif name not in tracked and not GENERATED.match(name):
                found.append(f"{where} is not in git")
            for number, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
                found += [f"{where}:{number} holds {what}" for what, pattern in PRIVATE.items() if pattern.search(line)]
    return found


def served(version: str) -> list[dict] | None:
    """PyPI's files for this version, or None when it has none."""
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{PROJECT}/{version}/json", timeout=30) as response:
            return json.load(response)["urls"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpublished(artifacts: list[Path], files: list[dict] | None) -> list[Path]:
    """The files PyPI still lacks. Refuses when it holds one of them with other bytes."""
    known = {row["filename"]: row["digests"]["sha256"] for row in files or []}
    if changed := [path.name for path in artifacts if known.get(path.name, digest(path)) != digest(path)]:
        raise ValueError(f"PyPI has {', '.join(changed)} with other bytes; raise the version in pyproject.toml")
    return [path for path in artifacts if path.name not in known]


def upload_blocker() -> str | None:
    if not (ROOT / "LICENSE").is_file():
        return "there is no LICENSE file; the owner chooses the licence before anything is published"
    if git("status", "--porcelain"):
        return "the checkout has uncommitted changes"
    git("fetch", "--quiet", "origin", "main")
    if git("rev-parse", "HEAD") != git("rev-parse", "origin/main"):
        return "HEAD is not origin/main"
    if not os.environ.get("UV_PUBLISH_TOKEN"):
        return "UV_PUBLISH_TOKEN is not set"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upload", action="store_true", help="publish to PyPI after every check has passed")
    parser.add_argument("--python", action="append", help=f"Python to test on; repeatable (default: {' '.join(PYTHONS + SYSTEM_PYTHONS)})")
    args = parser.parse_args()
    if args.upload and args.python:
        parser.error("--upload checks every supported Python; leave out --python")
    sys.stdout.reconfigure(line_buffering=True)  # in order with the tools it runs
    if args.upload and (reason := upload_blocker()):
        print(f"release: refusing to upload: {reason}", file=sys.stderr)
        return 1
    clean = {key: value for key, value in os.environ.items() if key != "UV_PUBLISH_TOKEN"}  # only the upload sees the token
    with tempfile.TemporaryDirectory(prefix="ivon-release-") as tmp:
        run("uv", "build", "--quiet", "--no-sources", "--out-dir", tmp, env=clean)
        artifacts = sorted([*Path(tmp).glob("*.whl"), *Path(tmp).glob("*.tar.gz")])
        version = artifacts[0].name.split("-")[1].removesuffix(".tar.gz")
        for path in artifacts:
            print(f"{path.name}  sha256 {digest(path)}  {path.stat().st_size} bytes")
        if found := problems(artifacts, set(git("ls-files").splitlines())):
            print("release: these must not be published:\n  " + "\n  ".join(found), file=sys.stderr)
            return 1
        try:
            missing = unpublished(artifacts, served(version))
        except ValueError as error:
            print(f"release: {error}", file=sys.stderr)
            return 1
        if not missing:
            print(f"{PROJECT} {version} is already on PyPI with these bytes; nothing to do")
            return 0
        if missing != artifacts:
            print(f"An earlier upload stopped half way; PyPI still lacks {', '.join(path.name for path in missing)}")
        names = [str(path) for path in artifacts]
        run("uvx", "--quiet", TWINE, "check", "--strict", *names, env=clean)
        pythons = [part for version_name in args.python or PYTHONS + SYSTEM_PYTHONS for part in ("--python", version_name)]
        run(sys.executable, "-m", "tests.verify_package", *names, *pythons, "--sandbox", env=clean)
        if not args.upload:
            print(f"{PROJECT} {version} is ready; nothing was uploaded")
            return 0
        run("uv", "publish", *map(str, missing))
        for _ in range(30):  # PyPI's cache may keep the earlier 404 for a few minutes
            if not unpublished(artifacts, served(version)):
                print(f"Published https://pypi.org/project/{PROJECT}/{version}/")
                return 0
            time.sleep(10)
    print(f"release: uploaded, but PyPI does not show these files yet; check https://pypi.org/project/{PROJECT}/{version}/", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
