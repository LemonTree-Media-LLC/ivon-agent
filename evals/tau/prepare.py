# AI_OWNED
"""Materialize the pinned upstream release for run.sh's container build."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROFILE = json.loads(Path(__file__).with_name('profile.json').read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT / 'evals/upstream/tau-bench-v2')
    args = p.parse_args()
    if not args.source.exists():
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', PROFILE['upstream_release'],
                        PROFILE['upstream_repository'] + '.git', str(args.source)], check=True)
    revision = subprocess.check_output(['git', '-C', str(args.source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != PROFILE['upstream_revision']:
        raise SystemExit('Upstream checkout does not match the pinned release')
    destination = Path(__file__).with_name('vendor')
    destination.mkdir(exist_ok=True)
    paths = ['README.md', 'pyproject.toml', 'uv.lock', 'src', 'data/tau2/benchmarks',
             'data/tau2/domains', 'data/tau2/multilingual', 'data/tau2/multilingual_extensions',
             'data/tau2/task_subsets', 'data/tau2/judge_catalog', 'data/tau2/voice_design']
    with tempfile.TemporaryFile() as archive:
        subprocess.run(['git', '-C', str(args.source), 'archive', revision, *paths], stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(destination, filter='data')
    pins = {str(path.relative_to(destination)): hashlib.sha256(path.read_bytes()).hexdigest()
            for top in paths for path in ([destination / top] if (destination / top).is_file()
                                        else (destination / top).rglob('*')) if path.is_file()}
    (destination / 'source-pin.json').write_text(json.dumps({'revision': revision, 'files': pins}, indent=2) + '\n')
    print(json.dumps({'prepared': str(destination), 'revision': revision, 'pinned_files': len(pins)}))


if __name__ == '__main__':
    main()
