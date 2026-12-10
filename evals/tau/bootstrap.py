# AI_OWNED
"""Install the upstream lock inside run.sh's container, then execute a harness module."""
import os
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    if not Path('/.dockerenv').exists():
        raise SystemExit('Use run.sh: tau agents and tests must run in a container')
    vendor = Path('/app/evals/tau/vendor')
    pin = json.loads((vendor / 'source-pin.json').read_text())
    profile = json.loads(Path(__file__).with_name('profile.json').read_text())
    if pin['revision'] != profile['upstream_revision']:
        raise SystemExit('Upstream revision mismatch; run evals.tau.prepare')
    for name, expected in pin['files'].items():
        if hashlib.sha256((vendor / name).read_bytes()).hexdigest() != expected:
            raise SystemExit('Upstream file changed: ' + name)
    envdir = '/tmp/tau-env'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                    'uv==0.9.18'], check=True, stdout=sys.stderr)
    subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', envdir], check=True)
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=envdir, TAU2_DATA_DIR=str(vendor / 'data'),
               PYTHONPATH='/app', LITELLM_LOCAL_MODEL_COST_MAP='True')
    subprocess.run(['uv', 'sync', '--frozen', '--no-dev', '--project', str(vendor)],
                   check=True, env=env, stdout=sys.stderr)
    os.execve(envdir + '/bin/python', [envdir + '/bin/python', '-m', *sys.argv[1:]], env)


if __name__ == '__main__':
    main()
