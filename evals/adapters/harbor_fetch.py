# AI_OWNED
"""Fetch immutable Harbor packages in small batches, retaining upstream hashes."""
import asyncio
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4


async def retry(operation):
    for attempt in range(3):
        try:
            return await operation()
        except Exception as exc:
            if attempt == 2:
                raise
            print(f'Transfer retry {attempt + 1}: {type(exc).__name__}', flush=True)
            await asyncio.sleep(attempt + 1)


async def fetch(reference, output):
    if version('harbor') != '0.28.0':
        raise ValueError('Run ./evals.sh setup --backend harbor to install Harbor 0.28.0')
    if '@sha256:' not in reference:
        raise ValueError('An immutable dataset digest is required')
    from harbor.registry.client.package import PackageDatasetClient
    from harbor.tasks.client import TaskClient
    registry, tasks = PackageDatasetClient(), TaskClient()
    metadata = await retry(lambda: registry.get_dataset_metadata(reference))
    destination = Path(output) / metadata.name.split('/')[-1]
    destination.mkdir(parents=True, exist_ok=True)
    transfer = str(uuid4())
    completed = []
    # The upstream default is 100 concurrent transfers. Four per batch avoids
    # registry connection resets and still populates Harbor's immutable cache.
    for start in range(0, len(metadata.task_ids), 4):
        batch = metadata.task_ids[start:start + 4]
        result = await retry(lambda: tasks.download_tasks(
            batch, dataset_versions={t: metadata.dataset_version_id for t in batch},
            transfer_id=transfer))
        for task, downloaded in zip(batch, result.results, strict=True):
            shutil.copytree(downloaded.path, destination / task.name, dirs_exist_ok=True)
            completed.append({'name': task.name, 'ref': task.ref, 'content_hash': downloaded.content_hash})
        print(f'{metadata.name}: {len(completed)}/{len(metadata.task_ids)}', flush=True)
    await retry(lambda: registry.download_dataset_files(metadata, output_dir=destination, transfer_id=transfer))
    (destination / 'download-manifest.json').write_text(json.dumps({
        'reference': reference, 'resolved_version': metadata.version,
        'tasks': completed, 'status': 'complete'}, indent=2) + '\n')
    print(f'Complete: {destination}', flush=True)


if __name__ == '__main__':
    asyncio.run(fetch(sys.argv[1], sys.argv[2]))
