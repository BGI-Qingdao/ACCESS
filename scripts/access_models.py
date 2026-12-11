"""Download the released model files to the user's cache on first use."""

import fcntl
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen


CHECKPOINT_URL = 'https://github.com/BGI-Qingdao/ACCESS/releases/download/v2.3.0/best_model.pt'
CHECKPOINT_SHA256 = '46957444082f94b93322cbc4ea9e1eed7a3cd18924a63d0f9c94d27f5d3a79e4'
ESMC_REPO = 'biohub/ESMC-6B'
# This revision matches the model layout used for the released checkpoint.
ESMC_REVISION = '45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a'
ESMC_FILES = ['config.json', *(f'model-{index:05d}-of-00006.safetensors' for index in range(1, 7))]


def cache_root():
    parent = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return parent / 'access-ec'


def checkpoint_path():
    directory = cache_root() / '2.3.0'
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / 'best_model.pt'
    with (directory / '.download.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if checkpoint.is_file():
            return checkpoint
        print(f'Downloading ACCESS weights to {checkpoint}', file=sys.stderr)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as target:
            temporary = Path(target.name)
            try:
                with urlopen(CHECKPOINT_URL, timeout=120) as source:
                    while chunk := source.read(1024 * 1024):
                        target.write(chunk)
                        digest.update(chunk)
                target.flush()
                if digest.hexdigest() != CHECKPOINT_SHA256:
                    raise ValueError('Checksum mismatch for the downloaded ACCESS checkpoint')
                temporary.replace(checkpoint)
            finally:
                temporary.unlink(missing_ok=True)
    return checkpoint


def encoder_path():
    from huggingface_hub import snapshot_download

    directory = cache_root() / 'huggingface'
    snapshot = directory / 'models--biohub--ESMC-6B' / 'snapshots' / ESMC_REVISION
    if all((snapshot / filename).is_file() for filename in ESMC_FILES):
        return snapshot
    print(f'Downloading ESMC-6B to {directory} (about 25 GB)', file=sys.stderr)
    snapshot = Path(snapshot_download(
        repo_id=ESMC_REPO, revision=ESMC_REVISION, cache_dir=directory, allow_patterns=ESMC_FILES,
    ))
    if not all((snapshot / filename).is_file() for filename in ESMC_FILES):
        raise FileNotFoundError(f'Incomplete ESMC-6B snapshot at {snapshot}')
    return snapshot
