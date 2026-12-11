#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
channel=${1:-"$repo/results/conda-channel"}
mkdir -p -- "$channel"
channel=$(cd -- "$channel" && pwd)
work=$(mktemp -d "$(dirname -- "$channel")/.access-conda-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

rattler-build build --recipe-dir "$repo/conda" --target-platform linux-64 \
    --output-dir "$work/packages" --package-format conda --test skip -c conda-forge

for platform in linux-64 noarch; do
    install -d "$channel/$platform"
    install -m644 "$work/packages/$platform/repodata.json" "$work/packages/$platform/"*.conda "$channel/$platform/"
done

conda_command=${CONDA_EXE:-conda}
conda_base=$("$conda_command" info --base)
"$conda_base/bin/python" - "$channel" "$work/pixi.toml" <<'PY'
import json
import sys
from pathlib import Path

channel = Path(sys.argv[1])
channels = [channel.as_uri(), 'pytorch', 'nvidia',
            'https://west.rosettacommons.org/pyrosetta/conda/release', 'conda-forge']
Path(sys.argv[2]).write_text(f'''[workspace]
name = "access-conda"
channels = {json.dumps(channels)}
platforms = [{{ name = "linux-64-cuda-11-8", subdir = "linux-64", cuda = "11.8" }}]

[dependencies]
access = "==2.3.0"
''')
PY

pixi lock --manifest-path "$work/pixi.toml"
pixi workspace export conda-explicit-spec --manifest-path "$work/pixi.toml" "$work/lock"
"$conda_base/bin/python" - "$channel" "$work/lock" <<'PY'
import sys
from pathlib import Path

channel = Path(sys.argv[1])
lock, = Path(sys.argv[2]).glob('*.txt')
contents = lock.read_text().replace(channel.as_uri() + '/', 'file://@ACCESS_CHANNEL@/')
(channel / 'linux-64.lock').write_text(contents)
PY
install -m755 "$repo/conda/install.sh" "$channel/install.sh"
