#!/usr/bin/env bash
set -euo pipefail

if [[ $(uname -sm) != 'Linux x86_64' ]]; then
    printf '%s\n' 'ACCESS packages target Linux x86-64.' >&2
    exit 1
fi

channel=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ! -s "$channel/linux-64.lock" ]]; then
    printf '%s\n' 'Run this installer from the extracted ACCESS Conda channel.' >&2
    exit 1
fi

conda_command=${CONDA_EXE:-conda}
conda_base=$("$conda_command" info --base)
environment=${1:-access}
if [[ ! "$environment" =~ ^[[:alnum:]][[:alnum:]_.-]*$ || "$environment" == base || "$environment" == root ]]; then
    printf '%s\n' 'Choose a new Conda environment name.' >&2
    exit 1
fi
spec=$(mktemp)
trap 'rm -f -- "$spec"' EXIT
"$conda_base/bin/python" - "$channel" "$spec" "$conda_command" "$environment" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

channel = Path(sys.argv[1])
environment = sys.argv[4]
info = json.loads(subprocess.check_output([sys.argv[3], 'info', '--json']))
if any((Path(directory) / environment).exists() for directory in info['envs_dirs']):
    raise SystemExit(f'Conda environment {environment!r} already exists. Pass a new name to install.sh.')
lock = (channel / 'linux-64.lock').read_text()
Path(sys.argv[2]).write_text(lock.replace('file://@ACCESS_CHANNEL@/', channel.as_uri() + '/'))
PY

"$conda_command" create --yes --no-default-packages --name "$environment" --file "$spec"
