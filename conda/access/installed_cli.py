"""Dispatch installed commands to the same entry points as the source tree."""

import os
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    _, command, *args = sys.argv
    sys.argv = [command, *args]
    os.environ.setdefault('PYTHONUNBUFFERED', '1')
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(variable, '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    if command == 'access-predict':
        sys.path.insert(0, str(root / 'inference'))
        from predict_pdb import main as predict

        predict(use_model_cache=True)
    elif command == 'access-prepare':
        sys.path.insert(0, str(root / 'data'))
        from data_prepare import main as prepare

        prepare(use_model_cache=True)
    else:
        entry = root / 'training' / 'train_amp.py'
        os.execv(sys.executable, [sys.executable, str(entry), *args])


if __name__ == '__main__':
    main()
