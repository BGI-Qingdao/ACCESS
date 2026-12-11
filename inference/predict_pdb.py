#!/usr/bin/env python3
"""Predict EC numbers end to end from a directory of protein PDB files.

Supply --pdb_dir and --output_dir. All model, GPU, dtype, batching and recovery
options are inherited from the existing bulk inference engine.
"""
from __future__ import annotations
import os
from pathlib import Path
import sys

from bulk_inference import parser as engine_parser

ENGINE = Path(__file__).resolve().with_name('bulk_inference.py')


def build_command(argv, *, use_model_cache=False):
    parser = engine_parser()
    parser.description = __doc__
    parser.set_defaults(pdb_dir=None, output_dir=None)
    if use_model_cache:
        parser.set_defaults(model=os.environ.get('ACCESS_CHECKPOINT'),
                            esmc_model_dir=os.environ.get('ESMC6B_MODEL_DIR'))
    args = parser.parse_args(argv)
    if not args.output_dir:
        parser.error('--output_dir is required; use a separate output directory for each dataset')
    if args.stage or args.work or args.batch_output or args.worker_rank != 0:
        parser.error('Private worker options are managed by the inference engine')
    output = Path(args.output_dir).expanduser().resolve()
    normalized = ['--output_dir', str(output)]
    if args.merge_only:
        if not (output / 'batches').is_dir():
            parser.error(f'No batch results found in {output}')
    else:
        if not args.pdb_dir:
            parser.error('--pdb_dir is required for prediction')
        source = Path(args.pdb_dir).expanduser().resolve()
        if not source.is_dir():
            parser.error(f'PDB directory does not exist: {source}')
        if source == output or source in output.parents or output in source.parents:
            parser.error('PDB input and output must be separate directory trees')
        normalized += ['--pdb_dir', str(source)]
        if use_model_cache:
            from access_models import checkpoint_path, encoder_path

            normalized += ['--model', args.model or str(checkpoint_path()),
                           '--esmc_model_dir', args.esmc_model_dir or str(encoder_path())]
    return [sys.executable, '-u', str(ENGINE), *argv, *normalized]


def main(*, use_model_cache=False):
    command = build_command(sys.argv[1:], use_model_cache=use_model_cache)
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
