#!/usr/bin/env python3
"""Migrate completed ACCESS outputs to EC/confidence + CA-quality format.

Prepare a complete replacement batch tree in writable output root, validate it
against the transformed aggregate, preserve originals, then atomically rename
individual files/directories. No protein features or models are recomputed.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil

from result_format import (FORMAT_VERSION, PRED_COLUMNS, ERROR_COLUMNS,
                           LEGACY_PRED_COLUMNS, prediction_row,
                           prediction_labels, structure_quality, ZERO_LABEL)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic_json(path, value):
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def transform_row(row):
    labels = prediction_labels(row['pred_label'])
    if 'confidence_score' in row:
        confidence = json.loads(row['confidence_score'])
    else:
        confidence = {entry.rsplit('/',1)[0]: float(entry.rsplit('/',1)[1])
                      for entry in row['pred_label'].split(';') if entry != ZERO_LABEL}
    return prediction_row(row['protein_name'], labels, confidence,
                          row['mean_CA_pLDDT'], row['length'], row['key_positions'])


def transform_predictions(source, destination):
    count = 0
    quality = Counter()
    with source.open(encoding='utf-8', newline='') as stream, destination.open('w', encoding='utf-8', newline='') as target:
        reader = csv.DictReader(stream, delimiter='\t')
        if reader.fieldnames not in [LEGACY_PRED_COLUMNS, PRED_COLUMNS]:
            raise ValueError(f'Unknown predictions schema: {source}: {reader.fieldnames}')
        writer = csv.writer(target, delimiter='\t')
        writer.writerow(PRED_COLUMNS)
        for row in reader:
            values = transform_row(row)
            writer.writerow(values)
            quality[values[3]] += 1
            count += 1
        target.flush()
        os.fsync(target.fileno())
    return count, dict(quality)


def transform_errors(source, destination):
    count = 0
    with source.open(encoding='utf-8', newline='') as stream, destination.open('w', encoding='utf-8', newline='') as target:
        reader = csv.DictReader(stream, delimiter='\t')
        if reader.fieldnames not in [ERROR_COLUMNS, ['protein_name','pdb_path','stage','error']]:
            raise ValueError(f'Unknown errors schema: {source}')
        writer = csv.writer(target, delimiter='\t')
        writer.writerow(ERROR_COLUMNS)
        for row in reader:
            writer.writerow([row[key] for key in ERROR_COLUMNS])
            count += 1
        target.flush()
        os.fsync(target.fileno())
    return count


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def clone_file(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        # Root-owned cluster files may disallow hardlinks; readable copies work.
        shutil.copy2(source, destination)


def merge_predictions(batches, destination):
    count = 0
    with destination.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(PRED_COLUMNS)
        for batch in batches:
            with (batch/'predictions.tsv').open(encoding='utf-8', newline='') as source:
                reader = csv.DictReader(source, delimiter='\t')
                if reader.fieldnames != PRED_COLUMNS:
                    raise ValueError(f'Unexpected transformed schema: {batch}')
                for row in reader:
                    writer.writerow([row[key] for key in PRED_COLUMNS])
                    count += 1
        stream.flush()
        os.fsync(stream.fileno())
    return count


def prepare(root, stage):
    stage.mkdir(exist_ok=True)
    summary = read_json(root/'summary.json')
    source_batches = sorted((root/'batches').glob('batch_*'))
    if len(source_batches) != summary['batches']:
        raise ValueError('Batch count does not match summary')
    prepared = stage/'batches'
    prepared.mkdir(exist_ok=True)
    successes = failures = 0
    quality = Counter()
    for number, source in enumerate(source_batches, 1):
        marker = read_json(source/'complete.json')
        for filename, size in marker['files'].items():
            if (source/filename).stat().st_size != size:
                raise ValueError(f'Original batch file truncated/modified: {source/filename}')
        destination = prepared/source.name
        ready = destination/'complete.json'
        if not ready.exists():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(source, destination, copy_function=clone_file,
                            ignore=shutil.ignore_patterns('predictions.tsv','errors.tsv','complete.json'))
            rows, qualities = transform_predictions(source/'predictions.tsv', destination/'predictions.tsv')
            errors = transform_errors(source/'errors.tsv', destination/'errors.tsv')
            if rows != marker['predicted'] or errors != marker['failed'] or rows+errors != marker['inputs']:
                raise ValueError(f'Batch row count mismatch: {source}')
            marker['prediction_format_version'] = FORMAT_VERSION
            marker['structure_quality_source'] = 'mean_CA_pLDDT'
            marker['quality_counts'] = qualities
            for filename in ['predictions.tsv','errors.tsv']:
                marker['files'][filename] = (destination/filename).stat().st_size
            atomic_json(ready, marker)
        new_marker = read_json(ready)
        for filename, size in new_marker['files'].items():
            if (destination/filename).stat().st_size != size:
                raise ValueError(f'Staged batch file truncated/modified: {destination/filename}')
        successes += new_marker['predicted']
        failures += new_marker['failed']
        quality.update(new_marker['quality_counts'])
        if number % 10 == 0 or number == len(source_batches):
            logging.info('%s: prepared %d/%d batches', root.name, number, len(source_batches))
    if successes != summary['predicted'] or failures != summary['failed']:
        raise ValueError('Transformed batch totals differ from summary')
    # Transform the existing aggregate independently, then check the staged batch
    # merge byte-for-byte by SHA256. This checks order, values and row coverage.
    rows, aggregate_quality = transform_predictions(root/'predictions.tsv', stage/'predictions.tsv')
    if rows != successes or aggregate_quality != dict(quality):
        raise ValueError('Aggregate row count or CA quality differs from batch totals')
    merged_rows = merge_predictions(sorted(prepared.glob('batch_*')), stage/'merged_check.tsv')
    if merged_rows != rows or digest(stage/'merged_check.tsv') != digest(stage/'predictions.tsv'):
        raise ValueError('Transformed aggregate and batch merge are different')
    (stage/'merged_check.tsv').unlink()
    if transform_errors(root/'errors.tsv', stage/'errors.tsv') != failures:
        raise ValueError('Aggregate error count mismatch')
    report = {'format_version': FORMAT_VERSION, 'prediction_columns': PRED_COLUMNS,
              'pred_label_value': 'confidence', 'structure_quality_source': 'mean_CA_pLDDT',
              'quality_thresholds': {'high_min_inclusive':70,'low_max_inclusive':30},
              'predicted': rows, 'failed': failures, 'quality_counts': dict(quality),
              'predictions_sha256': digest(stage/'predictions.tsv'),
              'original_predictions_bytes': (root/'predictions.tsv').stat().st_size,
              'predictions_bytes': (stage/'predictions.tsv').stat().st_size,
              'batch_merge_verified': True, 'original_run_config_preserved': True}
    atomic_json(stage/'result_format.json', report)
    atomic_json(stage/'prepared.json', {'ready': True})


def commit(root, stage, backup):
    backup.mkdir(exist_ok=True)
    # A persistent plan allows restart after interruption between the two renames.
    for name in ['batches','predictions.tsv','errors.tsv']:
        old, new = root/name, stage/name
        # Renaming a root-owned directory across parents requires write access
        # to that directory (its '..' entry). Archive it in the same parent.
        saved = root/'batches_before_format_v2' if name == 'batches' else backup/name
        if not saved.exists():
            os.rename(old, saved)
        if new.exists():
            os.rename(new, old)
        elif not old.exists():
            raise ValueError(f'Missing both staged and committed {name}')
    if not (backup/'batches').exists():
        (backup/'batches').symlink_to('../batches_before_format_v2', target_is_directory=True)
    report = read_json(stage/'result_format.json')
    report['original_batches_directory'] = str(root/'batches_before_format_v2')
    report['backup_directory'] = str(backup)
    atomic_json(root/'result_format.json', report)
    for name in ['summary.json','run_config.json']:
        if (root/name).exists() and not (backup/name).exists():
            shutil.copy2(root/name, backup/name)
    shutil.rmtree(stage)
    logging.info('%s: committed %d rows; CA quality %s', root.name, report['predicted'], report['quality_counts'])


def migrate(root):
    root = root.resolve()
    stage = root/'.format_v2_staging'
    backup = root/'backup_before_format_v2'
    lock_path = root/'.run.lock'
    with lock_path.open('rb' if lock_path.exists() else 'a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'result_format.json').exists() and read_json(root/'result_format.json').get('format_version') == FORMAT_VERSION:
            logging.info('%s: already migrated', root.name)
            return
        if not (stage/'prepared.json').exists():
            if backup.exists():
                raise ValueError('Backup exists without a prepared migration; inspect before continuing')
            prepare(root, stage)
        commit(root, stage, backup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dirs', nargs='+', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    for root in args.output_dirs:
        migrate(root)


if __name__ == '__main__':
    main()
