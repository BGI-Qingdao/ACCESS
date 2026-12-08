#!/usr/bin/env python3
"""Resumable PDB inference with confidence scoring and residue attribution.

Run predict_pdb.py or run_pdb_inference.sh for a new dataset. Stages use separate processes
so ESMC-6B and ACCESS never occupy GPU memory at the same time.
A global 10000-protein batch is partitioned across 1-8 visible GPUs.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import gzip
import hashlib
import importlib.util
import io
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
PREP = None
sys.path.insert(0, str(ROOT / 'inference'))
from result_format import (FORMAT_VERSION, PRED_COLUMNS, ERROR_COLUMNS,
                           prediction_row, structure_quality, ZERO_LABEL)

EC_COUNTS_FILE = Path(__file__).resolve().with_name('ec_protein_counts.csv')


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_tsv(path, columns, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(columns)
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def fingerprint(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def preparation():
    global PREP
    if PREP is None:
        spec = importlib.util.spec_from_file_location('bulk_v22_prepare', ROOT / 'data/data_prepare.py')
        PREP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(PREP)
    return PREP


def label_counts(ec_counts_file=EC_COUNTS_FILE):
    """Read weighted EC combinations, counting each EC/ancestor once per row.

    Each CSV row represents ``frequency`` proteins sharing an EC label set.
    Deduplicate ancestors within that set before adding its frequency.
    """
    counts = Counter({ZERO_LABEL: 0})
    with Path(ec_counts_file).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'ec_number', 'frequency'} <= set(reader.fieldnames or []):
            raise ValueError(f'{ec_counts_file}: expected ec_number,frequency columns')
        for row in reader:
            try:
                frequency = int(row['frequency'])
            except (TypeError, ValueError) as error:
                raise ValueError(f'{ec_counts_file}:{reader.line_num}: invalid frequency') from error
            if frequency < 0:
                raise ValueError(f'{ec_counts_file}:{reader.line_num}: negative frequency')
            labels = set()
            for ec in (row['ec_number'] or '').split(';'):
                parts = ec.strip().split('.')
                if len(parts) != 4 or any(not part for part in parts):
                    raise ValueError(f'{ec_counts_file}:{reader.line_num}: invalid EC: {ec}')
                depth = next((i for i, part in enumerate(parts) if part == '-'), 4)
                for level in range(1, depth + 1):
                    labels.add('.'.join(parts[:level] + ['-'] * (4-level)))
            counts.update({label: frequency for label in labels})
    if not any(v > 0 for k, v in counts.items() if k != ZERO_LABEL):
        raise ValueError(f'{ec_counts_file}: no enzyme label counts')
    return dict(counts)


def build_index(source, destination, limit=0):
    """Stream recursive directory traversal into SQLite, with no 2.4M-file list."""
    temporary = destination.with_suffix('.building.sqlite')
    temporary.unlink(missing_ok=True)
    connection = sqlite3.connect(temporary)
    try:
        connection.execute('CREATE TABLE proteins (id INTEGER PRIMARY KEY, name TEXT UNIQUE, path TEXT UNIQUE, size INTEGER, mtime INTEGER)')
        stack = [source]
        count = 0
        while stack:
            directory = stack.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.name.endswith(('.pdb', '.pdb.gz')) and entry.is_file():
                        name = entry.name[:-7] if entry.name.endswith('.pdb.gz') else entry.name[:-4]
                        stat = entry.stat()
                        try:
                            connection.execute('INSERT INTO proteins(name,path,size,mtime) VALUES (?,?,?,?)',
                                               (name, str(Path(entry.path).absolute()), stat.st_size, stat.st_mtime_ns))
                        except sqlite3.IntegrityError as error:
                            raise ValueError(f'Duplicate protein basename/path: {entry.path}; rename duplicates before inference') from error
                        count += 1
                        if count % 10000 == 0:
                            connection.commit()
                            logging.info('Indexed %d PDBs', count)
                        if limit and count >= limit:
                            stack.clear()
                            break
        if not count:
            raise ValueError(f'No .pdb/.pdb.gz in {source}')
        connection.commit()
    finally:
        connection.close()
    os.replace(temporary, destination)
    return count


def structure_worker(item):
    """Reuse exact training features; retain PDB mapping and atom mean B factor."""
    import torch
    from Bio.PDB import PDBParser
    name, filename, _, output = item
    try:
        prep = preparation()
        feature_path = output + '.features'
        prep.prepare_structure((name, filename, '', feature_path))
        opener = gzip.open if filename.endswith('.gz') else open
        with opener(filename, 'rt') as stream:
            content = stream.read()
        structure = PDBParser(QUIET=True).get_structure(name, io.StringIO(content))
        residues = prep.load_legacy().get_clean_res_list(structure.get_residues(), ensure_ca_exist=True)
        mapping = [{'position': i+1, 'chain': r.parent.id, 'residue_number': r.id[1],
                    'insertion_code': r.id[2].strip(), 'amino_acid': prep.load_legacy().three_to_one[r.resname]}
                   for i, r in enumerate(residues)]
        ca_factors = [float(line[60:66]) for line in content.splitlines()
                      if line.startswith('ATOM') and line[12:16].strip() == 'CA']
        mean_ca = sum(ca_factors) / len(ca_factors) if ca_factors else None
        record = torch.load(feature_path, map_location='cpu', weights_only=False)
        if len(mapping) != len(record['graph'][1]):
            raise ValueError('Residue mapping length differs from graph')
        record['metadata'] = {'pdb_path': filename, 'length': len(mapping), 'residues': mapping,
                              'mean_CA_pLDDT': mean_ca, 'structure_quality': structure_quality(mean_ca)}
        temp = output + '.tmp'
        torch.save(record, temp)
        os.replace(temp, output)
        Path(feature_path).unlink(missing_ok=True)
        return name, None
    except (ValueError, KeyError, IndexError, RuntimeError) as error:
        # Data-specific structural failures are retained; I/O failures stop the run.
        Path(output).unlink(missing_ok=True)
        return name, [name, filename, 'structure', f'{type(error).__name__}: {error}']


def guard_space(root, minimum_gb):
    free = shutil.disk_usage(root).free / (1024**3)
    if free < minimum_gb:
        raise OSError(f'Only {free:.1f} GiB free at {root}; need --min_free_gb {minimum_gb}. Reduce --chunk_size if needed.')


def stage_structure(args):
    import torch
    from tqdm import tqdm
    from lmdb_utils import write_lmdb_records, dump_pickle
    prep = preparation()
    root = Path(args.work)
    inputs = read_json(root / 'inputs.json')
    for kind in ['records', 'structure', 'pair_energy', 'esmc', 'shards']:
        (root / kind).mkdir(exist_ok=True)
    done = set()
    for marker in (root / 'shards').glob('*.json'):
        done.update(read_json(marker)['input_names'])
    tasks = [(row['name'], row['path'], '', str(root / 'records' / (hashlib.sha256(row['name'].encode()).hexdigest()+'.pt')))
             for row in inputs if row['name'] not in done]
    failed_path = root / 'structure_errors.json'
    failures = read_json(failed_path) if failed_path.exists() else {}
    tasks = [task for task in tasks if task[0] not in failures]
    pending = [task for task in tasks if not Path(task[3]).exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=args.cpu_workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for name, error in tqdm(pool.map(structure_worker, pending), total=len(pending), desc='Structure + Pair10'):
                if error:
                    failures[name] = error
                    atomic_json(failed_path, failures)


def assigned_inputs(inputs, rank, workers, shard_size):
    return [row for index, row in enumerate(inputs) if (index // shard_size) % workers == rank]


def stage_esmc(args):
    import torch
    from tqdm import tqdm
    from lmdb_utils import write_lmdb_records, dump_pickle
    prep = preparation()
    root = Path(args.work)
    inputs = read_json(root / 'inputs.json')
    failed_path = root / 'structure_errors.json'
    failures = read_json(failed_path) if failed_path.exists() else {}
    encoder = None
    for start in range(0, len(inputs), args.shard_size):
        shard_index = start // args.shard_size + 1
        if (shard_index - 1) % args.num_gpus != args.worker_rank:
            continue
        marker = root / 'shards' / f'{shard_index:06d}.json'
        if marker.exists():
            continue
        guard_space(root, args.min_free_gb)
        chunk = inputs[start:start + args.shard_size]
        structures, pairs, metadata, errors = {}, {}, {}, []
        # Streaming LMDB transactions keep only one ESMC protein in Python RAM.
        path = root / 'esmc' / f'test_{shard_index}.esmc6b.lmdb'
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir()
        import lmdb
        env = lmdb.open(str(path), map_size=1 << 40, meminit=False)
        names = []
        try:
            for row in tqdm(chunk, desc=f'ESMC shard {shard_index}'):
                name = row['name']
                if name in failures:
                    errors.append(failures[name])
                    continue
                record_path = root / 'records' / (hashlib.sha256(name.encode()).hexdigest()+'.pt')
                record = torch.load(record_path, map_location='cpu', weights_only=False)
                if encoder is None:
                    # Loading the original 6B encoder has a large CPU-memory peak.
                    # Serialize initialization across ranks, then encode in parallel.
                    with (root / '.esmc_load.lock').open('a') as load_lock:
                        fcntl.flock(load_lock, fcntl.LOCK_EX)
                        encoder = prep.SequenceEncoder(args.esmc_model_dir, args.esmc_dtype)
                    logging.info('Rank %d ESMC initialized: compute=%s, cache=float16',
                                 args.worker_rank, getattr(encoder, 'compute_dtype', 'unknown'))
                try:
                    embedding = encoder.encode(record['graph'][1])
                except torch.cuda.OutOfMemoryError as error:
                    message = str(error)
                    error.__traceback__ = None
                    torch.cuda.empty_cache()
                    errors.append([name, row['path'], 'esmc', f'CUDA OOM (no sequence truncation): {message}'])
                    continue
                if not all(torch.isfinite(value).all() for value in embedding.values()):
                    raise ValueError(f'{name}: non-finite ESMC embedding; stop instead of using invalid features')
                with env.begin(write=True) as txn:
                    txn.put(name.encode(), dump_pickle(embedding))
                structures[name] = record['graph']
                pairs[name] = record['pair_energy']
                metadata[name] = record['metadata']
                names.append(name)
                del embedding, record
            with env.begin(write=True) as txn:
                txn.put(b'__keys__', dump_pickle([n.encode() for n in names]))
                txn.put(b'__len__', str(len(names)).encode())
            env.sync()
        finally:
            env.close()
        for kind, values in [('structure', structures), ('pair_energy', pairs)]:
            destination = root / kind / f'test_{shard_index}.{kind}.lmdb'
            shutil.rmtree(destination, ignore_errors=True)
            write_lmdb_records(destination, values, map_size=1 << 40)
        atomic_json(marker, {'input_names': [r['name'] for r in chunk], 'names': names,
                             'metadata': metadata, 'errors': errors, 'shard_index': shard_index,
                             'compute_dtype': getattr(encoder, 'compute_dtype', None), 'storage_dtype': 'float16'})
        # Marker is durable before removing CPU records. Interrupted shards rebuild safely.
        for row in chunk:
            (root / 'records' / (hashlib.sha256(row['name'].encode()).hexdigest()+'.pt')).unlink(missing_ok=True)


def finalize_preparation(args):
    prep = preparation()
    root = Path(args.work)
    inputs = read_json(root / 'inputs.json')
    expected_markers = math.ceil(len(inputs) / args.shard_size)
    if any(not (root/'shards'/f'{index:06d}.json').exists() for index in range(1, expected_markers+1)):
        raise RuntimeError('Missing ESMC shard completion markers; retain caches')
    manifests = {kind: {'shards': []} for kind in ('structure', 'pair_energy', 'esmc')}
    manifests['esmc'].update(hidden_dim=2560, sequence_pooling='first_token', model_dir=args.esmc_model_dir,
                             compute_dtype_request=args.esmc_dtype, storage_dtype='float16')
    manifests['pair_energy'].update(terms=prep.PAIR_TERMS, convention='unweighted_ref2015_ci_cd_2b_bb_decomposed')
    length_rows, metadata, errors = [], {}, []
    compute_dtypes = set()
    for marker in sorted((root / 'shards').glob('*.json')):
        shard = read_json(marker)
        if shard.get('compute_dtype'):
            compute_dtypes.add(shard['compute_dtype'])
        errors.extend(shard['errors'])
        metadata.update(shard['metadata'])
        if not shard['names']:
            continue
        logical = f"protein_embedding_test_{shard['shard_index']}.pt"
        length_rows.append([str(root / logical), len(shard['names'])])
        for manifest in manifests.values():
            manifest['shards'].append({'split': 'test', 'shard_index': shard['shard_index'],
                                      'length': len(shard['names']), 'file_name': logical})
    manifests['esmc']['compute_dtypes'] = sorted(compute_dtypes)
    for kind, manifest in manifests.items():
        atomic_json(root / kind / 'manifest.json', manifest)
    with (root / 'data_length.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['file_path', 'length'])
        writer.writerows(length_rows)
    atomic_json(root / 'protein_metadata.json', metadata)
    atomic_json(root / 'errors.json', errors)
    atomic_json(root / 'dataset.json', {'version': '2.2', 'splits': {'test': len(metadata)}, 'labeled': False})


def stage_prepare(args):
    # Convenience entry for single-process tests and single-GPU private callers.
    if args.num_gpus != 1:
        raise ValueError('Use the public pipeline for multi-GPU preparation')
    stage_structure(args)
    stage_esmc(args)
    finalize_preparation(args)


def spatial_importance(gradient, edge_index, rbf):
    """Exact old symmetric, row-normalized propagation, without NxN tensors."""
    import torch
    if edge_index.numel() == 0:
        return torch.zeros_like(gradient)
    x = torch.linspace(0, 2, 16, device=rbf.device)
    rbf_weights = torch.exp(-(x.square() * torch.where(x < 1, 0.5, 5.0)))
    weight = torch.softmax((rbf[:, :16] * rbf_weights).sum(-1), dim=0)
    source = torch.cat([edge_index[0], edge_index[1]])
    target = torch.cat([edge_index[1], edge_index[0]])
    weight = torch.cat([weight, weight]) * 0.5
    degree = torch.zeros_like(gradient).index_add_(0, source, weight)
    # Isolated nodes receive zero propagation; inverse(D) in the old code fails.
    weight = weight / degree[source].clamp_min(torch.finfo(weight.dtype).tiny)
    def propagate(values):
        return torch.zeros_like(values).index_add_(0, source, weight * values[target])
    first = propagate(gradient)
    return first + 0.3 * propagate(first)


def key_sites(gradient, attention, quantile=0.9, maximum=50):
    import torch
    grad = torch.softmax(gradient, dim=0)
    attn = torch.softmax(attention, dim=0)
    grad_entropy = -(grad * torch.log(grad + 1e-9)).sum()
    attn_entropy = -(attn * torch.log(attn + 1e-9)).sum()
    denominator = grad_entropy + attn_entropy
    alpha = (attn_entropy / denominator).clamp(0.2, 0.8) if denominator > 1e-8 else grad.new_tensor(0.5)
    importance = alpha * grad + (1-alpha) * attn
    chosen = torch.nonzero(importance > torch.quantile(importance, quantile)).flatten()
    if not chosen.numel():
        chosen = importance.argmax().reshape(1)
    chosen = chosen[torch.argsort(importance[chosen], descending=True)][:maximum]
    return [(int(i)+1, float(importance[i])) for i in chosen]


def stage_predict(args):
    import torch
    from torch_geometric.data import Batch
    from tqdm import tqdm
    from data_loader_esmc import make_esmc_dataset
    from train_esmc_ddp import build_model, seed_everything, senior_train
    from scoring import LabelConfidenceEstimator
    torch.set_num_threads(1)
    root = Path(args.work)
    destination = Path(args.batch_output)
    destination.mkdir(parents=True, exist_ok=True)
    inputs = assigned_inputs(read_json(root / 'inputs.json'), args.worker_rank, args.num_gpus, args.shard_size)
    input_names = {row['name'] for row in inputs}
    metadata = {name: value for name, value in read_json(root/'protein_metadata.json').items() if name in input_names}
    errors = [row for row in read_json(root/'errors.json') if row[0] in input_names]
    checkpoint = torch.load(args.model, map_location='cpu', weights_only=False)
    if checkpoint.get('format_version') != 'ACCESS-v2.2' or 'ec_csv' not in checkpoint:
        raise ValueError('Use the downloadable ACCESS checkpoint or a checkpoint produced by training/train_amp.py')
    counts = label_counts()
    estimator = LabelConfidenceEstimator(counts, temperture=args.temperature)
    atomic_json(destination / 'scoring_metadata.json', {'temperature': args.temperature,
                'alpha': 0.7, 'beta': 0.3, 'label_counts': counts,
                'counts_source': str(EC_COUNTS_FILE),
                'zero_label_confidence': False,
                'frequency_convention': 'CSV frequency summed per unique EC/ancestor in each label combination'})
    ec_file = root / f'checkpoint_labels_rank{args.worker_rank}.csv'
    ec_file.write_text(checkpoint['ec_csv'], encoding='utf-8')
    config = argparse.Namespace(**checkpoint['args'])
    config.ec_file = str(ec_file)
    config.esmc_embedding_dir = str(root / 'esmc')
    config.esmc_cache_size = 1
    seed_everything(config.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(config, device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    del checkpoint
    model.eval()
    keys = [None] * len(model.node_dict)
    for ec, index in model.node_dict.items():
        keys[index] = ec
    rows, top_rows = [], []
    if metadata:
        dataset = make_esmc_dataset(str(root), 'test', str(root / 'structure'), str(root / 'pair_energy'))

        def predict(samples):
            model.zero_grad(set_to_none=True)
            model.conv_protein.last_h_V_grad = None
            data = Batch.from_data_list(samples).to(device)
            output = model(data, inference_only=True)
            distances = torch.cdist(output['pred'].detach(), output['projected_embs'].detach())
            values, indices = distances.topk(min(10, len(keys)), largest=False, sorted=True)
            selected = []
            for d, ix in zip(values.cpu().tolist(), indices.cpu().tolist()):
                separation = int(senior_train.maximum_separation(d, True)) if len(d) > 1 else 0
                selected.append(senior_train.filter_ec_numbers([keys[i] for i in ix[:separation+1]]))
            targets = torch.stack([output['projected_embs'][[model.node_dict[ec] for ec in ecs]].mean(0) for ecs in selected])
            (output['pred'] * targets.detach()).sum().backward()
            gradient = model.conv_protein.last_h_V_grad
            if gradient is None or not torch.isfinite(gradient).all():
                raise RuntimeError('Missing/non-finite residue gradients')
            gradient = gradient.detach().norm(dim=1)
            edge = data['protein', 'p2p', 'protein']
            attention = spatial_importance(gradient, edge.edge_index, edge.edge_s)
            result_rows, result_top = [], []
            for j, name in enumerate(data.protein_name):
                info = metadata[name]
                start, end = int(data['protein'].ptr[j]), int(data['protein'].ptr[j+1])
                sites = key_sites(gradient[start:end], attention[start:end])
                raw = {keys[ix]: d for ix, d in zip(indices[j].cpu().tolist(), values[j].cpu().tolist())}
                confidence = {ec: float(estimator.compute_score(ec, raw[ec]))
                              for ec in selected[j] if ec != ZERO_LABEL}
                if not all(math.isfinite(value) and 0 <= value <= 1.000001 for value in confidence.values()):
                    raise ValueError(f'{name}: invalid confidence score')
                result_rows.append(prediction_row(name, selected[j], confidence,
                                    info.get('mean_CA_pLDDT'), info['length'],
                                    ';'.join(str(p) for p, _ in sites)))
                result_top.extend([name, rank, ec, d] for rank, (ec, d) in enumerate(raw.items(), 1))
            model.conv_protein.last_h_V_grad = None
            return result_rows, result_top

        def handle(samples):
            try:
                batch_rows, batch_top = predict(samples)
                rows.extend(batch_rows)
                top_rows.extend(batch_top)
            except torch.cuda.OutOfMemoryError as error:
                model.zero_grad(set_to_none=True)
                model.conv_protein.last_h_V_grad = None
                message = str(error)
                error.__traceback__ = None
                torch.cuda.empty_cache()
                if len(samples) > 1:
                    middle = len(samples)//2
                    handle(samples[:middle])
                    handle(samples[middle:])
                else:
                    name = samples[0].protein_name
                    errors.append([name, metadata[name]['pdb_path'], 'predict', f'CUDA OOM (no sequence truncation): {message}'])
        # Iterate only this rank's successfully prepared shard rows.
        selected_indices = []
        offset = 0
        for shard in read_json(root/'structure/manifest.json')['shards']:
            if (int(shard['shard_index'])-1) % args.num_gpus == args.worker_rank:
                selected_indices.extend(range(offset, offset+shard['length']))
            offset += shard['length']
        for start in tqdm(range(0, len(selected_indices), args.batch_size), desc=f'Rank {args.worker_rank} ACCESS + key sites'):
            handle([dataset[i] for i in selected_indices[start:start+args.batch_size]])
    # Close environments explicitly for reuse in validation or embedded callers.
    for mapping in model.conv_protein._shard_cache.values():
        if hasattr(mapping, 'close'):
            mapping.close()
    model.conv_protein._shard_cache.clear()
    if metadata:
        if hasattr(dataset.protein_dict, 'close'):
            dataset.protein_dict.close()
        for mapping in dataset._pair_energy_cache.values():
            mapping.close()
        dataset._pair_energy_cache.clear()
    accounted = [row[0] for row in rows] + [row[0] for row in errors]
    if len(accounted) != len(set(accounted)) or set(accounted) != {row['name'] for row in inputs}:
        raise RuntimeError('Batch coverage mismatch; keep caches and stop')
    write_tsv(destination / 'predictions.tsv', PRED_COLUMNS, rows)
    write_tsv(destination / 'top10_distances.tsv', ['protein_name', 'rank', 'ec', 'distance'], top_rows)
    write_tsv(destination / 'errors.tsv', ERROR_COLUMNS,
              ([row[0], row[-2], row[-1]] for row in errors))
    atomic_json(destination / 'complete.json', {'inputs': len(inputs), 'predicted': len(rows), 'failed': len(errors),
        'prediction_format_version': FORMAT_VERSION, 'structure_quality_source': 'mean_CA_pLDDT',
        'files': {name: fingerprint(destination/name)[1] for name in ['predictions.tsv', 'top10_distances.tsv', 'errors.tsv']}})


def validate_batch(path):
    info = read_json(path / 'complete.json')
    with (path/'predictions.tsv').open(encoding='utf-8', newline='') as stream:
        if next(csv.reader(stream, delimiter='\t')) != PRED_COLUMNS:
            raise RuntimeError(f'Legacy/incompatible result columns at {path}; run inference/reformat_results.py first')
    with (path/'errors.tsv').open(encoding='utf-8', newline='') as stream:
        if next(csv.reader(stream, delimiter='\t')) != ERROR_COLUMNS:
            raise RuntimeError(f'Legacy/incompatible error columns at {path}; run inference/reformat_results.py first')
    for filename, size in info['files'].items():
        if (path / filename).stat().st_size != size:
            raise RuntimeError(f'Completed output modified/truncated: {path/filename}')
    return info


def check_failures(info, maximum_fraction):
    if info['failed'] / max(info['inputs'], 1) > maximum_fraction:
        raise RuntimeError(f"Batch failure fraction {info['failed']}/{info['inputs']} exceeds --max_error_fraction {maximum_fraction}. "
                           'Outputs and caches retained; inspect batch errors.tsv before continuing. '
                           'The threshold may be adjusted on rerun after checking the cause.')


def merge_results(root):
    """Streaming merge, atomic replacement; same command may be rerun safely."""
    batches = sorted((root / 'batches').glob('batch_*'))
    summaries = [validate_batch(path) for path in batches if (path/'complete.json').exists()]
    for filename in ['predictions.tsv', 'top10_distances.tsv', 'errors.tsv']:
        temp = root / (filename + '.tmp')
        with temp.open('w', encoding='utf-8', newline='') as output:
            header = None
            for batch in batches:
                if not (batch/'complete.json').exists():
                    continue
                with (batch/filename).open(encoding='utf-8', newline='') as source:
                    first = next(source)
                    if header is None:
                        header = first
                        output.write(header)
                    elif header != first:
                        raise RuntimeError('Inconsistent batch columns')
                    shutil.copyfileobj(source, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp, root/filename)
    atomic_json(root/'summary.json', {'batches': len(summaries),
        'inputs': sum(s['inputs'] for s in summaries), 'predicted': sum(s['predicted'] for s in summaries),
        'failed': sum(s['failed'] for s in summaries)})


def visible_gpu_tokens(count, visible=None, device_count=None):
    if visible is None:
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        tokens = [token.strip() for token in visible.split(',') if token.strip()]
    else:
        tokens = [str(index) for index in range(device_count or 0)]
    if len(tokens) < count or len(set(tokens)) != len(tokens):
        raise ValueError(f'Requested {count} GPUs but CUDA_VISIBLE_DEVICES exposes {tokens}')
    if any(token == '-1' for token in tokens):
        raise ValueError('CUDA_VISIBLE_DEVICES disables GPUs')
    return tokens[:count]


def run_gpu_workers(common, stage, gpu_tokens, active_ranks, destination, lock_fd):
    processes = []
    logs = []
    try:
        for rank in active_ranks:
            part = destination/'parts'/f'gpus_{len(gpu_tokens)}'/f'rank_{rank:02d}'
            if stage == 'predict' and (part/'complete.json').exists():
                validate_batch(part)
                logging.info('Reuse completed ACCESS part rank %d', rank)
                continue
            log_dir = destination/'logs'
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir/f'{stage}_rank_{rank:02d}.log'
            stream = log_path.open('a', encoding='utf-8')
            logs.append(stream)
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_tokens[rank])
            command = common + ['--stage', stage, '--num_gpus', str(len(gpu_tokens)), '--worker_rank', str(rank)]
            if stage == 'predict':
                command += ['--batch_output', str(part)]
            logging.info('Start %s rank %d, CUDA_VISIBLE_DEVICES=%s; log %s', stage, rank, gpu_tokens[rank], log_path)
            processes.append((rank, subprocess.Popen(command, env=environment, stdout=stream,
                                                     stderr=subprocess.STDOUT, pass_fds=(lock_fd,))))
        while any(process.poll() is None for _, process in processes):
            failed = [(rank, process.returncode) for rank, process in processes
                      if process.poll() is not None and process.returncode != 0]
            if failed:
                raise RuntimeError(f'{stage} GPU workers failed: {failed}; inspect {destination}/logs')
            time.sleep(0.2)
        failed = [(rank, process.returncode) for rank, process in processes if process.returncode != 0]
        if failed:
            raise RuntimeError(f'{stage} GPU workers failed: {failed}; inspect {destination}/logs')
    except BaseException:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    finally:
        for stream in logs:
            stream.close()


def finalize_predictions(work, destination, num_gpus, active_ranks):
    parts = [destination/'parts'/f'gpus_{num_gpus}'/f'rank_{rank:02d}' for rank in active_ranks]
    summaries = [validate_batch(part) for part in parts]
    inputs = read_json(work/'inputs.json')
    accounted = []
    for filename in ['predictions.tsv', 'errors.tsv']:
        for part in parts:
            with (part/filename).open(encoding='utf-8', newline='') as stream:
                accounted.extend(row['protein_name'] for row in csv.DictReader(stream, delimiter='\t'))
    if len(accounted) != len(set(accounted)) or set(accounted) != {row['name'] for row in inputs}:
        raise RuntimeError('Multi-GPU batch coverage mismatch; retain caches and results')
    for filename in ['predictions.tsv', 'top10_distances.tsv', 'errors.tsv']:
        with (destination/(filename+'.tmp')).open('w', encoding='utf-8', newline='') as output:
            header = None
            for part in parts:
                with (part/filename).open(encoding='utf-8', newline='') as stream:
                    first = next(stream)
                    if header is None:
                        header = first
                        output.write(first)
                    elif first != header:
                        raise RuntimeError('Inconsistent multi-GPU output columns')
                    shutil.copyfileobj(stream, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(destination/(filename+'.tmp'), destination/filename)
    scoring = read_json(parts[0]/'scoring_metadata.json')
    if any(read_json(part/'scoring_metadata.json') != scoring for part in parts[1:]):
        raise RuntimeError('GPU workers used different confidence parameters')
    atomic_json(destination/'scoring_metadata.json', scoring)
    atomic_json(destination/'complete.json', {'inputs': len(inputs), 'predicted': sum(row['predicted'] for row in summaries),
        'failed': sum(row['failed'] for row in summaries), 'num_gpus': num_gpus,
        'prediction_format_version': FORMAT_VERSION, 'structure_quality_source': 'mean_CA_pLDDT',
        'files': {name: (destination/name).stat().st_size for name in ['predictions.tsv', 'top10_distances.tsv', 'errors.tsv']}})
    shutil.rmtree(destination/'parts')


def run(args):
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Held for the entire run including children; disallow duplicate jobs on same output.
    lock_path = output / '.run.lock'
    with lock_path.open('rb' if lock_path.exists() else 'a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another process is using this output directory') from error
        try:
            file_handler = logging.FileHandler(output/'pipeline.log', encoding='utf-8')
        except PermissionError:
            # A finished cluster job may have created a root-owned log. Its
            # results can still be merged by the owner of the output directory.
            file_handler = logging.FileHandler(output/f'pipeline_{os.getuid()}.log', encoding='utf-8')
        logging.getLogger().addHandler(file_handler)
        if args.merge_only:
            merge_results(output)
            return
        prep = preparation()
        prep.check_pyrosetta()
        prep.check_esmc_sdk(args.esmc_model_dir)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('GPU required for full ESMC-6B inference; run on a GPU compute node')
        gpu_tokens = visible_gpu_tokens(args.num_gpus, device_count=torch.cuda.device_count())
        if torch.cuda.device_count() < args.num_gpus:
            raise ValueError(f'Requested {args.num_gpus} GPUs but CUDA can use only {torch.cuda.device_count()}')
        logging.info('Using %d GPUs: %s; ESMC dtype=%s, embedding cache=float16', args.num_gpus, gpu_tokens, args.esmc_dtype)
        source = Path(args.pdb_dir).resolve()
        if source == output or source in output.parents or output in source.parents:
            raise ValueError('Input and output must be separate directory trees')
        config = {'version': 3, 'prediction_format_version': FORMAT_VERSION, 'pdb_dir': str(source), 'model': fingerprint(args.model),
                  'esmc_files': [fingerprint(p) for p in sorted(Path(args.esmc_model_dir).iterdir())
                                 if p.suffix in ['.json', '.safetensors', '.bin', '.pt']],
                  'chunk_size': args.chunk_size, 'shard_size': args.shard_size,
                  'temperature': args.temperature, 'limit': args.limit, 'esmc_dtype': args.esmc_dtype,
                  'ec_counts_file': fingerprint(EC_COUNTS_FILE),
                  'code': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [Path(__file__), ROOT/'inference/scoring.py', ROOT/'inference/result_format.py', ROOT/'data/data_prepare.py',
                                     ROOT/'scripts/model_esmc.py', ROOT/'access/data/data_prepare.py',
                                     ROOT/'rosetta/features.xml']}}
        if (output/'run_config.json').exists() and read_json(output/'run_config.json') != config:
            raise ValueError('Run configuration/code changed; choose a new --output_dir (or restore original configuration)')
        atomic_json(output/'run_config.json', config)
        index = output/'input_manifest.sqlite'
        if not index.exists():
            logging.info('Building frozen PDB manifest')
            build_index(source, index, args.limit)
        connection = sqlite3.connect(index)
        total = connection.execute('SELECT count(*) FROM proteins').fetchone()[0]
        logging.info('%d input proteins, %d per batch', total, args.chunk_size)
        (output/'batches').mkdir(exist_ok=True)
        (output/'work').mkdir(exist_ok=True)
        for start in range(0, total, args.chunk_size):
            batch_id = start//args.chunk_size + 1
            if args.max_batches and batch_id > args.max_batches:
                break
            started = time.monotonic()
            destination = output/'batches'/f'batch_{batch_id:06d}'
            work = output/'work'/f'batch_{batch_id:06d}'
            if (destination/'complete.json').exists():
                info = validate_batch(destination)
                check_failures(info, args.max_error_fraction)
                if work.exists():
                    shutil.rmtree(work)
                logging.info('Batch %d already complete; skipped', batch_id)
                continue
            guard_space(output, args.min_free_gb)
            items = [{'name': n, 'path': p, 'size': size, 'mtime': mtime} for n,p,size,mtime in
                     connection.execute('SELECT name,path,size,mtime FROM proteins WHERE id > ? AND id <= ? ORDER BY id',
                                        (start, start+args.chunk_size))]
            for row in items:
                if fingerprint(row['path'])[1:] != [row['size'], row['mtime']]:
                    raise RuntimeError(f"Input changed after indexing: {row['path']}")
            work.mkdir(parents=True, exist_ok=True)
            atomic_json(work/'inputs.json', items)
            common = [sys.executable, '-u', str(Path(__file__).resolve()), '--work', str(work),
                      '--model', args.model, '--esmc_model_dir', args.esmc_model_dir,
                      '--temperature', str(args.temperature), '--batch_size', str(args.batch_size),
                      '--shard_size', str(args.shard_size), '--cpu_workers', str(args.cpu_workers),
                      '--min_free_gb', str(args.min_free_gb), '--esmc_dtype', args.esmc_dtype,
                      '--batch_output', str(destination)]
            logging.info('Batch %d/%d: %d proteins', batch_id, math.ceil(total/args.chunk_size), len(items))
            active_ranks = range(min(args.num_gpus, math.ceil(len(items)/args.shard_size)))
            if not (work/'dataset.json').exists():
                # CPU pool size is a node-wide total, not multiplied by GPU count.
                subprocess.run(common + ['--stage', 'structure'], check=True, pass_fds=(lock.fileno(),),
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
                run_gpu_workers(common, 'esmc', gpu_tokens, active_ranks, destination, lock.fileno())
                finalize_args = argparse.Namespace(**dict(vars(args), work=str(work)))
                finalize_preparation(finalize_args)
            run_gpu_workers(common, 'predict', gpu_tokens, active_ranks, destination, lock.fileno())
            finalize_predictions(work, destination, args.num_gpus, active_ranks)
            info = validate_batch(destination)
            info['elapsed_seconds'] = time.monotonic() - started
            atomic_json(destination/'complete.json', info)
            check_failures(info, args.max_error_fraction)
            shutil.rmtree(work)
            logging.info('Batch committed, caches deleted: %s', info)
            logging.info('Batch speed %.2f proteins/min; projected %d-GPU time for %d inputs: %.2f days',
                         60*info['inputs']/info['elapsed_seconds'], args.num_gpus, total,
                         total*info['elapsed_seconds']/info['inputs']/86400)
            if args.max_batches and batch_id >= args.max_batches:
                break
        connection.close()
        merge_results(output)
        logging.info('Results merged: %s', read_json(output/'summary.json'))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdb_dir', default='pdb', help='Directory of protein PDB or PDB.GZ files')
    p.add_argument('--model', default=os.environ.get('ACCESS_CHECKPOINT', 'weights/best_model.pt'),
                   help='Path to the ACCESS checkpoint')
    p.add_argument('--output_dir', default='results', help='Directory for prediction results')
    p.add_argument('--esmc_model_dir', default=os.environ.get('ESMC6B_MODEL_DIR', 'weights/ESMC-6B'),
                   help='ESMC-6B model directory (defaults to ESMC6B_MODEL_DIR or weights/ESMC-6B)')
    p.add_argument('--num_gpus', type=int, choices=range(1, 9), default=1, help='Use the first N scheduler-visible GPUs (1-8)')
    p.add_argument('--esmc_dtype', choices=['auto', 'bf16', 'fp16'], default='auto', help='ESMC compute precision; auto uses bf16 on A100; cache is always fp16')
    p.add_argument('--worker_rank', type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument('--chunk_size', type=int, default=10000, help='Maximum proteins whose features coexist on disk')
    p.add_argument('--shard_size', type=int, default=128, help='Durable ESMC checkpoint interval')
    p.add_argument('--batch_size', type=int, default=4, help='ACCESS prediction GPU batch; OOM batches split automatically')
    p.add_argument('--cpu_workers', type=int, default=16)
    p.add_argument('--temperature', type=float, default=2.241185, help='Temperature used by the EC confidence scorer')
    p.add_argument('--min_free_gb', type=float, default=100)
    p.add_argument('--max_error_fraction', type=float, default=0.05, help='Stop and retain caches if a batch has >5%% failures')
    p.add_argument('--limit', type=int, default=0, help='Freeze only this many inputs; use a separate output for smoke runs')
    p.add_argument('--max_batches', type=int, default=0, help='Stop after this batch number; rerun without it to continue')
    p.add_argument('--merge_only', action='store_true')
    p.add_argument('--stage', choices=['prepare', 'structure', 'esmc', 'predict'], help=argparse.SUPPRESS)
    p.add_argument('--work', help=argparse.SUPPRESS)
    p.add_argument('--batch_output', help=argparse.SUPPRESS)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if min(args.chunk_size, args.shard_size, args.batch_size, args.cpu_workers) < 1 or not math.isfinite(args.temperature) or args.temperature <= 0:
        p.error('Batch sizes/workers/temperature must be positive and finite')
    if not math.isfinite(args.max_error_fraction) or not 0 <= args.max_error_fraction <= 1:
        p.error('max_error_fraction must lie in [0,1]')
    if not math.isfinite(args.min_free_gb) or min(args.limit, args.max_batches, args.min_free_gb) < 0:
        p.error('Limits and minimum space must be non-negative')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.stage:
        if not args.work or not args.batch_output:
            p.error('Private stages require --work and --batch_output')
        if not 0 <= args.worker_rank < args.num_gpus:
            p.error('worker_rank must be smaller than num_gpus')
        {'prepare': stage_prepare, 'structure': stage_structure, 'esmc': stage_esmc, 'predict': stage_predict}[args.stage](args)
    else:
        run(args)


if __name__ == '__main__':
    main()
