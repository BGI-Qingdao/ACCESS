"""Build ACCESS feature caches from protein structures."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
PAIR_TERMS = ['fa_atr', 'fa_rep', 'fa_sol', 'lk_ball_wtd', 'fa_elec',
              'hbond_sr_bb', 'hbond_lr_bb', 'hbond_bb_sc', 'hbond_sc', 'dslf_fa13']
ROSETTA_PROTOCOL = ROOT / 'rosetta' / 'features.xml'
# Column order of the weighted ref2015 table and global scores used in training.
RESIDUE_ENERGY_TERMS = (
    'fa_atr', 'fa_rep', 'fa_sol', 'fa_intra_rep', 'fa_intra_sol_xover4',
    'lk_ball_wtd', 'fa_elec', 'pro_close', 'hbond_sr_bb', 'hbond_lr_bb',
    'hbond_bb_sc', 'hbond_sc', 'dslf_fa13', 'omega', 'fa_dun', 'p_aa_pp',
    'yhh_planarity', 'ref', 'rama_prepro',
)
GLOBAL_FILTERS = (
    'cavity_volume', 'contacts', 'degree', 'exposed_hydrophobics',
    'exposed_polars', 'exposed_total', 'net_charge', 'nres', 'packstat', 'unsat_hbond2',
)
_legacy = None
_scorefxn = None
_feature_protocol = None
os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def check_esmc_sdk(model_dir):
    """Check the ESMC SDK and local files before structure processing."""
    try:
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        from esm.sdk.api import ESMProtein, LogitsConfig
    except ImportError as error:
        raise RuntimeError(f'Install the esm SDK in {sys.executable}: {error}') from error
    directory = Path(model_dir)
    if not (directory / 'config.json').is_file():
        raise FileNotFoundError(f'Missing ESMC config.json in {directory}; set ESMC6B_MODEL_DIR or --esmc_model_dir')
    if not any(directory.glob('*.safetensors')) and not any(directory.glob('*.bin')) and not any(directory.glob('*.pt')):
        raise FileNotFoundError(f'No ESMC weights in {directory}')
    if any(directory.glob('*.safetensors')):
        from safetensors.torch import load_file


def check_pyrosetta():
    """Fail before scanning inputs or launching workers, without initializing Rosetta."""
    try:
        import pyrosetta
    except ImportError as error:
        raise RuntimeError(
            f'PyRosetta is unavailable in {sys.executable}. Pair10 generation requires it.\n'
            'Install into this same environment:\n'
            '  python -m pip install pyrosetta-installer\n'
            '  python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"\n'
            f'Original import error: {error}'
        ) from error


def load_legacy():
    global _legacy
    if _legacy is None:
        spec = importlib.util.spec_from_file_location(
            'v22_structure_prepare', ROOT / 'access/data/data_prepare.py')
        _legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_legacy)
    return _legacy


def paths(value):
    result = list(dict.fromkeys(p.strip() for p in value.split(',') if p.strip()))
    if not result:
        raise ValueError('Input path list is empty')
    return result


def collect_inputs(pdb_dirs, label_path, split_mode, conflicts=None):
    files = {}
    for directory in paths(pdb_dirs):
        for path in sorted(Path(directory).iterdir()):
            if path.is_file() and (path.name.endswith('.pdb') or path.name.endswith('.pdb.gz')):
                name = path.name[:-7] if path.name.endswith('.pdb.gz') else path.stem
                files.setdefault(name, str(path.resolve()))
    labels = {}
    sources = {}
    conflict_count = 0
    if label_path:
        for filename in paths(label_path):
            with open(filename, encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if not {'protein_name', 'labels'} <= set(reader.fieldnames or []):
                    raise ValueError(f'{filename}: requires protein_name and labels columns')
                for row_number, row in enumerate(reader, start=2):
                    name = row['protein_name'].strip()
                    label = row['labels'].strip()
                    if not name or not label:
                        raise ValueError(f'{filename}: empty protein_name or labels')
                    if name in labels and labels[name] != label:
                        conflict_count += 1
                        if conflicts is not None:
                            conflicts.append({'protein_name': name, 'kept_label': labels[name],
                                'kept_file': sources[name][0], 'kept_row': sources[name][1],
                                'ignored_label': label, 'ignored_file': filename, 'ignored_row': row_number})
                    if name not in labels:
                        labels[name] = label
                        sources[name] = (filename, row_number)
        if conflict_count:
            print(f'[Labels] {conflict_count} conflicting duplicate rows; keeping the first row '
                  'in input order, matching v1.1.')
        missing = set(labels) - set(files)
        if missing:
            raise FileNotFoundError(f'{len(missing)} labeled proteins have no PDB: {sorted(missing)[:10]}')
        files = {name: path for name, path in files.items() if name in labels}
    elif split_mode != 'all_test':
        raise ValueError('--label_path is required for training/validation preparation')
    if not files:
        raise ValueError('No matching PDB files')
    return [(name, path, labels.get(name, '')) for name, path in sorted(files.items())]


def split_inputs(items, mode, seed):
    if mode != 'train_split':
        return {mode[4:]: items}
    import random
    from collections import defaultdict
    # Split proteins once, grouped by their full label set. The inherited
    # per-label splitter can put a multi-label protein in both train and valid.
    buckets = defaultdict(list)
    for item in items:
        buckets[tuple(sorted(set(item[2].split(';'))))].append(item)
    rng = random.Random(seed)
    groups = {'train': [], 'valid': [], 'test': []}
    for key in sorted(buckets):
        bucket = buckets[key][:]
        rng.shuffle(bucket)
        held_out = len(bucket) // 10
        groups['test'].extend(bucket[:held_out])
        groups['valid'].extend(bucket[held_out:2*held_out])
        groups['train'].extend(bucket[2*held_out:])
    for split, group in groups.items():
        rng.shuffle(group)
        if not group:
            raise ValueError(f'Empty {split} split: train_split needs at least one label group with 10 proteins')
    return groups


def calculate_rosetta_features(pose, indices):
    """Calculate the training-time residue and global features for a plain PDB."""
    import numpy as np
    from pyrosetta.bindings.energies import nonzero_weights, residue_total_energies_array, total_energies_array
    from pyrosetta.rosetta.numeric.random import rg
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects

    global _feature_protocol
    if _feature_protocol is None:
        protocol = XmlObjects.create_from_file(str(ROSETTA_PROTOCOL))
        _feature_protocol = (
            protocol.get_score_function('ref_pure'),
            tuple(protocol.get_filter(name) for name in GLOBAL_FILTERS),
        )
    score, filters = _feature_protocol
    score(pose)
    energies = pose.energies()
    weights = nonzero_weights(energies)[0]
    residue_scores = residue_total_energies_array(energies)[np.asarray(indices) - 1]
    pose_scores = total_energies_array(energies)[0]
    residue_features = np.column_stack([
        *(residue_scores[term] * weights[term] for term in RESIDUE_ENERGY_TERMS),
        residue_scores['total_score'],
    ]).astype(np.float32)
    pose_features = [float(pose_scores[term] * weights[term]) for term in RESIDUE_ENERGY_TERMS]
    pose_features.append(float(pose_scores['total_score']))

    # CavityVolume and PackStat sample the structure. Seed each input so the
    # features are stable across worker counts and resumed batches.
    rg().set_seed(1111111)
    global_features = [float(metric.report_sm(pose)) for metric in filters]
    return residue_features, global_features + pose_features


def prepare_structure(task):
    """Build the same graph and Pair10 features from plain or annotated PDBs."""
    import numpy as np
    import torch
    import pyrosetta
    from Bio.PDB import PDBParser
    global _scorefxn
    torch.set_num_threads(1)
    if _scorefxn is None:
        pyrosetta.init('-mute all')
        _scorefxn = pyrosetta.create_score_function('ref2015')
        options = _scorefxn.energy_method_options()
        options.hbond_options().decompose_bb_hb_into_pair_energies(True)
        _scorefxn.set_energy_method_options(options)
    name, filename, label, output = task
    legacy = load_legacy()
    opener = gzip.open if filename.endswith('.gz') else open
    with opener(filename, 'rt') as stream:
        content = stream.read()
    annotated = '#BEGIN_POSE_ENERGIES_TABLE' in content
    structure = PDBParser(QUIET=True).get_structure(name, io.StringIO(content))
    residues = legacy.get_clean_res_list(structure.get_residues(), ensure_ca_exist=True)
    if not residues or any(not all(atom in r for atom in ('N', 'CA', 'C', 'O')) for r in residues):
        raise ValueError(f'{name}: missing backbone atoms; cannot align graph and pair energies')
    pose = pyrosetta.Pose()
    import_pose = pyrosetta.rosetta.core.import_pose
    if annotated:
        import_pose.pose_from_pdbstring(pose, content)
    else:
        options = import_pose.ImportPoseOptions()
        options.set_ignore_unrecognized_res(True)
        import_pose.pose_from_pdbstring(pose, content, options, filename)
    indices = []
    for residue in residues:
        index = pose.pdb_info().pdb2pose(residue.parent.id, residue.id[1], residue.id[2])
        if not index or pose.residue(index).name1() != legacy.three_to_one.get(residue.resname):
            raise ValueError(f'{name}: PDB residue mapping to PyRosetta failed')
        indices.append(index)
    if len(indices) != len(set(indices)):
        raise ValueError(f'{name}: duplicated PDB residue IDs/models cannot be aligned to Pair10')

    if annotated:
        energy, global_features = legacy.parse_energy_data(content.splitlines())
    else:
        energy, global_features = calculate_rosetta_features(pose, indices)
    if np.asarray(energy).shape != (len(residues), 20) or len(global_features) != 30:
        raise ValueError(f'{name}: expected [L,20] residue and 30 global energy features; '
                         f'got {np.asarray(energy).shape}, {len(global_features)}')
    if not np.isfinite(energy).all() or not np.isfinite(global_features).all():
        raise ValueError(f'{name}: non-finite input energy features')
    graph = legacy.get_protein_feature(residues, global_features, energy, label)
    _scorefxn(pose)
    terms = [getattr(pyrosetta.rosetta.core.scoring, term) for term in PAIR_TERMS]
    edge_index = graph[6]
    pairs = {}
    vectors = []
    for source, target in edge_index.t().tolist():
        key = tuple(sorted((indices[source], indices[target])))
        if key not in pairs:
            emap = pyrosetta.rosetta.core.scoring.EMapVector()
            _scorefxn.eval_ci_2b(pose.residue(key[0]), pose.residue(key[1]), pose, emap)
            _scorefxn.eval_cd_2b(pose.residue(key[0]), pose.residue(key[1]), pose, emap)
            pairs[key] = [float(emap[term]) for term in terms]
        vectors.append(pairs[key])
    pair = torch.tensor(vectors, dtype=torch.float32).reshape(-1, 10)
    if not torch.isfinite(pair).all():
        raise ValueError(f'{name}: non-finite Pair10')
    temporary = output + '.tmp'
    torch.save({'graph': graph, 'pair_energy': pair}, temporary)
    os.replace(temporary, output)
    return name, output


def resolve_esmc_dtype(device, compute_dtype='auto'):
    """Keep the original auto policy; allow an explicit GPU dtype for inference."""
    import torch
    if compute_dtype not in ('auto', 'bf16', 'fp16'):
        raise ValueError(f'Unknown ESMC compute dtype: {compute_dtype}')
    if device.type != 'cuda':
        if compute_dtype != 'auto':
            raise ValueError('Explicit bf16/fp16 ESMC execution requires CUDA')
        return torch.float32
    if compute_dtype == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('Requested bf16, but this GPU does not support bf16')
    if compute_dtype == 'fp16':
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class SequenceEncoder:
    def __init__(self, model_dir, compute_dtype='auto'):
        import torch
        import re
        from collections import defaultdict
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = resolve_esmc_dtype(self.device, compute_dtype)
        self.compute_dtype = str(dtype).removeprefix('torch.')
        model_path_obj = Path(model_dir)
        config_json_path = model_path_obj / "config.json"
        if not config_json_path.exists():
            raise FileNotFoundError(f"Cannot find config.json in {model_dir}")

        with open(config_json_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        d_model = config_data.get("d_model", config_data.get("hidden_size", config_data.get("encoder_embed_dim", 2560)))
        n_heads = config_data.get("n_heads",
                                  config_data.get("num_attention_heads", config_data.get("encoder_attention_heads", 32)))
        n_layers = config_data.get("n_layers", config_data.get("num_hidden_layers", config_data.get("encoder_layers", 80)))

        print(f"Initializing ESMC model instance (d_model={d_model}, n_heads={n_heads}, n_layers={n_layers})...")
        esm_model = ESMC(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=False
        )

        state_dict = {}
        found_safetensors = list(model_path_obj.glob("*.safetensors"))
        found_bins = list(model_path_obj.glob("*.bin"))
        found_pts = list(model_path_obj.glob("*.pt"))

        if found_safetensors:
            print(f"Found {len(found_safetensors)} .safetensors shards. Combining all shards...")
            try:
                from safetensors.torch import load_file
                for p in sorted(found_safetensors):
                    state_dict.update(load_file(str(p)))
            except ImportError:
                raise ImportError("Please install safetensors (`pip install safetensors`) to load .safetensors weights.")
        elif found_bins or found_pts:
            files_to_load = found_bins if found_bins else found_pts
            print(f"Found {len(files_to_load)} weight file shards. Combining all shards...")
            for p in sorted(files_to_load):
                shard_dict = torch.load(str(p), map_location="cpu", weights_only=False)
                if isinstance(shard_dict, dict):
                    if "model_state_dict" in shard_dict:
                        shard_dict = shard_dict["model_state_dict"]
                    elif "state_dict" in shard_dict:
                        shard_dict = shard_dict["state_dict"]
                    state_dict.update(shard_dict)
        else:
            raise FileNotFoundError(f"No weights file (*.safetensors, *.bin, *.pt) found in {model_dir}")

        model_keys = list(esm_model.state_dict().keys())
        matched_state_dict = {}

        def get_layer_and_meta(key, tensor):
            layer_matches = re.findall(r'(?:blocks|layer|layers)\.(\d+)\.', key)
            if not layer_matches:
                layer_matches = re.findall(r'\.(\d+)\.', key)
            layer_idx = int(layer_matches[0]) if layer_matches else None

            shape = tuple(tensor.shape)
            is_bias = "bias" in key
            kw = set(re.findall(r'[a-zA-Z]+', key.lower()))
            return layer_idx, shape, is_bias, kw

        print("Analyzing and partitioning checkpoint parameter topologies...")
        ckpt_global = []
        ckpt_layers = defaultdict(list)
        for ck, cv in state_dict.items():
            l_idx, shape, is_bias, kw = get_layer_and_meta(ck, cv)
            if l_idx is None:
                ckpt_global.append((ck, cv, shape, is_bias, kw))
            else:
                ckpt_layers[l_idx].append((ck, cv, shape, is_bias, kw))

        for mk in model_keys:
            mv = esm_model.state_dict()[mk]
            l_idx, shape, is_bias, kw = get_layer_and_meta(mk, mv)

            best_ck, best_cv, best_score = None, None, -1

            if l_idx is None:
                for ck, cv, c_shape, c_is_bias, c_kw in ckpt_global:
                    if c_shape == shape and c_is_bias == is_bias:
                        score = len(kw.intersection(c_kw))
                        if score > best_score:
                            best_score = score
                            best_ck, best_cv = ck, cv
            else:
                candidates = ckpt_layers[l_idx]
                for ck, cv, c_shape, c_is_bias, c_kw in candidates:
                    if c_shape == shape and c_is_bias == is_bias:
                        score = len(kw.intersection(c_kw))
                        if score > best_score:
                            best_score = score
                            best_ck, best_cv = ck, cv

                if best_ck is None:
                    for c_l_idx, c_candidates in ckpt_layers.items():
                        for ck, cv, c_shape, c_is_bias, c_kw in c_candidates:
                            if c_shape == shape and c_is_bias == is_bias:
                                score = len(kw.intersection(c_kw))
                                if score > best_score:
                                    best_score = score
                                    best_ck, best_cv = ck, cv

            if best_ck is not None:
                matched_state_dict[mk] = best_cv

        print(
            f"--> Alignment Report: Successfully matched {len(matched_state_dict)} / {len(model_keys)} keys from checkpoints via topological mapping.")

        if len(matched_state_dict) < len(model_keys) * 0.8:
            raise ValueError("Critical match failure: Aligned keys are too low. Check if checkpoint files are broken.")

        esm_model.load_state_dict(matched_state_dict, strict=False)


        print(f'ESMC compute dtype: {self.compute_dtype}; cached embeddings: float16')
        self.model = esm_model.to(device=self.device, dtype=dtype).eval()

    def encode(self, tokens):
        import torch
        from esm.sdk.api import ESMProtein, LogitsConfig
        letters = {23:'C',13:'D',8:'S',16:'Q',15:'K',12:'I',14:'P',11:'T',18:'F',5:'A',
                   6:'G',21:'H',9:'E',4:'L',10:'R',22:'W',7:'V',17:'N',19:'Y',20:'M'}
        sequence = ''.join(letters.get(int(token), 'A') for token in tokens)
        with torch.no_grad():
            protein_tensor = self.model.encode(ESMProtein(sequence=sequence))
            if hasattr(protein_tensor, 'to'):
                protein_tensor = protein_tensor.to(self.device)
            if self.device.type == 'cuda' and self.compute_dtype == 'float16':
                # SDK logits() hardcodes BF16 autocast. Call the same forward
                # directly to ensure an explicit FP16 request is respected.
                sequence_tokens = protein_tensor.sequence
                if sequence_tokens.ndim == 1:
                    sequence_tokens = sequence_tokens.unsqueeze(0)
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    output = self.model(sequence_tokens=sequence_tokens)
            else:
                output = self.model.logits(protein_tensor, LogitsConfig(sequence=True, return_embeddings=True))
            hidden = output.embeddings.squeeze(0)
        residue = hidden[1:-1, :]
        if residue.shape != (len(tokens), 2560):
            raise ValueError(f'Expected ESMC-6B residue shape {(len(tokens), 2560)}, got {tuple(residue.shape)}')
        return {'residue_embedding': residue.to(torch.float16).cpu(),
                'sequence_embedding': hidden[0, :].to(torch.float16).cpu()}


def main(*, use_model_cache=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdb_dir', required=True)
    parser.add_argument('--label_path')
    parser.add_argument('--processed_dir', required=True)
    parser.add_argument('--split_mode', choices=['train_split','all_train','all_valid','all_test'], default='train_split')
    parser.add_argument('--num_workers', type=int, default=32)
    parser.add_argument('--batch_size', type=int, default=128, help='Proteins per LMDB shard')
    parser.add_argument('--seed', type=int, default=42)
    default_model_dir = None if use_model_cache else 'weights/ESMC-6B'
    parser.add_argument('--esmc_model_dir', default=os.environ.get('ESMC6B_MODEL_DIR', default_model_dir),
                        help='ESMC-6B model directory (defaults to ESMC6B_MODEL_DIR or weights/ESMC-6B)')
    args = parser.parse_args()
    if args.num_workers < 1 or args.batch_size < 1:
        parser.error('num_workers and batch_size must be positive')
    check_pyrosetta()
    if args.esmc_model_dir is None:
        from access_models import encoder_path

        args.esmc_model_dir = str(encoder_path())
    check_esmc_sdk(args.esmc_model_dir)
    conflicts = []
    items = collect_inputs(args.pdb_dir, args.label_path, args.split_mode, conflicts)
    groups = split_inputs(items, args.split_mode, args.seed)
    root = Path(args.processed_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'dataset.json').exists():
        raise FileExistsError(f'{root} is already complete; choose a new processed_dir')
    # Allow exact-input reruns after a failed preparation; never reuse stale records.
    signature = {'inputs': [(n,p,y,Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for n,p,y in items],
                 'split_mode': args.split_mode, 'seed': args.seed, 'batch_size': args.batch_size,
                 'esmc_model_dir': str(Path(args.esmc_model_dir).resolve())}
    signature_text = json.dumps(signature, sort_keys=True)
    marker = root / 'preparation.json'
    if marker.exists() and marker.read_text(encoding='utf-8') != signature_text:
        raise ValueError('processed_dir contains a different preparation; use a new directory')
    marker.write_text(signature_text, encoding='utf-8')
    report = root / 'label_conflicts.csv'
    with report.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['protein_name', 'kept_label', 'kept_file',
            'kept_row', 'ignored_label', 'ignored_file', 'ignored_row'])
        writer.writeheader()
        writer.writerows(conflicts)
    if conflicts:
        print(f'[Labels] Conflict report: {report}')
    import torch
    from tqdm import tqdm
    from lmdb_utils import write_lmdb_records
    cache = root / 'records'
    cache.mkdir(exist_ok=True)
    tasks = [(n,p,y,str(cache / (hashlib.sha256(n.encode()).hexdigest()+'.pt'))) for n,p,y in items]
    pending = [task for task in tasks if not Path(task[3]).exists()]
    # Spawn CPU workers before loading the GPU model, avoiding CUDA after fork.
    import multiprocessing
    with ProcessPoolExecutor(max_workers=args.num_workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for _ in tqdm(pool.map(prepare_structure, pending), total=len(pending), desc='Structure + Pair10'):
            pass
    encoder = SequenceEncoder(args.esmc_model_dir)
    for kind in ('structure','pair_energy','esmc'):
        (root / kind).mkdir(exist_ok=True)
    manifests = {kind: {'shards': []} for kind in ('structure','pair_energy','esmc')}
    manifests['pair_energy'].update(terms=PAIR_TERMS, convention='unweighted_ref2015_ci_cd_2b_bb_decomposed')
    manifests['esmc'].update(hidden_dim=2560, sequence_pooling='first_token', model_dir=args.esmc_model_dir)
    records = {task[0]: task[3] for task in tasks}
    lengths = []
    for split, split_items in groups.items():
        with (root / f'labels_{split}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['protein_name','labels'])
            writer.writerows((n,y) for n,_,y in split_items)
        for start in tqdm(range(0,len(split_items),args.batch_size), desc=f'{split} ESMC/cache'):
            index = start // args.batch_size + 1
            chunk = split_items[start:start+args.batch_size]
            structure, pairs, esmc = {}, {}, {}
            for name, _, _ in chunk:
                record = torch.load(records[name], map_location='cpu', weights_only=False)
                structure[name] = record['graph']
                pairs[name] = record['pair_energy']
                esmc[name] = encoder.encode(record['graph'][1])
            logical = f'protein_embedding_{split}_{index}.pt'
            lengths.append([str(root / logical),len(chunk)])
            for kind, values, suffix in [('structure',structure,'structure'),('pair_energy',pairs,'pair_energy'),('esmc',esmc,'esmc6b')]:
                destination = root / kind / f'{split}_{index}.{suffix}.lmdb'
                write_lmdb_records(destination, values, map_size=1 << 40)
                manifests[kind]['shards'].append({'split':split,'shard_index':index,
                    'length':len(chunk),'file_name':logical})
    for kind, manifest in manifests.items():
        (root / kind / 'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    with (root / 'data_length.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['file_path','length'])
        writer.writerows(lengths)
    (root / 'dataset.json').write_text(json.dumps({'version':'2.2',
        'splits':{key:len(value) for key,value in groups.items()},
        'labeled':bool(args.label_path),'esmc_pooling':'first_token',
        'pair_terms':PAIR_TERMS},indent=2),encoding='utf-8')
    print(f'Complete: {root}. Ready for training/train_amp.py or inference/inference.py')


if __name__ == '__main__':
    main()
