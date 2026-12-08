#!/usr/bin/env python3
"""Frozen-checkpoint modality attribution on an ACCESS v2.2 held-out split.

Computes exact three-player Shapley values over all 2^3 modality coalitions and
Integrated Gradients (IG) over continuous modality gates. No weights are updated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_batch
from torch.utils.data import Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from data_loader_esmc import DistributedEvalSampler, make_esmc_dataset  # noqa: E402
from train_esmc_ddp import build_model, seed_everything  # noqa: E402
from model_esmc import senior  # noqa: E402

MODALITIES = ("energy", "structure", "sequence")
COALITION_NAMES = {
    0: "none",
    1: "energy",
    2: "structure",
    3: "energy_structure",
    4: "sequence",
    5: "energy_sequence",
    6: "structure_sequence",
    7: "all",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--ig-steps", type=int, default=32)
    parser.add_argument(
        "--ig-baseline", type=float, default=0.01,
        help="Near-zero gate baseline; strict zero is numerically singular before LayerNorm.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="0 means the entire split; a positive value selects a seeded random subset.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-ig", action="store_true")
    return parser.parse_args()


def setup_runtime():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    if distributed:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return distributed, rank, world_size, device


def true_label_score(pred: torch.Tensor, labels, model) -> torch.Tensor:
    """Maximum cosine similarity to any annotated leaf EC for each protein."""
    scores = []
    for row, label_string in zip(pred, labels):
        indices = [
            model.node_dict[label.strip()]
            for label in str(label_string).split(";")
            if label.strip() in model.node_dict
        ]
        if not indices:
            raise KeyError(f"No checkpoint EC label matches held-out label: {label_string}")
        label_embs = model.ec_embeddings[torch.tensor(indices, device=row.device)]
        scores.append(torch.max(label_embs @ row))
    return torch.stack(scores)


def gated_model_output(model, data, modality_gates):
    """Attribution-only forward; keeps the production model source untouched."""
    node_s = data["protein"].node_s
    protein_batch = data["protein"].batch
    batch_size = int(protein_batch.max().item()) + 1
    gates = torch.as_tensor(modality_gates, device=node_s.device, dtype=node_s.dtype)
    if gates.ndim == 1:
        gates = gates.reshape(1, 3).expand(batch_size, -1)
    if gates.shape != (batch_size, 3):
        raise ValueError(f"Expected gates [3] or [batch,3], got {tuple(gates.shape)}")
    energy_gate = gates[:, 0] * float(model.use_energy)
    structure_gate = gates[:, 1] * float(model.use_structure)
    sequence_gate = gates[:, 2] * float(model.use_sequence)
    node_energy = energy_gate[protein_batch].reshape(-1, 1)
    node_structure = structure_gate[protein_batch].reshape(-1, 1)
    nodes = (
        torch.cat([node_s[:, :18] * node_structure, node_s[:, 18:] * node_energy], dim=-1),
        data["protein"].node_v * node_structure.reshape(-1, 1, 1),
    )
    edge_store = data[("protein", "p2p", "protein")]
    edge_index = edge_store.edge_index
    edge_batch = protein_batch[edge_index[0]]
    edge_structure = structure_gate[edge_batch].reshape(-1, 1)
    edges = (
        edge_store.edge_s * edge_structure,
        edge_store.edge_v * edge_structure.reshape(-1, 1, 1),
    )
    conv = model.conv_protein
    seq_embeddings, cls_embeddings = conv.encode_sequence(
        data.seq, protein_batch, data.protein_name, data.embedding_shard
    )
    seq_embeddings = seq_embeddings * sequence_gate[protein_batch].reshape(-1, 1)
    cls_embeddings = cls_embeddings * sequence_gate.reshape(-1, 1)
    if conv.use_energy:
        pair_energy = edge_store.pair_energy.to(
            device=edge_store.edge_s.device, dtype=edge_store.edge_s.dtype
        )
        pair_embedding = conv.pair_energy_encoder(pair_energy)
        pair_embedding = pair_embedding * energy_gate[edge_batch].reshape(-1, 1)
    else:
        pair_embedding = edge_store.edge_s.new_zeros(
            (edge_store.edge_s.shape[0], conv.pair_energy_embedding_dim)
        )
    edge_s_augmented = torch.cat([edges[0], pair_embedding], dim=-1)
    h_v = (torch.cat([nodes[0], seq_embeddings], dim=-1), nodes[1])
    h_e = (edge_s_augmented, edges[1])
    h_v = conv.W_v(h_v)
    h_e = conv.W_e(h_e)
    for layer in conv.layers:
        h_v = layer(h_v, edge_index, h_e)
    protein_out = conv.W_out(h_v)
    protein_out = model.layernorm(protein_out)
    for gat_layer in model.gat_layers:
        residual = protein_out
        protein_out = gat_layer(protein_out, edge_index, edge_s_augmented) + residual
        protein_out = model.SELU(model.layernorm(protein_out))
    protein_out = senior.global_max_pool(protein_out, protein_batch)
    feature_count = 30
    feature_batch = torch.repeat_interleave(torch.unique(protein_batch), repeats=feature_count)
    features = data.features * energy_gate.repeat_interleave(feature_count)
    features, _ = to_dense_batch(features, feature_batch)
    features = model.layernorm2(features)
    combined = model.fc2(torch.cat((protein_out, cls_embeddings, features), dim=1))
    pred = F.normalize(model.fc3(model.layernorm(combined)), p=2, dim=1)
    return {"pred": pred, "projected_embs": model.ec_embeddings}


def coalition_values(model, data) -> torch.Tensor:
    values = []
    with torch.no_grad():
        for mask in range(8):
            gates = data["protein"].node_s.new_tensor(
                [(mask >> index) & 1 for index in range(3)]
            )
            output = gated_model_output(model, data, gates)
            values.append(true_label_score(output["pred"], data.y, model))
    return torch.stack(values, dim=1)


def exact_shapley(values: torch.Tensor) -> torch.Tensor:
    """Exact Shapley values for three players; columns follow MODALITIES."""
    result = torch.zeros((values.shape[0], 3), device=values.device, dtype=values.dtype)
    for player in range(3):
        bit = 1 << player
        for coalition in range(8):
            if coalition & bit:
                continue
            size = coalition.bit_count()
            weight = math.factorial(size) * math.factorial(2 - size) / math.factorial(3)
            result[:, player] += weight * (values[:, coalition | bit] - values[:, coalition])
    return result


def integrated_gradients(model, data, steps: int, baseline: float):
    if steps < 2:
        raise ValueError("--ig-steps must be at least 2")
    if not 0.0 < baseline < 1.0:
        raise ValueError("--ig-baseline must be strictly between zero and one")
    batch_size = len(data.y)
    device = data["protein"].node_s.device
    with torch.no_grad():
        baseline_output = gated_model_output(
            model, data, torch.full((batch_size, 3), baseline, device=device)
        )
        baseline_score = true_label_score(baseline_output["pred"], data.y, model)
    gradients = []
    fractions = (torch.arange(steps, device=device) + 0.5) / steps
    for alpha in baseline + fractions * (1.0 - baseline):
        gates = torch.full(
            (batch_size, 3), float(alpha.item()), device=alpha.device, requires_grad=True
        )
        output = gated_model_output(model, data, gates)
        score = true_label_score(output["pred"], data.y, model)
        gradient = torch.autograd.grad(score.sum(), gates, only_inputs=True)[0]
        gradients.append(torch.nan_to_num(gradient.detach()))
    attribution = torch.stack(gradients).mean(dim=0) * (1.0 - baseline)
    return attribution, baseline_score


def bootstrap_interval(values: np.ndarray, seed: int, replicates: int = 1000):
    if not len(values):
        return [float("nan"), float("nan")]
    generator = np.random.default_rng(seed)
    estimates = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        estimates[index] = generator.choice(values, size=len(values), replace=True).mean()
    return [float(x) for x in np.quantile(estimates, [0.025, 0.975])]


def summarize(rows: list[dict], args: argparse.Namespace) -> dict:
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "root_dir": str(Path(args.root_dir).resolve()),
        "split": args.split,
        "samples": len(rows),
        "target": "max cosine similarity to annotated leaf EC embedding",
        "shapley_baseline": "all three modality gates equal zero",
        "ig_baseline": None if args.skip_ig else args.ig_baseline,
        "ig_steps": None if args.skip_ig else args.ig_steps,
        "methods": {},
    }
    delta = np.asarray([float(row["utility_all"]) - float(row["utility_none"]) for row in rows])
    summary["mean_utility_none"] = float(np.mean([float(row["utility_none"]) for row in rows]))
    summary["mean_utility_all"] = float(np.mean([float(row["utility_all"]) for row in rows]))
    summary["mean_utility_gain"] = float(delta.mean())
    for method in (["shapley"] if args.skip_ig else ["shapley", "ig"]):
        arrays = {
            modality: np.asarray([float(row[f"{method}_{modality}"]) for row in rows])
            for modality in MODALITIES
        }
        total_abs = sum(float(np.mean(np.abs(values))) for values in arrays.values())
        method_summary = {}
        for offset, (modality, values) in enumerate(arrays.items()):
            mean_abs = float(np.mean(np.abs(values)))
            method_summary[modality] = {
                "mean_signed": float(values.mean()),
                "mean_signed_95ci": bootstrap_interval(values, args.seed + offset),
                "mean_absolute": mean_abs,
                "absolute_share": mean_abs / total_abs if total_abs else float("nan"),
                "positive_fraction": float(np.mean(values > 0)),
            }
        method_delta = delta if method == "shapley" else np.asarray([
            float(row["utility_all"]) - float(row["utility_ig_baseline"]) for row in rows
        ])
        residual = np.asarray([sum(float(row[f"{method}_{m}"]) for m in MODALITIES) for row in rows]) - method_delta
        method_summary["completeness_mae"] = float(np.mean(np.abs(residual)))
        method_summary["completeness_p95_abs"] = float(np.quantile(np.abs(residual), 0.95))
        summary["methods"][method] = method_summary
    if not args.skip_ig:
        summary["shapley_ig_pearson"] = {
            modality: float(np.corrcoef(
                [float(row[f"shapley_{modality}"]) for row in rows],
                [float(row[f"ig_{modality}"]) for row in rows],
            )[0, 1])
            for modality in MODALITIES
        }
    return summary


def write_report(summary: dict, path: Path) -> None:
    lines = [
        "# ACCESS v2.2 held-out modality attribution",
        "",
        f"- Samples: {summary['samples']}",
        f"- Target: {summary['target']}",
        f"- Shapley baseline: {summary['shapley_baseline']}",
        f"- IG gate baseline: {summary['ig_baseline']}",
        f"- Mean target utility, empty/full/gain: {summary['mean_utility_none']:.6f} / "
        f"{summary['mean_utility_all']:.6f} / {summary['mean_utility_gain']:.6f}",
        "",
        "| Method | Modality | Mean signed | Bootstrap 95% CI | Mean absolute | Absolute share | Positive fraction |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for method, result in summary["methods"].items():
        for modality in MODALITIES:
            item = result[modality]
            low, high = item["mean_signed_95ci"]
            lines.append(
                f"| {method} | {modality} | {item['mean_signed']:.6f} | "
                f"[{low:.6f}, {high:.6f}] | {item['mean_absolute']:.6f} | "
                f"{100 * item['absolute_share']:.2f}% | {100 * item['positive_fraction']:.2f}% |"
            )
        lines.append(
            f"\n{method} completeness MAE: {result['completeness_mae']:.6g}; "
            f"95th percentile absolute error: {result['completeness_p95_abs']:.6g}.\n"
        )
    lines.extend([
        "## Interpretation",
        "",
        "Signed values measure change in true-label evidence relative to each method's stated baseline. "
        "Negative values mean that a modality lowers that evidence for a protein. Absolute share "
        "is the recommended global contribution percentage because signed effects can cancel.",
        "",
        "Shapley is exact for the three modality gates and allocates interaction effects fairly over "
        "all eight coalitions. IG follows a straight-line near-zero to all-one gate path; strict zero "
        "is avoided because LayerNorm makes its gradient numerically singular. Zero ablation is an "
        "operational baseline and may be out of distribution, so these values are "
        "model reliance diagnostics rather than causal biological effects.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    distributed, rank, world_size, device = setup_runtime()
    output_dir = Path(args.output_dir).resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    try:
        seed_everything(args.seed + rank)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if checkpoint.get("format_version") != "ACCESS-v2.2" or "ec_csv" not in checkpoint:
            raise ValueError("Checkpoint must be a self-contained ACCESS-v2.2 checkpoint")
        label_file = output_dir / "checkpoint_labels.csv"
        if rank == 0:
            label_file.write_text(checkpoint["ec_csv"], encoding="utf-8")
        if distributed:
            dist.barrier()
        config = argparse.Namespace(**checkpoint["args"])
        config.ec_file = str(label_file)
        config.esmc_embedding_dir = str(Path(args.root_dir) / "esmc")
        model = build_model(config, device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        root = Path(args.root_dir)
        dataset = make_esmc_dataset(
            str(root), args.split, str(root / "structure"), str(root / "pair_energy")
        )
        selected_indices = list(range(len(dataset)))
        if args.max_samples > 0 and args.max_samples < len(dataset):
            generator = torch.Generator().manual_seed(args.seed)
            selected_indices = torch.randperm(len(dataset), generator=generator)[: args.max_samples].tolist()
            dataset = Subset(dataset, selected_indices)
        sampler = DistributedEvalSampler(dataset, world_size, rank)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
        rows = []
        iterator = tqdm(loader, desc=f"Attribution rank {rank}", disable=rank != 0)
        for batch_positions, data in enumerate(iterator):
            data = data.to(device)
            values = coalition_values(model, data)
            shapley = exact_shapley(values)
            if args.skip_ig:
                ig, ig_baseline_values = None, None
            else:
                ig, ig_baseline_values = integrated_gradients(
                    model, data, args.ig_steps, args.ig_baseline
                )
            local_positions = list(range(
                rank + batch_positions * args.batch_size * world_size,
                min(len(dataset), rank + (batch_positions * args.batch_size + len(data.y)) * world_size),
                world_size,
            ))
            for row_index, (position, name, label) in enumerate(zip(local_positions, data.protein_name, data.y)):
                original_index = selected_indices[position]
                row = {
                    "dataset_index": original_index,
                    "protein_name": str(name),
                    "true_label": str(label),
                }
                for mask in range(8):
                    row[f"utility_{COALITION_NAMES[mask]}"] = float(values[row_index, mask].item())
                row["utility_ig_baseline"] = (
                    float("nan") if ig_baseline_values is None
                    else float(ig_baseline_values[row_index].item())
                )
                for index, modality in enumerate(MODALITIES):
                    row[f"shapley_{modality}"] = float(shapley[row_index, index].item())
                    row[f"ig_{modality}"] = float("nan") if ig is None else float(ig[row_index, index].item())
                row["shapley_completeness_error"] = float(
                    shapley[row_index].sum().item() - (values[row_index, 7] - values[row_index, 0]).item()
                )
                row["ig_completeness_error"] = float("nan") if ig is None else float(
                    ig[row_index].sum().item()
                    - (values[row_index, 7] - ig_baseline_values[row_index]).item()
                )
                rows.append(row)

        shard_path = output_dir / f"sample_attributions.rank{rank}.tsv"
        fieldnames = list(rows[0]) if rows else []
        with shard_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        if distributed:
            dist.barrier()
        if rank == 0:
            combined = []
            for other_rank in range(world_size):
                with (output_dir / f"sample_attributions.rank{other_rank}.tsv").open(
                    newline="", encoding="utf-8"
                ) as stream:
                    combined.extend(csv.DictReader(stream, delimiter="\t"))
            combined.sort(key=lambda row: int(row["dataset_index"]))
            final_path = output_dir / "sample_attributions.tsv"
            with final_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(combined[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(combined)
            summary = summarize(combined, args)
            (output_dir / "attribution_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            write_report(summary, output_dir / "attribution_report.md")
            print(output_dir / "attribution_report.md")
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
