#!/usr/bin/env python3
"""输入：8:1:1虚拟索引、415外测及三类LMDB；输出：Node+Pair训练和双测试结果。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from data_loader_esmc import (
    DistributedEvalSampler,
    FileWiseDistributedSampler,
    make_esmc_dataset,
    validate_shared_pt_layout,
)
from model_esmc import EsmcACCESS
from senior_source import load_senior_module


senior_train = load_senior_module("train")


class ParentHierarchyLoss(torch.nn.Module):
    """输入：预测向量和EC层级target；输出：总loss；作用：加入父类正样本joint loss。"""

    def __init__(self):
        super().__init__()
        # v1.1 enzyme hierarchy coefficients; EC0 is identified separately.
        self.weight_map = {1: 2.0, 2: 1.5, 3: 1.2, 4: 0.8}
        self.non_enzyme_weight = 0.05

    def compute_joint_loss(self, y_pred, hierarchy_embs, levels, external_weights=None, is_non_enzyme=None):
        """输入：预测向量、层级EC embedding和层级号；输出：加权joint loss。"""
        device = y_pred.device
        max_num = max(len(items) for items in hierarchy_embs)
        dim = y_pred.size(1)
        padded_embeds = []
        padded_weights = []
        masks = []
        for sample_index, (embs, lvls) in enumerate(zip(hierarchy_embs, levels)):
            count = len(embs)
            pad = max_num - count
            padded_embeds.append(
                torch.cat([torch.stack(embs), torch.zeros(pad, dim, device=device)])
            )
            padded_weights.append(
                torch.tensor(
                    [(self.non_enzyme_weight if is_non_enzyme is not None and is_non_enzyme[sample_index][i]
                      else self.weight_map[int(level)]) * (external_weights[sample_index][i] if external_weights is not None else 1.0)
                     for i, level in enumerate(lvls)] + [0.0] * pad,
                    device=device,
                    dtype=y_pred.dtype,
                )
            )
            masks.append(
                torch.tensor([1] * count + [0] * pad, dtype=torch.bool, device=device)
            )
        padded_embeds = torch.stack(padded_embeds)
        padded_weights = torch.stack(padded_weights)
        masks = torch.stack(masks)
        distances = torch.norm(y_pred.unsqueeze(1) - padded_embeds, p=2, dim=-1)
        loss_matrix = (distances**2) * padded_weights
        loss_matrix = loss_matrix * masks.float()
        sample_loss = loss_matrix.sum(dim=-1) / masks.sum(dim=-1).clamp(min=1)
        return sample_loss.mean()

    def forward(self, model_output, target_info):
        """输入：模型输出和层级target；输出：joint loss + leaf hard-negative loss。"""
        y_pred = model_output["pred"]
        joint_loss = self.compute_joint_loss(
            y_pred,
            target_info["hierarchy_embs"],
            target_info["levels"],
            target_info.get("external_weights"),
            target_info["is_non_enzyme"],
        )
        hard_negatives = model_output["hard_negatives"]
        dn = hard_negatives["Dn"]
        margins = hard_negatives["margins"]
        mask = hard_negatives["mask"]
        negs_exist = hard_negatives["negs_exist"]
        if not negs_exist.any():
            return joint_loss

        y_pred_valid = y_pred[negs_exist]
        dn_valid = dn[negs_exist]
        margins_valid = margins[negs_exist]
        mask_valid = mask[negs_exist]
        leaf_embs = target_info["leaf_embs"]
        max_positives = max(len(pos_list) for pos_list in leaf_embs)
        padded_embs = []
        for emb in leaf_embs:
            pad_size = max_positives - len(emb)
            padded_embs.append(
                F.pad(torch.stack(emb, dim=0), (0, 0, 0, pad_size), value=0)
            )
        y_true_valid = torch.stack(padded_embs)[negs_exist]
        dp = torch.norm(y_pred_valid.unsqueeze(1) - y_true_valid, dim=-1)
        dp_expanded = dp.unsqueeze(-1).expand_as(dn_valid)
        loss_matrix = torch.clamp_min(dp_expanded - dn_valid + margins_valid, 0)
        masked_loss = loss_matrix * mask_valid.float()
        sample_loss = (
            masked_loss.sum(dim=(1, 2))
            / mask_valid.sum(dim=(1, 2)).clamp(min=1)
        )
        return joint_loss + sample_loss.mean()


def seed_everything(seed: int) -> None:
    """输入：随机种子；输出：无；作用：复现采样与训练随机性。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def setup_distributed():
    """输入：torchrun环境变量；输出：DDP状态、rank和设备；作用：初始化多卡训练。"""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    if is_ddp:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return is_ddp, rank, world_size, device


def cleanup_distributed(is_ddp: bool) -> None:
    """输入：DDP状态；输出：无；作用：释放进程组。"""
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def raw_model(model):
    """输入：可能被DDP包装的模型；输出：原始模型；作用：保存和评估时访问真实模块。"""
    return model.module if isinstance(model, DDP) else model


def configure_logging(result_dir: Path, rank: int) -> None:
    """输入：结果目录和rank；输出：无；作用：只让rank0写正式日志。"""
    if rank == 0:
        result_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=result_dir / "logfile.log",
            level=logging.INFO,
            format="%(asctime)s %(message)s",
        )
        logging.getLogger().addHandler(logging.StreamHandler())
    else:
        logging.basicConfig(level=logging.ERROR)


def make_loader(dataset, batch_size: int, workers: int, sampler, device):
    """输入：数据集和采样器；输出：PyG DataLoader；作用：统一训练/评估加载参数。"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


def reduce_pair(total: float, count: int, device, is_ddp: bool) -> float:
    """输入：局部总和与数量；输出：全局平均；作用：汇总loss。"""
    pair = torch.tensor([total, count], dtype=torch.float64, device=device)
    if is_ddp:
        dist.all_reduce(pair, op=dist.ReduceOp.SUM)
    return (pair[0] / pair[1].clamp(min=1)).item()


def all_gather_rows(rows: list, is_ddp: bool, world_size: int) -> list:
    """输入：当前rank明细；输出：全rank明细；作用：无重复汇总评估结果。"""
    if not is_ddp:
        return rows
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, rows)
    return [row for part in gathered for row in part]


def predict_labels(distances: np.ndarray, names: list, ec_keys: list) -> list:
    """输入：距离矩阵；输出：maximum separation预测；作用：复用学长指标口径。"""
    frame = pd.DataFrame(distances.T, index=ec_keys, columns=names)
    predictions, _top10, _confidence = senior_train.write_max_sep_choices(frame)
    return predictions


def compute_ec_metrics(rows: list, ec_keys: list) -> dict:
    """输入：预测明细；输出：普通与层级指标；作用：复用主线评估口径。"""
    true_labels = [str(row["true"]).split(";") for row in rows]
    pred_labels = [str(row["pred"]).split(";") if row["pred"] else [] for row in rows]
    pred_probs = []
    for row, labels in zip(rows, pred_labels):
        if not labels:
            pred_probs.append(torch.tensor([], dtype=torch.float32))
            continue
        distances = torch.tensor(
            [float(f"{distance:.4f}") for distance in row["pred_scores"]],
            dtype=torch.float32,
        ).clamp(min=1e-8)
        probs = (1 - torch.exp(-1 / distances)) / (1 + torch.exp(-1 / distances))
        pred_probs.append(probs / torch.sum(probs).clamp(min=1e-8))
    all_true_labels = {label for labels in true_labels for label in labels}
    precision, recall, f1, auc, _accuracy = senior_train.get_eval_metrics(
        pred_labels, pred_probs, true_labels, all_true_labels
    )
    hierarchical = senior_train.hierarchical_metrics(true_labels, pred_labels)
    return {
        "samples": len(rows),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "hierarchical_precision": hierarchical["precision"],
        "hierarchical_recall": hierarchical["recall"],
        "hierarchical_f1": hierarchical["f1"],
    }


def evaluate(model, dataset, args, device, is_ddp: bool, rank: int, world_size: int):
    """输入：模型和评估集；输出：loss、指标和明细；作用：rank0去重后计算指标。"""
    sampler = DistributedEvalSampler(dataset, world_size, rank)
    loader = make_loader(dataset, args.batch_size, args.num_workers, sampler, device)
    criterion = ParentHierarchyLoss()
    model.eval()
    base = raw_model(model)
    ec_keys = list(base.node_dict.keys())
    ec_to_index = {ec: index for index, ec in enumerate(ec_keys)}
    local_rows = []
    loss_sum = 0.0
    count = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            output = base(data)
            target_info = base.get_embeddings(data.y, device=device)
            loss = criterion(output, target_info)
            names = [str(item) for item in data.protein_name]
            truths = [str(item) for item in data.y]
            distances = torch.cdist(output["pred"], base.ec_embeddings).detach().cpu().numpy()
            predictions = predict_labels(distances, names, ec_keys)
            for index, name in enumerate(names):
                predicted_labels = (
                    predictions[index].split(";") if predictions[index] else []
                )
                local_rows.append(
                    {
                        "protein_name": name,
                        "true": truths[index],
                        "pred": predictions[index],
                        "pred_scores": np.asarray(
                            [distances[index, ec_to_index[label]] for label in predicted_labels],
                            dtype=np.float32,
                        ),
                    }
                )
            loss_sum += loss.item() * len(names)
            count += len(names)
    average_loss = reduce_pair(loss_sum, count, device, is_ddp)
    rows = all_gather_rows(local_rows, is_ddp, world_size)
    if rank == 0:
        rows = list({row["protein_name"]: row for row in rows}.values())
        return average_loss, compute_ec_metrics(rows, ec_keys), rows
    return average_loss, None, []


def save_ec_outputs(rows: list, result_dir: Path, prefix: str) -> None:
    """输入：评估明细；输出：预测/真值CSV；作用：保存可复核结果。"""
    pd.DataFrame(
        [{"protein_name": row["protein_name"], "pred_label": row["pred"]} for row in rows]
    ).to_csv(result_dir / f"{prefix}_pred.csv", index=False)
    pd.DataFrame(
        [{"protein_name": row["protein_name"], "true_label": row["true"]} for row in rows]
    ).to_csv(result_dir / f"{prefix}_true.csv", index=False)


def save_metrics(path: Path, title: str, metrics: dict, loss: float) -> None:
    """输入：指标字典；输出：Markdown汇总；作用：便于人工快速查看。"""
    lines = [f"# {title}", "", f"- loss: {loss:.6f}"]
    for key, value in metrics.items():
        lines.append(f"- {key}: {value:.6f}" if isinstance(value, float) else f"- {key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_model(args, device):
    """输入：CLI参数；输出：Node+Pair模型；作用：统一ESMC与hard-negative默认口径。"""
    return EsmcACCESS(
        ec_file=args.ec_file,
        dropout=args.dropout,
        hard_negative_top_k=args.hard_negative_top_k,
        esmc_embedding_dir=args.esmc_embedding_dir,
        esmc_cache_size=args.esmc_cache_size,
        pair_energy_dim=args.pair_energy_dim,
        pair_energy_embedding_dim=args.pair_energy_embedding_dim,
        modalities=args.modalities,
    ).to(device)


def load_checkpoint_if_needed(model, optimizer, scheduler, checkpoint_path: Path, device, no_resume: bool, weight_digest=None, early_stopping_min_delta=0.0):
    """输入：模型与checkpoint；输出：训练及早停状态；作用：完整支持断点续训。"""
    if no_resume or not checkpoint_path.exists():
        return 0, -1.0, -1.0, 0
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get('hierarchy_loss_version') != 'v11_levels_zero005':
        raise ValueError('Hierarchy loss changed. Use a new resultFolder for this experiment.')
    if checkpoint.get('weight_digest') != weight_digest:
        raise ValueError('External weights changed since checkpoint. Use a new resultFolder for the weighted experiment.')
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    best_f1 = float(checkpoint.get("best_f1", -1.0))
    reference_f1 = float(checkpoint.get("early_stop_reference_f1", best_f1))
    bad_epochs = int(checkpoint.get("early_stop_bad_epochs", 0))
    old_delta = checkpoint.get("args", {}).get("early_stopping_min_delta", 0.0002)
    if old_delta != early_stopping_min_delta:
        # The old counter used a different definition of improvement.
        reference_f1, bad_epochs = best_f1, 0
        logging.info("Early stopping min_delta changed; reset patience counter and use saved best F1.")
    return (
        int(checkpoint["epoch"]) + 1,
        best_f1,
        reference_f1,
        bad_epochs,
    )


def parse_args():
    """输入：命令行；输出：训练参数；作用：提供07阶段正式训练入口。"""
    parser = argparse.ArgumentParser(description="Train ACCESS 04 with cached ESMC-6B embeddings.")
    parser.add_argument(
        "--root_dir",
        default=(
            "04_esmc6b_top30/"
            "07_train185488_valid23186_test23186_external415/"
            "00_data/results/processed"
        ),
        help="8:1:1及外部415虚拟索引目录。",
    )
    parser.add_argument(
        "--result_dir",
        default=(
            "04_esmc6b_top30/"
            "07_train185488_valid23186_test23186_external415/"
            "03_node_pair/results/bs32_4xa100"
        ),
    )
    parser.add_argument("--ec_file", default="PDB_file/train_benchmark_sim30.csv")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--early_stopping_patience", type=int, default=100,
                        help="Stop when non-improving epochs exceed this value (v1.1 semantics).")
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hard_negative_top_k", type=int, default=30)
    parser.add_argument(
        "--esmc_embedding_dir",
        default=os.environ.get(
            "ESMC_EMBEDDING_DIR",
            "00_project_docs/shared_esmc6b_lmdb_fp16_shards",
        ),
        help="离线HuggingFace ESMC-6B embedding缓存目录，默认使用fp16 LMDB分片。",
    )
    parser.add_argument(
        "--lmdb_root",
        default="00_project_docs/shared_structure_lmdb_shards",
        help="分片LMDB根目录；默认读取LMDB结构/标签/seq。",
    )
    parser.add_argument(
        "--pair_energy_lmdb_root",
        default=os.environ.get(
            "PAIR_ENERGY_LMDB_ROOT",
            "00_project_docs/shared_pair_energy_lmdb_node_pair_10term",
        ),
        help="Rosetta残基对能量LMDB根目录，分片必须与结构LMDB的edge_index顺序对齐。",
    )
    parser.add_argument("--pair_energy_dim", type=int, default=10)
    parser.add_argument("--pair_energy_embedding_dim", type=int, default=32)
    parser.add_argument(
        "--modalities",
        default="energy,structure,sequence",
        help="启用模态，逗号分隔：energy、structure、sequence。",
    )
    parser.add_argument("--esmc_cache_size", type=int, default=1)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument('--label_path', '--weight_path', dest='weight_path', default=None,
                        help='External CSV(s), comma separated: protein_name,labels,weights; training joint loss only')
    parser.add_argument("--portable_layout", action="store_true",
                        help="Use self-contained v2.2 preprocessing output; test415 is optional")
    return parser.parse_args()


def main() -> None:
    """输入：CLI参数；输出：checkpoint、指标和预测文件；作用：执行07阶段多卡训练。"""
    args = parse_args()
    from sample_weights import load_weights, batch_weights
    import hashlib
    weight_table = load_weights(args.weight_path) if args.weight_path else {}
    weight_text = json.dumps(weight_table, sort_keys=True, ensure_ascii=False)
    weight_digest = hashlib.sha256(weight_text.encode('utf-8')).hexdigest() if args.weight_path else None
    is_ddp, rank, world_size, device = setup_distributed()
    try:
        seed_everything(args.seed + rank)
        torch.set_num_threads(1)
        torch.multiprocessing.set_sharing_strategy("file_system")
        result_dir = Path(args.result_dir)
        configure_logging(result_dir, rank)
        if args.weight_path:
            training_labels = pd.read_csv(args.ec_file).drop_duplicates('protein_name')
            # Validate against cached labels before the first GPU training step.
            batch_weights(training_labels.protein_name, training_labels.labels, weight_table)
            if rank == 0:
                matched = sum(str(name) in weight_table for name in training_labels.protein_name)
                logging.info(f'External weights: {matched}/{len(training_labels)} training proteins matched; unmatched=1.0; joint loss only')
        if rank == 0:
            layout = ({"root_dir": args.root_dir, "portable_layout": True} if args.portable_layout else validate_shared_pt_layout(
                args.root_dir,
                args.lmdb_root or None,
                args.pair_energy_lmdb_root or None,
                world_size,
            ))
            layout["modalities"] = [
                item.strip() for item in args.modalities.split(",") if item.strip()
            ]
            (result_dir / "input_layout.json").write_text(
                json.dumps(layout, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logging.info(f"输入PT布局：{layout}")
        if is_ddp:
            dist.barrier()

        train_data = make_esmc_dataset(
            args.root_dir,
            "train",
            args.lmdb_root or None,
            args.pair_energy_lmdb_root or None,
        )
        valid_data = make_esmc_dataset(
            args.root_dir,
            "valid",
            args.lmdb_root or None,
            args.pair_energy_lmdb_root or None,
        )
        test_data = make_esmc_dataset(
            args.root_dir,
            "test",
            args.lmdb_root or None,
            args.pair_energy_lmdb_root or None,
        )
        has_test415 = not args.portable_layout
        test415_data = make_esmc_dataset(
            args.root_dir,
            "test415",
            args.lmdb_root or None,
            args.pair_energy_lmdb_root or None,
        ) if has_test415 else None
        if args.portable_layout:
            from torch.utils.data.distributed import DistributedSampler
            train_sampler = DistributedSampler(train_data, world_size, rank, seed=args.seed)
        else:
            train_sampler = FileWiseDistributedSampler(train_data, world_size, rank, args.seed)
        if not len(train_data) or not len(valid_data):
            raise ValueError('Training requires nonempty train and valid splits; use --split_mode train_split')
        train_loader = make_loader(
            train_data, args.batch_size, args.num_workers, train_sampler, device
        )
        model = build_model(args, device)
        optimizer = torch.optim.SGD(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=1, T_mult=2, eta_min=0.0001)
        start_epoch, best_f1, early_stop_reference_f1, early_stop_bad_epochs = load_checkpoint_if_needed(
            model,
            optimizer,
            scheduler,
            result_dir / "checkpoint.pt",
            device,
            args.no_resume,
            weight_digest,
            args.early_stopping_min_delta,
        )
        if is_ddp:
            model = DDP(
                model,
                device_ids=[device.index] if device.type == "cuda" else None,
                find_unused_parameters=True,
            )
        if rank == 0 and args.weight_path:
            (result_dir/'external_weights.json').write_text(weight_text, encoding='utf-8')
        criterion = ParentHierarchyLoss()
        history = []
        history_path = result_dir / "training_validation_results.csv"
        if history_path.exists() and not args.no_resume:
            history = pd.read_csv(history_path).to_dict("records")

        for epoch in range(start_epoch, args.epochs):
            train_sampler.set_epoch(epoch)
            model.train()
            total = 0.0
            count = 0
            iterator = tqdm(train_loader, desc=f"esmc epoch {epoch + 1}", disable=rank != 0)
            for step, data in enumerate(iterator, start=1):
                data = data.to(device)
                optimizer.zero_grad(set_to_none=True)
                output = model(data)
                weights = batch_weights(data.protein_name, data.y, weight_table) if args.weight_path else None
                target_info = raw_model(model).get_embeddings(data.y, device=device, sample_weights=weights)
                loss = criterion(output, target_info)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total += loss.item() * len(data.y)
                count += len(data.y)
                if args.max_train_steps is not None and step >= args.max_train_steps:
                    break

            train_loss = reduce_pair(total, count, device, is_ddp)
            if args.skip_eval:
                if rank == 0:
                    logging.info({"epoch": epoch + 1, "train_loss": train_loss, "skip_eval": True})
                break
            valid_loss, valid_metrics, valid_rows = evaluate(
                model, valid_data, args, device, is_ddp, rank, world_size
            )
            stop_training = False
            if rank == 0:
                row = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "valid_loss": valid_loss,
                    **valid_metrics,
                }
                current_f1 = float(valid_metrics["f1"])
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    is_best = True
                else:
                    is_best = False
                if current_f1 > early_stop_reference_f1 + args.early_stopping_min_delta:
                    early_stop_reference_f1 = current_f1
                    early_stop_bad_epochs = 0
                else:
                    early_stop_bad_epochs += 1
                stop_training = early_stop_bad_epochs > args.early_stopping_patience
                row["best_f1"] = best_f1
                row["early_stop_bad_epochs"] = early_stop_bad_epochs
                history.append(row)
                pd.DataFrame(history).to_csv(history_path, index=False)
                checkpoint = {
                    "format_version": "ACCESS-v2.2",
                    "hierarchy_loss_version": "v11_levels_zero005",
                    "weight_digest": weight_digest,
                    "ec_csv": Path(args.ec_file).read_text(encoding="utf-8"),
                    "epoch": epoch,
                    "model_state_dict": raw_model(model).state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_f1": best_f1,
                    "early_stop_reference_f1": early_stop_reference_f1,
                    "early_stop_bad_epochs": early_stop_bad_epochs,
                    "valid_metrics": valid_metrics,
                    "args": vars(args),
                }
                torch.save(checkpoint, result_dir / "checkpoint.pt")
                if is_best:
                    torch.save(checkpoint, result_dir / "best_model.pt")
                    save_ec_outputs(valid_rows, result_dir, "valid")
                logging.info(row)
            if is_ddp:
                stop_tensor = torch.tensor([int(stop_training)], device=device)
                dist.broadcast(stop_tensor, src=0)
                stop_training = bool(stop_tensor.item())
                dist.barrier()
            if stop_training:
                if rank == 0:
                    logging.info(
                        f"Early stopping: {early_stop_bad_epochs} consecutive epochs without "
                        f"valid F1 improvement > {args.early_stopping_min_delta} "
                        f"(patience={args.early_stopping_patience})."
                    )
                break

        if args.skip_eval:
            return

        best_path = result_dir / "best_model.pt"
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=device, weights_only=False)
            raw_model(model).load_state_dict(checkpoint["model_state_dict"])
        test_loss, test_metrics, test_rows = evaluate(
            model, test_data, args, device, is_ddp, rank, world_size
        )
        if rank == 0:
            save_ec_outputs(test_rows, result_dir, "test")
            save_metrics(
                result_dir / "test_metrics_summary.md",
                "ACCESS ESMC-6B Internal Test Metrics",
                test_metrics,
                test_loss,
            )
            logging.info(f"内部test指标：{test_metrics}")
        if is_ddp:
            dist.barrier()

        if test415_data is None:
            return
        test415_loss, test415_metrics, test415_rows = evaluate(
            model, test415_data, args, device, is_ddp, rank, world_size
        )
        if rank == 0:
            save_ec_outputs(test415_rows, result_dir, "test415")
            save_metrics(
                result_dir / "test415_metrics_summary.md",
                "ACCESS ESMC-6B Independent Test415 Metrics",
                test415_metrics,
                test415_loss,
            )
            logging.info(f"独立test415指标：{test415_metrics}")
    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
