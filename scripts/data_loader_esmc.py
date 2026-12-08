#!/usr/bin/env python3
"""输入：四分区虚拟索引和共享LMDB；输出：PyG Data与DDP采样器；作用：零复制读取。"""

from __future__ import annotations

import contextlib
import io
import json
import re
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Sampler

from senior_source import load_senior_module
from lmdb_utils import IndexedLmdbViewMapping, LmdbShardMapping


senior = load_senior_module("data_loader")
SHARD_RE = re.compile(r"protein_embedding_(train|valid|test)_(\d+)\.pt$")


def lmdb_name_from_pt(file_path: str, kind: str) -> str:
    """输入：原PT路径和类型；输出：LMDB分片名；作用：保持96逻辑分片映射。"""
    match = SHARD_RE.search(Path(file_path).name)
    if not match:
        raise ValueError(f"无法从PT文件名解析分片：{file_path}")
    return f"{match.group(1)}_{int(match.group(2))}.{kind}.lmdb"


def pair_lmdb_name_from_pt(file_path: str) -> str:
    """输入：原PT路径；输出：pair-energy LMDB分片名；作用：对齐结构LMDB逻辑分片。"""
    match = SHARD_RE.search(Path(file_path).name)
    if not match:
        raise ValueError(f"无法从PT文件名解析pair-energy分片：{file_path}")
    return f"{match.group(1)}_{int(match.group(2))}.pair_energy.lmdb"


class EsmcDataset(senior.ACCSEE_DataSet):
    """输入：processed目录和split；输出：38维ACCESS图；作用：增加本rank下一PT预读。"""

    def __init__(self, root: str, split: str):
        with contextlib.redirect_stdout(io.StringIO()):
            super().__init__(
                root=root,
                csv_file_path=str(Path(root) / "data_length.csv"),
                type=split,
            )
        self._prefetch_executor: Optional[ThreadPoolExecutor] = None
        self._prefetch_future: Optional[Future] = None
        self._prefetch_path: Optional[str] = None
        self._pending_prefetch_from: Optional[str] = None
        self._prefetch_next_path = {}

    def configure_rank_prefetch(self, assigned_files) -> None:
        """输入：当前rank顺序PT；输出：预读映射；作用：跳过其他rank负责的PT。"""
        normalized = [str(Path(file_path)) for file_path in assigned_files]
        self._prefetch_next_path = {
            current: following for current, following in zip(normalized, normalized[1:])
        }

    @staticmethod
    def _load_pt_sync(file_path: str):
        """输入：PT路径；输出：蛋白字典；作用：执行原始torch.load。"""
        return torch.load(file_path, map_location="cpu", weights_only=False)

    def _ensure_prefetch_executor(self) -> ThreadPoolExecutor:
        """输入：无；输出：worker本地线程池；作用：延迟创建后台预读线程。"""
        if self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="esmc-pt-prefetch",
            )
        return self._prefetch_executor

    def _start_next_prefetch(self, current_path: str) -> None:
        """输入：当前PT；输出：无；作用：后台预读本rank下一组PT。"""
        normalized = str(Path(current_path))
        next_path = self._prefetch_next_path.get(normalized)
        if next_path is None:
            self._prefetch_future = None
            self._prefetch_path = None
            return
        self._prefetch_path = next_path
        self._prefetch_future = self._ensure_prefetch_executor().submit(
            self._load_pt_sync, next_path
        )

    def _load_protein_dict(self, file_path):
        """输入：当前PT；输出：蛋白字典；作用：命中预读缓存或同步读取。"""
        normalized = str(Path(file_path))
        if self._prefetch_path == normalized and self._prefetch_future is not None:
            protein_dict = self._prefetch_future.result()
            self._prefetch_future = None
            self._prefetch_path = None
        else:
            protein_dict = self._load_pt_sync(normalized)
        self._pending_prefetch_from = normalized
        return protein_dict

    def get(self, idx):
        """输入：全局索引；输出：38维主线Data；作用：保持共享PT原始特征维度。"""
        file_path, _local_idx = self._get_file_index(idx)
        data = super().get(idx)
        data.embedding_shard = Path(file_path).name
        if self._pending_prefetch_from is not None:
            current_path = self._pending_prefetch_from
            self._pending_prefetch_from = None
            self._start_next_prefetch(current_path)
        node_s_dim = data["protein"].node_s.shape[-1]
        if node_s_dim != 38:
            raise ValueError(f"{data.protein_name} 的node_s不是38维：{node_s_dim}")
        if data.features.reshape(-1).numel() != 30:
            raise ValueError(f"{data.protein_name} 的features不是30维")
        return data


class LmdbEsmcDataset(EsmcDataset):
    """输入：共享PT、结构LMDB和可选pair-energy LMDB；输出：38维ACCESS图。"""

    def __init__(self, root: str, split: str, lmdb_root: str, pair_energy_lmdb_root: str | None = None):
        self.lmdb_root = Path(lmdb_root)
        self.pair_energy_lmdb_root = Path(pair_energy_lmdb_root) if pair_energy_lmdb_root else None
        self._pair_energy_cache = OrderedDict()
        self.pair_energy_manifest = None
        self._lmdb_split = split
        self._lmdb_root_dir = Path(root)
        self._view_manifest_path = self._lmdb_root_dir / "lmdb_view_manifest.json"
        self._view_manifest = (
            json.loads(self._view_manifest_path.read_text(encoding="utf-8"))
            if self._view_manifest_path.exists()
            else None
        )
        self._view_rows_by_file = {}
        manifest_path = self.lmdb_root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"缺少LMDB manifest：{manifest_path}")
        self.lmdb_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.pair_energy_lmdb_root is not None:
            pair_manifest_path = self.pair_energy_lmdb_root / "manifest.json"
            if not pair_manifest_path.exists():
                raise FileNotFoundError(f"缺少pair-energy manifest：{pair_manifest_path}")
            self.pair_energy_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
        super().__init__(root=root, split=split)
        self._configure_lmdb_index(split)

    def _configure_lmdb_index(self, split: str) -> None:
        """输入：split；输出：data_files等索引；作用：LMDB模式不依赖原始PT文件存在。"""
        if self._view_manifest is not None:
            rows = self._view_manifest.get("splits", {}).get(split, {}).get("shards", [])
            if not rows:
                raise ValueError(f"虚拟LMDB索引中找不到split={split}")
            self._view_rows_by_file = {str(row["logical_file"]): row for row in rows}
            self.data_files = [
                str(self._lmdb_root_dir / row["logical_file"]) for row in rows
            ]
            self.file_lengths = {
                str(self._lmdb_root_dir / row["logical_file"]): int(row["length"])
                for row in rows
            }
            self.cumulative_sizes = []
            cumulative_size = 0
            for size in self.file_lengths.values():
                cumulative_size += size
                self.cumulative_sizes.append(cumulative_size)
            return
        rows = [
            row for row in self.lmdb_manifest.get("shards", [])
            if row.get("split") == split
        ]
        rows = sorted(rows, key=lambda row: int(row["shard_index"]))
        if not rows:
            raise ValueError(f"LMDB manifest中找不到split={split}的分片")
        self.data_files = [str(self._lmdb_root_dir / row["file_name"]) for row in rows]
        self.file_lengths = {
            str(self._lmdb_root_dir / row["file_name"]): int(row["length"])
            for row in rows
        }
        self.cumulative_sizes = []
        cumulative_size = 0
        for size in self.file_lengths.values():
            cumulative_size += size
            self.cumulative_sizes.append(cumulative_size)

    def configure_rank_prefetch(self, assigned_files) -> None:
        """输入：当前rank分片；输出：无；作用：LMDB按需读取，不再预读整分片。"""
        self._prefetch_next_path = {}

    def _load_protein_dict(self, file_path):
        """输入：原始PT路径；输出：LMDB映射；作用：替代整分片torch.load。"""
        if hasattr(self.protein_dict, "close"):
            self.protein_dict.close()
        if self._view_manifest is not None:
            logical_name = Path(file_path).name
            row = self._view_rows_by_file[logical_name]
            entries = json.loads(
                (self._lmdb_root_dir / row["index_file"]).read_text(encoding="utf-8")
            )
            return IndexedLmdbViewMapping(
                self.lmdb_root,
                entries,
                kind="structure",
                max_open_shards=8,
            )
        lmdb_path = self.lmdb_root / lmdb_name_from_pt(file_path, "structure")
        return LmdbShardMapping(lmdb_path)

    def _load_pair_energy_shard(self, shard_name: str):
        """输入：pair-energy分片名；输出：LMDB映射；作用：缓存当前结构分片的边能量。"""
        if self.pair_energy_lmdb_root is None:
            return None
        if shard_name in self._pair_energy_cache:
            cached = self._pair_energy_cache.pop(shard_name)
            self._pair_energy_cache[shard_name] = cached
            return cached
        shard = LmdbShardMapping(self.pair_energy_lmdb_root / shard_name)
        self._pair_energy_cache[shard_name] = shard
        while len(self._pair_energy_cache) > 8:
            _old_name, old_shard = self._pair_energy_cache.popitem(last=False)
            if hasattr(old_shard, "close"):
                old_shard.close()
        return shard

    @staticmethod
    def _read_pair_energy_entry(entry):
        """输入：pair-energy缓存记录；输出：[E,D]张量；作用：兼容dict或裸tensor格式。"""
        if isinstance(entry, dict):
            value = entry.get("pair_energy")
        else:
            value = entry
        if value is None:
            raise ValueError("pair-energy记录缺少 pair_energy")
        return value

    def get(self, idx):
        """输入：全局索引；输出：带可选pair_energy的Data；作用：保持边能量与edge_index对齐。"""
        data = super().get(idx)
        if isinstance(self.protein_dict, IndexedLmdbViewMapping):
            data.embedding_shard = self.protein_dict.source_shard(
                str(data.protein_name)
            )
        if self.pair_energy_lmdb_root is None:
            return data
        shard_name = pair_lmdb_name_from_pt(str(data.embedding_shard))
        shard = self._load_pair_energy_shard(shard_name)
        protein_name = str(data.protein_name)
        if protein_name not in shard:
            raise KeyError(f"{shard_name} 中找不到 {protein_name} 的pair energy")
        pair_energy = self._read_pair_energy_entry(shard[protein_name]).to(torch.float32)
        edge_count = data[("protein", "p2p", "protein")].edge_s.shape[0]
        if pair_energy.shape[0] != edge_count:
            raise ValueError(
                f"{protein_name} pair_energy边数不匹配：{pair_energy.shape[0]} vs {edge_count}"
            )
        data[("protein", "p2p", "protein")].pair_energy = pair_energy
        return data


class FileWiseDistributedSampler(Sampler[int]):
    """输入：96个训练PT；输出：多rank独占PT且片内随机索引；作用：避免多卡重复读同PT。"""

    def __init__(self, dataset, replicas: int = 1, rank: int = 0, seed: int = 42):
        self.dataset = dataset
        self.replicas = replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.sizes = list(dataset.file_lengths.values())
        self.offsets = []
        offset = 0
        for size in self.sizes:
            self.offsets.append(offset)
            offset += size
        if replicas < 1 or len(self.sizes) % replicas != 0:
            raise ValueError(
                f"07版本正式训练要求rank数能整除训练PT数，"
                f"实际rank数={replicas}、PT数={len(self.sizes)}"
            )
        self.assigned_positions = list(range(rank, len(self.sizes), replicas))
        assigned_totals = [
            sum(self.sizes[position] for position in range(other, len(self.sizes), replicas))
            for other in range(replicas)
        ]
        # 末尾分片数量不完全一致时，样本更多的rank每轮随机少取少量样本。
        self.num_samples = min(assigned_totals)
        dataset.configure_rank_prefetch(
            [dataset.data_files[position] for position in self.assigned_positions]
        )

    def __iter__(self):
        """输入：当前epoch；输出：本rank索引流；作用：每个PT内部随机，跨PT保持顺序。"""
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        yielded = 0
        for position in self.assigned_positions:
            offset = self.offsets[position]
            size = self.sizes[position]
            indices = torch.randperm(size, generator=generator).tolist()
            remaining = self.num_samples - yielded
            selected = indices[:remaining]
            yield from (offset + index for index in selected)
            yielded += len(selected)
            if yielded >= self.num_samples:
                break

    def __len__(self):
        """输入：无；输出：本rank样本数；作用：保证多rank步数一致。"""
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        """输入：epoch；输出：无；作用：改变片内随机顺序和末尾多余样本丢弃位置。"""
        self.epoch = epoch


class DistributedEvalSampler(Sampler[int]):
    """输入：验证/测试集；输出：无重复rank步进索引；作用：避免评估重复样本。"""

    def __init__(self, dataset, replicas: int = 1, rank: int = 0):
        self.length = len(dataset)
        self.replicas = replicas
        self.rank = rank

    def __iter__(self):
        """输入：无；输出：当前rank评估索引；作用：按rank步进切分。"""
        return iter(range(self.rank, self.length, self.replicas))

    def __len__(self):
        """输入：无；输出：当前rank评估样本数；作用：允许小验证集分配不均。"""
        return len(range(self.rank, self.length, self.replicas))


def make_esmc_dataset(
    root_dir: str,
    split: str,
    lmdb_root: str | None = None,
    pair_energy_lmdb_root: str | None = None,
):
    """输入：PT目录、split和可选LMDB目录；输出：训练数据集；作用：统一读取模式。"""
    if lmdb_root:
        return LmdbEsmcDataset(root_dir, split, lmdb_root, pair_energy_lmdb_root)
    if pair_energy_lmdb_root:
        raise ValueError("pair_energy_lmdb_root 只能与 lmdb_root 一起使用")
    return EsmcDataset(root_dir, split)


def validate_shared_pt_layout(
    root_dir: str,
    lmdb_root: str | None = None,
    pair_energy_lmdb_root: str | None = None,
    replicas: int = 4,
) -> dict:
    """输入：processed目录；输出：布局摘要；作用：训练前校验96PT和多卡分片口径。"""
    train_data = make_esmc_dataset(root_dir, "train", lmdb_root, pair_energy_lmdb_root)
    sizes = list(train_data.file_lengths.values())
    if len(sizes) != 96:
        raise ValueError(f"训练PT数量应为96，实际为{len(sizes)}")
    pair_manifest = None
    if pair_energy_lmdb_root:
        pair_manifest_path = Path(pair_energy_lmdb_root) / "manifest.json"
        pair_manifest = json.loads(pair_manifest_path.read_text(encoding="utf-8"))
        pair_train_files = [row for row in pair_manifest.get("shards", []) if row.get("split") == "train"]
        if len(pair_train_files) != 96:
            raise ValueError(f"pair-energy训练分片应为96，实际为{len(pair_train_files)}")
    if replicas < 1 or len(sizes) % replicas != 0:
        raise ValueError(f"rank数必须整除训练PT数：rank={replicas}, train_files={len(sizes)}")
    assigned_totals = [
        sum(sizes[position] for position in range(rank, len(sizes), replicas))
        for rank in range(replicas)
    ]
    return {
        "train_files": len(sizes),
        "train_samples": sum(sizes),
        "replicas": replicas,
        "rank_totals": assigned_totals,
        "rank_samples_per_epoch": min(assigned_totals),
        "last_group": sizes[-4:],
        "storage": "lmdb" if lmdb_root else "pt",
        "pair_energy": bool(pair_energy_lmdb_root),
        "pair_energy_terms": pair_manifest.get("terms") if pair_manifest else None,
    }
