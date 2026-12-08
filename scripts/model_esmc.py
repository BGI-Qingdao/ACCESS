#!/usr/bin/env python3
"""输入：38维ACCESS图和离线ESMC缓存；输出：64维蛋白表征与hard negatives。"""

from __future__ import annotations

import json
import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.init import xavier_uniform_
from torch_geometric.utils import to_dense_batch

from senior_source import load_senior_module
from lmdb_utils import LmdbShardMapping


senior = load_senior_module("model")
SHARD_RE = re.compile(r"protein_embedding_(train|valid|test)_(\d+)\.pt$")
VALID_MODALITIES = {"energy", "structure", "sequence"}

ID_TO_AA = {
    23: "C",
    13: "D",
    8: "S",
    16: "Q",
    15: "K",
    12: "I",
    14: "P",
    11: "T",
    18: "F",
    5: "A",
    6: "G",
    21: "H",
    9: "E",
    4: "L",
    10: "R",
    22: "W",
    7: "V",
    17: "N",
    19: "Y",
    20: "M",
}


class GCNEmbeddingBMM(nn.Module):
    """输入：EC图节点；输出：64维标签embedding；作用：bmm替换einsum并去掉第一层b1。"""

    def __init__(self, num_labels: int, embedding_dim: int):
        super().__init__()
        self.embed_dim = embedding_dim
        self.layernorm = nn.LayerNorm(embedding_dim)
        self.conv1 = senior.GCNConv(embedding_dim, embedding_dim)
        self.conv2 = senior.GCNConv(embedding_dim, embedding_dim)
        self.W1 = nn.Parameter(torch.empty(num_labels, embedding_dim, embedding_dim))
        # 学长原代码保留：self.b1 = nn.Parameter(torch.Tensor(num_labels, embedding_dim))
        # 04默认优化：第一层标签专属偏置b1删除。
        self.W2 = nn.Parameter(torch.empty(num_labels, embedding_dim, embedding_dim))
        self.b2 = nn.Parameter(torch.zeros(num_labels, embedding_dim))
        xavier_uniform_(self.W1.view(-1, embedding_dim))
        xavier_uniform_(self.W2.view(-1, embedding_dim))

    def forward(self, x, edge_index, edge_weight):
        """输入：初始EC embedding和EC图；输出：变换后的EC embedding。"""
        x = torch.selu(self.conv1(x, edge_index, edge_weight=edge_weight))
        x = torch.selu(self.conv2(x, edge_index, edge_weight=edge_weight))
        transformed = torch.bmm(x.unsqueeze(1), self.W1).squeeze(1)
        transformed = self.layernorm(transformed)
        transformed = torch.bmm(transformed.unsqueeze(1), self.W2).squeeze(1) + self.b2
        return transformed


class PairEnergyEncoder(nn.Module):
    """输入：Rosetta残基对能量；输出：边能量embedding；作用：把pair能量接入edge_s。"""

    def __init__(self, pair_energy_dim: int = 10, output_dim: int = 32):
        super().__init__()
        self.pair_energy_dim = int(pair_energy_dim)
        self.output_dim = int(output_dim)
        self.encoder = nn.Sequential(
            nn.LayerNorm(self.pair_energy_dim),
            nn.Linear(self.pair_energy_dim, self.output_dim),
            nn.SELU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.LayerNorm(self.output_dim),
        )

    def forward(self, pair_energy):
        """输入：[E,10] pair能量；输出：[E,32] 边能量embedding。"""
        pair_energy = torch.nan_to_num(pair_energy)
        return self.encoder(pair_energy)


class CachedESMCGVPEmbedding(nn.Module):
    """输入：38维节点、边和缓存索引；输出：GVP节点表征和ESMC整蛋白表征。"""

    def __init__(
        self,
        node_in_dim=(38, 3),
        node_h_dim=(128, 16),
        edge_in_dim=(32, 1),
        edge_h_dim=(32, 1),
        embedding_dir: Optional[str] = None,
        cache_size: int = 1,
        num_layers: int = 3,
        drop_rate: float = 0.3,
        pair_energy_dim: int = 10,
        pair_energy_embedding_dim: int = 32,
        use_energy: bool = True,
        use_sequence: bool = True,
    ):
        super().__init__()
        if not embedding_dir:
            raise ValueError("必须提供 --esmc_embedding_dir，训练阶段只读取离线ESMC缓存。")
        self.embedding_dir = Path(embedding_dir)
        self.manifest = self._load_manifest(self.embedding_dir)
        self.esmc_hidden_dim = int(self.manifest["hidden_dim"])
        self.cache_size = int(cache_size)
        self._shard_cache: OrderedDict[str, dict] = OrderedDict()
        self.fc = nn.Linear(self.esmc_hidden_dim, 128)
        self.layer_norm = nn.LayerNorm(128)
        self.pair_energy_dim = int(pair_energy_dim)
        self.pair_energy_embedding_dim = int(pair_energy_embedding_dim)
        self.use_energy = bool(use_energy)
        self.use_sequence = bool(use_sequence)
        self.pair_energy_encoder = PairEnergyEncoder(
            self.pair_energy_dim,
            self.pair_energy_embedding_dim,
        )

        node_in_dim = (node_in_dim[0] + 128, node_in_dim[1])
        edge_in_dim = (edge_in_dim[0] + self.pair_energy_embedding_dim, edge_in_dim[1])
        self.W_v = nn.Sequential(
            senior.LayerNorm(node_in_dim),
            senior.GVP(node_in_dim, node_h_dim, activations=(None, None)),
        )
        self.W_e = nn.Sequential(
            senior.LayerNorm(edge_in_dim),
            senior.GVP(edge_in_dim, edge_h_dim, activations=(None, None)),
        )
        self.layers = nn.ModuleList(
            senior.GVPConvLayer(node_h_dim, edge_h_dim, drop_rate=drop_rate)
            for _ in range(num_layers)
        )
        self.W_out = nn.Sequential(
            senior.LayerNorm(node_h_dim),
            senior.GVP(node_h_dim, (node_h_dim[0], 0)),
        )

    @staticmethod
    def _load_manifest(embedding_dir: Path) -> dict:
        """输入：embedding目录；输出：manifest字典；作用：读取hidden维度和缓存格式。"""
        manifest_path = embedding_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"缺少ESMC缓存manifest：{manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "hidden_dim" not in manifest:
            raise ValueError(f"{manifest_path} 缺少 hidden_dim")
        return manifest

    @staticmethod
    def _as_list(value):
        """输入：PyG批处理后的字段；输出：Python列表；作用：兼容单样本和batch。"""
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    @staticmethod
    def _read_entry(entry):
        """输入：单条缓存记录；输出：残基embedding和整蛋白embedding；作用：兼容缓存格式。"""
        if isinstance(entry, dict):
            residue = entry.get("residue_embedding")
            sequence = entry.get("sequence_embedding")
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            residue, sequence = entry[0], entry[1]
        else:
            raise TypeError(f"不支持的ESMC缓存记录类型：{type(entry)}")
        if residue is None or sequence is None:
            raise ValueError("ESMC缓存记录缺少 residue_embedding 或 sequence_embedding")
        return residue, sequence

    def _load_shard(self, shard_name: str) -> dict:
        """输入：原始PT分片名；输出：该分片embedding字典；作用：按需缓存分片。"""
        if shard_name in self._shard_cache:
            shard = self._shard_cache.pop(shard_name)
            self._shard_cache[shard_name] = shard
            return shard
        shard_path = self.embedding_dir / shard_name
        if shard_path.exists():
            shard = torch.load(shard_path, map_location="cpu", weights_only=False)
        else:
            match = SHARD_RE.search(shard_name)
            if not match:
                raise FileNotFoundError(f"缺少ESMC embedding分片：{shard_path}")
            stem = f"{match.group(1)}_{int(match.group(2))}"
            lmdb_path = self.embedding_dir / f"{stem}.esmc6b.lmdb"
            shard = LmdbShardMapping(lmdb_path)
        self._shard_cache[shard_name] = shard
        while len(self._shard_cache) > self.cache_size:
            _old_name, old_shard = self._shard_cache.popitem(last=False)
            if hasattr(old_shard, "close"):
                old_shard.close()
        return shard

    def encode_sequence(self, seq, batch, protein_names, embedding_shards):
        """输入：稀疏token和缓存定位字段；输出：稀疏残基128维及整蛋白128维。"""
        seq_dense, seq_mask = to_dense_batch(seq, batch, fill_value=0)
        device = seq.device
        if not self.use_sequence:
            sparse = torch.zeros((seq.shape[0], 128), device=device, dtype=self.fc.weight.dtype)
            whole = torch.zeros(
                (seq_dense.shape[0], 128),
                device=device,
                dtype=self.fc.weight.dtype,
            )
            return sparse, whole
        protein_names = [str(name) for name in self._as_list(protein_names)]
        embedding_shards = [str(name) for name in self._as_list(embedding_shards)]
        if len(embedding_shards) == 1 and len(protein_names) > 1:
            embedding_shards = embedding_shards * len(protein_names)
        if len(protein_names) != seq_dense.size(0) or len(embedding_shards) != seq_dense.size(0):
            raise ValueError(
                f"缓存定位字段数量不匹配：proteins={len(protein_names)} "
                f"shards={len(embedding_shards)} batch={seq_dense.size(0)}"
            )

        max_len = seq_dense.size(1)
        dense = torch.zeros(
            (len(protein_names), max_len, self.esmc_hidden_dim),
            device=device,
            dtype=self.fc.weight.dtype,
        )
        sequence_chunks = []
        for index, (protein_name, shard_name) in enumerate(zip(protein_names, embedding_shards)):
            shard = self._load_shard(shard_name)
            if protein_name not in shard:
                raise KeyError(f"{shard_name} 中找不到 {protein_name} 的ESMC embedding")
            residue_raw, sequence_raw = self._read_entry(shard[protein_name])
            length = int(seq_mask[index].sum().item())
            if residue_raw.shape[0] != length:
                raise ValueError(
                    f"{protein_name} 的ESMC长度{residue_raw.shape[0]}与图节点长度{length}不一致"
                )
            dense[index, :length] = residue_raw.to(device=device, dtype=dense.dtype)
            sequence_chunks.append(sequence_raw.to(device=device, dtype=dense.dtype))
        projected = self.layer_norm(self.fc(dense))
        cls_embeddings = self.layer_norm(self.fc(torch.stack(sequence_chunks, dim=0)))
        sparse = senior.flatten_dense_to_sparse(projected * seq_mask.unsqueeze(-1).float(), seq_mask)
        return sparse, cls_embeddings

    def augment_edge_s(self, edge_s, pair_energy):
        """输入：原edge_s和pair_energy；输出：拼接后的edge_s；作用：供GVP和GAT共用。"""
        if not self.use_energy:
            pair_embedding = torch.zeros(
                (edge_s.shape[0], self.pair_energy_embedding_dim),
                device=edge_s.device,
                dtype=edge_s.dtype,
            )
            return torch.cat([edge_s, pair_embedding], dim=-1)
        if pair_energy is None:
            raise ValueError("Node+Pair版本必须提供 pair_energy_lmdb_root 和 pair_energy")
        if pair_energy.shape[-1] != self.pair_energy_dim:
            raise ValueError(
                f"pair_energy维度应为{self.pair_energy_dim}，实际为{pair_energy.shape[-1]}"
            )
        pair_energy = pair_energy.to(device=edge_s.device, dtype=edge_s.dtype)
        pair_embedding = self.pair_energy_encoder(pair_energy)
        return torch.cat([edge_s, pair_embedding], dim=-1)

    def forward(self, h_V, edge_index, h_E, seq, batch, protein_names, embedding_shards, pair_energy):
        """输入：图和序列；输出：GVP节点输出与CLS；作用：保持主线融合结构。"""
        seq_embeddings, cls_embeddings = self.encode_sequence(
            seq, batch, protein_names, embedding_shards
        )
        edge_s = self.augment_edge_s(h_E[0], pair_energy)
        h_E = (edge_s, h_E[1])
        h_V = (torch.cat([h_V[0], seq_embeddings], dim=-1), h_V[1])
        if h_V[0].requires_grad:
            h_V[0].register_hook(lambda grad: setattr(self, "last_h_V_grad", grad.clone()))
        h_V = self.W_v(h_V)
        h_E = self.W_e(h_E)
        for layer in self.layers:
            h_V = layer(h_V, edge_index, h_E)
        return self.W_out(h_V), cls_embeddings, edge_s


class EsmcACCESS(senior.ACCESS):
    """输入：38维主线图；输出：EC对比学习结果；作用：替换ESM2并集成04默认优化。"""

    def __init__(
        self,
        ec_file: str,
        emb_dim: int = 64,
        num_node_features: int = 128,
        protein_feature_count: int = 30,
        num_heads: int = 8,
        hidden_channels: int = 128,
        embedding_channels: int = 128,
        dropout: float = 0.3,
        hard_negative_top_k: int = 30,
        esmc_embedding_dir: Optional[str] = None,
        esmc_cache_size: int = 1,
        pair_energy_dim: int = 10,
        pair_energy_embedding_dim: int = 32,
        modalities: str = "energy,structure,sequence",
    ):
        nn.Module.__init__(self)
        self.layernorm = nn.LayerNorm(embedding_channels)
        self.layernorm2 = nn.LayerNorm(protein_feature_count)
        self.dropout = nn.Dropout(p=dropout)
        self.SELU = nn.SELU()
        self.LeakyReLU = nn.LeakyReLU()
        self.emb_dim = emb_dim
        self.ec_file = ec_file
        self.cooc_counts = senior.defaultdict(int)
        self._init_ec_embedding()
        # Persist the iterated label state for checkpoint reload and DDP sync.
        initial_ec_state = self.ec_embeddings.detach()
        del self.ec_embeddings
        self.register_buffer('ec_embeddings', initial_ec_state)
        self.ec_cache = {}
        self.hard_negative_top_k = hard_negative_top_k
        selected_modalities = {
            item.strip().lower() for item in str(modalities).split(",") if item.strip()
        }
        unknown_modalities = selected_modalities - VALID_MODALITIES
        if not selected_modalities or unknown_modalities:
            raise ValueError(
                f"modalities必须是energy/structure/sequence的非空组合，未知值：{sorted(unknown_modalities)}"
            )
        self.modalities = tuple(sorted(selected_modalities))
        self.use_energy = "energy" in selected_modalities
        self.use_structure = "structure" in selected_modalities
        self.use_sequence = "sequence" in selected_modalities
        self.edge_scalar_dim = 32 + int(pair_energy_embedding_dim)
        self.conv_protein = CachedESMCGVPEmbedding(
            (38, 3),
            (embedding_channels, 16),
            (32, 1),
            (32, 1),
            embedding_dir=esmc_embedding_dir,
            cache_size=esmc_cache_size,
            drop_rate=dropout,
            pair_energy_dim=pair_energy_dim,
            pair_energy_embedding_dim=pair_energy_embedding_dim,
            use_energy=self.use_energy,
            use_sequence=self.use_sequence,
        )
        self.gat_layers = nn.ModuleList(
            [
                senior.GATConv(
                    num_node_features,
                    hidden_channels // num_heads,
                    heads=num_heads,
                    dropout=dropout,
                    edge_dim=self.edge_scalar_dim,
                )
                for _ in range(1)
            ]
        )
        self.fc2 = nn.Linear(embedding_channels + embedding_channels + protein_feature_count, 128)
        self.fc3 = nn.Linear(128, 64)
        self.label_optimizer = GCNEmbeddingBMM(len(self.node_dict), emb_dim)
        self._build_fast_negative_tables()

    def _parse_level_ec(self, ec):
        """输入：EC号；输出：父类路径和层级；作用：为父类joint loss构建正样本。"""
        if ec in self.ec_cache:
            return self.ec_cache[ec]
        parts = [part for part in str(ec).split(".") if part != "-"]
        hierarchy = []
        current = []
        for part in parts:
            current.append(part)
            hierarchy.append(".".join(current + ["-"] * (4 - len(current))))
        parents = hierarchy[:-1]
        levels = list(range(1, len(hierarchy) + 1))
        self.ec_cache[ec] = {
            "parts": parts,
            "parents": parents,
            "hierarchy": hierarchy,
            "levels": levels,
            "depth": len(parts),
        }
        return self.ec_cache[ec]

    def get_embeddings(self, ec_list, device="cpu", sample_weights=None):
        """输入：batch EC标签；输出：层级正样本和叶子正样本；作用：支持父类joint loss。"""
        hierarchy_embs = []
        hierarchy_levels = []
        leaf_embs = []
        external_weights = []
        is_non_enzyme = []
        for sample_index, ec_string in enumerate(ec_list):
            sample_hierarchy = []
            sample_levels = []
            sample_leafs = []
            sample_external = []
            sample_zero = []
            for ec_index, ec in enumerate(str(ec_string).split(";")):
                weight = sample_weights[sample_index][ec_index] if sample_weights is not None else 1.0
                ec = ec.strip()
                if ec and ec in self.node_dict:
                    parsed = self._parse_level_ec(ec)
                    for h_ec, level in zip(parsed["hierarchy"], parsed["levels"]):
                        if h_ec not in self.node_dict:
                            continue
                        sample_hierarchy.append(self.ec_embeddings[self.node_dict[h_ec]].to(device))
                        sample_levels.append(level)
                        sample_zero.append(h_ec == '0.-.-.-')
                        sample_external.append(weight)
                    sample_leafs.append(self.ec_embeddings[self.node_dict[ec]].to(device))
                elif ec:
                    random_ec = random.randint(0, self.ec_embeddings.size(0) - 1)
                    random_embedding = self.ec_embeddings[random_ec].to(device)
                    sample_hierarchy.append(random_embedding)
                    sample_levels.append(4)
                    sample_zero.append(False)
                    sample_external.append(weight)
                    sample_leafs.append(random_embedding)
            if not sample_leafs:
                random_ec = random.randint(0, self.ec_embeddings.size(0) - 1)
                random_embedding = self.ec_embeddings[random_ec].to(device)
                sample_hierarchy.append(random_embedding)
                sample_levels.append(4)
                sample_zero.append(False)
                sample_external.append(1.0)
                sample_leafs.append(random_embedding)
            hierarchy_embs.append(sample_hierarchy)
            hierarchy_levels.append(sample_levels)
            leaf_embs.append(sample_leafs)
            external_weights.append(sample_external)
            is_non_enzyme.append(sample_zero)
        return {
            "hierarchy_embs": hierarchy_embs,
            "levels": hierarchy_levels,
            "leaf_embs": leaf_embs,
            "external_weights": external_weights,
            "is_non_enzyme": is_non_enzyme,
        }

    def forward(self, data, inference_only=False):
        """输入：ACCESS图与ESMC缓存定位字段；输出：EC预测与hard negatives。"""
        node_s = data["protein"]["node_s"]
        if self.use_structure and self.use_energy:
            masked_node_s = node_s
        elif self.use_structure:
            masked_node_s = torch.cat(
                [node_s[:, :18], torch.zeros_like(node_s[:, 18:])], dim=-1
            )
        elif self.use_energy:
            masked_node_s = torch.cat(
                [torch.zeros_like(node_s[:, :18]), node_s[:, 18:]], dim=-1
            )
        else:
            masked_node_s = torch.zeros_like(node_s)
        node_v = data["protein"]["node_v"]
        nodes = (
            masked_node_s,
            node_v if self.use_structure else torch.zeros_like(node_v),
        )
        edge_s = data[("protein", "p2p", "protein")]["edge_s"]
        edge_v = data[("protein", "p2p", "protein")]["edge_v"]
        edges = (
            edge_s if self.use_structure else torch.zeros_like(edge_s),
            edge_v if self.use_structure else torch.zeros_like(edge_v),
        )
        pair_energy = getattr(data[("protein", "p2p", "protein")], "pair_energy", None)
        protein_batch = data["protein"].batch
        edge_index = data[("protein", "p2p", "protein")].edge_index
        unique = torch.unique(protein_batch)
        protein_feature_count = 30
        features_batch = torch.repeat_interleave(unique, repeats=protein_feature_count)
        features = data.features if self.use_energy else torch.zeros_like(data.features)
        protein_out, cls_embeddings, edge_s_augmented = self.conv_protein(
            nodes,
            edge_index,
            edges,
            data.seq,
            protein_batch,
            data.protein_name,
            data.embedding_shard,
            pair_energy,
        )
        protein_out = self.layernorm(protein_out)
        for gat_layer in self.gat_layers:
            residual = protein_out
            protein_out = gat_layer(protein_out, edge_index, edge_s_augmented)
            protein_out = protein_out + residual
            protein_out = self.SELU(self.layernorm(protein_out))
        protein_out = senior.global_max_pool(protein_out, protein_batch)

        p_features_batched, _p_features_mask = to_dense_batch(features, features_batch)
        p_features_batched = self.layernorm2(p_features_batched)
        combined_features = torch.cat((protein_out, cls_embeddings, p_features_batched), dim=1)
        combined_features = self.fc2(combined_features)

        pred_features = self.layernorm(combined_features)
        pred_features = self.fc3(pred_features)
        pred_features = F.normalize(pred_features, p=2, dim=1)

        if self.training:
            edge_indices = torch.nonzero(self.adj_matrix, as_tuple=False).t()
            edge_weights = self.adj_matrix[edge_indices[0], edge_indices[1]]
            self.ec_embeddings = self.label_optimizer(
                self.ec_embeddings.detach(), edge_index=edge_indices, edge_weight=edge_weights
            )
            self.ec_embeddings = F.normalize(self.ec_embeddings, p=2, dim=1)
        hard_negatives = None if inference_only else self._precompute_hard_negatives(pred_features, data.y, self.ec_embeddings)
        return {
            "pred": pred_features,
            "projected_embs": self.ec_embeddings,
            "hard_negatives": hard_negatives,
        }

    def _build_fast_negative_tables(self) -> None:
        """输入：EC关系；输出：过滤mask和margin表；作用：预计算hard-negative规则。"""
        count = len(self.node_dict)
        negative_mask = torch.ones((count, count), dtype=torch.bool)
        margins = torch.full((count, count), float(self.margin["unrelated"]), dtype=torch.float32)
        for ec, row in self.node_dict.items():
            negative_mask[row, row] = False
            cooccurring = {ec2 for (ec1, ec2) in self.cooc_counts if ec1 in ec}
            co_indices = [self.node_dict[item] for item in cooccurring if item in self.node_dict]
            if co_indices:
                negative_mask[row, torch.tensor(co_indices)] = False
            parent_indices = [self.node_dict[item] for item in self._get_parents(ec)]
            sibling_indices = [
                self.node_dict[item] for item in self._get_siblings(ec) if item in self.node_dict
            ]
            if parent_indices:
                margins[row, torch.tensor(parent_indices)] = float(self.margin["parent"])
            if sibling_indices:
                margins[row, torch.tensor(sibling_indices)] = float(self.margin["sibling"])
        self.register_buffer("fast_negative_mask", negative_mask)
        self.register_buffer("fast_margin_rules", margins)

    def _sample_hard_negatives(self, pred, true_ecs, projected_emb, top_k=None):
        """输入：预测向量和真实EC；输出：难负标签距离和margin；作用：默认采30个负标签。"""
        top_k = self.hard_negative_top_k if top_k is None else top_k
        device = pred.device
        all_dists = torch.norm(projected_emb - pred, p=2, dim=1)
        if true_ecs not in self.node_dict:
            empty = torch.empty(0, dtype=torch.float32, device=device)
            return [], empty, empty
        positive_index = self.node_dict[true_ecs]
        min_pos_dist = all_dists[positive_index]
        candidates = torch.where(self.fast_negative_mask[positive_index].to(device))[0]
        margin_row = self.fast_margin_rules[positive_index].to(device=device, dtype=all_dists.dtype)
        valid = all_dists[candidates] < (min_pos_dist + margin_row[candidates])
        final_candidates = candidates[valid]
        if final_candidates.numel() == 0:
            empty = torch.empty(0, dtype=torch.float32, device=device)
            return [], empty, empty
        selected_count = min(int(top_k), final_candidates.numel())
        selected = torch.topk(all_dists[final_candidates], k=selected_count, largest=False).indices
        indices = final_candidates[selected]
        return (
            [self.reverse_dict[index.item()] for index in indices],
            all_dists[indices],
            margin_row[indices],
        )


def get_model(
    device,
    ec_file: str,
    dropout: float = 0.3,
    hard_negative_top_k: int = 30,
    esmc_embedding_dir: Optional[str] = None,
    esmc_cache_size: int = 1,
    pair_energy_dim: int = 10,
    pair_energy_embedding_dim: int = 32,
    modalities: str = "energy,structure,sequence",
):
    """输入：设备和模型参数；输出：04 ACCESS模型；作用：训练脚本统一构建入口。"""
    model = EsmcACCESS(
        ec_file=ec_file,
        dropout=dropout,
        hard_negative_top_k=hard_negative_top_k,
        esmc_embedding_dir=esmc_embedding_dir,
        esmc_cache_size=esmc_cache_size,
        pair_energy_dim=pair_energy_dim,
        pair_energy_embedding_dim=pair_energy_embedding_dim,
        modalities=modalities,
    )
    return model.to(device)
