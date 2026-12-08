#!/usr/bin/env python3
"""输入：分片LMDB路径；输出：按protein_name读取的映射；作用：复用LMDB读写细节。"""

from __future__ import annotations

import pickle
import re
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import lmdb


KEYS_KEY = b"__keys__"
LEN_KEY = b"__len__"
META_KEY = b"__meta__"
SOURCE_SHARD_RE = re.compile(r"^protein_embedding_(train|valid|test)_(\d+)\.pt$")


def dump_pickle(value) -> bytes:
    """输入：Python对象；输出：pickle字节；作用：统一LMDB value序列化格式。"""
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(value: bytes):
    """输入：pickle字节；输出：Python对象；作用：统一LMDB value反序列化格式。"""
    return pickle.loads(value)


def open_lmdb_readonly(path: str | Path):
    """输入：LMDB目录；输出：只读env；作用：训练时按key读取分片。"""
    return lmdb.open(
        str(path),
        readonly=True,
        lock=False,
        readahead=True,
        subdir=True,
        max_readers=2048,
    )


def open_lmdb_write(path: str | Path, map_size: int):
    """输入：LMDB目录和map_size；输出：可写env；作用：转换PT分片。"""
    return lmdb.open(
        str(path),
        map_size=int(map_size),
        subdir=True,
        lock=True,
        readahead=True,
        meminit=False,
        map_async=True,
    )


class LmdbShardMapping:
    """输入：单个分片LMDB；输出：类dict接口；作用：替代整分片torch.load字典。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"缺少LMDB分片：{self.path}")
        self.env = open_lmdb_readonly(self.path)
        with self.env.begin(buffers=False) as txn:
            raw_keys = txn.get(KEYS_KEY)
            if raw_keys is None:
                raise KeyError(f"{self.path} 缺少 __keys__")
            self._keys_bytes = load_pickle(raw_keys)
        self._keys = [key.decode("utf-8") for key in self._keys_bytes]
        self._key_set = set(self._keys)

    def keys(self) -> list[str]:
        """输入：无；输出：protein_name列表；作用：兼容原dict.keys。"""
        return list(self._keys)

    def __contains__(self, key: str) -> bool:
        """输入：protein_name；输出：是否存在；作用：训练前定位缺失缓存。"""
        return str(key) in self._key_set

    def __getitem__(self, key: str):
        """输入：protein_name；输出：单蛋白record；作用：按需反序列化一个蛋白。"""
        key_bytes = str(key).encode("utf-8")
        with self.env.begin(buffers=True) as txn:
            raw = txn.get(key_bytes)
            if raw is None:
                raise KeyError(f"{self.path} 中缺少 {key}")
            return load_pickle(bytes(raw))

    def __len__(self) -> int:
        """输入：无；输出：分片蛋白数；作用：快速校验分片长度。"""
        return len(self._keys)

    def close(self) -> None:
        """输入：无；输出：无；作用：释放LMDB env。"""
        if getattr(self, "env", None) is not None:
            self.env.close()
            self.env = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class IndexedLmdbViewMapping:
    """输入：虚拟分片记录和共享LMDB根目录；输出：跨源分片dict接口。"""

    def __init__(
        self,
        lmdb_root: str | Path,
        entries: list[dict],
        kind: str = "structure",
        max_open_shards: int = 8,
    ):
        self.lmdb_root = Path(lmdb_root)
        self.kind = str(kind)
        self.max_open_shards = int(max_open_shards)
        self._keys = [str(entry["protein_name"]) for entry in entries]
        self._sources = {
            str(entry["protein_name"]): str(entry["source_shard"]) for entry in entries
        }
        if len(self._keys) != len(self._sources):
            raise ValueError("虚拟分片存在重复protein_name")
        self._cache: OrderedDict[str, LmdbShardMapping] = OrderedDict()

    def keys(self) -> list[str]:
        """输入：无；输出：虚拟分片有序key；作用：兼容主线Dataset。"""
        return list(self._keys)

    def __len__(self) -> int:
        """输入：无；输出：虚拟分片长度；作用：支持布局校验。"""
        return len(self._keys)

    def __contains__(self, key: str) -> bool:
        """输入：protein_name；输出：是否存在；作用：兼容dict判断。"""
        return str(key) in self._sources

    def source_shard(self, key: str) -> str:
        """输入：protein_name；输出：原始PT分片名；作用：定位ESMC和pair-energy。"""
        return self._sources[str(key)]

    def _lmdb_name(self, source_shard: str) -> str:
        """输入：源PT分片名；输出：实体LMDB名；作用：映射三类split。"""
        match = SOURCE_SHARD_RE.fullmatch(source_shard)
        if match is None:
            raise ValueError(f"无法解析源分片：{source_shard}")
        return f"{match.group(1)}_{int(match.group(2))}.{self.kind}.lmdb"

    def _load_source(self, source_shard: str) -> LmdbShardMapping:
        """输入：源分片；输出：LMDB映射；作用：LRU缓存最多8个打开的源库。"""
        if source_shard in self._cache:
            shard = self._cache.pop(source_shard)
            self._cache[source_shard] = shard
            return shard
        shard = LmdbShardMapping(self.lmdb_root / self._lmdb_name(source_shard))
        self._cache[source_shard] = shard
        while len(self._cache) > self.max_open_shards:
            _old_name, old_shard = self._cache.popitem(last=False)
            old_shard.close()
        return shard

    def __getitem__(self, key: str):
        """输入：protein_name；输出：结构记录；作用：按索引跨LMDB读取。"""
        normalized = str(key)
        source_shard = self._sources[normalized]
        return self._load_source(source_shard)[normalized]

    def close(self) -> None:
        """输入：无；输出：无；作用：关闭所有源LMDB。"""
        for shard in self._cache.values():
            shard.close()
        self._cache.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def write_lmdb_records(path: str | Path, records: dict, map_size: int, meta: dict | None = None) -> None:
    """输入：key-record字典；输出：LMDB目录；作用：把一个PT分片转换为逐蛋白key-value。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    keys = [str(key).encode("utf-8") for key in records.keys()]
    env = open_lmdb_write(path, map_size)
    try:
        with env.begin(write=True) as txn:
            for key, value in records.items():
                txn.put(str(key).encode("utf-8"), dump_pickle(value))
            txn.put(KEYS_KEY, dump_pickle(keys))
            txn.put(LEN_KEY, str(len(keys)).encode("ascii"))
            if meta is not None:
                txn.put(META_KEY, dump_pickle(meta))
        env.sync()
    finally:
        env.close()


def total_file_size(paths: Iterable[Path]) -> int:
    """输入：文件路径集合；输出：总字节数；作用：估计LMDB map_size。"""
    return sum(path.stat().st_size for path in paths if path.exists())
