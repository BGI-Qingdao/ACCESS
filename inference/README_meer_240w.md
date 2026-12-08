# 大规模 PDB 推理

数百万条 PDB 与其他规模使用同一个[推理入口](README_pdb_inference.md)。引擎在 SQLite 中冻结输入清单，按批做结构特征、ESMC 编码和 ACCESS 预测。批次完成后自动清理相应的临时特征。

集群示例假设调度器已分配 8 张 GPU，输入目录中的 PDB 已有 Rosetta 注释。

```bash
bash inference/run_pdb_inference.sh \
  --pdb_dir /path/to/annotated_pdbs \
  --output_dir results/bulk \
  --model weights/best_model.pt \
  --esmc_model_dir weights/ESMC-6B \
  --num_gpus 8 --chunk_size 10000 --cpu_workers 32
```

`inference/run_meer_240w.sh` 仍可调用同一个分批引擎。也可用 `--merge_only` 单独合并已完成的批次。旧运行若只需升级输出表头，可使用[格式转换脚本](RESULT_FORMAT.md)。
