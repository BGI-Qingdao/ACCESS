# PDB 推理

使用 `bash inference/run_pdb_inference.sh` 或 `python inference/predict_pdb.py`。从仓库根目录执行，输入普通 PDB 即可。程序在结构处理阶段计算 Rosetta 特征，也兼容已有 Rosetta 注释的 PDB。程序递归读取 `.pdb` 和 `.pdb.gz`，去掉扩展名后蛋白名称必须唯一。输入目录和输出目录应位于不同的目录树。

```bash
bash inference/run_pdb_inference.sh \
  --pdb_dir pdb \
  --output_dir results/prediction \
  --model weights/best_model.pt \
  --esmc_model_dir weights/ESMC-6B \
  --num_gpus 1
```

`--model` 使用 ACCESS 发布权重或训练生成的 checkpoint。也可以通过 `ACCESS_CHECKPOINT` 设置权重路径，通过 `ESMC6B_MODEL_DIR` 设置 ESMC-6B 目录。默认位置分别为 `weights/best_model.pt` 与 `weights/ESMC-6B`。

## 批次与恢复

- `--num_gpus` 支持单节点 1–8 张卡，使用调度器分配的前 N 张可见卡。`--cpu_workers` 为节点总量。
- `--chunk_size` 控制每批最多同时落盘的蛋白数量，默认 10000。`--shard_size` 控制 ESMC 保存进度的间隔，默认 128。`--batch_size` 是单卡 ACCESS 预测 batch 大小。
- `--esmc_dtype auto` 在支持 BF16 的 GPU 上使用 BF16，其他 GPU 使用 FP16。`--esmc_dtype fp16` 可显式使用 FP16。缓存统一写为 FP16。
- 同一版本中断后可用相同命令续跑。可调整 GPU 数、预测 batch 大小和 CPU worker 数。改变模型、输入范围、温度、计算精度或分片参数时使用新的输出目录。
- `--max_batches 1` 只跑首批，可在续跑时移除。少量试跑可加 `--limit` 并指定独立的输出目录。`--min_free_gb` 控制开始新批次时要求的磁盘空间，默认 100 GiB。
- 每批失败超过 5% 时默认停止并保留缓存。失败详情和 GPU 日志位于相应批次目录。

## 输出

输出目录包含 `predictions.tsv`、`top10_distances.tsv`、`errors.tsv` 和 `summary.json`，以及分批结果目录 `batches/`。预测列和旧结果转换方式见 [结果格式](RESULT_FORMAT.md)。

独立合并已完成的批次只需要输出目录，无需加载模型。

```bash
bash inference/run_pdb_inference.sh --output_dir results/prediction --merge_only
```

运行 `bash inference/run_pdb_inference.sh --help` 查看全部参数。
