# 预测结果格式 v2

`predictions.tsv` 使用制表符分隔，固定六列：

| 列 | 含义 |
| --- | --- |
| protein_name | 蛋白名称 |
| pred_label | `EC/置信度`；`0.-.-.-` 仅输出标签，不附带分数；多标签以分号分隔，标签顺序保持预测顺序，置信度不额外截断精度 |
| mean_CA_pLDDT | CA 原子的 B-factor 均值，按残基等权 |
| structure_quality | CA 均值 ≥70 为 high、≤30 为 low，其余 medium；缺失/非有限值 unknown |
| length | 图中蛋白序列长度 |
| key_positions | 1-based 关键位点，分号分隔，保持重要性降序 |

删除 pdb_path、confidence_score、mean_pLDDT、key_residues。errors.tsv 同时删除 pdb_path，保留 protein_name、stage、error。top10_distances.tsv 继续保存原始距离。酶标签评分公式不变，频次改为读取 `inference/ec_protein_counts.csv`，按组合频次累计各 EC 及祖先并去除行内重复；非酶 `0.-.-.-` 跳过评分。EC 候选选择、模型权重和关键位点算法不变。

## 已完成结果转换

```bash
python inference/reformat_results.py 输出目录1 输出目录2
```

先转换分批与汇总结果并核对行数、质量分布及合并后的 SHA256，再替换正式文件；自动获得运行锁以免与推理同时写入。转换不会加载模型或重算 embedding，可以中断后使用相同命令继续。

旧版主表和错误表保存在各输出目录的 `backup_before_format_v2/`。旧批次目录保存在同级 `batches_before_format_v2/`，`backup_before_format_v2/batches` 是指向该目录的符号链接；这种同父目录归档方式兼容 root 创建的只读批次目录。旧 summary.json 和 run_config.json 也有备份，原始 run_config 保留计算来源记录，不改写为新代码签名。

`result_format.json` 记录新格式、行数、CA 质量数量、SHA256 和备份位置。各批次 complete.json 的文件大小同步更新。重新合并使用 `run_pdb_inference.sh --output_dir 输出目录 --merge_only`，不启动模型；已完成的旧运行不要用新代码重新预测，新增推理任务使用独立输出目录。
