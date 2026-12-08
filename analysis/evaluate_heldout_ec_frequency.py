#!/usr/bin/env python3
"""Audit held-out predictions and report EC-class / training-frequency metrics.

Primary fields use EC-METRICS-v1.0 ec4_exact and ancestors (no mapping).
An EC row evaluates all test proteins whose original truth contains that EC,
retaining their entire true and predicted sets. Frequency groups deduplicate
proteins within each group, then recompute support weights in that subset.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics
import sys
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy.stats import pearsonr, spearmanr
import sklearn
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

HERE = Path(__file__).resolve().parent
ENGINE_PATH = HERE / 'evaluate_multilabel_f1.py'
spec = importlib.util.spec_from_file_location('access_ec_metrics', ENGINE_PATH)
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
FIELDS = ['Weighted_F1', 'Sample_F1', 'Weighted_Hierarchical_F1', 'Sample_Hierarchical_F1']
BINS = ['0-50', '50-100', '100-150', '150-200', '200+']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_labels(path, column='labels', delimiter=',', prediction=False):
    result, raw, duplicate_labels = {}, {}, 0
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        for row in reader:
            name = row['protein_name'].strip()
            if not name or name in result:
                raise ValueError(f'{path}: empty or duplicate protein_name: {name!r}')
            value = row[column].strip()
            labels = set() if prediction and value in {'', 'None', 'NA'} else engine.label_set(value, prediction)
            if not prediction and not labels:
                raise ValueError(f'{path}: empty truth for {name}')
            if not prediction and engine.ZERO in labels and len(labels) > 1:
                raise ValueError(f'{path}: mixed EC0/enzyme truth for {name}: {labels}')
            duplicate_labels += max(0, len([t for t in value.split(';') if t.strip()]) - len(labels))
            result[name], raw[name] = labels, value
    return result, raw, duplicate_labels


def ancestors(labels):
    nodes = set()
    for ec in labels:
        parts = []
        for part in ec.split('.'):
            if part == '-':
                break
            parts.append(part)
            nodes.add('.'.join(parts))
    return nodes


def frequency_bin(count):
    return BINS[min(count // 50, 4)]


def write_csv(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def ec_sort(ec):
    return tuple((0, int(x)) if x.isdigit() else (1, x) for x in ec.split('.'))


def check_cases():
    cases = [({'3.1.1.1'}, {'3.1.1.1'}, 1, 1),
             ({'3.1.1.1'}, {'3.1.1.9'}, 0, .75),
             ({'1.2.-.-'}, {'1.2.3.4'}, 0, 2/3),
             ({'1.2.3.4'}, {'1.2.3.-'}, 0, 6/7),
             ({'1.2.3.4'}, {'2.2.3.4'}, 0, 0),
             ({engine.ZERO}, {engine.ZERO}, 1, 1),
             ({'1.2.3.4'}, set(), 0, 0)]
    for t, p, exact, hierarchical in cases:
        assert math.isclose(engine.sample_score(t, p), exact, abs_tol=1e-12)
        assert math.isclose(engine.sample_score(ancestors(t), ancestors(p)), hierarchical, abs_tol=1e-12)
    assert len(ancestors({'3.1.1.1', '3.1.1.101'})) == 5
    assert engine.label_set('3.1.1.1;3.1.1.1') == {'3.1.1.1'}
    assert engine.label_set('3.1.1.1/0.92', True) == {'3.1.1.1'}
    assert [frequency_bin(n) for n in [0,49,50,99,100,149,150,199,200]] == [
        '0-50','0-50','50-100','50-100','100-150','100-150','150-200','150-200','200+']
    m = engine.Metrics()
    for t,p in [({'a'},{'a'}),({'b'},{'a'})]:
        m.add(t,p,engine.sample_score(t,p))
    assert m.summary('case')['weighted_f1'] == 1/3
    assert m.summary('case')['sample_f1'] == .5


class Scorer:
    def __init__(self, names, truth, predictions, output):
        self.names = names
        self.spaces = {'ec4_exact': ([truth[n] for n in names], [predictions[n] for n in names]),
                       'ancestors': ([ancestors(truth[n]) for n in names], [ancestors(predictions[n]) for n in names])}
        self.output = output
        self.verified = 0
        self.max_error = 0.0
        self.node_rows = []

    def score(self, indices, scope, key, retain_nodes=False):
        indices = sorted(set(indices))
        result = dict.fromkeys(FIELDS)
        if not indices:
            return result
        for space, (all_t, all_p) in self.spaces.items():
            ts, ps = [all_t[i] for i in indices], [all_p[i] for i in indices]
            metric = engine.Metrics()
            for t,p in zip(ts, ps):
                metric.add(t, p, engine.sample_score(t,p))
            summary = metric.summary(key)
            suffix = '_Hierarchical_F1' if space == 'ancestors' else '_F1'
            result['Weighted' + suffix] = summary['weighted_f1']
            result['Sample' + suffix] = summary['sample_f1']
            # All true and predicted elements are fitted, including prediction-only labels.
            mlb = MultiLabelBinarizer(sparse_output=True).fit(ts + ps)
            if len(mlb.classes_) == 1:
                # sklearn treats a one-column matrix as binary, rejecting sample
                # averaging (and sparse binary inputs). An all-zero extra column
                # preserves every metric and makes the multilabel type explicit.
                mlb = MultiLabelBinarizer(sparse_output=True).fit(ts + ps + [{'__unused_zero_support__'}])
            yt,yp = mlb.transform(ts),mlb.transform(ps)
            tp = sum(metric.correct.values())
            total = sum(metric.support.values()) + sum(metric.predicted.values())
            for average, value in [('weighted', summary['weighted_f1']), ('samples', summary['sample_f1']),
                                   ('micro', 2*tp/total if total else 1.)]:
                checked = float(f1_score(yt,yp,average=average,zero_division=1 if average=='samples' else 0))
                delta = abs(checked-value)
                if delta > 1e-12:
                    raise AssertionError((scope,key,space,average,checked,value))
                self.max_error = max(self.max_error,delta)
                self.verified += 1
            if retain_nodes:
                for row in metric.classes(key):
                    self.node_rows.append(dict(zip(
                        ['scope','group','space','node','support','predicted','tp','fp','fn','f1','support_weight'],
                        [scope,row[0],space,*row[1:]])))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path, required=True, help='Directory with the processed split labels')
    parser.add_argument('--export-dir', type=Path, required=True, help='Directory with the frozen split labels and summary.json')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--metrics-standard', type=Path, help='Optional evaluation protocol to record in the provenance')
    args = parser.parse_args()
    check_cases()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    source_paths = [Path(__file__), ENGINE_PATH, args.checkpoint,
                    args.export_dir/'summary.json', args.export_dir/'labels_train.csv',
                    args.export_dir/'labels_test.csv', args.export_dir/'labels_valid.csv', args.predictions]
    if args.metrics_standard:
        source_paths.append(args.metrics_standard)
    source_paths += [args.dataset_dir/f'labels_{split}.csv' for split in ['train','valid','test']]
    source_paths += [HERE.parent/p for p in ['inference/inference.py','scripts/model_esmc.py',
                    'scripts/train_esmc_ddp.py','scripts/data_loader_esmc.py','access/training/train.py',
                    'access/model/model.py','access/data/data_loader.py','scripts/lmdb_utils.py']]
    inference_config = args.predictions.parent.parent.parent/'inference_run_config.json'
    if inference_config.exists():
        source_paths.append(inference_config)
    source_hashes = {str(p.resolve()): sha(p) for p in source_paths}
    splits = {}
    for split in ['train','valid','test']:
        original, _, _ = read_labels(args.dataset_dir/f'labels_{split}.csv')
        exported, _, _ = read_labels(args.export_dir/f'labels_{split}.csv')
        if original != exported:
            raise ValueError(f'Processed/exported {split} labels differ')
        splits[split] = exported
    for a,b in [('train','test'),('train','valid'),('valid','test')]:
        if splits[a].keys() & splits[b].keys():
            raise ValueError(f'{a}/{b} protein ID overlap')
    import torch
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    embedded_hash = hashlib.sha256(checkpoint['ec_csv'].encode('utf-8')).hexdigest()
    if embedded_hash != sha(args.export_dir/'labels_train.csv'):
        raise ValueError('Checkpoint embedded labels differ from exported training labels')
    checkpoint_info = {'format_version': checkpoint['format_version'], 'epoch':checkpoint.get('epoch'),
                       'embedded_train_labels_sha256':embedded_hash, 'args':checkpoint['args']}
    del checkpoint
    truth = splits['test']
    predictions, raw_predictions, dedup = read_labels(args.predictions, 'pred_label', '\t', True)
    if truth.keys() != predictions.keys():
        raise ValueError(f'Coverage mismatch: {len(truth.keys()-predictions.keys())} missing, '
                         f'{len(predictions.keys()-truth.keys())} extra predictions')
    inference_truth = args.predictions.with_name('test_inference_true.csv')
    if inference_truth.exists():
        if read_labels(inference_truth, 'true_label', '\t')[0] != truth:
            raise ValueError('Inference truth differs from frozen held-out truth')
        source_hashes[str(inference_truth.resolve())] = sha(inference_truth)
    output.mkdir(parents=True)
    names = list(truth)
    scorer = Scorer(names, truth, predictions, output)
    train_counts = Counter(ec for labels in splits['train'].values() for ec in labels)
    ec_members, class_members = defaultdict(list), defaultdict(list)
    for i,n in enumerate(names):
        for ec in truth[n]:
            ec_members[ec].append(i)
        for major in {ec.split('.')[0] for ec in truth[n]}:
            if major not in {str(x) for x in range(8)}:
                raise ValueError(f'Unexpected top-level class {major}')
            class_members[major].append(i)
    # The primary JSON has exactly the user-requested column-array layout.
    major_rows = []
    for major in map(str,range(8)):
        major_rows.append({'EC_Class':major, 'Number_proteins':len(class_members[major]),
                           **scorer.score(class_members[major], 'ec_class',major,True)})
    write_json(output/'ec_class_metrics.json', {field:[row[field] for row in major_rows] for field in major_rows[0]})
    write_csv(output/'ec_class_metrics.csv', major_rows)
    overall = scorer.score(range(len(names)), 'overall','all_proteins',True)
    ec_rows = []
    for ec in sorted(train_counts.keys() | ec_members.keys(), key=ec_sort):
        indices = ec_members.get(ec, [])
        ec_rows.append({'EC':ec, 'Train_Number_proteins':train_counts[ec],
                        **scorer.score(indices,'ec',ec), 'Test_Number_proteins':len(indices),
                        'Training_frequency_group':frequency_bin(train_counts[ec])})
    evaluated_ec_rows = [row for row in ec_rows if row['Test_Number_proteins'] > 0]
    write_csv(output/'ec_training_frequency_metrics.csv', evaluated_ec_rows)
    group_rows, group_means, membership = [], [], []
    for label in BINS:
        rows = [r for r in ec_rows if r['Training_frequency_group']==label]
        evaluated = [r for r in rows if r['Test_Number_proteins']]
        indices = {i for r in evaluated for i in ec_members[r['EC']]}
        summary = {'Training_frequency_group':label,'Number_EC':len(rows),
                   'Number_EC_with_test_proteins':len(evaluated),'Number_proteins':len(indices),
                   **scorer.score(indices,'training_frequency_group',label,True)}
        group_rows.append(summary)
        means = {'Training_frequency_group':label,'Number_EC_with_test_proteins':len(evaluated),
                 'Sum_EC_test_support':sum(r['Test_Number_proteins'] for r in evaluated)}
        for field in FIELDS:
            values = [r[field] for r in evaluated]
            means[field+'_Mean'] = statistics.mean(values) if values else None
            means[field+'_Median'] = statistics.median(values) if values else None
            means[field+'_Std_population'] = statistics.pstdev(values) if values else None
            means[field+'_Test_support_weighted_mean'] = (
                math.fsum(r[field]*r['Test_Number_proteins'] for r in evaluated)/means['Sum_EC_test_support']
                if values else None)
        group_means.append(means)
        membership.extend({'scope':'training_frequency_group','group':label,'protein_name':names[i]} for i in sorted(indices))
    write_csv(output/'training_frequency_group_metrics.csv', group_rows)
    write_json(output/'training_frequency_group_metrics.json', group_rows)
    write_csv(output/'training_frequency_group_ec_summary.csv', group_means)
    membership.extend({'scope':'ec_class','group':c,'protein_name':names[i]} for c in map(str,range(8)) for i in class_members[c])
    write_csv(output/'subset_membership.csv', membership)
    details = []
    for i,n in enumerate(names):
        t,p = truth[n],predictions[n]
        detail = {'protein_name':n,'true_ec_set':';'.join(sorted(t,key=ec_sort)),
                  'predicted_ec_set':';'.join(sorted(p,key=ec_sort)),'raw_prediction':raw_predictions[n],
                  'EC_Classes':';'.join(sorted({x.split('.')[0] for x in t})),
                  'Training_frequency_groups':';'.join(label for label in BINS if any(frequency_bin(train_counts[ec])==label for ec in t))}
        for space,(ts,ps) in scorer.spaces.items():
            t,p = ts[i],ps[i]
            detail.update({f'tp_{space}':len(t&p),f'fp_{space}':len(p-t),f'fn_{space}':len(t-p),
                           f'sample_f1_{space}':engine.sample_score(t,p)})
        details.append(detail)
    write_csv(output/'per_protein_metrics.csv',details)
    write_csv(output/'weighted_f1_per_class_and_node.csv',scorer.node_rows)
    # Conventional per-label F1 over the WHOLE test set also counts false positives
    # on proteins that do not carry that true EC; distinct from conditional rows.
    global_metric = engine.Metrics()
    for n in names:
        global_metric.add(truth[n],predictions[n],engine.sample_score(truth[n],predictions[n]))
    global_rows = []
    for row in global_metric.classes('all_proteins'):
        _,ec,s,q,tp,fp,fn,f1,weight = row
        global_rows.append({'EC':ec,'Train_Number_proteins':train_counts[ec],'Test_support':s,
                            'Predicted':q,'TP':tp,'FP':fp,'FN':fn,'Global_Class_F1':f1,'True_support_weight':weight})
    write_csv(output/'global_per_ec_class_f1.csv',global_rows)
    correlations = []
    for scope,selected in [('all_ec',[r for r in ec_rows if r['Test_Number_proteins']]),
                           ('enzyme_ec',[r for r in ec_rows if r['Test_Number_proteins'] and r['EC']!=engine.ZERO])]:
        x = np.array([r['Train_Number_proteins'] for r in selected],dtype=float)
        for field in FIELDS:
            y = np.array([r[field] for r in selected],dtype=float)
            for method,pair in [('Spearman',spearmanr(x,y)),('Pearson',pearsonr(x,y)),
                                ('Pearson_log1p_train_count',pearsonr(np.log1p(x),y))]:
                correlations.append({'scope':scope,'metric':field,'method':method,'Number_EC':len(selected),
                                     'coefficient':float(pair[0]),'p_value':float(pair[1])})
    write_csv(output/'frequency_metric_correlations.csv',correlations)
    audit = {'standard':'EC-METRICS-v1.0','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             'dataset':'v2.2 checkpoint matched internal held-out test; evaluated with v2.3 inference code',
             'truth_annotation':'Frozen checkpoint-matched labels; no annotation refresh',
             'split_proteins':{split:len(data) for split,data in splits.items()},
             'split_protein_id_overlap':0,'matched_test_predictions':len(predictions),
             'missing_prediction_rows':0,'empty_prediction_sets':sum(not p for p in predictions.values()),
             'prediction_labels_deduplicated':dedup,'checkpoint':checkpoint_info,
             'candidate_strategy':'Native v2.3 write_max_sep_choices: top10 distances, first-gradient maximum separation, native filter_ec_numbers; no added confidence threshold',
             'zero_and_null_policy':'0.-.-.- is explicit annotation class; empty/None/NA predictions are empty sets',
             'primary_spaces':{'Weighted_F1':'weighted_f1_ec4_exact','Sample_F1':'sample_f1_ec4_exact',
                               'Weighted_Hierarchical_F1':'weighted_f1_ancestors','Sample_Hierarchical_F1':'sample_f1_ancestors'},
             'ec_row_policy':'Truth-positive protein subset per original four-field EC; keep full truth/prediction sets, recalculate subset support. Not a one-vs-rest class F1.',
             'ec_row_universe':'Test truth EC labels only; omit EC rows with zero test proteins',
             'major_class_policy':'Membership if any true EC has the corresponding first field; deduplicate per protein per class; multi-class proteins can occur in multiple classes',
             'frequency_bin_intervals':{'0-50':'0 <= n < 50','50-100':'50 <= n < 100','100-150':'100 <= n < 150',
                                        '150-200':'150 <= n < 200','200+':'n >= 200'},
             'group_policy':'Union of proteins carrying any true EC in that training-count bin; deduplicate within a bin, preserve all labels/predictions; a protein may occur in multiple bins',
             'group_ec_summary_policy':'Mean/median/population std across EC rows with nonempty test subsets; support-weighted mean is supplemental, not pooled weighted F1',
             'global_per_ec_policy':'Conventional per-class F1 counts all 51801 test proteins including false positives outside truth-positive EC subset',
             'overall_metrics':overall,'EC_Class_rows':major_rows,'frequency_group_rows':group_rows,
             'distinct_train_EC':len(train_counts),'distinct_test_EC':len(ec_members),'EC_output_rows':len(evaluated_ec_rows),
             'test_EC_unseen_in_training':[ec for ec in sorted(ec_members,key=ec_sort) if train_counts[ec]==0],
             'multi_major_class_proteins':sum(len({x.split('.')[0] for x in t})>1 for t in truth.values()),
             'multi_frequency_group_proteins':sum(len({frequency_bin(train_counts[x]) for x in t})>1 for t in truth.values()),
             'sklearn_verification':{'comparisons':scorer.verified,'maximum_absolute_error':scorer.max_error,'tolerance':1e-12,
                                     'scope':'Every nonempty EC row, every major class, every frequency group and overall; exact and ancestor spaces; weighted/samples/micro',
                                     'single_class_adapter':'Add an all-zero, zero-support column only when the union has one element, to preserve sklearn multilabel handling'},
             'software':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
                         'sklearn':sklearn.__version__,'torch':torch.__version__},
             'source_sha256':source_hashes,'command':sys.argv}
    # Reject mid-run source changes.
    for path,digest in source_hashes.items():
        if sha(path)!=digest:
            raise ValueError(f'Source changed during scoring: {path}')
    lines = ['# v2.3 内部留出测试集 EC 统计\n\n',
             f'训练 {len(splits["train"]):,} 条，验证 {len(splits["valid"]):,} 条，测试 {len(names):,} 条。使用 v2.3 代码、v2.2 `best_model.pt`，全部测试 ID 精确对齐，无划分间蛋白 ID 重叠。\n\n',
             '遵循 `EC-METRICS-v1.0`：F1 为四位严格匹配；hF1 为四位原始祖先集合，无已知位映射。Weighted 按当前子集真实标签/祖先节点 support 加权；Sample 对蛋白等权。保留完整多标签和全部原生预测，不加置信度阈值。0 类为显式 `0.-.-.-`。\n\n',
             '## EC 大类\n\n',
             '依据真值第一字段分组；同一蛋白在同一大类只计一次，跨大类多标签蛋白可进入多个组，所以各组数之和可能超过测试蛋白数。\n\n',
             '| EC_Class | Number_proteins | Weighted_F1 | Sample_F1 | Weighted_Hierarchical_F1 | Sample_Hierarchical_F1 |\n|---|---:|---:|---:|---:|---:|\n']
    for r in major_rows:
        lines.append('| '+str(r['EC_Class'])+' | '+str(r['Number_proteins'])+' | '+' | '.join(f'{r[f]:.6f}' for f in FIELDS)+' |\n')
    lines += ['\n## 训练频次分组\n\n',
              '区间固定为 `[0,50)`、`[50,100)`、`[100,150)`、`[150,200)`、`[200,+∞)`。训练频次为真正训练划分中包含该 EC 的唯一蛋白数量，不含验证和测试。\n\n',
              '每个 EC 行的四项指标，在真值包含该 EC 的测试蛋白子集上重算，保留这些蛋白全部真值与预测。逐 EC CSV 仅保留测试集中有样本的 EC，删除测试蛋白数为 0 的行。\n\n',
              '`training_frequency_group_metrics.csv` 对每组所含 EC 的测试蛋白取并集、组内去重后重新评分；一个跨频次多标签蛋白可以进入多个组。此表不是 EC 行指标的平均。\n\n',
              '| 训练频次 | 有测试样本 EC 数 | 去重测试蛋白数 | Weighted_F1 | Sample_F1 | Weighted_hF1 | Sample_hF1 |\n|---|---:|---:|---:|---:|---:|---:|\n']
    for r in group_rows:
        lines.append('| '+r['Training_frequency_group']+' | '+str(r['Number_EC_with_test_proteins'])+' | '+str(r['Number_proteins'])+' | '+' | '.join(f'{r[f]:.6f}' if r[f] is not None else 'NA' for f in FIELDS)+' |\n')
    lines += ['\n`training_frequency_group_ec_summary.csv` 另给出各组 EC 行的算术均值、中位数、总体标准差和按测试 support 加权均值，均排除测试无样本的 EC。加权均值不能代替在合并蛋白集合上重算的 Weighted F1。\n\n',
              '`global_per_ec_class_f1.csv` 是传统 one-vs-rest 单类别 F1：在整个测试集上计数，包含真值不含该 EC 的蛋白上的 FP。它与主表中真值阳性蛋白子集的 Weighted F1 含义不同，可用于检查条件子集评分的局限。\n\n',
              '`frequency_metric_correlations.csv` 报告 EC 层面的 Spearman、Pearson 及 log1p(训练频次) Pearson 相关系数与 p 值，并分别报告全部 EC、去除 0 类的酶 EC。p 值为探索性结果；多标签 EC 子集有重叠，不能视为相互独立的实验。\n\n',
              '## 文件与核验\n\n',
              '- `ec_class_metrics.json`：所需列数组 JSON；另存同名 CSV。\n',
              '- `ec_training_frequency_metrics.csv`：首列 EC，第二列训练蛋白数，随后是四项指标，再附测试蛋白数及分组。\n',
              '- `per_protein_metrics.csv`、`subset_membership.csv`：逐蛋白原始标签、计数及分组清单。\n',
              '- `weighted_f1_per_class_and_node.csv`：overall、大类及频次分组的逐标签/祖先节点 support、F1 和权重。\n',
              '- `evaluation_metadata.json`：输入/脚本/checkpoint SHA256、软件版本、口径及 sklearn 交叉验证。\n\n',
              f'所有非空 EC 子集、大类、频次组及总体的严格/祖先空间均通过 sklearn 稀疏矩阵独立核验，共 {scorer.verified:,} 项，最大误差 {scorer.max_error:.3g}。\n\n',
              '复现命令（在相同环境中选择新的输出目录）：\n\n```bash\n',
              f'{sys.executable} {Path(__file__).resolve()} \\\n  --predictions {args.predictions.resolve()} \\\n  --output-dir /path/to/new_output\n```\n']
    (output/'REPORT.md').write_text(''.join(lines),encoding='utf-8')
    audit['output_sha256'] = {str(p.name):sha(p) for p in sorted(output.iterdir()) if p.is_file()}
    write_json(output/'evaluation_metadata.json',audit)
    print(json.dumps({'overall':overall,'major_classes':major_rows,'frequency_groups':group_rows,
                      'EC_output_rows':len(evaluated_ec_rows),'sklearn_checks':scorer.verified,'max_error':scorer.max_error},indent=2))


if __name__ == '__main__':
    main()
