#!/usr/bin/env python3
"""Exact-set sample F1 and support-weighted EC F1 without a dense label matrix."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

EC = re.compile(r'\d+\.(?:\d+|n\d+|-)\.(?:\d+|n\d+|-)\.(?:\d+|n\d+|-)\Z')
FULL_EC = re.compile(r'[1-9]\d*\.\d+\.\d+\.\d+\Z')
ZERO = '0.-.-.-'


def label_set(value, prediction=False):
    result = set()
    for token in value.split(';'):
        token = token.strip()
        if not token:
            continue
        if prediction and '/' in token:
            token = token.rsplit('/', 1)[0].strip()
        if not EC.fullmatch(token):
            raise ValueError(f'Invalid EC label: {token!r}')
        result.add(token)
    return result


def sample_score(truth, prediction):
    if not truth and not prediction:
        return 1.0
    return 2*len(truth & prediction)/(len(truth)+len(prediction))


class Metrics:
    def __init__(self):
        self.scores = []
        self.support = Counter()
        self.predicted = Counter()
        self.correct = Counter()
        self.exact = 0
        self.multilabel = 0

    def add(self, truth, prediction, score):
        self.scores.append(score)
        self.support.update(truth)
        self.predicted.update(prediction)
        self.correct.update(truth & prediction)
        self.exact += truth == prediction
        self.multilabel += len(truth) > 1

    def summary(self, subset):
        total_support = sum(self.support.values())
        weighted = math.fsum(self.support[label]*2*self.correct[label]/(self.support[label]+self.predicted[label])
                             for label in self.support)/total_support if total_support else 0.0
        return {'subset': subset, 'proteins': len(self.scores), 'true_label_support': total_support,
                'true_ec_classes': len(self.support), 'predicted_ec_classes': len(self.predicted),
                'multilabel_true_proteins': self.multilabel,
                'sample_f1': math.fsum(self.scores)/len(self.scores) if self.scores else None,
                'weighted_f1': weighted if self.scores else None,
                'exact_set_accuracy': self.exact/len(self.scores) if self.scores else None}

    def classes(self, subset):
        support_sum = sum(self.support.values())
        for ec in sorted(self.support.keys() | self.predicted.keys()):
            support, predicted, tp = self.support[ec], self.predicted[ec], self.correct[ec]
            f1 = 2*tp/(support+predicted) if support+predicted else 0.0
            yield [subset, ec, support, predicted, tp, predicted-tp, support-tp, f1,
                   support/support_sum if support_sum else 0.0]


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--truth_id_column', default='protein_id')
    parser.add_argument('--truth_label_column', default='ec_number')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--guide', type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f'Choose a new evaluation directory: {args.output_dir}')
    truth = {}
    truth_raw_labels = 0
    with args.truth.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            name = row[args.truth_id_column].strip()
            if not name or name in truth:
                raise ValueError(f'Empty or duplicate truth ID: {name}')
            labels = label_set(row[args.truth_label_column])
            truth[name] = labels
            truth_raw_labels += len([x for x in row[args.truth_label_column].split(';') if x.strip()])
    args.output_dir.mkdir(parents=True)
    subsets = {name: Metrics() for name in ['all_proteins', 'enzymes_only', 'non_enzymes_only', 'complete_ec_enzymes_only']}
    seen = set()
    verification_true, verification_pred = [], []
    with (args.output_dir/'sample_f1_per_protein.tsv').open('w', encoding='utf-8', newline='') as target:
        writer = csv.writer(target, delimiter='\t')
        writer.writerow(['protein_name','true_ec_set','predicted_ec_set','tp','fp','fn','sample_f1','truth_group'])
        with args.predictions.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                name = row['protein_name']
                if name in seen or name not in truth:
                    raise ValueError(f'Duplicate prediction or missing truth: {name}')
                seen.add(name)
                true_set = truth[name]
                pred_set = label_set(row['pred_label'], prediction=True)
                value = sample_score(true_set, pred_set)
                if true_set == {ZERO}:
                    group = 'non_enzymes_only'
                else:
                    group = 'enzymes_only'
                subsets['all_proteins'].add(true_set, pred_set, value)
                subsets[group].add(true_set, pred_set, value)
                complete = bool(true_set) and all(FULL_EC.fullmatch(ec) for ec in true_set)
                if complete:
                    subsets['complete_ec_enzymes_only'].add(true_set, pred_set, value)
                writer.writerow([name,';'.join(sorted(true_set)),';'.join(sorted(pred_set)),len(true_set&pred_set),
                                 len(pred_set-true_set),len(true_set-pred_set),value,
                                 'complete_ec_enzyme' if complete else group])
                verification_true.append(true_set)
                verification_pred.append(pred_set)
    if seen != truth.keys():
        raise ValueError(f'Truth/prediction coverage differs: {len(truth.keys()-seen)} unused truth proteins')
    summaries = [metrics.summary(name) for name,metrics in subsets.items()]
    with (args.output_dir/'metrics.tsv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summaries[0]),delimiter='\t')
        writer.writeheader();writer.writerows(summaries)
    with (args.output_dir/'weighted_f1_per_class.tsv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,delimiter='\t')
        writer.writerow(['subset','ec','support','predicted','tp','fp','fn','class_f1','support_weight'])
        for name,metrics in subsets.items():
            writer.writerows(metrics.classes(name))
    # Independently check both formulas with sklearn's sparse multilabel path.
    from sklearn.preprocessing import MultiLabelBinarizer
    from sklearn.metrics import f1_score
    mlb = MultiLabelBinarizer(sparse_output=True)
    mlb.fit(verification_true+verification_pred)
    y_true = mlb.transform(verification_true)
    y_pred = mlb.transform(verification_pred)
    checked = {'sample_f1':float(f1_score(y_true,y_pred,average='samples',zero_division=1)),
               'weighted_f1':float(f1_score(y_true,y_pred,average='weighted',zero_division=0))}
    for key in checked:
        if not math.isclose(checked[key],summaries[0][key],rel_tol=0,abs_tol=1e-12):
            raise AssertionError(f'sklearn cross-check failed: {key}: {checked[key]} vs {summaries[0][key]}')
    report = {'predictions':str(args.predictions.resolve()),'predictions_sha256':sha256(args.predictions),
              'truth':str(args.truth.resolve()),'truth_sha256':sha256(args.truth),
              'truth_id_column':args.truth_id_column,'truth_label_column':args.truth_label_column,
              'guide':str(args.guide.resolve()) if args.guide else None,
              'guide_sha256':sha256(args.guide) if args.guide else None,
              'matched_proteins':len(seen),'missing_predictions':0,'missing_truth':0,'duplicate_prediction_ids':0,
              'deduplicated_truth_labels':truth_raw_labels-sum(len(v) for v in truth.values()),
              'sample_f1_definition':'mean over proteins of 2*|true intersection pred|/(|true|+|pred|); double empty=1',
              'weighted_f1_definition':'per-EC binary F1 weighted by its true support; multilabel support counts each EC',
              'label_policy':'retain provisional n-number EC annotations literally; exact EC strings, no hierarchy expansion or wildcard matches; no confidence threshold; retain non-enzyme and partial EC labels in all_proteins',
              'complete_ec_subset_policy':'all true ECs must be complete numeric enzyme ECs; retain every predicted label so incomplete/unseen predictions are not silently ignored',
              'training_overlap_filter':'none; full-dataset metrics, not a held-out test split',
              'sklearn_full_dataset_verification':checked,'subsets':summaries}
    (args.output_dir/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=['# Swiss-Prot 2601 F1\n\n',f'真值：`{args.truth.resolve()}` 的 `{args.truth_label_column}`；按 `{args.truth_id_column}` 与预测 protein_name 精确对齐。\n\n',
           'Sample F1 按指定指南逐蛋白等权计算，双空集合为 1；weighted F1 按真实 EC support 加权。置信度后缀仅剥除，不设置额外阈值。EC 精确匹配，不做层级扩展或通配符匹配。\n\n',
           '| 数据范围 | 蛋白数 | Sample F1 | Weighted F1 |\n|---|---:|---:|---:|\n']
    for row in summaries:
        lines.append(f"| {row['subset']} | {row['proteins']} | {row['sample_f1']:.9f} | {row['weighted_f1']:.9f} |\n")
    lines+=['\n全量包含非酶 `0.-.-.-` 和部分 EC，均按独立标签处理。完整 EC 酶子集要求所有真实标签均为完整数字 EC；其预测中的非酶或不完整 EC 仍作为错误预测计入，不会删除以提高分数。\n',
            '\n两项全量指标均以 sklearn 稀疏多标签矩阵独立复核通过。没有剔除训练重叠样本，不能将全量结果直接视为独立测试集指标。\n']
    (args.output_dir/'F1_REPORT.md').write_text(''.join(lines),encoding='utf-8')
    print(json.dumps({'matched_proteins':len(seen),'subsets':summaries,'sklearn_verified':checked},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
