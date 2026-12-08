#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Date: Created on 10 Jun 2026 13:54
# @Author: Yao LI
# @File: scoring.py
"""EC confidence scoring and temperature calibration utilities."""

import numpy as np
import pandas as pd
from typing import Dict, Any
from scipy.optimize import minimize_scalar
try:
    from .result_format import ZERO_LABEL
except ImportError:
    from result_format import ZERO_LABEL


def read_pdb(fn):
    with open(fn, 'r') as f:
        lines = [line for line in f if line.startswith('ATOM')]
    from io import StringIO
    filtered_content = ''.join(lines)
    colspecs = [(0, 4), (4, 11), (12, 17), (17, 20), (21, 27),
                (30, 38), (38, 46), (46, 54), (54, 60), (60, 66), (76, 78)]
    df = pd.read_fwf(StringIO(filtered_content),
                     header=None,
                     colspecs=colspecs)
    return df


def compute_mean_ppdlt(data: pd.DataFrame):
    """Compute the average plddt score across all the atoms"""
    m_plddt = data[9].mean()
    return m_plddt


def evaulate_struc_plddt(pdb_fn: str, criteria=None) -> str:
    """
    Assessing structural prediction quality using the pLDDT score
    :param pdb_fn: pdb file name
    :param criteria: [high, medium, low] scores for the average plddt score
    :return:
    """
    if criteria is None:
        criteria = [30, 50, 70]
    struc = read_pdb(pdb_fn)
    mean_plddt = compute_mean_ppdlt(struc)
    sorted_criteria = sorted(criteria, reverse=True)
    print(f'Current quality thresholds are: {sorted_criteria}.')
    if mean_plddt >= sorted_criteria[0]:  # high
        return f'The protein structure has high average pLDDT score: {mean_plddt}'
    elif mean_plddt <= sorted_criteria[-1]:  # low
        print('Using low-quality structure predictions can significantly compromise the overall model performance.')
        return f'The protein structure has low average pLDDT score: {mean_plddt}'
    else:  # mid  # TODO:
        return f'The protein structure has medium average pLDDT score: {mean_plddt}'


class LabelConfidenceEstimator:
    def __init__(self, training_label_counts_dict: Dict[str, int], temperture: float = 1):
        """
        Initialize the confidence estimator
        :param training_label_counts_dict
        """
        self.training_label_counts = training_label_counts_dict
        # Precompute the logarithm of the maximum sample size for subsequent normalization
        # (baseline for Min-Max Normalization)
        tmp_dict = self.training_label_counts.copy()
        del tmp_dict['0.-.-.-']
        self.max_count = max(tmp_dict.values()) if self.training_label_counts else 1

        self.temperture = temperture

        self.results = {}

    def _normalize_distance(self, distance: float, alpha=0.7) -> float:
        """
        Map the embedding-space distance (the smaller the better) to a score in the range of 0~1
        (the larger the better)
        :param distance: distance between protein and its predicted label in embedding space
        :param alpha: weight of distance
        :return: normalized distance
        """
        # Use negative exponential decay: when distance = 0, the score is 1.0;
        # the larger the distance, the closer the score is to 0
        self.score_distance = float(np.exp(-distance * alpha / self.temperture))
        return self.score_distance

    def compute_optimal_penalty(self, adjust_value=1):
        """Compute optimal penalty coefficient value based on maximum sample size and 0.-.-.- sample size"""
        count = self.training_label_counts.get('0.-.-.-', 0)
        return float(adjust_value / (np.log1p(count) / np.log(1 + self.max_count)))

    def _normalize_count(self, label: str, penalty_0=None) -> float:
        """
        Transform the training sample size (the larger the better) to a 0~1 scale via logarithmic scaling
        :param label: predicted EC label
        :param penalty_0: penalty coefficient of label 0.-.-.-
        :return: (float) normalized counts
        """
        count = self.training_label_counts.get(label, 0)
        if count == 0:
            return 0.0
        # Provide a penalty score for label 0.-.-.-
        if label == '0.-.-.-' and penalty_0:
            penalty = penalty_0
        elif label == '0.-.-.-' and penalty_0 is None:
            penalty = self.compute_optimal_penalty()
        else:
            penalty = 1
        if label == '0.-.-.-':
            print(f'Current penalty score for label 0.-.-.- is {penalty}')
        # Use log1p to prevent log(0) errors when count = 0
        return float(np.log1p(count) / np.log(1 + self.max_count) * penalty)

    def compute_score(self, label: str, embedding_dist: float,
                      alpha: float = 0.7, beta: float = 0.3,
                      penalty_0=None) -> float:
        """
        Compute prediction confidence score
        :param label: predicted EC label
        :param embedding_dist: distance between the predicted EC label and the protein embedding
        :param alpha: weight of distance. alpha and beta sum to 1.
        :param beta: weight of label sample size. distance weights more than sample size.
        :param penalty_0: penalty coefficient of label 0.-.-.-
        :return: confidence score of given prediction
        """
        # 1. Compute the normalized sub-scores
        score_dist = self._normalize_distance(embedding_dist, alpha)
        score_count = self._normalize_count(label, penalty_0)
        # 2. Geometric weighted averaging (sensitive to weaknesses:
        # no matter how close the distance is, if a class has almost no samples, the confidence should be suppressed)
        return score_dist * np.power(score_count, beta)

    def compute(self, raw_preds, alpha: float = 0.7, beta: float = 0.3, penalty_0=None, pdb_fn=''):
        # 0. pLDDT
        pLDDT = evaulate_struc_plddt(pdb_fn, criteria = [30,50,70])
        # 2. prediction confidence score
        labels_dists = parse_predictions(raw_preds)
        confidence_score_dict = {}
        for label, embedding_dist in labels_dists:  # one protein may have more than one predicted labels
            if label == ZERO_LABEL:
                continue
            # for each predicted label, compute a confidence score
            confidence_score_dict[label] = self.compute_score(label, embedding_dist,
                                                              alpha=alpha, beta=beta, penalty_0=penalty_0)
        sorted_confidence_score_dict = {k: v for k, v in
                                        sorted(confidence_score_dict.items(), key=lambda item: item[1], reverse=True)}
        # 3. output
        self.results = {
            "mean_pLDDT": pLDDT,
            "predicted_label": list(sorted_confidence_score_dict.keys()) +
                               [ZERO_LABEL for entry in str(raw_preds).split(';')
                                if entry.split('/', 1)[0].strip() == ZERO_LABEL],
            "confidence_score": sorted_confidence_score_dict,
        }


def prepare_calibration_data(pred_df, true_df, hash=True) -> tuple:
    """
    Read the prediction and true label CSV files, and extract the d_val and y_val arrays used for computing
    calculating the number of right and wrong predictions
    :param pred_df: dataframe containing predicted labels
    :param true_df: dataframe containing true labels
    :param hash: for multi-label prediction, when set True, only use the closest EC label to determine right/wrong.
                when set False,  the prediction would be considered as 'right' if one of the labels matched with true label
    :return: (d_val, y_val)
    """
    # Convert the true labels into a dictionary for fast ID-based lookup
    true_dict = dict(zip(true_df['protein_name'], true_df['true_label']))

    d_list = []
    y_list = []

    # Iterate through the prediction data and match against the true labels
    for _, row in pred_df.iterrows():
        sample_id = row['protein_name']
        raw_preds = row['pred_label']
        true_label = str(true_dict[sample_id]).strip()

        # parse prediction string（"7.5.2.12/0.2784;7.5.2.7/0.3379"）
        items = str(raw_preds).split(';')
        if not items or '/' not in items[0]:
            continue
        item_tuples = parse_predictions(raw_preds)
        # Only choose top 1 predicted label
        if hash:
            sorted_items = sorted(item_tuples, key=lambda x: x[1])
            top1_item = sorted_items[0]
            # pred_ec, dist_str = top1_item.rsplit('/', 1)
            pred_ec, dist_str = top1_item
            pred_ec = pred_ec.strip()
            dist = float(dist_str)
            # Determine whether the Top-1 prediction is correct (1 for correct, 0 for incorrect)
            is_correct = 1 if pred_ec == true_label else 0
        else:
            # Note: If the true label contains multiple labels (e.g., separated by commas), n use if pred_ec in true_label
            labels = [i[0] for i in item_tuples]
            is_correct = 1 if true_label in labels else 0

        d_list.append(dist)
        y_list.append(is_correct)

    return np.array(d_list), np.array(y_list)


def calibrate_temperature(d_val: np.ndarray, y_val: np.ndarray) -> float:
    def nll(T, d, y):
        s = np.exp(-d / T)
        s = np.clip(s, 1e-6, 1 - 1e-6)  # Avoid log(0)
        loss = -np.mean(y * np.log(s) + (1 - y) * np.log(1 - s))
        return loss

    # Between 0.01 and 100, find T that makes loss the smallest
    res = minimize_scalar(nll, bounds=(0.01, 100), method='bounded', args=(d_val, y_val))

    if res.success:
        print(f"Optimal Temperature T_opt = {res.x:.6f}")
        return float(res.x)
    else:
        raise ValueError("no convergence, check data quality")


def compute_temperture(training_pred_label_fn, training_true_label_fn):
    """Compute optimal temperture for the model"""
    d_val, y_val = prepare_calibration_data(training_pred_label_fn, training_true_label_fn)
    return calibrate_temperature(d_val, y_val)


def parse_predictions(raw_preds: str):
    """Parse prediction string '6.5.1.1/0.5182;6.1.1.14/0.5312'"""
    results = []
    # Split multiple prediction results by semicolon
    items = str(raw_preds).split(';')
    for item in items:
        if '/' in item:
            ec, dist_str = item.rsplit('/', 1)
            dist = float(dist_str)
            results.append((ec.strip(), dist))
    return results


def if_correct(raw_preds, true_label, hash=True):
    """Determine if the prediction is correct, return 1/0"""
    # parse prediction string（"7.5.2.12/0.2784;7.5.2.7/0.3379"）
    item_tuples = parse_predictions(raw_preds)
    # Only choose top 1 predicted label
    if hash:
        sorted_items = sorted(item_tuples, key=lambda x: x[1])
        top1_item = sorted_items[0]
        # pred_ec, dist_str = top1_item.rsplit('/', 1)
        pred_ec, dist_str = top1_item
        pred_ec = pred_ec.strip()
        dist = float(dist_str)
        # Determine whether the Top-1 prediction is correct (1 for correct, 0 for incorrect)
        is_correct = 1 if pred_ec == true_label else 0
    else:
        # Note: If the true label contains multiple labels (e.g., separated by commas), n use if pred_ec in true_label
        labels = [i[0] for i in item_tuples]
        is_correct = 1 if true_label in labels else 0
    return is_correct


# -- non-essential functions
def score_df(df):
    for row in df.itertuples():
        results = parse_predictions(row.pred_label)
        print(results)
        for pred_entries in results:
            ec_label = pred_entries[0]
            pred_emb_dist = pred_entries[1]
            print(ec_label, pred_emb_dist)
            confidence_score = estimator.compute_score(ec_label, pred_emb_dist)
            print(f'result: {row.protein_name}: {confidence_score}')


def get_score_dist(pred_df):
    distances = []
    scores = []
    for row in pred_df.itertuples():
        results = parse_predictions(row.pred_label)
        for pred_entries in results:
            ec_label = pred_entries[0]
            pred_emb_dist = pred_entries[1]
            distances.append(pred_emb_dist)
            confidence_score = estimator.compute_score(ec_label, pred_emb_dist)
            # print(f'result: {row.protein_name}: {confidence_score}')
            scores.append(confidence_score)
    return distances, scores
