"""Shared prediction table schema and CA-based structure quality policy."""
from __future__ import annotations
import math

FORMAT_VERSION = 2
PRED_COLUMNS = ['protein_name', 'pred_label', 'mean_CA_pLDDT',
                'structure_quality', 'length', 'key_positions']
ERROR_COLUMNS = ['protein_name', 'stage', 'error']
LEGACY_PRED_COLUMNS = ['protein_name', 'pdb_path', 'pred_label', 'confidence_score',
                       'mean_pLDDT', 'mean_CA_pLDDT', 'structure_quality', 'length',
                       'key_positions', 'key_residues']
ZERO_LABEL = '0.-.-.-'


def structure_quality(mean_ca):
    if mean_ca is None or mean_ca == '':
        return 'unknown'
    score = float(mean_ca)
    if not math.isfinite(score):
        return 'unknown'
    return 'high' if score >= 70 else 'low' if score <= 30 else 'medium'


def confidence_predictions(labels, confidence):
    labels = list(labels)
    scored_labels = set(labels) - {ZERO_LABEL}
    if (not labels or len(set(labels)) != len(labels)
            or not scored_labels <= set(confidence) <= set(labels)):
        raise ValueError('Predicted EC labels and confidence mapping do not match')
    values = []
    for ec in labels:
        if ec == ZERO_LABEL:
            values.append(ec)
            continue
        score = float(confidence[ec])
        if not ec or not math.isfinite(score) or not 0 <= score <= 1.000001:
            raise ValueError(f'Invalid EC confidence: {ec}/{score}')
        # Shortest float representation roundtrips without losing stored precision.
        values.append(f'{ec}/{score}')
    return ';'.join(values)


def prediction_row(name, labels, confidence, mean_ca, length, key_positions):
    return [name, confidence_predictions(labels, confidence), mean_ca,
            structure_quality(mean_ca), length, key_positions]


def prediction_labels(value):
    labels = []
    for entry in value.split(';'):
        if entry == ZERO_LABEL:
            labels.append(entry)
            continue
        ec, number = entry.rsplit('/', 1)
        if not ec or not math.isfinite(float(number)):
            raise ValueError(f'Invalid prediction entry: {entry}')
        labels.append(ec)
    return labels
