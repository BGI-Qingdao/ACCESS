#!/usr/bin/env python3
"""Export every residue rank using the v2.2 attribution formula.

The output key_positions column contains the FULL descending ranking, not the
usual thresholded/capped list. The normal inference entry points are unchanged.
"""
import hashlib
import json
from pathlib import Path
import bulk_inference as engine

ORIGINAL_ENGINE = Path(engine.__file__).resolve()
ORIGINAL_HASH = hashlib.sha256(ORIGINAL_ENGINE.read_bytes()).hexdigest()


def full_residue_ranking(gradient, attention, quantile=0.9, maximum=50):
    import torch
    grad = torch.softmax(gradient, dim=0)
    attn = torch.softmax(attention, dim=0)
    grad_entropy = -(grad * torch.log(grad + 1e-9)).sum()
    attn_entropy = -(attn * torch.log(attn + 1e-9)).sum()
    denominator = grad_entropy + attn_entropy
    alpha = (attn_entropy / denominator).clamp(0.2, 0.8) if denominator > 1e-8 else grad.new_tensor(0.5)
    importance = alpha * grad + (1-alpha) * attn
    # Stable ties use ascending graph coordinate; no threshold or 50-site cap.
    chosen = torch.argsort(importance, descending=True, stable=True)
    return [(int(i)+1, float(importance[i])) for i in chosen]


def main():
    engine.key_sites = full_residue_ranking
    # Workers must invoke this same wrapper; ROOT was already initialized by import.
    engine.__file__ = str(Path(__file__).resolve())
    import sys
    args = engine.parser().parse_args()
    if not args.stage:
        root = Path(args.output_dir)
        root.mkdir(parents=True, exist_ok=True)
        schema = dict(key_positions='Full descending residue-importance ranking, including all graph residues',
            tie_break='ascending graph position', source_engine=str(ORIGINAL_ENGINE), source_engine_sha256=ORIGINAL_HASH,
            attribution_formula='Identical to bulk_inference.key_sites; threshold/cap removed only')
        (root/'ranking_schema.json').write_text(json.dumps(schema,indent=2))
    engine.main()

if __name__=='__main__':main()
