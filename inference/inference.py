"""Predict independent proteins with a self-contained v2.2 checkpoint."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from result_format import ZERO_LABEL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--root_dir', required=True)
    parser.add_argument('--resultFolder', required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--conf', action='store_true', help='Write normalized distance confidence instead of distance')
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from tqdm import tqdm
    from data_loader_esmc import make_esmc_dataset
    from train_esmc_ddp import build_model, make_loader, seed_everything, senior_train

    root = Path(args.root_dir).resolve()
    if not (root / 'dataset.json').exists():
        raise FileNotFoundError(f'{root}: run data/data_prepare.py --split_mode all_test first')
    metadata = json.loads((root / 'dataset.json').read_text(encoding='utf-8'))
    if not metadata['splits'].get('test'):
        raise ValueError('No test proteins in prepared dataset')
    destination = Path(args.resultFolder).resolve() / 'results'
    destination.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.model, map_location='cpu', weights_only=False)
    if checkpoint.get('format_version') != 'ACCESS-v2.2' or 'ec_csv' not in checkpoint:
        raise ValueError('Use a checkpoint trained with v2.2 training/train_amp.py; old checkpoints lack label state/metadata')
    ec_file = destination / 'checkpoint_labels.csv'
    ec_file.write_text(checkpoint['ec_csv'], encoding='utf-8')
    config = argparse.Namespace(**checkpoint['args'])
    config.ec_file = str(ec_file)
    config.esmc_embedding_dir = str(root / 'esmc')
    seed_everything(config.seed)
    model = build_model(config, device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    dataset = make_esmc_dataset(str(root), 'test', str(root/'structure'), str(root/'pair_energy'))
    loader = make_loader(dataset, args.batch_size, args.num_workers, None, device)
    keys = list(model.node_dict)
    rows, top_rows, truths = [], [], []
    with torch.no_grad():
        for data in tqdm(loader, desc='Predict'):
            data = data.to(device)
            output = model(data)
            distances = torch.cdist(output['pred'], output['projected_embs']).cpu().numpy()
            names = list(data.protein_name)
            frame = pd.DataFrame(distances.T, index=keys, columns=names)
            predictions, top10, _ = senior_train.write_max_sep_choices(frame)
            for name, prediction, truth in zip(names, predictions, data.y):
                values = []
                for ec in prediction.split(';'):
                    if args.conf and ec == ZERO_LABEL:
                        values.append(ec)
                        continue
                    distance = float(top10[name][ec])
                    score = distance
                    if args.conf:
                        score = (1/(1+np.exp(distance-1)) - 1/(1+np.exp(1))) / (1/(1+np.exp(-1)) - 1/(1+np.exp(1)))
                    values.append(f'{ec}/{score:.4f}')
                rows.append([name, ';'.join(values)])
                top_rows.extend([name, rank, ec, float(distance)] for rank, (ec,distance) in enumerate(top10[name].items(),1))
                truths.append([name, truth])
    for filename, header, data_rows in [
        ('test_inference_pred.csv',['protein_name','pred_label'],rows),
        ('test_top10_distances.csv',['protein_name','rank','ec','distance'],top_rows),
    ]:
        with (destination/filename).open('w',newline='',encoding='utf-8') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(header)
            writer.writerows(data_rows)
    if metadata['labeled']:
        with (destination/'test_inference_true.csv').open('w',newline='',encoding='utf-8') as stream:
            writer = csv.writer(stream,delimiter='\t')
            writer.writerow(['protein_name','true_label'])
            writer.writerows(truths)
    print(f'Predictions: {destination / "test_inference_pred.csv"}')


if __name__ == '__main__':
    main()
