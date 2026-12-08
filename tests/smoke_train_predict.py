"""CPU integration smoke test with synthetic cached features (no ESMC/PyRosetta)."""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def main():
    import torch
    from lmdb_utils import write_lmdb_records
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)/'processed'
        root.mkdir()
        kinds = ['structure','esmc','pair_energy']
        manifests = {kind:{'shards':[]} for kind in kinds}
        manifests['esmc']['hidden_dim'] = 2560
        manifests['pair_energy']['terms'] = ['fa_atr','fa_rep','fa_sol','lk_ball_wtd','fa_elec','hbond_sr_bb','hbond_lr_bb','hbond_bb_sc','hbond_sc','dslf_fa13']
        lengths = []
        for kind in kinds:
            (root/kind).mkdir()
        for split,count in [('train',4),('valid',2),('test',2)]:
            structure, esmc, pair = {}, {}, {}
            rows = []
            for index in range(count):
                name = f'{split}_{index}'
                label = '2.5.1.-' if index%2 else '0.-.-.-'
                rows.append([name,label])
                xyz = torch.randn(8,3)
                edges = torch.stack([torch.arange(8),torch.arange(8).roll(1)])
                structure[name] = (xyz,torch.full((8,),5,dtype=torch.long),torch.randn(30).tolist(),xyz.mean(0),
                    torch.randn(8,38),torch.randn(8,3,3),edges,torch.randn(8,32),torch.randn(8,1,3),torch.rand(8),label)
                esmc[name] = {'residue_embedding':torch.randn(8,2560).half(),'sequence_embedding':torch.randn(2560).half()}
                pair[name] = torch.randn(8,10)
            logical = f'protein_embedding_{split}_1.pt'
            lengths.append([str(root/logical),count])
            for kind,values,suffix in [('structure',structure,'structure'),('esmc',esmc,'esmc6b'),('pair_energy',pair,'pair_energy')]:
                write_lmdb_records(root/kind/f'{split}_1.{suffix}.lmdb',values,1<<26)
                manifests[kind]['shards'].append({'split':split,'shard_index':1,'length':count,'file_name':logical})
            with (root/f'labels_{split}.csv').open('w',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['protein_name','labels'])
                writer.writerows(rows)
        for kind,manifest in manifests.items():
            (root/kind/'manifest.json').write_text(json.dumps(manifest))
        with (root/'data_length.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['file_path','length'])
            writer.writerows(lengths)
        (root/'dataset.json').write_text(json.dumps({'version':'2.2','labeled':True,'splits':{'train':4,'valid':2,'test':2}}))
        environment = dict(os.environ,CUDA_VISIBLE_DEVICES='')
        def run(script,*args):
            subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],check=True,env=environment)
        result=Path(directory)/'run'
        extra=[]
        if '--weighted' in sys.argv:
            weight_file=Path(directory)/'weights.csv'
            weight_file.write_text('protein_name,labels,weights\ntrain_0,0.-.-.-,1\ntrain_1,2.5.1.-,5\ntrain_2,0.-.-.-,1\ntrain_3,2.5.1.-,5\n')
            extra=['--label_path',weight_file]
        run('training/train_amp.py','--root_dir',root,'--resultFolder',result,
            '--batch_size',2,'--num_workers',0,'--epochs',1,'--no_resume',*extra)
        checkpoint=result/'models/best_model.pt'
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert 'ec_embeddings' in saved['model_state_dict']
        assert saved['format_version']=='ACCESS-v2.2'
        # Verify pure nonenzyme joint loss is exactly 0.05 * squared distance.
        from train_esmc_ddp import ParentHierarchyLoss
        loss=ParentHierarchyLoss().compute_joint_loss(torch.tensor([[1.,0.]]),[[torch.tensor([0.,0.])]],[[1]],is_non_enzyme=[[True]])
        assert torch.allclose(loss,torch.tensor(0.05))
        # Independent inference must need neither labels nor original training files.
        for split in ('train','valid'):
            (root/f'labels_{split}.csv').unlink()
        (root/'dataset.json').write_text(json.dumps({'version':'2.2','labeled':False,'splits':{'test':2}}))
        from lmdb_utils import LmdbShardMapping
        mapping=LmdbShardMapping(root/'structure/test_1.structure.lmdb')
        unlabeled={key:(*mapping[key][:-1],'') for key in mapping.keys()}
        mapping.close()
        write_lmdb_records(root/'structure/test_1.structure.lmdb',unlabeled,1<<26)
        predictions=[]
        for batch in (1,2):
            destination=Path(directory)/f'prediction{batch}'
            run('inference/inference.py','--model',checkpoint,'--root_dir',root,
                '--resultFolder',destination,'--batch_size',batch,'--conf')
            predictions.append((destination/'results/test_inference_pred.csv').read_text())
            assert not (destination/'results/test_inference_true.csv').exists()
        assert predictions[0]==predictions[1], 'Predictions changed with batch size/reload'
        print('PASS: CPU forward/backward, best checkpoint, 0.05 loss, unlabeled inference and batch/reload stability')


if __name__=='__main__':
    main()
