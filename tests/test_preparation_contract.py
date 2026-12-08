"""Exercise the real cache writer/reader with only costly feature extraction stubbed."""
import csv
import gzip
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prepare_contract',ROOT/'data/data_prepare.py')
prepare=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
from data_loader_esmc import make_esmc_dataset
from lmdb_utils import LmdbShardMapping


class InlinePool:
    def __init__(self,**kwargs): pass
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def map(self,fn,tasks): return map(fn,tasks)


class FakeEncoder:
    def __init__(self,*args): pass
    def encode(self,tokens):
        return {'residue_embedding':torch.zeros(len(tokens),2560).half(),
                'sequence_embedding':torch.zeros(2560).half()}


def fake_structure(task):
    name,path,label,output=task
    edges=torch.stack([torch.arange(8),torch.arange(8).roll(1)])
    graph=(torch.zeros(8,3),torch.full((8,),5),[0.]*30,torch.zeros(3),
           torch.zeros(8,38),torch.zeros(8,3,3),edges,torch.zeros(8,32),
           torch.zeros(8,1,3),torch.zeros(8),label)
    torch.save({'graph':graph,'pair_energy':torch.zeros(8,10)},output)
    return name,output


class PreparationContract(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('pyrosetta'), 'requires PyRosetta')
    def test_prepares_plain_gzipped_pdb(self):
        import pyrosetta

        pyrosetta.init('-mute all')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdb = root / 'raw.pdb'
            sequence = 'ACDEFGHIKLMNPQRSTVWY'
            pyrosetta.pose_from_sequence(sequence).dump_pdb(str(pdb))
            content = pdb.read_bytes()
            self.assertNotIn(b'#BEGIN_POSE_ENERGIES_TABLE', content)
            compressed = root / 'raw.pdb.gz'
            with gzip.open(compressed, 'wb') as stream:
                stream.write(content)
            output = root / 'features.pt'

            prepare.prepare_structure(('raw', str(compressed), '', str(output)))

            record = torch.load(output, map_location='cpu', weights_only=False)
            graph = record['graph']
            self.assertEqual(graph[4].shape, (len(sequence), 38))
            self.assertEqual(len(graph[2]), 30)
            self.assertTrue(torch.isfinite(torch.as_tensor(graph[2])).all())
            self.assertEqual(record['pair_energy'].shape, (graph[6].shape[1], 10))

    def test_training_and_unlabeled_prediction_layouts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            pdb=root/'pdb'
            pdb.mkdir()
            labels=root/'labels.csv'
            with labels.open('w',newline='') as stream:
                writer=csv.writer(stream)
                writer.writerow(['protein_name','labels'])
                for index in range(20):
                    name=f'p{index:02d}'
                    (pdb/f'{name}.pdb').write_text('feature extraction is stubbed')
                    writer.writerow([name,'2.5.1.-'])
            for mode,labeled in [('train_split',True),('all_test',False)]:
                destination=root/mode
                argv=['data_prepare.py','--pdb_dir',str(pdb),'--processed_dir',str(destination),
                      '--split_mode',mode,'--num_workers','1','--batch_size','4']
                if labeled:
                    argv += ['--label_path',str(labels)]
                with patch.object(sys,'argv',argv),patch.object(prepare,'check_pyrosetta'),\
                     patch.object(prepare,'check_esmc_sdk'),\
                     patch.object(prepare,'SequenceEncoder',FakeEncoder),\
                     patch.object(prepare,'ProcessPoolExecutor',InlinePool),\
                     patch.object(prepare,'prepare_structure',fake_structure):
                    prepare.main()
                metadata=json.loads((destination/'dataset.json').read_text())
                self.assertEqual(metadata['labeled'],labeled)
                self.assertEqual(metadata['splits'],{'train':16,'valid':2,'test':2} if labeled else {'test':20})
                for split,count in metadata['splits'].items():
                    dataset=make_esmc_dataset(str(destination),split,str(destination/'structure'),str(destination/'pair_energy'))
                    self.assertEqual(len(dataset),count)
                    sample=dataset[0]
                    self.assertEqual(sample['protein'].node_s.shape,(8,38))
                    self.assertEqual(sample['protein','p2p','protein'].pair_energy.shape,(8,10))
                    self.assertEqual(sample.y,'2.5.1.-' if labeled else '')
                    esmc=LmdbShardMapping(destination/'esmc'/f'{split}_1.esmc6b.lmdb')
                    self.assertEqual(esmc[sample.protein_name]['residue_embedding'].shape,(8,2560))
                    esmc.close()
                    dataset.protein_dict.close()
                    for mapping in dataset._pair_energy_cache.values():
                        mapping.close()


if __name__=='__main__':
    unittest.main()
