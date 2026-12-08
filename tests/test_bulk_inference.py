"""Bulk inference correctness, recovery and sparse attribution checks."""
import csv
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bulk_inference', ROOT/'inference/bulk_inference.py')
bulk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bulk)


class BulkTests(unittest.TestCase):
    def test_sparse_matches_original_dense(self):
        edge = torch.tensor([[0, 1, 1, 2, 2, 3, 0], [1, 0, 2, 1, 3, 2, 1]])
        rbf = torch.randn(edge.shape[1], 32)
        grad = torch.randn(4).abs()
        x = torch.linspace(0, 2, 16)
        w = torch.softmax((rbf[:, :16] * torch.exp(-x.square()*torch.where(x<1, .5, 5.))).sum(1),0)
        matrix = torch.sparse_coo_tensor(edge, w, (4,4)).to_dense()
        matrix = (matrix+matrix.T)/2
        matrix = torch.linalg.inv(torch.diag(matrix.sum(1)))@matrix
        expected = matrix@grad + .3*matrix@(matrix@grad)
        torch.testing.assert_close(bulk.spatial_importance(grad, edge, rbf),expected)
        self.assertTrue(torch.isfinite(bulk.spatial_importance(torch.ones(5),edge,rbf)).all())

    def test_sites_singleton_and_limit(self):
        self.assertEqual(bulk.key_sites(torch.ones(1),torch.zeros(1)),[(1,1.0)])
        self.assertLessEqual(len(bulk.key_sites(torch.arange(1000).float()/1000,torch.zeros(1000))),50)

    def test_csv_frequency_weights_combinations_without_duplicate_ancestors(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/'counts.csv'
            source.write_text('ec_number,frequency\n1.2.3.-;1.2.3.4,3\n'
                              '1.2.3.-,2\n1.2.3.4;1.2.4.5,7\n0.-.-.-,11\n')
            counts = bulk.label_counts(source)
        self.assertEqual(counts['1.2.3.-'], 12)
        self.assertEqual(counts['1.2.3.4'], 10)
        self.assertEqual(counts['1.2.4.5'], 7)
        self.assertEqual(counts['0.-.-.-'], 11)
        self.assertEqual(counts['1.2.-.-'], 12)
        self.assertEqual(counts['1.-.-.-'], 12)

    def test_csv_frequency_rejects_invalid_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/'counts.csv'
            for data in ['protein_name,labels\na,1.2.3.4\n',
                         'ec_number,frequency\n1.2.3.4,-1\n',
                         'ec_number,frequency\n1.2.3.4,1.5\n',
                         'ec_number,frequency\n1.2.3,2\n',
                         'ec_number,frequency\n0.-.-.-,2\n']:
                with self.subTest(data=data):
                    source.write_text(data)
                    with self.assertRaises(ValueError):
                        bulk.label_counts(source)

    def test_estimator_output_skips_zero_label_confidence(self):
        import scoring
        estimator = scoring.LabelConfidenceEstimator({'0.-.-.-': 11, '1.2.3.4': 10})
        with patch.object(scoring, 'evaulate_struc_plddt', return_value='high'), \
             patch.object(estimator, 'compute_score', return_value=.8) as compute:
            estimator.compute('0.-.-.-/0.9;1.2.3.4/0.2')
            compute.assert_called_once_with('1.2.3.4', .2, alpha=.7, beta=.3, penalty_0=None)
            self.assertEqual(estimator.results['confidence_score'], {'1.2.3.4': .8})
            self.assertEqual(set(estimator.results['predicted_label']), {'0.-.-.-', '1.2.3.4'})
            compute.reset_mock()
            for prediction in ['0.-.-.-', '0.-.-.-/0.9']:
                estimator.compute(prediction)
                self.assertEqual(estimator.results['predicted_label'], ['0.-.-.-'])
                self.assertEqual(estimator.results['confidence_score'], {})
            compute.assert_not_called()

    def test_recursive_index_duplicate_and_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp);source=p/'pdb';source.mkdir();(source/'sub').mkdir()
            (source/'a.pdb').write_text('a');(source/'sub/b.pdb.gz').write_text('b')
            self.assertEqual(bulk.build_index(source,p/'index.sqlite'),2)
            self.assertEqual(bulk.build_index(source,p/'limit.sqlite',1),1)
            (source/'sub/a.pdb').write_text('duplicate')
            with self.assertRaises(ValueError):
                bulk.build_index(source,p/'duplicates.sqlite')
            self.assertFalse((p/'duplicates.sqlite').exists())

    def test_interrupted_esmc_resumes_only_uncommitted_shard(self):
        class InlinePool:
            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def map(self, fn, tasks): return map(fn, tasks)
        encoded = []
        class Encoder:
            def __init__(self, *args): pass
            def encode(self, tokens):
                encoded.append(int(tokens[0]))
                if len(encoded) == 3:
                    raise RuntimeError('simulated interruption')
                return {'residue_embedding': torch.zeros(len(tokens),2560).half(),
                        'sequence_embedding': torch.zeros(2560).half()}
        def worker(task):
            name,filename,label,path=task
            token=int(name[1:])+5
            graph=(torch.zeros(2,3),torch.full((2,),token),[0.]*30,torch.zeros(3),
                   torch.zeros(2,38),torch.zeros(2,3,3),torch.tensor([[0,1],[1,0]]),
                   torch.zeros(2,32),torch.zeros(2,1,3),torch.zeros(2),'')
            torch.save({'graph':graph,'pair_energy':torch.zeros(2,10),
                        'metadata':{'length':2,'pdb_path':filename}},path)
            return name,None
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            bulk.atomic_json(root/'inputs.json',[{'name':f'p{i}','path':str(root/f'p{i}.pdb')} for i in range(3)])
            args=bulk.parser().parse_args(['--work',str(root),'--shard_size','2','--min_free_gb','0'])
            prep=bulk.preparation()
            with patch.object(bulk,'ProcessPoolExecutor',InlinePool), patch.object(bulk,'structure_worker',worker), \
                 patch.object(prep,'SequenceEncoder',Encoder):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                    bulk.stage_prepare(args)
                self.assertTrue((root/'shards/000001.json').exists())
                self.assertFalse((root/'dataset.json').exists())
                bulk.stage_prepare(args)
            self.assertEqual(encoded,[5,6,7,7])
            self.assertEqual(bulk.read_json(root/'dataset.json')['splits'],{'test':3})
            from data_loader_esmc import make_esmc_dataset
            data=make_esmc_dataset(str(root),'test',str(root/'structure'),str(root/'pair_energy'))
            self.assertEqual([data[i].protein_name for i in range(3)],['p0','p1','p2'])
            data.protein_dict.close()
            for mapping in data._pair_energy_cache.values():mapping.close()

    def test_merge_idempotent_and_truncation_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for i in [1,2]:
                p=root/'batches'/f'batch_{i:06d}';p.mkdir(parents=True)
                for f,columns,rows in [('predictions.tsv',bulk.PRED_COLUMNS,[[str(i)]*len(bulk.PRED_COLUMNS)]),
                                       ('top10_distances.tsv',['protein_name','rank','ec','distance'],[[str(i),1,'1.2.3.4',.2]]),
                                       ('errors.tsv',bulk.ERROR_COLUMNS,[])]:
                    bulk.write_tsv(p/f,columns,rows)
                bulk.atomic_json(p/'complete.json',{'inputs':1,'predicted':1,'failed':0,
                    'files':{f:(p/f).stat().st_size for f in ['predictions.tsv','top10_distances.tsv','errors.tsv']}})
            bulk.merge_results(root);first=(root/'predictions.tsv').read_text()
            bulk.merge_results(root);self.assertEqual((root/'predictions.tsv').read_text(),first)
            self.assertEqual(len(list(csv.DictReader(io.StringIO(first),delimiter='\t'))),2)
            (root/'batches/batch_000001/predictions.tsv').write_text('broken')
            with self.assertRaises(RuntimeError):bulk.merge_results(root)


if __name__=='__main__':unittest.main()
