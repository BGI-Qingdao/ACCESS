"""Dependency-free checks for the four-command workflow."""
import contextlib
import csv
import importlib.util
import io
import json
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prepare_v22', ROOT/'data/data_prepare.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class WorkflowTests(unittest.TestCase):
    def test_missing_pyrosetta_fails_before_input_scan(self):
        argv = ['data_prepare.py','--pdb_dir','unused','--processed_dir','unused']
        with patch.object(sys,'argv',argv), patch.dict(sys.modules,{'pyrosetta':None}), \
             patch.object(prepare,'collect_inputs') as collect:
            with self.assertRaisesRegex(RuntimeError,'python -m pip install pyrosetta-installer'):
                prepare.main()
            collect.assert_not_called()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.a = self.root/'a'
        self.b = self.root/'b'
        self.a.mkdir()
        self.b.mkdir()
        (self.a/'p.pdb').write_text('first')
        (self.b/'p.pdb').write_text('second')
        (self.b/'q.pdb.gz').write_text('placeholder; discovery only')

    def tearDown(self):
        self.temp.cleanup()

    def labels(self, name, rows):
        path = self.root/name
        with path.open('w',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['protein_name','labels'])
            writer.writerows(rows)
        return path

    def test_unlabeled_reviewer_and_directory_priority(self):
        result = prepare.collect_inputs(f'{self.a}, {self.b}', None, 'all_test')
        self.assertEqual([r[0] for r in result], ['p','q'])
        self.assertEqual(result[0][1], str((self.a/'p.pdb').resolve()))
        self.assertTrue(all(r[2] == '' for r in result))

    def test_multiple_labels_and_no_duplicate_proteins(self):
        one = self.labels('one.csv',[('p','2.5.1.-')])
        two = self.labels('two.csv',[('q','3.2.2.-'),('p','2.5.1.-')])
        result = prepare.collect_inputs(f'{self.a},{self.b}',f'{one},{two}','train_split')
        self.assertEqual([(r[0],r[2]) for r in result],[('p','2.5.1.-'),('q','3.2.2.-')])

    def test_conflicting_labels_keep_first_and_record_sources(self):
        one = self.labels('one.csv',[('p','2.5.1.-')])
        two = self.labels('two.csv',[('p','0.-.-.-')])
        conflicts = []
        result = prepare.collect_inputs(str(self.a),f'{one},{two}','train_split',conflicts)
        self.assertEqual([(r[0],r[2]) for r in result],[('p','2.5.1.-')])
        self.assertEqual(conflicts,[{'protein_name':'p','kept_label':'2.5.1.-',
            'kept_file':str(one),'kept_row':2,'ignored_label':'0.-.-.-',
            'ignored_file':str(two),'ignored_row':2}])
        reversed_result = prepare.collect_inputs(str(self.a),f'{two},{one}','train_split')
        self.assertEqual(reversed_result[0][2],'0.-.-.-')

    def test_conflicts_within_one_csv_also_keep_first(self):
        labels = self.labels('one.csv',[('p','2.5.1.-'),('p','2.5.1.1'),('p','2.5.1.-')])
        conflicts = []
        result = prepare.collect_inputs(str(self.a),str(labels),'train_split',conflicts)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0][2],'2.5.1.-')
        self.assertEqual(len(conflicts),1)
        self.assertEqual(conflicts[0]['ignored_row'],3)

    def test_missing_pdb_and_missing_training_labels_fail(self):
        one = self.labels('one.csv',[('absent','2.5.1.-')])
        with self.assertRaises(FileNotFoundError):
            prepare.collect_inputs(str(self.a),str(one),'train_split')
        with self.assertRaisesRegex(ValueError,'required'):
            prepare.collect_inputs(str(self.a),None,'train_split')

    def test_multilabel_split_is_disjoint_reproducible_and_complete(self):
        items = [(f'p{i}',f'/p/{i}.pdb','1.1.1.1;2.5.1.-' if i%2 else '0.-.-.-') for i in range(100)]
        groups = prepare.split_inputs(items,'train_split',42)
        self.assertEqual(groups,prepare.split_inputs(items,'train_split',42))
        self.assertEqual([len(groups[k]) for k in ('train','valid','test')],[80,10,10])
        names = [r[0] for group in groups.values() for r in group]
        self.assertEqual(len(names),len(set(names)))
        self.assertEqual(set(names),{r[0] for r in items})

    def test_training_alias_routes_generated_data_and_checkpoint_path(self):
        data = self.root/'processed'
        data.mkdir()
        (data/'dataset.json').write_text(json.dumps({'version':'2.2'}))
        called = []
        mock = types.ModuleType('train_esmc_ddp')
        mock.main = lambda: called.extend(sys.argv)
        argv = ['train_amp.py','--root_dir',str(data),'--resultFolder',str(self.root/'run'),
                '--batch_size','32','--num_workers','8']
        with patch.object(sys,'argv',argv), patch.dict(sys.modules,{'train_esmc_ddp':mock}):
            runpy.run_path(str(ROOT/'training/train_amp.py'),run_name='__main__')
        def value(flag):
            return called[called.index(flag)+1]
        self.assertEqual(value('--result_dir'),str((self.root/'run/models').resolve()))
        self.assertEqual(value('--ec_file'),str(data/'labels_train.csv'))
        self.assertEqual(value('--esmc_embedding_dir'),str(data/'esmc'))
        self.assertEqual(value('--batch_size'),'32')
        self.assertIn('--portable_layout',called)

    def test_cli_help_requires_no_gpu_imports(self):
        for script in ['data/data_prepare.py','training/train_amp.py','inference/inference.py']:
            result = subprocess.run([sys.executable,str(ROOT/script),'--help'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('--',result.stdout)


if __name__ == '__main__':
    unittest.main()
