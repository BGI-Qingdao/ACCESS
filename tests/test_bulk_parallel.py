"""Multi-GPU assignment, actual subprocess binding and atomic output assembly."""
import csv
import sys
import os
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inference'))
import bulk_inference as bulk

class ParallelTests(unittest.TestCase):
    def test_one_to_eight_gpu_coverage_and_scheduler_order(self):
        inputs=[{'name':str(i)} for i in range(10000)]
        for workers in range(1,9):
            assigned=[bulk.assigned_inputs(inputs,rank,workers,128) for rank in range(workers)]
            names=[row['name'] for rows in assigned for row in rows]
            self.assertEqual(len(names),10000)
            self.assertEqual(len(set(names)),10000)
            self.assertLessEqual(max(map(len,assigned))-min(map(len,assigned)),128)
        self.assertEqual(bulk.visible_gpu_tokens(3,'7,2,5,0'),['7','2','5'])
        self.assertEqual(bulk.visible_gpu_tokens(2,'GPU-a,GPU-b'),['GPU-a','GPU-b'])
        with self.assertRaises(ValueError):bulk.visible_gpu_tokens(3,'0,1')
        with self.assertRaises(ValueError):bulk.visible_gpu_tokens(2,'0,0')

    def test_actual_eight_process_gpu_masks(self):
        fixture="""import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--probe_dir');p.add_argument('--stage');p.add_argument('--num_gpus');p.add_argument('--worker_rank')
a=p.parse_args();root=Path(a.probe_dir);root.mkdir(exist_ok=True)
(root/f'{a.worker_rank}.json').write_text(json.dumps({'gpu':os.environ['CUDA_VISIBLE_DEVICES']}))
"""
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);masks=[str(i) for i in reversed(range(8))]
            with (root/'lock').open('a') as lock:
                bulk.run_gpu_workers([sys.executable,'-c',fixture,'--probe_dir',str(root/'probe')],
                                     'esmc',masks,range(8),root/'batch',lock.fileno())
            self.assertEqual([bulk.read_json(root/'probe'/f'{i}.json')['gpu'] for i in range(8)],masks)
            self.assertEqual(len(list((root/'batch/logs').glob('*.log'))),8)

    def test_pipeline_resume_and_change_gpu_count(self):
        calls=[]
        def fake_structure(command,**kwargs):
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
            args=bulk.parser().parse_args(command[3:]);work=Path(args.work)
            for kind in ['shards','structure','pair_energy','esmc']:(work/kind).mkdir(exist_ok=True)
        def fake_workers(common,stage,tokens,ranks,dest,lock_fd):
            args=bulk.parser().parse_args(common[3:]);work=Path(args.work)
            inputs=bulk.read_json(work/'inputs.json');workers=len(tokens);calls.append((stage,workers))
            if stage=='esmc':
                for start in range(0,len(inputs),args.shard_size):
                    chunk=inputs[start:start+args.shard_size];index=start//args.shard_size+1
                    bulk.atomic_json(work/'shards'/f'{index:06d}.json',{'input_names':[r['name'] for r in chunk],
                        'names':[r['name'] for r in chunk],'metadata':{r['name']:{'length':1} for r in chunk},
                        'errors':[],'shard_index':index,'compute_dtype':'bfloat16'})
                return
            for rank in ranks:
                part=dest/'parts'/f'gpus_{workers}'/f'rank_{rank:02d}';part.mkdir(parents=True,exist_ok=True)
                rows=bulk.assigned_inputs(inputs,rank,workers,args.shard_size)
                for filename,columns,values in [('predictions.tsv',bulk.PRED_COLUMNS,[[r['name']]+['fixture']*(len(bulk.PRED_COLUMNS)-1) for r in rows]),
                                                ('top10_distances.tsv',['protein_name','rank','ec','distance'],[]),('errors.tsv',bulk.ERROR_COLUMNS,[])]:
                    bulk.write_tsv(part/filename,columns,values)
                bulk.atomic_json(part/'scoring_metadata.json',{'temperature':args.temperature})
                bulk.atomic_json(part/'complete.json',{'inputs':len(rows),'predicted':len(rows),'failed':0,
                    'files':{f:(part/f).stat().st_size for f in ['predictions.tsv','top10_distances.tsv','errors.tsv']}})
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);pdb=root/'pdb';pdb.mkdir();esmc=root/'esmc';esmc.mkdir()
            (esmc/'config.json').write_text('{}');model=root/'model.pt';model.write_text('fixture')
            for index in range(9):(pdb/f'p{index}.pdb').write_text('fixture')
            args=bulk.parser().parse_args(['--pdb_dir',str(pdb),'--output_dir',str(root/'out'),'--model',str(model),
                '--esmc_model_dir',str(esmc),'--chunk_size','8','--shard_size','1','--num_gpus','8','--max_batches','1','--min_free_gb','0'])
            prep=SimpleNamespace(check_pyrosetta=lambda:None,check_esmc_sdk=lambda x:None,PAIR_TERMS=['fixture'])
            with patch.object(bulk,'preparation',return_value=prep),patch('torch.cuda.is_available',return_value=True), \
                 patch('torch.cuda.device_count',return_value=8),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'7,6,5,4,3,2,1,0'}), \
                 patch.object(bulk.subprocess,'run',side_effect=fake_structure),patch.object(bulk,'run_gpu_workers',side_effect=fake_workers):
                bulk.run(args);bulk.run(args)
                self.assertEqual(calls,[('esmc',8),('predict',8)])
                self.assertEqual(bulk.read_json(root/'out/summary.json')['inputs'],8)
                args.num_gpus=3;args.max_batches=0
                bulk.run(args);bulk.run(args)
            self.assertEqual(calls[-2:],[('esmc',3),('predict',3)])
            self.assertEqual(bulk.read_json(root/'out/summary.json')['inputs'],9)
            self.assertFalse(list((root/'out/work').iterdir()))

    def test_multi_gpu_merge_with_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);work=root/'work';work.mkdir();dest=root/'batch'
            inputs=[{'name':f'p{i}'} for i in range(7)]
            bulk.atomic_json(work/'inputs.json',inputs)
            for rank in range(3):
                part=dest/'parts/gpus_3'/f'rank_{rank:02d}';part.mkdir(parents=True)
                assigned=bulk.assigned_inputs(inputs,rank,3,2)
                preds=[[row['name']]+['fixture']*(len(bulk.PRED_COLUMNS)-1) for row in assigned if row['name']!='p3']
                errors=[['p3','esmc','fixture failure']] if any(row['name']=='p3' for row in assigned) else []
                for f,columns,rows in [('predictions.tsv',bulk.PRED_COLUMNS,preds),('errors.tsv',bulk.ERROR_COLUMNS,errors),
                                       ('top10_distances.tsv',['protein_name','rank','ec','distance'],[])]:
                    bulk.write_tsv(part/f,columns,rows)
                bulk.atomic_json(part/'scoring_metadata.json',{'temperature':2.241185})
                bulk.atomic_json(part/'complete.json',{'inputs':len(assigned),'predicted':len(preds),'failed':len(errors),
                    'files':{f:(part/f).stat().st_size for f in ['predictions.tsv','top10_distances.tsv','errors.tsv']}})
            bulk.finalize_predictions(work,dest,3,range(3))
            info=bulk.validate_batch(dest)
            self.assertEqual((info['inputs'],info['predicted'],info['failed']),(7,6,1))
            self.assertFalse((dest/'parts').exists())

if __name__=='__main__':unittest.main()
