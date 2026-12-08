"""Confidence formatting, CA quality boundaries and reversible output migration."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'inference'))
import result_format as fmt
import reformat_results as migration


def write_table(path, columns, rows):
    with path.open('w', newline='') as stream:
        writer=csv.writer(stream,delimiter='\t');writer.writerow(columns);writer.writerows(rows)


class ResultFormatTests(unittest.TestCase):
    def test_zero_label_has_no_confidence_and_roundtrips(self):
        self.assertEqual(fmt.confidence_predictions(['0.-.-.-'], {}), '0.-.-.-')
        # Accept legacy score mappings while suppressing the zero-label score.
        self.assertEqual(fmt.confidence_predictions(['0.-.-.-'], {'0.-.-.-': .9}), '0.-.-.-')
        value = fmt.confidence_predictions(['0.-.-.-', '1.2.3.4'], {'1.2.3.4': .8})
        self.assertEqual(value, '0.-.-.-;1.2.3.4/0.8')
        self.assertEqual(fmt.prediction_labels(value), ['0.-.-.-', '1.2.3.4'])
        self.assertEqual(fmt.prediction_labels('0.-.-.-/0.9'), ['0.-.-.-'])
        with self.assertRaises(ValueError):
            fmt.confidence_predictions(['0.-.-.-', '1.2.3.4'], {})
        with self.assertRaises(ValueError):
            fmt.confidence_predictions(['0.-.-.-'], {'2.3.4.5': .8})
        with self.assertRaises(ValueError):
            fmt.prediction_labels('1.2.3.4')

    def test_migration_handles_zero_with_and_without_legacy_score(self):
        row = dict(protein_name='p', pred_label='0.-.-.-/0.9',
                   confidence_score=json.dumps({'0.-.-.-': .7}),
                   mean_CA_pLDDT='80', length='8', key_positions='3;1')
        self.assertEqual(migration.transform_row(row)[1], '0.-.-.-')
        del row['confidence_score']
        self.assertEqual(migration.transform_row(row)[1], '0.-.-.-')
        row['pred_label'] = '0.-.-.-;1.2.3.4/0.8'
        self.assertEqual(migration.transform_row(row)[1], row['pred_label'])

    def test_confidence_order_precision_and_missing_mapping(self):
        scores={'2.3.4.5':0.1234567890123456,'1.2.3.4':0.9876543210123456}
        value=fmt.confidence_predictions(['1.2.3.4','2.3.4.5'],scores)
        self.assertEqual(value,'1.2.3.4/0.9876543210123456;2.3.4.5/0.1234567890123456')
        with self.assertRaises(ValueError):fmt.confidence_predictions(['1.2.3.4'],{})
        with self.assertRaises(ValueError):fmt.confidence_predictions(['1.2.3.4'],{'1.2.3.4':float('nan')})
        for value,expected in [(None,'unknown'),('','unknown'),(float('nan'),'unknown'),(30,'low'),(30.01,'medium'),(69.99,'medium'),(70,'high')]:
            self.assertEqual(fmt.structure_quality(value),expected)

    def fixture(self,root):
        (root/'batches').mkdir();(root/'.run.lock').touch()
        rows=[]
        for index in [1,2]:
            batch=root/'batches'/f'batch_{index:06d}';batch.mkdir()
            row=[f'p{index}','/old/pdb','1.2.3.4/0.1;2.3.4.5/0.2',
                 json.dumps({'2.3.4.5':.1234567890123456,'1.2.3.4':.9876543210123456}),
                 '43','90' if index==1 else '30','medium','8','3;1','[]']
            rows.append(row)
            write_table(batch/'predictions.tsv',fmt.LEGACY_PRED_COLUMNS,[row])
            write_table(batch/'errors.tsv',['protein_name','pdb_path','stage','error'],[])
            write_table(batch/'top10_distances.tsv',['protein_name','rank','ec','distance'],[[f'p{index}',1,'1.2.3.4',.1]])
            migration.atomic_json(batch/'complete.json',{'inputs':1,'predicted':1,'failed':0,
                'files':{f:(batch/f).stat().st_size for f in ['predictions.tsv','top10_distances.tsv','errors.tsv']}})
        write_table(root/'predictions.tsv',fmt.LEGACY_PRED_COLUMNS,rows)
        write_table(root/'errors.tsv',['protein_name','pdb_path','stage','error'],[])
        migration.atomic_json(root/'summary.json',{'inputs':2,'predicted':2,'failed':0,'batches':2})
        migration.atomic_json(root/'run_config.json',{'original':'compute provenance'})

    def test_migration_keeps_backup_and_batch_merge_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);self.fixture(root)
            original=(root/'predictions.tsv').read_bytes()
            config=(root/'run_config.json').read_bytes()
            migration.migrate(root)
            with (root/'predictions.tsv').open() as stream:
                reader=csv.DictReader(stream,delimiter='\t');self.assertEqual(reader.fieldnames,fmt.PRED_COLUMNS);rows=list(reader)
            self.assertEqual([r['structure_quality'] for r in rows],['high','low'])
            self.assertEqual(rows[0]['key_positions'],'3;1')
            self.assertEqual(rows[0]['pred_label'],'1.2.3.4/0.9876543210123456;2.3.4.5/0.1234567890123456')
            self.assertEqual((root/'backup_before_format_v2/predictions.tsv').read_bytes(),original)
            self.assertEqual((root/'run_config.json').read_bytes(),config)
            updated=(root/'predictions.tsv').read_bytes();migration.migrate(root)
            self.assertEqual((root/'predictions.tsv').read_bytes(),updated)
            report=migration.read_json(root/'result_format.json');self.assertTrue(report['batch_merge_verified'])
            for batch in (root/'batches').iterdir():
                for name,size in migration.read_json(batch/'complete.json')['files'].items():
                    self.assertEqual((batch/name).stat().st_size,size)

    def test_commit_resumes_between_directory_renames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);self.fixture(root)
            rename=migration.os.rename;calls=[]
            def interrupt(source,target):
                calls.append(str(source))
                if len(calls)==2:raise RuntimeError('simulated interruption')
                return rename(source,target)
            with patch.object(migration.os,'rename',side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):migration.migrate(root)
            migration.migrate(root)
            self.assertTrue((root/'batches/batch_000001/complete.json').exists())
            self.assertTrue((root/'backup_before_format_v2/batches').exists())
            self.assertTrue((root/'result_format.json').exists())


if __name__=='__main__':unittest.main()
