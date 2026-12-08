import sys
import tempfile
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from sample_weights import parse_weights, load_weights, batch_weights
from train_esmc_ddp import ParentHierarchyLoss
from model_esmc import EsmcACCESS


class WeightTests(unittest.TestCase):
    def test_csv_priority_order_and_default(self):
        with tempfile.TemporaryDirectory() as temp:
            a=Path(temp)/'a.csv'; b=Path(temp)/'b.csv'
            a.write_text('protein_name,labels,weights\np,2.5.1.-;3.2.2.-,5;2\n')
            b.write_text('protein_name,labels,weights\np,0.-.-.-,99\n')
            table=load_weights(f'{a},{b}')
            self.assertEqual(batch_weights(['p','missing'],['3.2.2.-;2.5.1.-','0.-.-.-'],table),[[2,5],[1]])
            with self.assertRaises(ValueError):
                batch_weights(['p'],['0.-.-.-'],table)

    def test_invalid_and_scalar_weights(self):
        self.assertEqual(parse_weights('3',2),[3,3])
        self.assertEqual(parse_weights('',2),[1,1])
        for value in ['nan','inf','-1','1;2;3']:
            with self.assertRaises(ValueError): parse_weights(value,2)

    def test_hierarchy_expansion_and_gradient(self):
        model=EsmcACCESS.__new__(EsmcACCESS)
        torch.nn.Module.__init__(model)
        model.ec_cache={}
        model.node_dict={ec:i for i,ec in enumerate(['0.-.-.-','2.-.-.-','2.5.-.-','2.5.1.-','3.-.-.-','3.2.-.-','3.2.2.-','2.5.1.1'])}
        model.ec_embeddings=torch.zeros(8,2)
        target=model.get_embeddings(['2.5.1.-;3.2.2.-'],sample_weights=[[5,2]])
        self.assertEqual(target['external_weights'],[[5,5,5,2,2,2]])
        loss=ParentHierarchyLoss()
        pred=torch.tensor([[1.,0.]],requires_grad=True)
        actual=loss.compute_joint_loss(pred,target['hierarchy_embs'],target['levels'],target['external_weights'])
        expected=(2.+1.5+1.2)*(5+2)/6
        self.assertAlmostEqual(actual.item(),expected,places=6)
        actual.backward()
        self.assertAlmostEqual(pred.grad[0,0].item(),2*expected,places=6)
        # Distinguish enzyme level 1 from EC0, including external weights.
        target=model.get_embeddings(['0.-.-.-','2.-.-.-','2.5.1.-','2.5.1.1'],sample_weights=[[3],[1],[2],[1]])
        self.assertEqual(target['is_non_enzyme'],[[True],[False],[False,False,False],[False]*4])
        for i, expected in enumerate([.15,2.,(2.+1.5+1.2)*2/3,(2.+1.5+1.2+.8)/4]):
            value=loss.compute_joint_loss(pred,[target['hierarchy_embs'][i]],[target['levels'][i]],
                [target['external_weights'][i]],[target['is_non_enzyme'][i]])
            self.assertAlmostEqual(value.item(),expected,places=6)


if __name__=='__main__': unittest.main()
