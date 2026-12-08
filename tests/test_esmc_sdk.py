"""Verify v1.1 SDK calls and cache tensors without loading the 6B model."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sdk_prepare', ROOT/'data/data_prepare.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class FakeModel:
    def __init__(self, **kwargs):
        self.config = kwargs
    def state_dict(self):
        return {'blocks.0.weight': torch.zeros(2, 2)}
    def load_state_dict(self, state, strict):
        self.loaded = state
        self.strict = strict
    def to(self, **kwargs):
        return self
    def eval(self):
        return self
    def encode(self, protein):
        self.sequence = protein.sequence
        return torch.tensor([1])
    def logits(self, protein, config):
        assert config.sequence and config.return_embeddings
        return types.SimpleNamespace(embeddings=torch.arange(5*2560).reshape(1,5,2560).float())


class SDKTests(unittest.TestCase):
    def test_loader_and_sdk_encoding(self):
        modules = {}
        for name in ['esm.models.esmc', 'esm.tokenization', 'esm.sdk.api']:
            modules[name] = types.ModuleType(name)
        modules['esm.models.esmc'].ESMC = FakeModel
        modules['esm.tokenization'].get_esmc_model_tokenizers = lambda: 'sdk_tokenizer'
        modules['esm.sdk.api'].ESMProtein = types.SimpleNamespace
        modules['esm.sdk.api'].LogitsConfig = types.SimpleNamespace
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, modules), patch('torch.cuda.is_available', return_value=False):
            root = Path(temp)
            (root/'config.json').write_text(json.dumps({'d_model':2560,'n_heads':32,'n_layers':80}))
            torch.save({'state_dict':{'blocks.0.weight':torch.ones(2,2)}},root/'weights.pt')
            prepare.check_esmc_sdk(root)
            encoder = prepare.SequenceEncoder(root)
            result = encoder.encode(torch.tensor([5,6,4]))
            self.assertEqual(encoder.model.sequence, 'AGL')
            self.assertEqual(encoder.model.config['tokenizer'], 'sdk_tokenizer')
            self.assertFalse(encoder.model.config['use_flash_attn'])
            self.assertTrue(torch.equal(encoder.model.loaded['blocks.0.weight'],torch.ones(2,2)))
            expected = torch.arange(5*2560).reshape(5,2560).half()
            self.assertTrue(torch.equal(result['sequence_embedding'],expected[0]))
            self.assertTrue(torch.equal(result['residue_embedding'],expected[1:-1]))


if __name__ == '__main__':
    unittest.main()
