"""Actual compute dtype selection and FP16 bypass of SDK's fixed BF16 autocast."""
import contextlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
spec=importlib.util.spec_from_file_location('precision_prepare',Path(__file__).resolve().parents[1]/'data/data_prepare.py')
prepare=importlib.util.module_from_spec(spec);spec.loader.exec_module(prepare)

class PrecisionTests(unittest.TestCase):
    def test_dtype_policy(self):
        cuda=torch.device('cuda');cpu=torch.device('cpu')
        with patch('torch.cuda.is_bf16_supported',return_value=True):
            self.assertEqual(prepare.resolve_esmc_dtype(cuda,'auto'),torch.bfloat16)
            self.assertEqual(prepare.resolve_esmc_dtype(cuda,'fp16'),torch.float16)
            self.assertEqual(prepare.resolve_esmc_dtype(cuda,'bf16'),torch.bfloat16)
        with patch('torch.cuda.is_bf16_supported',return_value=False):
            self.assertEqual(prepare.resolve_esmc_dtype(cuda,'auto'),torch.float16)
            with self.assertRaises(ValueError):prepare.resolve_esmc_dtype(cuda,'bf16')
        self.assertEqual(prepare.resolve_esmc_dtype(cpu,'auto'),torch.float32)

    def test_explicit_fp16_bypasses_sdk_bf16(self):
        class Model:
            def encode(self,protein):return types.SimpleNamespace(sequence=torch.tensor([1,5,6,2]))
            def logits(self,*args):raise AssertionError('Must bypass SDK BF16 autocast for explicit FP16')
            def __call__(self,sequence_tokens):
                assert sequence_tokens.shape==(1,4)
                return types.SimpleNamespace(embeddings=torch.ones(1,4,2560))
        encoder=prepare.SequenceEncoder.__new__(prepare.SequenceEncoder)
        encoder.device=torch.device('cuda');encoder.compute_dtype='float16';encoder.model=Model()
        api=types.ModuleType('esm.sdk.api');api.ESMProtein=types.SimpleNamespace;api.LogitsConfig=types.SimpleNamespace
        with patch.dict(sys.modules,{'esm.sdk.api':api}), patch('torch.autocast',return_value=contextlib.nullcontext()) as cast:
            result=encoder.encode(torch.tensor([5,6]))
        cast.assert_called_once_with(device_type='cuda',dtype=torch.float16)
        self.assertEqual(result['residue_embedding'].dtype,torch.float16)
        self.assertEqual(result['residue_embedding'].shape,(2,2560))

if __name__=='__main__':unittest.main()
