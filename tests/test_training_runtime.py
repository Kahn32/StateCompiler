"""Numerical training checks for a runtime with PyTorch and safetensors."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
from contextlib import contextmanager
import unittest
from unittest.mock import patch
from test_compile_plan import record
from statecompiler.data.schema import History, Session
from statecompiler.compile.plan import TrainConfig

HAS_TORCH = importlib.util.find_spec('torch') is not None
HAS_SAFE = importlib.util.find_spec('safetensors') is not None


@unittest.skipUnless(HAS_TORCH, 'PyTorch required for training numerical checks')
class TrainingRuntimeTests(unittest.TestCase):
    def test_tempered_kl_is_zero_for_matching_distributions(self):
        import torch
        from statecompiler.compile.train import distillation_loss
        teacher = torch.tensor([[.4, .3, .2, .1]])
        logits = teacher.log().requires_grad_()
        loss = distillation_loss(logits, teacher, tau=2.)
        self.assertAlmostEqual(loss.item(), 0., places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_option_alias_max_retains_gradient_and_question_order(self):
        import torch
        from statecompiler.models.differentiable import DecisionLogits
        vocabulary = torch.arange(5., requires_grad=True)
        sequences = [(0, 1, [1], 0, [1], [[0]], {}), (0, 0, [1], 0, [1], [[0]], {})]
        adapter = DecisionLogits.__new__(DecisionLogits)
        adapter.prompt = SimpleNamespace(readout_ids=lambda tok, q: [[0, 4], [1], [2], [3]])
        adapter.engine = SimpleNamespace(ask=lambda q: q, tokenizer=None,
            _sequences=lambda requests: sequences, _batches=lambda seqs: [[0, 1]],
            _slot_logits=lambda seqs, batch, slots, pointer: (torch.stack([vocabulary + slot[1][1] * 10 for slot in slots]), None))
        scores = adapter([record(0), record(1)])
        torch.testing.assert_close(scores[0], torch.tensor([4., 1., 2., 3.]))
        torch.testing.assert_close(scores[1], torch.tensor([14., 11., 12., 13.]))
        scores.sum().backward()
        torch.testing.assert_close(vocabulary.grad, torch.tensor([0., 2., 2., 2., 2.]))

    def test_fp32_master_memory_receives_gradients_after_bf16_cast(self):
        import torch
        from statecompiler.models.inject import GlobalMemory, _KVUpdate
        memory = GlobalMemory({2: (torch.ones(2, 1, 2), torch.ones(2, 1, 2))})
        current = torch.zeros(1, 1, 1, 2, dtype=torch.bfloat16)
        keys, values = _KVUpdate(2, memory, None, None).update(current, current, 2)
        self.assertEqual(keys.dtype, torch.bfloat16)
        (keys.float().sum() + values.float().sum()).backward()
        self.assertTrue(all(p.grad.dtype == torch.float32 for p in memory.parameters()))

    @unittest.skipUnless(HAS_SAFE, 'safetensors required for checkpoint and artifact checks')
    def test_interrupted_training_resumes_and_freezes_reader_weights(self):
        import torch
        from statecompiler.compile.train import train_memory
        from statecompiler.compile.artifacts import load_memory
        active = [None]
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
            def _revision(self):
                return 'test_double'
            def gradient_checkpointing_enable(self, **kwargs):
                self.checkpointing = True
            def gradient_checkpointing_disable(self):
                self.checkpointing = False
        class Adapter:
            def __init__(self, reader):
                self.reader = reader
                self.engine = SimpleNamespace()
                self.backbone = SimpleNamespace(config=SimpleNamespace(num_key_value_heads=1, head_dim=2))
            def __call__(self, records, state=''):
                scalar = sum(p.sum() for p in active[0].parameters()) * .1
                return torch.stack([scalar, -scalar, scalar * .5, -scalar * .5]).expand(len(records), -1)
        @contextmanager
        def context(backbone, **kwargs):
            old, active[0] = active[0], kwargs['memory']
            try:
                yield None
            finally:
                active[0] = old
        history = History('h', 'fixture', [Session('s1', 'date', 'source')], [])
        records = [record(i) for i in range(20)]
        config = TrainConfig(slots=2, steps=60, init='random', layers=(2,), patience=100)
        reader = SimpleNamespace(model=Model())
        with tempfile.TemporaryDirectory() as directory, \
             patch('statecompiler.models.differentiable.DecisionLogits', Adapter), \
             patch('statecompiler.models.inject.global_layers', return_value={2: None}), \
             patch('statecompiler.models.inject.global_kv', context), \
             patch('statecompiler.compile.train.plot_training'):
            root = Path(directory)
            expected, _ = train_memory(reader, history, records, root / 'reference', config)
            original_step = torch.optim.AdamW.step
            calls = [0]
            def interrupt(optimizer, *args, **kwargs):
                calls[0] += 1
                if calls[0] == 51:
                    raise RuntimeError('simulated interruption')
                return original_step(optimizer, *args, **kwargs)
            with patch.object(torch.optim.AdamW, 'step', interrupt):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    train_memory(reader, history, records, root / 'resume', config)
            self.assertEqual(torch.load(root / 'resume/checkpoint.pt', weights_only=True)['step'], 50)
            actual, metadata = train_memory(reader, history, records, root / 'resume', config)
            self.assertEqual(metadata['steps_completed'], 60)
            for name, tensor in expected.state_dict().items():
                torch.testing.assert_close(tensor, actual.state_dict()[name], rtol=0, atol=0)
            self.assertEqual(reader.model.weight.item(), 0.)
            self.assertIsNone(reader.model.weight.grad)
            self.assertFalse(reader.model.checkpointing)
            loaded = load_memory(root / 'resume/memory.safetensors', 'cpu', torch.float32)
            self.assertEqual(loaded.slots, 2)
            artifact = root / 'resume/memory.safetensors'
            content = artifact.read_bytes()
            artifact.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'do not match'):
                load_memory(artifact, 'cpu', torch.float32)

@unittest.skipUnless(HAS_TORCH, 'PyTorch required for joint-reader gradient lifecycle checks')
class JointReaderTests(unittest.TestCase):
    def test_joint_backward_keeps_the_memory_context_active(self):
        import torch
        from statecompiler.models.vl_api import JointVLLoss
        active=[False]
        class Guard(torch.autograd.Function):
            @staticmethod
            def forward(ctx,value): return value.clone()
            @staticmethod
            def backward(ctx,gradient):
                if not active[0]: raise RuntimeError('memory context closed before backward')
                return gradient
        memory=torch.tensor(.2,requires_grad=True)
        class VL:
            revision='fixture'
            tokenizer=SimpleNamespace(encode=lambda *args,**kwargs:[1])
            @contextmanager
            def context(self,mem):
                active[0]=True
                try: yield
                finally: active[0]=False
            def prefix(self,*args): return torch.tensor([[1]])
            def continuation_logits(self,*args):
                logits=torch.tensor([[[0.,1.,2.,3.]]])
                if active[0]: logits=logits+Guard.apply(memory)*torch.tensor([[[-1.,0.,1.,2.]]])
                return logits
        reader=SimpleNamespace(model=torch.nn.Linear(1,1))
        history=History('h','fixture',[Session('s1','date','source')],[])
        loss=JointVLLoss(reader,VL(),history)
        value=loss.compute(memory,[record(0)],True)
        self.assertGreaterEqual(value,0.)
        self.assertIsNotNone(memory.grad)
        self.assertFalse(active[0])
