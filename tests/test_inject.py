"""Numerical injection checks run when PyTorch is installed."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    from statecompiler.models.inject import GlobalMemory, _KVUpdate, memory_attention, global_kv


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for numerical injection checks")
class InjectionTests(unittest.TestCase):
    def test_memory_prefix_composes_with_question_mask(self):
        class Mask:
            def rows(self, start, width, device):
                # Each of two questions sees itself. Every query sees memory.
                return torch.eye(2, dtype=torch.bool)[start:start + width][None, None]
        q = torch.zeros(1, 2, 2, 2)
        k = torch.zeros(1, 1, 3, 2)
        v = torch.tensor([[[[10., 10.], [2., 2.], [6., 6.]]]])
        output = memory_attention(q, k, v, Mask(), slots=1, scale=1., chunk_size=1)
        torch.testing.assert_close(output[0, 0], torch.tensor([[6., 6.], [8., 8.]]))
        torch.testing.assert_close(output[0, 0], output[0, 1])

    def test_cache_update_captures_post_projection_values(self):
        captures = {}
        key = torch.arange(12.).reshape(1, 2, 3, 2)
        update = _KVUpdate(2, None, captures, 2)
        actual, _ = update.update(key, key + 1, 2)
        self.assertIs(actual, key)
        torch.testing.assert_close(captures[2][0], key[0, :, :2].transpose(0, 1))

    def test_gradients_reach_memory_with_checkpointing(self):
        class Mask:
            def rows(self, start, width, device):
                return torch.ones(1, 1, width, 2, dtype=torch.bool)
        memory = GlobalMemory({2: (torch.randn(3, 1, 2), torch.randn(3, 1, 2))})
        key = torch.randn(1, 1, 2, 2)
        q = torch.randn(1, 2, 2, 2)
        def forward():
            k, v = _KVUpdate(2, memory, None, None).update(key, key, 2)
            return memory_attention(q, k, v, Mask(), slots=3, scale=1.).square().sum()
        checkpoint(forward, use_reentrant=False).backward()
        for parameter in memory.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_context_offsets_positions_and_restores_after_failure(self):
        from types import SimpleNamespace
        class Mask:
            def rows(self, start, width, device):
                return torch.ones(1, 1, width, 2, dtype=torch.bool)
            def attend(self, q, k, v, scale, window=None):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)
        class Attention(nn.Module):
            def __init__(self, index):
                super().__init__()
                self.layer_idx = index
                self.sliding_window = None
                self.config = SimpleNamespace(_attn_implementation="d1")
            def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None):
                q = hidden_states.unsqueeze(1)
                k, v = q, q
                if past_key_values is not None:
                    k, v = past_key_values.update(k, v, self.layer_idx)
                return attention_mask.attend(q, k, v, 1.).squeeze(1)
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(layer_types=["full_attention"] * 6)
                self.layers = nn.ModuleList([nn.Module() for _ in range(6)])
                for index, layer in enumerate(self.layers):
                    layer.self_attn = Attention(index)
            def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                        past_key_values=None, inputs_embeds=None, use_cache=True):
                self.positions = position_ids
                self.used_cache = use_cache
                x = inputs_embeds
                for layer in self.layers:
                    x = checkpoint(layer.self_attn, x, None, attention_mask, use_reentrant=False)
                return x
        backbone = Backbone()
        memory = GlobalMemory({index: (torch.randn(3, 1, 2), torch.randn(3, 1, 2)) for index in range(6)})
        with global_kv(backbone, memory=memory):
            result = backbone(inputs_embeds=torch.randn(1, 2, 2), attention_mask=Mask())
            result.square().sum().backward()
            self.assertEqual(backbone.positions.tolist(), [[3, 4]])
            self.assertFalse(backbone.used_cache)
        for layer in backbone.layers:
            self.assertNotIn("forward", vars(layer.self_attn))
        self.assertFalse(backbone._forward_pre_hooks)
        for parameter in memory.parameters():
            self.assertIsNotNone(parameter.grad)
        with self.assertRaisesRegex(ValueError, "Expected Liquid"):
            with global_kv(backbone, memory=memory):
                backbone(inputs_embeds=torch.zeros(1, 2, 2))
        self.assertFalse(backbone._forward_pre_hooks)
        self.assertNotIn("_statecompiler_kv_active", vars(backbone))

    def test_memory_geometry_and_accounting(self):
        memory = GlobalMemory({2: (torch.zeros(3, 1, 2), torch.zeros(3, 1, 2))})
        self.assertEqual(memory.memory_bytes, 48)
        with self.assertRaises(ValueError):
            GlobalMemory({2: (torch.zeros(3, 1, 2), torch.zeros(4, 1, 2))})


if __name__ == "__main__":
    unittest.main()

@unittest.skipUnless(HAS_TORCH, 'PyTorch is required for SDPA cross-reader checks')
class SDPAMemoryTests(unittest.TestCase):
    def test_sdpa_prefix_preserves_causal_boolean_and_additive_masks(self):
        from types import SimpleNamespace
        from statecompiler.models.inject import global_kv
        class Attention(nn.Module):
            def __init__(self,index):
                super().__init__()
                self.layer_idx=index
                self.sliding_window=None
                self.config=SimpleNamespace(_attn_implementation='sdpa')
            def forward(self,hidden_states,position_embeddings=None,attention_mask=None,past_key_values=None):
                q=torch.zeros_like(hidden_states).unsqueeze(1)
                k,v=q,hidden_states.unsqueeze(1)
                if past_key_values is not None:
                    k,v=past_key_values.update(k,v,self.layer_idx)
                return torch.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=attention_mask)
        backbone=nn.Module()
        backbone.config=SimpleNamespace(layer_types=['full_attention']*6)
        backbone.layers=nn.ModuleList([nn.Module() for _ in range(6)])
        for index,layer in enumerate(backbone.layers): layer.self_attn=Attention(index)
        memory=GlobalMemory({0:(torch.zeros(1,1,2),torch.full((1,1,2),10.))})
        hidden=torch.tensor([[[2.,2.],[8.,8.]]])
        boolean=torch.eye(2,dtype=torch.bool)[None,None]
        additive=torch.where(boolean,0.,float('-inf'))
        with global_kv(backbone,memory=memory):
            causal=backbone.layers[0].self_attn(hidden_states=hidden,attention_mask=None)
            torch.testing.assert_close(causal[0,0],torch.tensor([[6.,6.],[20/3,20/3]]))
            for mask in (boolean,additive):
                output=backbone.layers[0].self_attn(hidden_states=hidden,attention_mask=mask)
                torch.testing.assert_close(output[0,0],torch.tensor([[6.,6.],[9.,9.]]))
