"""Versioned memory files and atomic training checkpoints."""

import json
import hashlib
from pathlib import Path
from statecompiler.data.schema import write_json


def save_checkpoint(path, payload):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def save_memory(memory, path: Path, metadata):
    import torch
    from safetensors.torch import save_file
    tensors = {name: tensor.detach().to(device='cpu', dtype=torch.bfloat16).contiguous()
               for name, tensor in memory.state_dict().items()}
    temporary = path.with_suffix('.tmp')
    save_file(tensors, str(temporary), metadata={'schema_version': '1'})
    temporary.replace(path)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    write_json(path.with_suffix('.json'), {**metadata, 'tensor_file_sha256': digest})


def load_memory(path: Path, device, dtype):
    from safetensors.torch import load_file
    from statecompiler.models.inject import GlobalMemory
    metadata = json.loads(path.with_suffix('.json').read_text())
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if metadata.get('tensor_file_sha256') != digest:
        raise ValueError('Memory tensor file and metadata do not match; resume the compile job')
    tensors = load_file(str(path), device='cpu')
    indices = {int(name.split('.')[1]) for name in tensors if name.startswith('keys.')}
    memory = GlobalMemory({index: (tensors[f'keys.{index}'], tensors[f'values.{index}']) for index in indices})
    memory.position_offset = int(metadata.get('position_offset', memory.slots))
    return memory.to(device=device, dtype=dtype)
