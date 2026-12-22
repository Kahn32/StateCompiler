"""Compile one history into global K/V slots with a frozen reader."""

import hashlib
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

from statecompiler.data.schema import write_json
from statecompiler.eval.storage import fingerprint

from .artifacts import save_checkpoint, save_memory
from .plan import TrainConfig, chunk_positions, split_records, strided_positions, validate_study


def distillation_loss(student_logits, teacher_probabilities, tau):
    from torch.nn import functional as F

    teacher_log = F.log_softmax(
        teacher_probabilities.clamp_min(1e-30).log() / tau, dim=-1
    )
    student_log = F.log_softmax(student_logits.float() / tau, dim=-1)
    return (teacher_log.exp() * (teacher_log - student_log)).sum(-1).mean()


def teacher_tensor(records, device):
    import torch

    return torch.tensor(
        [
            [record["teacher_raw"][label] for label in record["options"]]
            for record in records
        ],
        dtype=torch.float32,
        device=device,
    )


def initialize_memory(adapter, history, config, indices):
    import torch

    from statecompiler.models.inject import GlobalMemory, global_kv

    model_parameter = next(adapter.reader.model.parameters())
    device = model_parameter.device
    text = adapter.backbone.config
    shape = (config.slots, text.num_key_value_heads, text.head_dim)
    if config.init == "random":
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
        tables = {
            index: (
                torch.randn(shape, generator=generator).to(device) * 0.02,
                torch.randn(shape, generator=generator).to(device) * 0.02,
            )
            for index in indices
        }
        return GlobalMemory(tables), {"kind": "random"}
    prefix, _ = adapter.engine._prefix(history.state_text(), [])
    tokens = adapter.engine.tokenizer.encode(prefix, add_special_tokens=False)
    if config.init.startswith("captured"):
        # One real read of the whole history; keep a subset of its post-RoPE K/V
        # at the original positions (the interface test's state-only replay).
        n = len(tokens)
        seq = (0, 0, tokens, n, [-1] * n, [[n - 1]], {})
        with torch.no_grad(), global_kv(adapter.backbone, capture_length=n) as tables:
            adapter.engine._slot_logits([seq], [0], [(0, (0, 0), None, n - 1)], None)
        selected = (strided_positions(n, config.slots) if config.init == "captured_strided"
                    else chunk_positions(n, config.slots, config.seed))
        if len(selected) != config.slots:
            raise RuntimeError("Captured selection returned the wrong slot count")
        rows = torch.tensor(selected, device=tables[indices[0]][0].device)
        memory = GlobalMemory({index: (tables[index][0][rows].float(), tables[index][1][rows].float())
                               for index in indices})
        memory.position_offset = n
        del tables
        return memory, {"kind": config.init, "source_token_count": n, "source_positions": selected,
                        "source_includes_prompt_markup": True, "position_offset": n,
                        "positions_in_capture": "original positions from one full read"}
    selected = chunk_positions(len(tokens), config.slots, config.seed)
    ids = [tokens[index] for index in selected]
    seq = (0, 0, ids, len(ids), [-1] * len(ids), [[len(ids) - 1]], {})
    with (
        torch.no_grad(),
        global_kv(adapter.backbone, capture_length=len(ids)) as tables,
    ):
        adapter.engine._slot_logits([seq], [0], [(0, (0, 0), None, len(ids) - 1)], None)
    memory = GlobalMemory(
        {
            index: (tables[index][0].float(), tables[index][1].float())
            for index in indices
        }
    )
    return memory, {
        "kind": "sampled_chunks",
        "source_token_count": len(tokens),
        "source_positions": selected,
        "source_includes_prompt_markup": True,
        "positions_in_capture": "sampled chunks packed at positions 0..p-1",
    }


def memory_digest(memory):
    digest = hashlib.sha256()
    for name, tensor in sorted(memory.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def plot_training(logs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    training = [row for row in logs if row.get("train_kl") is not None]
    validation = [row for row in logs if row.get("validation_kl") is not None]
    axes[0].plot(
        [row["step"] for row in training],
        [row["train_kl"] for row in training],
        label="Train KL",
    )
    axes[0].plot(
        [row["step"] for row in validation],
        [row["validation_kl"] for row in validation],
        label="Validation KL",
    )
    axes[0].set(xlabel="Optimizer step", ylabel="Mean KL")
    axes[0].legend()
    axes[1].plot(
        [row["step"] for row in validation],
        [row["teacher_agreement"] for row in validation],
    )
    axes[1].set(
        xlabel="Optimizer step", ylabel="Held-out teacher agreement", ylim=(0, 1)
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def train_memory(
    reader,
    history,
    records,
    output_dir: Path,
    config=TrainConfig(),
    *,
    initial_memory=None,
    validation_records=None,
    auxiliary_loss=None,
):
    import torch

    from statecompiler.measure.runtime import synchronize
    from statecompiler.models.differentiable import DecisionLogits
    from statecompiler.models.inject import GlobalMemory, global_kv, global_layers

    started = time.perf_counter()
    config.validate()
    validate_study(records, history)
    if validation_records is None:
        train, validation = split_records(records, config.seed)
    else:
        validate_study(validation_records, history)
        train, validation = list(records), list(validation_records)
        if {r["id"] for r in train} & {r["id"] for r in validation}:
            raise ValueError("A validation question reached the training split")
    adapter = DecisionLogits(reader)
    all_layers = global_layers(adapter.backbone)
    indices = sorted(all_layers if config.layers is None else config.layers)
    if not set(indices) <= all_layers.keys():
        raise ValueError("A selected memory layer is not global attention")
    if initial_memory is not None and (
        initial_memory.layer_indices != set(indices)
        or initial_memory.slots != config.slots
    ):
        raise ValueError("Warm-start memory geometry differs from this training job")
    parameter = next(reader.model.parameters())
    device = parameter.device
    identity = {
        "history_id": history.history_id,
        "sessions": fingerprint([asdict(s) for s in history.sessions]),
        "train_records": fingerprint(train),
        "validation_records": fingerprint(validation),
        "option_orders": [list(record["options"]) for record in train + validation],
        "config": asdict(config),
        "layers": indices,
        "reader_revision": reader.model._revision(),
        "reader_dtype": str(parameter.dtype),
        "device": str(device),
        "warm_start": None if initial_memory is None else memory_digest(initial_memory),
        "auxiliary_objective": None
        if auxiliary_loss is None
        else auxiliary_loss.identity,
        "version": 1,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    checkpoint = (
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint_path.exists()
        else None
    )
    if checkpoint is not None and checkpoint["identity"] != identity:
        raise ValueError("Training inputs changed; use a new output directory")
    torch.manual_seed(config.seed)
    if checkpoint is not None:
        state = checkpoint["memory"]
        memory = GlobalMemory(
            {
                index: (
                    state[f"keys.{index}"].to(device),
                    state[f"values.{index}"].to(device),
                )
                for index in indices
            }
        )
        initialization = checkpoint["initialization"]
        memory.position_offset = initialization.get("position_offset", memory.slots)
    elif initial_memory is not None:
        memory = GlobalMemory(
            {
                index: tuple(
                    tensor.detach().to(device=device, dtype=torch.float32)
                    for tensor in initial_memory.table(index)
                )
                for index in indices
            }
        )
        memory.position_offset = initial_memory.position_offset
        initialization = {"kind": "warm_start", "position_offset": initial_memory.position_offset}
    else:
        memory, initialization = initialize_memory(adapter, history, config, indices)
    offset = memory.position_offset
    memory = memory.to(device=device, dtype=torch.float32)
    memory.position_offset = offset
    reader.model.requires_grad_(False)
    reader.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    reader.model.train()
    optimizer = torch.optim.AdamW(
        memory.parameters(), lr=config.learning_rate, weight_decay=0.0
    )
    rng = random.Random(config.seed)
    step, bad_checks, logs, elapsed_before = 0, 0, [], 0.0
    best_loss, best_state, best_step = float("inf"), None, 0
    complete = False
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.setstate(checkpoint["random_state"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        step, bad_checks, logs = (
            checkpoint["step"],
            checkpoint["bad_checks"],
            checkpoint["logs"],
        )
        best_loss, best_state, best_step = (
            checkpoint["best_loss"],
            checkpoint["best_memory"],
            checkpoint["best_step"],
        )
        elapsed_before, complete = checkpoint["elapsed_seconds"], checkpoint["complete"]

    def state_copy():
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in memory.state_dict().items()
        }

    def validate():
        was_training = reader.model.training
        reader.model.eval()
        total_loss, total_hits = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(validation), config.batch_size):
                batch = validation[start : start + config.batch_size]
                logits = adapter(batch)
                teacher = teacher_tensor(batch, device)
                value = distillation_loss(logits, teacher, config.tau).item()
                if not math.isfinite(value):
                    raise RuntimeError("Synthetic validation loss became nonfinite")
                if auxiliary_loss is not None:
                    value += auxiliary_loss.validation(memory, batch)
                total_loss += value * len(batch)
                total_hits += (logits.argmax(-1) == teacher.argmax(-1)).sum().item()
        reader.model.train(was_training)
        return total_loss / len(validation), total_hits / len(validation)

    def persist(done=False):
        synchronize(device.type)
        elapsed = (
            elapsed_before
            if complete
            else elapsed_before + time.perf_counter() - started
        )
        payload = {
            "identity": identity,
            "memory": state_copy(),
            "optimizer": optimizer.state_dict(),
            "initialization": initialization,
            "step": step,
            "bad_checks": bad_checks,
            "logs": logs,
            "best_loss": best_loss,
            "best_memory": best_state,
            "best_step": best_step,
            "random_state": rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()
            if device.type == "cuda"
            else None,
            "elapsed_seconds": elapsed,
            "complete": done,
        }
        save_checkpoint(checkpoint_path, payload)
        return elapsed

    try:
        with global_kv(adapter.backbone, memory=memory):
            if best_state is None:
                best_loss, agreement = validate()
                best_state = state_copy()
                logs.append(
                    {
                        "step": 0,
                        "validation_kl": best_loss,
                        "teacher_agreement": agreement,
                    }
                )
                persist()
            if not complete:
                remaining = (
                    range(step + 1, config.steps + 1)
                    if bad_checks < config.patience
                    else ()
                )
                for step in remaining:
                    batch = rng.sample(train, min(config.batch_size, len(train)))
                    optimizer.zero_grad(set_to_none=True)
                    logits = adapter(batch)
                    loss = distillation_loss(
                        logits, teacher_tensor(batch, device), config.tau
                    )
                    if not loss.requires_grad or not torch.isfinite(loss):
                        raise RuntimeError(
                            "Memory loss lost its gradient path or became nonfinite"
                        )
                    loss.backward()
                    auxiliary_value = (
                        auxiliary_loss.backward(memory, batch)
                        if auxiliary_loss is not None
                        else 0.0
                    )
                    if any(
                        p.grad is None or not torch.isfinite(p.grad).all()
                        for p in memory.parameters()
                    ):
                        raise RuntimeError("Memory gradients are missing or nonfinite")
                    torch.nn.utils.clip_grad_norm_(memory.parameters(), 1.0)
                    optimizer.step()
                    row = {
                        "step": step,
                        "train_kl": loss.item() + auxiliary_value,
                        "d1_kl": loss.item(),
                        "auxiliary_kl": auxiliary_value,
                    }
                    if step % config.validation_every == 0 or step == config.steps:
                        value, agreement = validate()
                        row.update(validation_kl=value, teacher_agreement=agreement)
                        if value < best_loss:
                            best_loss, best_state, best_step, bad_checks = (
                                value,
                                state_copy(),
                                step,
                                0,
                            )
                        else:
                            bad_checks += 1
                    logs.append(row)
                    if step % 50 == 0:
                        persist()
                    if bad_checks >= config.patience:
                        break
                elapsed = persist(done=True)
            else:
                elapsed = elapsed_before
    finally:
        reader.model.eval()
        reader.model.gradient_checkpointing_disable()
    memory.load_state_dict(best_state)
    metadata = {
        "schema_version": 1,
        "status": "complete",
        "history_id": history.history_id,
        "identity": identity,
        "slots": config.slots,
        "layers": indices,
        "steps_completed": step,
        "best_step": best_step,
        "validation_kl": best_loss,
        "train_questions": len(train),
        "validation_questions": len(validation),
        "initialization": initialization,
        "position_offset": memory.position_offset,
        "compile_seconds": elapsed,
        "compile_gpu_minutes": elapsed / 60 if device.type == "cuda" else None,
        "compile_laptop_minutes": elapsed / 60 if device.type != "cuda" else None,
        "runtime_master_memory_bytes": memory.memory_bytes,
        "artifact_tensor_bytes": sum(p.numel() * 2 for p in memory.parameters()),
    }
    save_memory(memory, output_dir / "memory.safetensors", metadata)
    write_json(output_dir / "training_log.json", logs)
    plot_training(logs, output_dir / "training.png")
    return memory, metadata
