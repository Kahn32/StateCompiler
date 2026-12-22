"""Text-only cross-reader scoring through the published LFM3-VL interface."""

import json
from contextlib import nullcontext


class VLReader:
    def __init__(self, model, processor, revision):
        self.model, self.processor, self.revision = model, processor, revision
        self.tokenizer = processor.tokenizer
        self.backbone = model.model.language_model
        from statecompiler.models.inject import global_layers

        global_layers(self.backbone)

    @classmethod
    def load(cls, device="cpu", dtype=None, revision="main"):
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModelForImageTextToText, AutoProcessor

        commit = HfApi().model_info("LiquidAI/LFM3-VL-2B", revision=revision).sha
        dtype = dtype or (
            torch.bfloat16
            if str(device) == "mps"
            or str(device).startswith("cuda")
            and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        model = (
            AutoModelForImageTextToText.from_pretrained(
                "LiquidAI/LFM3-VL-2B",
                revision=commit,
                trust_remote_code=True,
                dtype=dtype,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        model.requires_grad_(False)
        processor = AutoProcessor.from_pretrained(
            "LiquidAI/LFM3-VL-2B", revision=commit, trust_remote_code=True
        )
        return cls(model, processor, commit)

    def prefix(self, state, question, options=None):
        text = (
            "Use the conversation below to answer the question.\nConversation\n"
            + state
            + "\nQuestion\n"
            + question
        )
        if options is not None:
            text += (
                "\nOptions\n"
                + json.dumps(options, ensure_ascii=False)
                + "\nReturn only the option label."
            )
        else:
            text += "\nAnswer with one short phrase."
        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        encoded = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        return encoded["input_ids"].to(next(self.model.parameters()).device)

    def context(self, memory):
        from statecompiler.models.inject import global_kv

        return (
            global_kv(self.backbone, memory=memory)
            if memory is not None
            else nullcontext()
        )

    def continuation_logits(self, prefix, targets):
        import torch

        ids = torch.cat((prefix, targets), dim=1)
        # Project only the requested text positions, avoiding T x vocabulary
        # logits for the full source state.
        hidden = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
        selected = hidden[
            :, prefix.shape[1] - 1 : prefix.shape[1] + targets.shape[1] - 1
        ]
        return self.model.get_output_embeddings()(selected).float()

    def choice(self, state, question, options, memory=None):
        import torch

        prefix = self.prefix(state, question, options)
        scores = []
        with torch.no_grad(), self.context(memory):
            for label in options:
                ids = self.tokenizer.encode(label, add_special_tokens=False)
                if not ids:
                    raise ValueError("Choice label has no tokenizer tokens")
                targets = torch.tensor([ids], device=prefix.device)
                logits = self.continuation_logits(prefix, targets).log_softmax(-1)
                scores.append(logits.gather(-1, targets.unsqueeze(-1)).sum())
        return dict(zip(options, torch.stack(scores).softmax(0).cpu().tolist()))

    def answer(self, state, question, memory=None, max_tokens=64):
        import torch

        ids = self.prefix(state, question)
        initial = ids.shape[1]
        eos = self.tokenizer.eos_token_id
        with torch.no_grad(), self.context(memory):
            for _ in range(max_tokens):
                hidden = self.model.model(
                    input_ids=ids, use_cache=False
                ).last_hidden_state[:, -1:]
                token = self.model.get_output_embeddings()(hidden).argmax(-1)
                ids = torch.cat((ids, token), dim=1)
                if token.item() == eos:
                    break
        return (
            self.tokenizer.decode(ids[0, initial:], skip_special_tokens=True)
            .split("</think>")[-1]
            .strip()
        )


class JointVLLoss:
    """Accumulate VL token-KL gradients with one frozen GPU reader at a time."""

    def __init__(self, d1, vl, history, beta=1.0):
        import math

        if not math.isfinite(beta) or beta < 0:
            raise ValueError("Joint-training beta must be finite and nonnegative")
        self.d1, self.vl, self.beta = d1, vl, beta
        self.device = next(d1.model.parameters()).device
        self.sessions = {s.id: s for s in history.sessions}
        self.identity = {
            "vl_revision": vl.revision,
            "beta": beta,
            "short_answer_cap": 32,
            "offload": "sequential_frozen_readers",
        }

    def compute(self, memory, records, backward):
        import torch
        from torch.nn import functional as F

        from statecompiler.baselines.run import render_sessions

        total = 0.0
        for record in records:
            state = render_sessions(
                [
                    s
                    for sid, s in self.sessions.items()
                    if sid in record["source_session_ids"]
                ]
            )
            target = record["options"][record["intended_answer"]]
            ids = self.vl.tokenizer.encode(target, add_special_tokens=False)[:32]
            if not ids:
                raise ValueError("Synthetic short answer is empty")
            targets = torch.tensor([ids], device=self.device)
            with torch.no_grad():
                teacher = self.vl.continuation_logits(
                    self.vl.prefix(state, record["question"]), targets
                ).softmax(-1)
            with self.vl.context(memory):
                student = self.vl.continuation_logits(
                    self.vl.prefix("", record["question"]), targets
                ).log_softmax(-1)
                loss = (
                    F.kl_div(student, teacher, reduction="none").sum(-1).mean()
                    * self.beta
                    / len(records)
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("VL token distillation became nonfinite")
                total += loss.item()
                if backward:
                    # The injection context stays active during checkpoint recomputation.
                    loss.backward()
        return total

    def run(self, memory, records, backward):
        import torch

        self.d1.model.to("cpu")
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.vl.model.to(self.device)
        self.vl.model.train(backward)
        if backward:
            self.vl.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        try:
            return self.compute(memory, records, backward)
        finally:
            self.vl.model.gradient_checkpointing_disable()
            self.vl.model.eval().to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.d1.model.to(self.device)

    def backward(self, memory, records):
        return self.run(memory, records, True)

    def validation(self, memory, records):
        return self.run(memory, records, False)
