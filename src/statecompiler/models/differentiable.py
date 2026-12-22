"""Differentiable d1 option scores before served calibration."""

import importlib
import inspect
import torch
from statecompiler.models.d1_api import ChoiceQuestion


class DecisionLogits:
    def __init__(self, reader):
        self.reader = reader
        self.engine = reader.engine
        self.runner = inspect.getmodule(self.engine._sequences)
        self.prompt = importlib.import_module(self.runner.readouts.__module__)
        if not callable(getattr(self.prompt, 'readout_ids', None)):
            raise RuntimeError('Run the d1 probe: option-token groups are unavailable')
        self.backbone = self.runner.language_model(reader.model)

    def __call__(self, records, state=''):
        if torch.is_inference_mode_enabled():
            raise RuntimeError('Differentiable decisions cannot run under inference_mode')
        questions = [self.engine.ask(ChoiceQuestion(r['question'], r['options']).as_d1()) for r in records]
        sequences = self.engine._sequences([(state, questions, [])])
        scores = {}
        for batch in self.engine._batches(sequences):
            slots = []
            indices = []
            for row, sequence_index in enumerate(batch):
                sequence = sequences[sequence_index]
                for offset, ends in enumerate(sequence[5]):
                    index = sequence[1] + offset
                    if len(ends) != 1:
                        raise RuntimeError('Expected a single answer slot for each Choice')
                    slots.append((row, (0, index), questions[index], ends[0]))
                    indices.append(index)
            logz, _ = self.engine._slot_logits(sequences, batch, slots, None)
            if len(logz) != len(slots):
                raise RuntimeError('d1 answer-slot row count changed')
            for row, index in enumerate(indices):
                groups = self.prompt.readout_ids(self.engine.tokenizer, questions[index])
                if len(groups) != len(records[index]['options']) or any(not group for group in groups):
                    raise RuntimeError('d1 option-token group layout changed')
                scores[index] = torch.stack([logz[row, group].max() for group in groups])
        if set(scores) != set(range(len(records))):
            raise RuntimeError('d1 did not score every training question')
        return torch.stack([scores[index] for index in range(len(records))])
