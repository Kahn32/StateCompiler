"""Chronological text memory capped in reader-token space."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statecompiler.data.schema import write_json


def running_notes(sessions, tokenizer, generator, cache_dir: Path, cap=2048, seed=42):
    if cap < 1:
        raise ValueError("Notes cap must be positive")
    notes = ""
    prefix = []
    for session in sessions:
        prefix.append(asdict(session))
        identity = {"session_prefix_hash": hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest(),
                    "generator": generator.identity, "cap": cap, "seed": seed, "prompt_version": 1}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        path = cache_dir / f"{key}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["identity"] != identity:
                raise ValueError("Notes cache identity mismatch")
            notes = record["notes"]
            continue
        prompt = ("Update a compact memory of this conversation using only the prior notes and the new session. "
                  "Keep user facts, preferences, plans, and changes with their dates. Keep older values with dates "
                  "when they matter. Return JSON with a notes string. Be concise. "
                  f"The stored result is capped at {cap} reader tokens.\n" + json.dumps({
                      "prior_notes": notes, "session": asdict(session)}, ensure_ascii=False))
        response = generator.complete([prompt], seed=seed)[0]
        if not isinstance(response.get("notes"), str) or not response["notes"].strip():
            raise ValueError("Notes generator returned no notes string")
        ids = tokenizer.encode(response["notes"], add_special_tokens=False)[:cap]
        notes = tokenizer.decode(ids[:cap], skip_special_tokens=True)
        # Decoder boundary behavior can change the token count. Trim until the
        # stored text itself fits the declared reader-token budget.
        while len(tokenizer.encode(notes, add_special_tokens=False)) > cap:
            ids = ids[:-1]
            notes = tokenizer.decode(ids, skip_special_tokens=True)
        write_json(path, {"identity": identity, "notes": notes, "source_session_ids": [s.id for s in sessions[:len(prefix)]]})
    return notes
