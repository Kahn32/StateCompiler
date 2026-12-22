"""Atomic, identity-checked run checkpoints and the shared prediction schema."""

import hashlib
import json
from pathlib import Path
from statecompiler.data.schema import write_json


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class RunStore:
    def __init__(self, path: Path, identity: dict):
        self.path = path
        self.identity = identity
        self.rows = []
        self.complete = False
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["identity"] != identity:
                raise ValueError(f"Run inputs changed; use a new output directory: {path}")
            self.rows = saved["rows"]
            self.complete = saved.get("complete", False)

    def save(self):
        write_json(self.path, {"identity": self.identity, "rows": self.rows, "complete": self.complete})

    def export_parquet(self, path: Path):
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema = pa.schema([
            ("dataset", pa.string()), ("method", pa.string()), ("history_id", pa.string()),
            ("question_id", pa.string()), ("question_type", pa.string()), ("status", pa.string()),
            ("error", pa.string()), ("labels", pa.list_(pa.string())), ("gold_index", pa.int64()),
            ("probabilities", pa.list_(pa.float64())), ("raw_probabilities", pa.list_(pa.float64())),
            ("temperature", pa.float64()), ("decision_seconds", pa.float64()),
            ("prefill_forward_seconds", pa.float64()), ("batch_question_count", pa.int64()),
            ("state_tokens", pa.int64()), ("estimated_global_kv_bytes", pa.int64()),
            ("peak_accelerator_memory_bytes", pa.int64()), ("peak_rss_bytes", pa.int64()),
            ("memory_measurement", pa.string()), ("retrieval_index_bytes", pa.int64()),
            ("preparation_seconds", pa.float64()), ("metadata_json", pa.string()),
        ], metadata={b"schema_version": b"1", b"run_fingerprint": fingerprint(self.identity).encode(),
                     b"run_status": b"complete" if self.complete else b"partial"})
        table = pa.Table.from_pylist(self.rows, schema=schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        pq.write_table(table, temporary)
        temporary.replace(path)
