"""Shared benchmark records. Evaluation labels stay outside session text."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass(frozen=True)
class Session:
    id: str
    date: str
    text: str


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    gold: str
    type: str
    evidence_session_ids: list[str] = field(default_factory=list)
    evidence_turn_ids: list[str] = field(default_factory=list)
    question_date: str | None = None
    unresolved_evidence_turn_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class History:
    history_id: str
    dataset: str
    sessions: list[Session]
    eval_questions: list[EvalQuestion]
    metadata: dict = field(default_factory=dict)

    def state_text(self) -> str:
        return "\n\n".join(f"Session {session.id}\nDate {session.date}\n{session.text}" for session in self.sessions)


def write_json(path: Path, value) -> None:
    """Replace a cache only after its complete JSON has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_histories(path: Path, histories: list[History]) -> None:
    write_json(path, {"schema_version": 1, "split": "evaluation", "histories": [asdict(history) for history in histories]})


def load_histories(path: Path) -> list[History]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["schema_version"] != 1 or payload["split"] != "evaluation":
        raise ValueError("Unsupported history schema or split")
    return [History(history_id=row["history_id"], dataset=row["dataset"],
                    sessions=[Session(**session) for session in row["sessions"]],
                    eval_questions=[EvalQuestion(**question) for question in row["eval_questions"]],
                    metadata=row["metadata"]) for row in payload["histories"]]
