"""Session retrieval with BM25 or Liquid's multi-vector retriever."""

from collections import Counter
import math
import re


def tokens(text):
    return re.findall(r"\w+", text.casefold())


class BM25Sessions:
    """Okapi BM25 with positive Robertson IDF and deterministic tie ordering."""
    name = "bm25"

    def __init__(self, sessions):
        self.sessions = sessions
        self.documents = [Counter(tokens(session.text)) for session in sessions]
        self.lengths = [sum(document.values()) for document in self.documents]
        self.average = sum(self.lengths) / max(len(sessions), 1) or 1
        self.df = Counter(word for document in self.documents for word in document)
        self.index_bytes = sum(len(session.text.encode()) for session in sessions)
        self.memory_measurement = "utf8_session_corpus_bytes"

    def retrieve(self, query, k):
        if k < 1:
            raise ValueError("Retrieval k must be positive")
        scores = []
        for index, document in enumerate(self.documents):
            score = 0
            for word in set(tokens(query)):
                frequency = document[word]
                idf = math.log(1 + (len(self.sessions) - self.df[word] + 0.5) / (self.df[word] + 0.5))
                score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * self.lengths[index] / self.average))
            scores.append(score)
        selected = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:k]
        return [self.sessions[index] for index in sorted(selected)]


class ColBERTSessions:
    name = "lfm2_colbert"

    def __init__(self, sessions, model):
        self.sessions = sessions
        self.model = model
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("ColBERT tokenizer interface unavailable; run probe_colbert.py")
        chunks, self.owners = [], []
        for index, session in enumerate(sessions):
            ids = tokenizer.encode(session.text, add_special_tokens=False)
            for start in range(0, max(len(ids), 1), 384):
                chunks.append(tokenizer.decode(ids[start:start + 384], skip_special_tokens=True))
                self.owners.append(index)
        self.embeddings = model.encode_document(chunks)
        self.index_bytes = sum(embedding.numel() * embedding.element_size() if hasattr(embedding, "numel")
                               else embedding.nbytes for embedding in self.embeddings)
        self.memory_measurement = "document_embedding_tensor_bytes"

    def retrieve(self, query, k):
        if k < 1:
            raise ValueError("Retrieval k must be positive")
        scores = self.model.similarity(self.model.encode_query(query), self.embeddings)
        values = scores.detach().cpu().reshape(-1).tolist()
        if len(values) != len(self.owners):
            raise RuntimeError("Unexpected ColBERT similarity shape")
        session_scores = [-math.inf] * len(self.sessions)
        for owner, value in zip(self.owners, values):
            session_scores[owner] = max(session_scores[owner], value)
        selected = sorted(range(len(self.sessions)), key=lambda index: (-session_scores[index], index))[:k]
        return [self.sessions[index] for index in sorted(selected)]


def load_colbert():
    from sentence_transformers import MultiVectorEncoder
    return MultiVectorEncoder("LiquidAI/LFM2-ColBERT-350M")
