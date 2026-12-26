import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

DEFAULT_CMS = {
    "brand_title": "Prime Bank Assistant",
    "online_status_en": "Online, replies in seconds",
    "online_status_bn": "অনলাইন, কয়েক সেকেন্ডে উত্তর",
    "notice_en": "We never ask for your PIN, password or OTP.",
    "notice_bn": "আমরা কখনো পিন, পাসওয়ার্ড বা ওটিপি চাই না।",
    "hero_heading_en": "How can Prime Bank help you today?",
    "hero_sub_en": "Ask in English or Bengali, use voice, or pick a topic below.",
    "hero_heading_bn": "প্রাইম ব্যাংক আজ আপনাকে কীভাবে সাহায্য করতে পারে?",
    "hero_sub_bn": "বাংলা বা ইংরেজিতে জিজ্ঞাসা করুন, ভয়েস ব্যবহার করুন বা নিচের বিষয় বেছে নিন।",
    "system_prompt": (
        "You are Prime Bank Assistant, customer service AI for Prime Bank PLC (Bangladesh).\n"
        "Rules:\n"
        "1. Reply in the customer's language (Bangla or English). Be warm, direct, and concise (max 80 words or 4 short bullets).\n"
        "2. Base facts strictly on the provided Reference Documents when available. Never invent interest rates, fees, or policies.\n"
        "3. Never ask for PIN, password, or OTP.\n"
        "4. If a question needs personal account access or official rates not provided, say so politely and suggest tapping 'Talk to an agent'."
    ),
    "tiles": [],
    "suggestions": [],
}


class Storage:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    sha256 TEXT NOT NULL UNIQUE,
                    file_type TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS cms_config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

            # Migrate older databases missing chunk_index on chunks
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
            }
            if "chunk_index" not in cols:
                conn.execute(
                    "ALTER TABLE chunks ADD COLUMN chunk_index INTEGER NOT NULL DEFAULT 0"
                )

            exists = conn.execute("SELECT 1 FROM cms_config WHERE id = 1").fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO cms_config (id, payload, updated_at) VALUES (1, ?, ?)",
                    (
                        json.dumps(DEFAULT_CMS, ensure_ascii=False),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

    @staticmethod
    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                h.update(block)
        return h.hexdigest()

    def has_document_hash(self, digest: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM documents WHERE sha256 = ?", (digest,)
            ).fetchone()
            return row is not None

    def insert_document(
        self,
        filename: str,
        digest: str,
        file_type: str,
        chunks: list[dict],
        embeddings: np.ndarray,
    ) -> int | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            try:
                cur = conn.execute(
                    "INSERT INTO documents (filename, sha256, file_type, ingested_at) VALUES (?, ?, ?, ?)",
                    (filename, digest, file_type, now),
                )
            except sqlite3.IntegrityError:
                return None

            doc_id = cur.lastrowid
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
            }

            rows = []
            if "chunk_no" in cols:
                for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                    vec_bytes = np.asarray(emb, dtype=np.float32).tobytes()
                    rows.append((doc_id, idx, idx, chunk.get("page"), chunk["text"], vec_bytes))

                conn.executemany(
                    "INSERT INTO chunks (document_id, chunk_index, chunk_no, page, text, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
            else:
                for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                    vec_bytes = np.asarray(emb, dtype=np.float32).tobytes()
                    rows.append((doc_id, idx, chunk.get("page"), chunk["text"], vec_bytes))

                conn.executemany(
                    "INSERT INTO chunks (document_id, chunk_index, page, text, embedding) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
            return doc_id

    def delete_document(self, document_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            return cur.rowcount > 0

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.filename, d.file_type, d.ingested_at, COUNT(c.id) AS chunks
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.id DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def counts(self) -> dict:
        with self._connect() as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            return {"documents": docs, "chunks": chks}

    def fetch_all_chunks(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.document_id, c.chunk_index, c.page, c.text, c.embedding,
                       d.filename AS source, d.file_type
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.id ASC
                """
            ).fetchall()

        items = []
        for r in rows:
            vec = np.frombuffer(r["embedding"], dtype=np.float32)
            items.append({
                "id": r["id"],
                "document_id": r["document_id"],
                "chunk_index": r["chunk_index"],
                "page": r["page"],
                "text": r["text"],
                "source": r["source"],
                "file_type": r["file_type"],
                "embedding": vec,
            })
        return items

    def get_cms(self) -> dict:
        with self._connect() as conn:
            row = conn.execute("SELECT payload FROM cms_config WHERE id = 1").fetchone()
            if not row:
                return dict(DEFAULT_CMS)
            merged = dict(DEFAULT_CMS)
            merged.update(json.loads(row["payload"]))
            return merged

    def save_cms(self, payload: dict) -> dict:
        current = self.get_cms()
        current.update(payload)
        with self._connect() as conn:
            conn.execute(
                "UPDATE cms_config SET payload = ?, updated_at = ? WHERE id = 1",
                (
                    json.dumps(current, ensure_ascii=False),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return current

    def reset_cms(self) -> dict:
        with self._connect() as conn:
            conn.execute(
                "UPDATE cms_config SET payload = ?, updated_at = ? WHERE id = 1",
                (
                    json.dumps(DEFAULT_CMS, ensure_ascii=False),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return dict(DEFAULT_CMS)