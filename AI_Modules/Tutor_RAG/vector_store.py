"""SQLite vector index and cosine similarity retrieval for course-isolated chunk embeddings (Step 3C)."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple
from uuid import UUID

import numpy as np
from sqlalchemy import delete, select, text as sql_text
from sqlalchemy.orm import Session

from Database.models.all_models import ChunkEmbedding, ContentChunk

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768


def serialize_vector(vector: Sequence[float]) -> bytes:
    """Serialize float vector into normalized float32 binary payload compatible with sqlite-vec."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    try:
        import sqlite_vec
        return sqlite_vec.serialize_float32(arr.tolist())
    except Exception:
        return arr.tobytes()


def deserialize_vector(blob: bytes) -> np.ndarray:
    """Deserialize float32 vector bytes to a 1-D NumPy array."""
    return np.frombuffer(blob, dtype=np.float32)


class CourseVectorStore:
    """Stores and queries dense chunk embeddings with strict course-level isolation."""

    def __init__(self, dimensions: int = EMBEDDING_DIM):
        self.dimensions = dimensions

    def index_course_chunks(
        self,
        session: Session,
        course_id: UUID | str,
        chunks: Sequence[ContentChunk],
        llm_gateway: Optional[Any] = None,
        commit: bool = False,
    ) -> int:
        """Generate and persist vector embeddings for course chunks when embeddings are enabled."""
        chunk_list = list(chunks)
        if not chunk_list:
            return 0

        gateway = llm_gateway
        if gateway is None:
            from Backend.services.llm_gateway import LLMGateway
            gateway = LLMGateway()

        if not gateway.is_embeddings_enabled():
            return 0

        texts: List[str] = []
        for chunk in chunk_list:
            header = ""
            if getattr(chunk, "metadata_json", None) and isinstance(chunk.metadata_json, dict):
                header = chunk.metadata_json.get("section_header") or ""
            body = f"{header}\n{chunk.text_content}".strip() if header else chunk.text_content
            texts.append(body[:6000])

        try:
            emb_res = gateway.generate_embeddings(
                texts,
                dimensions=self.dimensions,
                task_type="RETRIEVAL_DOCUMENT",
            )
        except Exception as exc:
            logger.warning("Chunk embedding generation skipped cleanly: %s", exc)
            return 0

        if len(emb_res.vectors) != len(chunk_list):
            return 0

        str_course_id = str(course_id)
        target_ids = {str(ch.id) for ch in chunk_list}

        # Enforce a single coherent embedding model & vector space per course.
        mismatched = session.scalars(
            select(ChunkEmbedding).where(
                ChunkEmbedding.course_id == str_course_id,
                (
                    (ChunkEmbedding.embedding_provider != emb_res.provider)
                    | (ChunkEmbedding.embedding_model != emb_res.model)
                    | (ChunkEmbedding.dimensions != emb_res.dimensions)
                ),
            )
        ).all()
        extra_chunks: List[ContentChunk] = []
        if mismatched:
            logger.info(
                "Course %s switched embedding space to %s/%s (%dd); re-aligning %d existing chunks cleanly.",
                str_course_id, emb_res.provider, emb_res.model, emb_res.dimensions, len(mismatched),
            )
            extra_chunk_ids = [m.chunk_id for m in mismatched if m.chunk_id not in target_ids]
            if extra_chunk_ids:
                extra_chunks = session.scalars(
                    select(ContentChunk).where(ContentChunk.id.in_(extra_chunk_ids))
                ).all()
            session.execute(delete(ChunkEmbedding).where(ChunkEmbedding.course_id == str_course_id))
            for old_c in session.scalars(
                select(ContentChunk).where(ContentChunk.id.in_([m.chunk_id for m in mismatched]))
            ).all():
                old_c.embedding_id = None
            session.flush()

        if extra_chunks:
            extra_texts: List[str] = []
            for ch in extra_chunks:
                hdr = ""
                if getattr(ch, "metadata_json", None) and isinstance(ch.metadata_json, dict):
                    hdr = ch.metadata_json.get("section_header") or ""
                extra_texts.append((f"{hdr}\n{ch.text_content}".strip() if hdr else ch.text_content)[:6000])
            extra_res = gateway.generate_embeddings(
                extra_texts,
                dimensions=emb_res.dimensions,
                task_type="RETRIEVAL_DOCUMENT",
                model_override={emb_res.provider: emb_res.model},
                provider_chain=(emb_res.provider,),
            )
            if len(extra_res.vectors) == len(extra_chunks):
                chunk_list = chunk_list + extra_chunks
                emb_vectors = list(emb_res.vectors) + list(extra_res.vectors)
            else:
                emb_vectors = list(emb_res.vectors)
        else:
            emb_vectors = list(emb_res.vectors)

        chunk_ids = [str(ch.id) for ch in chunk_list]
        session.execute(delete(ChunkEmbedding).where(ChunkEmbedding.chunk_id.in_(chunk_ids)))
        session.flush()

        for chunk, vec in zip(chunk_list, emb_vectors):
            row = ChunkEmbedding(
                chunk_id=str(chunk.id),
                course_id=str_course_id,
                document_id=str(chunk.document_id),
                page_number=int(chunk.page_number),
                embedding_provider=emb_res.provider,
                embedding_model=emb_res.model,
                dimensions=emb_res.dimensions,
                vector_blob=serialize_vector(vec),
            )
            session.add(row)
            session.flush()
            chunk.embedding_id = row.id

        if commit:
            session.commit()
        else:
            session.flush()
        return len(chunk_list)

    def get_course_index_metadata(
        self,
        session: Session,
        course_id: UUID | str,
    ) -> Optional[Tuple[str, str, int]]:
        """Return `(embedding_provider, embedding_model, dimensions)` only when uniform across the course."""
        distinct_spaces = session.execute(
            select(
                ChunkEmbedding.embedding_provider,
                ChunkEmbedding.embedding_model,
                ChunkEmbedding.dimensions,
            )
            .where(ChunkEmbedding.course_id == str(course_id))
            .distinct()
        ).all()
        if not distinct_spaces:
            return None
        if len(distinct_spaces) > 1:
            logger.warning(
                "Mixed embedding models detected in course %s (%s); disabling vector search until re-indexed.",
                course_id, distinct_spaces,
            )
            return None
        provider, model, dims = distinct_spaces[0]
        return (str(provider), str(model), int(dims))

    def search_course(
        self,
        session: Session,
        course_id: UUID | str,
        query_vector: Sequence[float],
        *,
        embedding_provider: Optional[str] = None,
        embedding_model: Optional[str] = None,
        dimensions: Optional[int] = None,
    ) -> Dict[str, float]:
        """Compute clamped [0, 1] cosine similarity within one course and consistent model space."""
        str_course_id = str(course_id)
        if embedding_provider is None or embedding_model is None or dimensions is None:
            meta = self.get_course_index_metadata(session, str_course_id)
            if meta is None:
                return {}
            embedding_provider, embedding_model, dimensions = meta
        q_blob = serialize_vector(query_vector)
        q_arr = deserialize_vector(q_blob)
        if len(q_arr) != dimensions:
            return {}

        # Prefer native sqlite-vec cosine distance in SQL when loaded on this SQLite connection.
        try:
            bind = session.get_bind()
            dialect = getattr(getattr(bind, "dialect", None), "name", "")
            if dialect == "sqlite":
                rows = session.execute(
                    sql_text(
                        "SELECT chunk_id, (1.0 - vec_distance_cosine(vector_blob, :q)) AS sim "
                        "FROM chunk_embeddings "
                        "WHERE course_id = :cid AND embedding_provider = :prov "
                        "AND embedding_model = :mod AND dimensions = :dims"
                    ),
                    {
                        "q": q_blob,
                        "cid": str_course_id,
                        "prov": embedding_provider,
                        "mod": embedding_model,
                        "dims": dimensions,
                    },
                ).all()
                return {str(cid): max(0.0, min(1.0, float(sim))) for cid, sim in rows if sim is not None}
        except Exception:
            pass

        # Portable NumPy fallback (e.g., raw test engines without sqlite-vec extension loaded)
        rows = session.execute(
            select(ChunkEmbedding.chunk_id, ChunkEmbedding.vector_blob)
            .where(
                ChunkEmbedding.course_id == str_course_id,
                ChunkEmbedding.embedding_provider == embedding_provider,
                ChunkEmbedding.embedding_model == embedding_model,
                ChunkEmbedding.dimensions == dimensions,
            )
        ).all()
        if not rows:
            return {}

        q_norm = float(np.linalg.norm(q_arr))
        if q_norm <= 1e-12:
            return {}

        scores: Dict[str, float] = {}
        for chunk_id, blob in rows:
            vec = deserialize_vector(blob)
            if vec.shape != q_arr.shape:
                continue
            v_norm = float(np.linalg.norm(vec))
            if v_norm <= 1e-12:
                continue
            cos = float(np.dot(vec, q_arr) / (v_norm * q_norm))
            scores[str(chunk_id)] = max(0.0, min(1.0, cos))
        return scores
