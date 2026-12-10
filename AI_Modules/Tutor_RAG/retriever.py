"""
Eduvance AI - Course-Specific Document Retriever
WBS 4.2 - Step 2: Course Chunk Retrieval & Source Anchoring

Provides isolated, deterministic, source-anchored retrieval over course documents:
- Strictly queries only chunks associated with Document.course_id == course_id.
- Employs BM25 ranking with phrase-matching bonuses and section-header awareness.
- Supports optional lesson-context prioritization.
- Extracts sentence-level matched excerpts for transparent citations.

Owner: Member 2 (Content and RAG Engineer)
"""

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from Database.models.all_models import ContentChunk, Document, Lesson, Module


# Common English stopwords to ignore during keyword scoring
STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "explain", "few", "for", "from",
    "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd",
    "he'll", "he's", "her", "here", "here's", "hers", "herself", "him", "himself", "his", "how",
    "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor",
    "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should",
    "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs",
    "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't",
    "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll",
    "you're", "you've", "your", "yours", "yourself", "yourselves", "tell", "describe", "give",
}


def tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric tokens from text."""
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized)


def stem_token(token: str) -> str:
    """Basic rule-based suffix normalization for English vocabulary."""
    if len(token) > 4:
        if token.endswith("sses"):
            return token[:-2]
        if token.endswith("ies"):
            return token[:-3] + "y"
        if token.endswith("ing"):
            base = token[:-3]
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
                return base[:-1]
            return base
        if token.endswith("ed"):
            base = token[:-2]
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
                return base[:-1]
            return base
        if token.endswith("s") and not token.endswith(("ss", "us", "is")):
            return token[:-1]
    return token


@dataclass
class RetrievedChunk:
    """Scored chunk candidate for grounding tutor responses."""
    chunk_id: UUID
    document_name: str
    page_number: int
    text_content: str
    section_header: Optional[str]
    matched_text_excerpt: str
    score: float
    confidence: float
    term_overlap_ratio: float
    semantic_score: float = 0.0


class CourseRetriever:
    """
    Retrieves and ranks content chunks within a specific course scope.
    Combines deterministic BM25 with SQLite vector semantic similarity when available,
    guaranteeing strict tenant and course boundary isolation.
    """

    MIN_SEMANTIC_THRESHOLD = 0.62

    def __init__(self, k1: float = 1.5, b: float = 0.75, llm_gateway=None, vector_store=None):
        self.k1 = k1
        self.b = b
        self.llm_gateway = llm_gateway
        self.vector_store = vector_store

    def retrieve_chunks(
        self,
        session: Session,
        course_id: UUID,
        query: str,
        lesson_id: Optional[UUID] = None,
        top_k: int = 3,
    ) -> List[RetrievedChunk]:
        """
        Executes isolated BM25 search over all chunks belonging to course_id.
        Optionally boosts chunks belonging to lesson_id.
        """
        course_id_str = str(course_id)

        # 1. Fetch chunks joined with documents strictly within course_id
        stmt = (
            select(ContentChunk, Document.filename)
            .join(Document, ContentChunk.document_id == Document.id)
            .where(Document.course_id == course_id_str)
        )
        rows = session.execute(stmt).all()
        if not rows:
            return []

        # 2. Check for lesson-specific chunk boost if lesson_id provided
        lesson_chunk_ids: Set[str] = set()
        if lesson_id:
            lesson_obj = session.scalar(
                select(Lesson).join(Module, Lesson.module_id == Module.id).where(
                    Lesson.id == str(lesson_id), Module.course_id == course_id_str
                )
            )
            if lesson_obj and lesson_obj.source_chunk_ids:
                lesson_chunk_ids = {str(cid) for cid in lesson_obj.source_chunk_ids}

        # 3. Parse query tokens and extract meaningful terms
        raw_query_tokens = tokenize(query)
        query_terms = [t for t in raw_query_tokens if t not in STOPWORDS]
        if not query_terms:
            return []

        query_stems = [stem_token(t) for t in query_terms]
        query_clean_str = " ".join(query_terms)

        total_docs = len(rows)
        doc_lengths: Dict[str, int] = {}
        doc_token_counts: Dict[str, Dict[str, int]] = {}
        doc_stems: Dict[str, Set[str]] = {}
        doc_meta: Dict[str, Tuple[ContentChunk, str]] = {}

        # 4. Inverted index and term statistics
        df: Dict[str, int] = {}

        for chunk, doc_filename in rows:
            cid = str(chunk.id)
            doc_meta[cid] = (chunk, doc_filename)

            text = chunk.text_content
            header = ""
            if chunk.metadata_json and isinstance(chunk.metadata_json, dict):
                header = chunk.metadata_json.get("section_header") or ""

            full_text = f"{header} {text}"
            tokens = tokenize(full_text)
            doc_lengths[cid] = len(tokens)

            tf_map: Dict[str, int] = {}
            stems_present: Set[str] = set()
            for token in tokens:
                s = stem_token(token)
                tf_map[s] = tf_map.get(s, 0) + 1
                stems_present.add(s)

            doc_token_counts[cid] = tf_map
            doc_stems[cid] = stems_present

            for s in stems_present:
                df[s] = df.get(s, 0) + 1

        avg_doc_len = sum(doc_lengths.values()) / max(total_docs, 1)

        # 5. Optional semantic similarity via course-isolated vector store
        semantic_scores: Dict[str, float] = {}
        try:
            from AI_Modules.Tutor_RAG.vector_store import CourseVectorStore
            store = self.vector_store or CourseVectorStore()
            meta = store.get_course_index_metadata(session, course_id_str)
            if meta is not None:
                emb_provider, emb_model, emb_dims = meta
                gateway = self.llm_gateway
                if gateway is None:
                    from Backend.services.llm_gateway import LLMGateway
                    gateway = LLMGateway()
                if gateway.is_embeddings_enabled(provider_chain=(emb_provider,)):
                    q_emb = gateway.generate_embeddings(
                        [query],
                        dimensions=emb_dims,
                        task_type="RETRIEVAL_QUERY",
                        model_override={emb_provider: emb_model},
                        provider_chain=(emb_provider,),
                    )
                    if q_emb.vectors and q_emb.provider == emb_provider and q_emb.model == emb_model:
                        semantic_scores = store.search_course(
                            session,
                            course_id_str,
                            q_emb.vectors[0],
                            embedding_provider=emb_provider,
                            embedding_model=emb_model,
                            dimensions=emb_dims,
                        )
        except Exception:
            semantic_scores = {}

        # 6. Score candidates using hybrid BM25 + semantic similarity with phrase/header bonuses
        scored_candidates: List[RetrievedChunk] = []

        for cid, (chunk, doc_filename) in doc_meta.items():
            tf_map = doc_token_counts[cid]
            doc_len = doc_lengths[cid]
            stems_present = doc_stems[cid]

            matched_stem_count = sum(1 for qs in query_stems if qs in stems_present)
            term_overlap = matched_stem_count / max(len(query_stems), 1)
            cos_sim = semantic_scores.get(cid, 0.0)

            # Skip candidate unless it has lexical overlap OR high semantic similarity
            if matched_stem_count == 0 and cos_sim < self.MIN_SEMANTIC_THRESHOLD:
                continue

            # BM25 core score
            bm25_score = 0.0
            for qs in query_stems:
                tf = tf_map.get(qs, 0)
                if tf == 0:
                    continue

                doc_freq = df.get(qs, 0)
                # Robertson-Spärck Jones IDF
                idf = math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(avg_doc_len, 1.0)))
                bm25_score += idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-6))

            # Phrase match bonus
            chunk_lower = chunk.text_content.casefold()
            if bm25_score > 0.0:
                if query_clean_str and query_clean_str in chunk_lower:
                    bm25_score *= 1.8
                elif len(query_terms) >= 2:
                    for i in range(len(query_terms) - 1):
                        bigram = f"{query_terms[i]} {query_terms[i+1]}"
                        if bigram in chunk_lower:
                            bm25_score *= 1.25
                            break

            # Section header bonus
            header_val = None
            if chunk.metadata_json and isinstance(chunk.metadata_json, dict):
                header_val = chunk.metadata_json.get("section_header")
                if header_val and bm25_score > 0.0:
                    header_lower = header_val.casefold()
                    if any(t in header_lower for t in query_terms):
                        bm25_score *= 1.3

            # Hybrid fusion preserving pure BM25 scale when semantic_scores is empty
            score = bm25_score + (4.5 * cos_sim if cos_sim >= 0.40 else 0.0)

            # Lesson context priority boost
            if cid in lesson_chunk_ids:
                score *= 1.25

            best_excerpt = self._extract_best_excerpt(chunk.text_content, query_terms)

            lexical_conf = (term_overlap * 0.55) + min(bm25_score / 12.0, 0.45) if matched_stem_count > 0 else 0.0
            semantic_conf = cos_sim * 0.90 if cos_sim >= self.MIN_SEMANTIC_THRESHOLD else 0.0
            confidence = min(1.0, max(0.0, max(lexical_conf, semantic_conf)))

            scored_candidates.append(
                RetrievedChunk(
                    chunk_id=UUID(chunk.id),
                    document_name=doc_filename,
                    page_number=chunk.page_number,
                    text_content=chunk.text_content,
                    section_header=header_val,
                    matched_text_excerpt=best_excerpt,
                    score=score,
                    confidence=confidence,
                    term_overlap_ratio=term_overlap,
                    semantic_score=cos_sim,
                )
            )

        # Sort descending by score
        scored_candidates.sort(key=lambda c: (c.score, c.term_overlap_ratio), reverse=True)
        return scored_candidates[:top_k]

    def _extract_best_excerpt(self, text: str, query_terms: List[str]) -> str:
        """
        Identifies and extracts the most relevant sentence or short excerpt
        from the chunk to use as a grounded citation.
        """
        # Split text into sentences
        raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) >= 15]

        if not sentences:
            # Fall back to first 200 characters if no clean sentences found
            return text.strip()[:200]

        best_sentence = sentences[0]
        max_matches = -1

        query_terms_lower = [t.casefold() for t in query_terms if len(t) > 2]
        if not query_terms_lower:
            query_terms_lower = [t.casefold() for t in query_terms]

        for s in sentences:
            s_lower = s.casefold()
            matches = sum(1 for term in query_terms_lower if term in s_lower)
            if matches > max_matches:
                max_matches = matches
                best_sentence = s

        # If sentence is excessively long, truncate gracefully with ellipsis
        if len(best_sentence) > 300:
            return best_sentence[:297].rstrip() + "..."
        return best_sentence

