"""
Eduvance AI - Domain Concept Extraction & Graph Linking Service
WBS 3.2 - Step 4 / Update Plan Task P1.3: LLM-Upgraded Concept Extractor

Extracts pedagogical concepts from source chunks using LLMGateway (chunk-batched
concept & prerequisite DAG extraction) with a domain-neutral regex fallback when
LLM mode is disabled or offline.

Owner: Member 2 (Content and RAG Engineer)
"""

import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional, Set
from uuid import UUID

from pydantic import BaseModel, Field

from Backend.services.llm_gateway import LLMGateway, LLMGatewayError

from .schemas import DifficultyLevel, ExtractedChunk, ExtractedConcept

logger = logging.getLogger(__name__)

# Domain-neutral keywords indicating pedagogical difficulty grading
BEGINNER_KEYWORDS = {
    "overview",
    "introduction",
    "basics",
    "fundamentals",
    "core",
    "concept",
    "definition",
    "foundation",
    "principles",
    "getting started",
}
ADVANCED_KEYWORDS = {
    "advanced",
    "optimization",
    "architecture",
    "metrics",
    "adaptive",
    "synthesis",
    "evaluation",
    "scalability",
    "integration",
    "distributed",
    "continuous",
    "governance",
    "audit",
}

# Stopwords to filter out non-concept noun phrases
COMMON_STOPWORDS = {
    "the", "a", "an", "this", "that", "these", "those", "such", "all", "each", "every",
    "some", "any", "other", "many", "more", "most", "several", "figure", "table", "section",
    "chapter", "page", "note", "example", "document", "framework", "organization", "system",
}


class _LLMConceptItem(BaseModel):
    name: str = Field(..., min_length=2, max_length=80)
    description: str = Field(..., min_length=10)
    difficulty: DifficultyLevel = Field(default=DifficultyLevel.BEGINNER)
    prerequisite_names: List[str] = Field(default_factory=list)
    source_chunk_ids: List[str] = Field(..., min_length=1)


class _LLMConceptBatchResponse(BaseModel):
    concepts: List[_LLMConceptItem] = Field(..., min_length=1)


class ConceptExtractor:
    """Extracts, categorizes, and links domain concepts from document chunks."""

    def __init__(
        self,
        min_concepts: int = 2,
        max_concepts: int = 15,
        llm_gateway: Optional[LLMGateway] = None,
        batch_size: int = 6,
    ):
        self.min_concepts = min_concepts
        self.max_concepts = max_concepts
        self.llm_gateway = llm_gateway if llm_gateway is not None else LLMGateway()
        self.batch_size = max(1, batch_size)

    def extract_concepts(self, chunks: List[ExtractedChunk]) -> List[ExtractedConcept]:
        """
        Analyzes chunks to discover domain concepts, infer difficulty,
        construct an acyclic prerequisite DAG, and map source chunk IDs.

        Uses LLMGateway (long_context profile) in chunk batches when enabled,
        seamlessly falling back to the domain-neutral regex extractor on offline
        runs or provider exhaustion.
        """
        if not chunks:
            return []

        if self.llm_gateway is not None and self.llm_gateway.is_enabled("long_context"):
            try:
                llm_concepts = self._extract_concepts_via_llm(chunks)
                if llm_concepts:
                    return self._complete_source_coverage(chunks, llm_concepts)
            except (LLMGatewayError, ValueError) as exc:
                logger.warning("LLM concept extraction failed; falling back to domain-neutral heuristics: %s", exc)

        return self._complete_source_coverage(chunks, self._extract_concepts_fallback(chunks))

    @staticmethod
    def _complete_source_coverage(chunks, concepts):
        """Retain source topics missed by model/regex extraction without invented links.

        max_concepts is a synthesis target, not permission to discard later pages.
        Supplemental topics quote their own source and still pass outline review.
        """
        covered = {cid for concept in concepts for cid in concept.source_chunk_ids}
        result = list(concepts)
        for chunk in chunks:
            if chunk.chunk_id in covered:
                continue
            text = chunk.text_content.strip()
            if not text:
                continue
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            title = chunk.section_header or max(lines, key=len)
            title = " ".join(title.split()[:12])[:160]
            result.append(ExtractedConcept(
                name=title, description=text[:1200] if len(text) >= 10 else f"Source text: {text}",
                difficulty=DifficultyLevel.BEGINNER, prerequisite_names=[], source_chunk_ids=[chunk.chunk_id],
            ))
        return result

    def _extract_concepts_via_llm(self, chunks: List[ExtractedChunk]) -> List[ExtractedConcept]:
        """Executes chunk-batched structured concept and prerequisite extraction via LLMGateway."""
        valid_chunk_map: Dict[str, ExtractedChunk] = {str(c.chunk_id): c for c in chunks}
        merged_by_key: Dict[str, Dict] = {}

        system_prompt = (
            "You are an expert Curriculum Analyst for Eduvance AI. "
            "Extract the key domain concepts, pedagogical difficulty (BEGINNER, INTERMEDIATE, ADVANCED), "
            "direct prerequisite relationships, and supporting source_chunk_ids strictly from the provided chunks. "
            "Only include prerequisite links supported by conceptual dependencies in the material, and never introduce cycles."
        )

        for start_idx in range(0, len(chunks), self.batch_size):
            batch = chunks[start_idx : start_idx + self.batch_size]
            existing_names = [entry["name"] for entry in merged_by_key.values()]

            chunk_payload = [
                {
                    "chunk_id": str(c.chunk_id),
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "section_header": c.section_header,
                    "text_content": c.text_content,
                }
                for c in batch
            ]

            user_prompt = (
                f"Previously discovered concepts: {existing_names}\n"
                f"Target up to {self.max_concepts} total course concepts.\n"
                f"Extract concepts grounded strictly in these chunks (cite exact chunk_id UUIDs):\n"
                f"{chunk_payload}"
            )

            batch_result = self.llm_gateway.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema=_LLMConceptBatchResponse,
                profile="long_context",
            )

            batch_chunk_ids = [c.chunk_id for c in batch]
            for item in batch_result.concepts:
                clean_name = self._clean_concept_name(item.name)
                if not self._is_valid_concept_name(clean_name):
                    continue

                grounded_chunk_ids: List[UUID] = []
                for raw_cid in item.source_chunk_ids:
                    if raw_cid in valid_chunk_map:
                        uid = valid_chunk_map[raw_cid].chunk_id
                        if uid not in grounded_chunk_ids:
                            grounded_chunk_ids.append(uid)

                # If LLM returned invalid UUIDs, bind to matching batch chunks deterministically
                if not grounded_chunk_ids:
                    lower_name = clean_name.lower()
                    matched = [
                        c.chunk_id for c in batch if lower_name in c.text_content.lower()
                    ]
                    grounded_chunk_ids = matched or [batch_chunk_ids[0]]

                key = clean_name.casefold()
                if key not in merged_by_key:
                    merged_by_key[key] = {
                        "name": clean_name,
                        "description": item.description.strip(),
                        "difficulty": item.difficulty,
                        "prerequisite_names": list(item.prerequisite_names),
                        "source_chunk_ids": grounded_chunk_ids,
                    }
                else:
                    existing = merged_by_key[key]
                    if len(item.description.strip()) > len(existing["description"]):
                        existing["description"] = item.description.strip()
                    for cid in grounded_chunk_ids:
                        if cid not in existing["source_chunk_ids"]:
                            existing["source_chunk_ids"].append(cid)
                    for prereq in item.prerequisite_names:
                        if prereq not in existing["prerequisite_names"]:
                            existing["prerequisite_names"].append(prereq)

        if not merged_by_key:
            return []

        selected_items = list(merged_by_key.values())[: self.max_concepts]
        canonical_by_key = {item["name"].casefold(): item["name"] for item in selected_items}

        # Normalize prerequisites to known concept names and enforce acyclic DAG
        dag_edges: Dict[str, List[str]] = {}
        for item in selected_items:
            cname = item["name"]
            valid_prereqs: List[str] = []
            for raw_prereq in item["prerequisite_names"]:
                prereq_canon = canonical_by_key.get(raw_prereq.strip().casefold())
                if prereq_canon and prereq_canon != cname and prereq_canon not in valid_prereqs:
                    if not self._creates_cycle(dag_edges, cname, prereq_canon):
                        valid_prereqs.append(prereq_canon)
            dag_edges[cname] = valid_prereqs

        concepts_list: List[ExtractedConcept] = []
        for item in selected_items:
            cname = item["name"]
            concepts_list.append(
                ExtractedConcept(
                    name=cname,
                    description=item["description"],
                    difficulty=item["difficulty"],
                    prerequisite_names=dag_edges.get(cname, []),
                    source_chunk_ids=item["source_chunk_ids"],
                )
            )
        return concepts_list

    @staticmethod
    def _creates_cycle(adj: Dict[str, List[str]], node: str, target_prereq: str) -> bool:
        """Returns True if adding edge node -> target_prereq creates a directed cycle."""
        visited: Set[str] = set()
        stack = [target_prereq]
        while stack:
            curr = stack.pop()
            if curr == node:
                return True
            if curr not in visited:
                visited.add(curr)
                stack.extend(adj.get(curr, []))
        return False

    def _extract_concepts_fallback(self, chunks: List[ExtractedChunk]) -> List[ExtractedConcept]:
        """
        Domain-neutral regex and statistical keyphrase extraction fallback
        when LLMGateway is disabled or unavailable.
        """
        candidates: Dict[str, Dict] = defaultdict(lambda: {
            "descriptions": [],
            "source_chunk_ids": set(),
            "first_chunk_index": float("inf"),
            "occurrences": 0,
        })

        for chunk in chunks:
            self._scan_chunk_for_concepts(chunk, candidates)

        if len(candidates) < self.min_concepts:
            self._fallback_extract_keyphrases(chunks, candidates)

        sorted_candidates = sorted(
            candidates.items(),
            key=lambda item: (item[1]["first_chunk_index"], -item[1]["occurrences"]),
        )[: self.max_concepts]

        total_chunks = max(1, len(chunks))
        concepts_list: List[ExtractedConcept] = []

        for name, data in sorted_candidates:
            description = self._synthesize_description(name, data["descriptions"])
            if len(description) < 10:
                description = f"Core domain concept concerning {name} and its foundational principles."

            rel_pos = data["first_chunk_index"] / total_chunks
            difficulty = self._estimate_difficulty(name, description, rel_pos)

            prerequisites: List[str] = []
            # Only explicit source statements establish dependencies. Position
            # and difficulty alone are not evidence of a prerequisite.
            for other_name, _ in sorted_candidates:
                if other_name.casefold() == name.casefold():
                    continue
                dependent = re.escape(name)
                prerequisite = re.escape(other_name)
                patterns = [
                    rf"\b{dependent}\s+(?:requires|depends on|builds on)\s+(?:an? understanding of\s+)?{prerequisite}\b",
                    rf"\b{prerequisite}\s+is a prerequisite (?:for|to)\s+{dependent}\b",
                ]
                if any(
                    re.search(pattern, chunk.text_content, re.I)
                    for pattern in patterns
                    for chunk in chunks
                ):
                    prerequisites.append(other_name)

            concept = ExtractedConcept(
                name=name,
                description=description,
                difficulty=difficulty,
                prerequisite_names=prerequisites,
                source_chunk_ids=list(data["source_chunk_ids"]),
            )
            concepts_list.append(concept)

        return concepts_list

    def _scan_chunk_for_concepts(self, chunk: ExtractedChunk, candidates: Dict[str, Dict]):
        """Scans a single chunk for headings and domain-neutral definitional patterns."""
        text = chunk.text_content

        # A. Section Header inspection
        if chunk.section_header:
            clean_hdr = self._clean_concept_name(chunk.section_header)
            if self._is_valid_concept_name(clean_hdr):
                candidates[clean_hdr]["source_chunk_ids"].add(chunk.chunk_id)
                candidates[clean_hdr]["first_chunk_index"] = min(
                    candidates[clean_hdr]["first_chunk_index"], chunk.chunk_index
                )
                candidates[clean_hdr]["occurrences"] += 1
                first_sent = text.split(".")[0].strip()
                if len(first_sent) > 15:
                    candidates[clean_hdr]["descriptions"].append(first_sent + ".")

        # B. Domain-neutral definitional sentence patterns (e.g. 'X is defined as Y', 'X refers to Y')
        def_pattern = (
            r"(?:(?:The\s+term|A|An)?\s*([A-Z][a-zA-Z0-9\s\-]{2,35}))\s+"
            r"(is defined as|refers to|consists of|is the process of|involves|represents|describes)\s+([^.\n]+)"
        )
        for match in re.finditer(def_pattern, text):
            raw_term = match.group(1).strip()
            connector = match.group(2).strip()
            rest = match.group(3).strip()
            clean_term = self._clean_concept_name(raw_term)

            if self._is_valid_concept_name(clean_term):
                desc = f"{clean_term} {connector} {rest}."
                candidates[clean_term]["source_chunk_ids"].add(chunk.chunk_id)
                candidates[clean_term]["descriptions"].append(desc)
                candidates[clean_term]["first_chunk_index"] = min(
                    candidates[clean_term]["first_chunk_index"], chunk.chunk_index
                )
                candidates[clean_term]["occurrences"] += 2

        # C. Domain-neutral colon-introduced term definitions (e.g., 'Backpropagation: an algorithm for...')
        colon_pattern = r"(?:^|\n)\s*([A-Z][a-zA-Z0-9\s\-]{2,35}):\s+([A-Za-z][^.\n]{12,})"
        for match in re.finditer(colon_pattern, text):
            raw_term = match.group(1).strip()
            rest = match.group(2).strip()
            clean_term = self._clean_concept_name(raw_term)
            if self._is_valid_concept_name(clean_term):
                desc = f"{clean_term}: {rest}."
                candidates[clean_term]["source_chunk_ids"].add(chunk.chunk_id)
                candidates[clean_term]["descriptions"].append(desc)
                candidates[clean_term]["first_chunk_index"] = min(
                    candidates[clean_term]["first_chunk_index"], chunk.chunk_index
                )
                candidates[clean_term]["occurrences"] += 1

    def _fallback_extract_keyphrases(self, chunks: List[ExtractedChunk], candidates: Dict[str, Dict]):
        """Extracts prominent capitalized noun phrases if formal definitions are scarce."""
        phrase_pattern = r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b"
        for chunk in chunks:
            for match in re.finditer(phrase_pattern, chunk.text_content):
                phrase = match.group(1).strip()
                clean = self._clean_concept_name(phrase)
                if self._is_valid_concept_name(clean):
                    candidates[clean]["source_chunk_ids"].add(chunk.chunk_id)
                    candidates[clean]["first_chunk_index"] = min(
                        candidates[clean]["first_chunk_index"], chunk.chunk_index
                    )
                    candidates[clean]["occurrences"] += 1
                    sent = self._extract_surrounding_sentence(chunk.text_content, match.start())
                    if sent:
                        candidates[clean]["descriptions"].append(sent)

    @staticmethod
    def _clean_concept_name(name: str) -> str:
        """Strips leading numbers, bullets, or labels like 'Section 1.1'."""
        cleaned = re.sub(r"^(?:Section|Chapter|Part|Module|Unit)?\s*[0-9]+(?:\.[0-9]+)*[:.\s-]*", "", name, flags=re.IGNORECASE)
        cleaned = re.sub(r"^(?:Topic|Concept|Function|Category|Tier)[:\s-]*", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    @staticmethod
    def _is_valid_concept_name(name: str) -> bool:
        """Filters out stopwords, very short strings, or purely numerical strings."""
        if not name or len(name) < 3 or len(name) > 60:
            return False
        words = name.lower().split()
        if len(words) == 1 and words[0] in COMMON_STOPWORDS:
            return False
        if all(w in COMMON_STOPWORDS for w in words):
            return False
        if name.isdigit():
            return False
        return True

    @staticmethod
    def _synthesize_description(name: str, descriptions: List[str]) -> str:
        """Combines and cleans collected descriptions into a domain-neutral concise definition."""
        if not descriptions:
            return f"Key domain concept covering {name} and its foundational principles."
        best = max(descriptions, key=len).strip()
        if not best.endswith("."):
            best += "."
        return best

    @staticmethod
    def _estimate_difficulty(name: str, description: str, relative_pos: float) -> DifficultyLevel:
        """Determines pedagogical difficulty level based on vocabulary and curriculum placement."""
        combined_text = f"{name} {description}".lower()

        if any(kw in combined_text for kw in ADVANCED_KEYWORDS) or relative_pos > 0.75:
            return DifficultyLevel.ADVANCED
        if any(kw in combined_text for kw in BEGINNER_KEYWORDS) or relative_pos < 0.35:
            return DifficultyLevel.BEGINNER
        return DifficultyLevel.INTERMEDIATE

    @staticmethod
    def _extract_surrounding_sentence(text: str, match_pos: int) -> str:
        """Extracts the sentence containing the matched term."""
        start = text.rfind(".", 0, match_pos)
        start = 0 if start == -1 else start + 1
        end = text.find(".", match_pos)
        end = len(text) if end == -1 else end + 1
        sent = text[start:end].strip()
        return sent if len(sent) > 20 else ""
