"""
Isolated English source-document fixtures and golden evaluation datasets for T02+.

All fixtures are generated deterministically in-memory using pure Python, Pillow,
and pypdf so baseline evaluations never mutate Database/eduvance.db or depend on
external network calls.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Sequence, Tuple
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter


# ---------------------------------------------------------------------------
# Deterministic Native, Scanned, Mixed, Corrupt, and Encrypted PDF Builders
# ---------------------------------------------------------------------------

def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_native_pdf(pages: Sequence[Sequence[str]]) -> bytes:
    """
    Build a multi-page native digital PDF where each page is a list of text lines.
    Produces clean, multi-line UTF-8/ASCII English streams extractable by pypdf.
    """
    numbered_objs: List[Tuple[int, str]] = [
        (1, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"),
        (3, "3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"),
    ]
    font_id = 3

    page_ids: List[int] = []
    next_id = 4

    for lines in pages:
        p_id = next_id
        c_id = next_id + 1
        page_ids.append(p_id)
        next_id += 2

        stream_lines = ["BT", "/F1 11 Tf", "54 740 Td", "16 TL"]
        first = True
        for line in lines:
            escaped = _escape_pdf_text(line)
            if first:
                stream_lines.append(f"({escaped}) Tj")
                first = False
            else:
                stream_lines.append(f"T* ({escaped}) Tj")
        stream_lines.append("ET")
        stream_data = "\n".join(stream_lines)
        s_bytes = stream_data.encode("latin1")

        numbered_objs.append(
            (
                p_id,
                f"{p_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {c_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>\nendobj\n",
            )
        )
        numbered_objs.append(
            (
                c_id,
                f"{c_id} 0 obj\n<< /Length {len(s_bytes)} >>\nstream\n{stream_data}\nendstream\nendobj\n",
            )
        )

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    numbered_objs.append(
        (2, f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>\nendobj\n")
    )
    numbered_objs.sort(key=lambda pair: pair[0])

    body = "%PDF-1.4\n"
    offsets = [0]
    for _, obj in numbered_objs:
        offsets.append(len(body.encode("latin1")))
        body += obj

    xref_offset = len(body.encode("latin1"))
    body += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n"
    for off in offsets[1:]:
        body += f"{off:010d} 00000 n \n"
    body += f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    return body.encode("latin1")


def _load_ocr_font(size: int = 24) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_scanned_pdf(pages: Sequence[Sequence[str]], dpi: int = 150) -> bytes:
    """
    Render printed English lines onto high-contrast white raster images saved as an
    image-only PDF (zero native text layer) for OCR validation and CER baselines.
    """
    if not pages:
        raise ValueError("Scanned PDF fixture requires at least one page.")

    width = int(8.27 * dpi)
    height = int(11.69 * dpi)
    font = _load_ocr_font(size=24)
    images: List[Image.Image] = []

    for lines in pages:
        img = Image.new("RGB", (width, height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        y = 90
        for line in lines:
            draw.text((75, y), line, fill=(15, 15, 15), font=font)
            y += 42
        images.append(img)

    buf = io.BytesIO()
    images[0].save(
        buf,
        format="PDF",
        resolution=float(dpi),
        save_all=True,
        append_images=images[1:],
    )
    return buf.getvalue()


def make_mixed_pdf(native_lines: Sequence[str], scanned_lines: Sequence[str]) -> bytes:
    """Create a 2-page mixed PDF: page 1 is native text and page 2 is scanned image-only."""
    native_reader = PdfReader(io.BytesIO(make_native_pdf([native_lines])))
    scanned_reader = PdfReader(io.BytesIO(make_scanned_pdf([scanned_lines])))
    writer = PdfWriter()
    writer.add_page(native_reader.pages[0])
    writer.add_page(scanned_reader.pages[0])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_encrypted_pdf(lines: Sequence[str], password: str = "secret123") -> bytes:
    """Create a password-encrypted English PDF for failure-path validation."""
    reader = PdfReader(io.BytesIO(make_native_pdf([lines])))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_two_column_scanned_pdf(
    left_lines: Sequence[str],
    right_lines: Sequence[str],
    dpi: int = 150,
) -> bytes:
    """Render a two-column printed English page for OCR reading-order verification."""
    width = int(8.27 * dpi)
    height = int(11.69 * dpi)
    font = _load_ocr_font(size=22)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    y_left = 100
    for line in left_lines:
        draw.text((60, y_left), line, fill=(15, 15, 15), font=font)
        y_left += 44

    y_right = 100
    right_x = width // 2 + 30
    for line in right_lines:
        draw.text((right_x, y_right), line, fill=(15, 15, 15), font=font)
        y_right += 44

    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=float(dpi))
    return buf.getvalue()


def make_table_scanned_pdf(rows: Sequence[Sequence[str]], dpi: int = 150) -> bytes:
    """Render a bordered 3-column printed English table page for OCR table benchmarking."""
    width = int(8.27 * dpi)
    height = int(11.69 * dpi)
    font = _load_ocr_font(size=22)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    x_edges = [60, 380, 760, width - 60]
    row_height = 56
    top_y = 100
    for r_idx, row in enumerate(rows):
        y0 = top_y + r_idx * row_height
        y1 = y0 + row_height
        for c_idx in range(3):
            x0, x1 = x_edges[c_idx], x_edges[c_idx + 1]
            draw.rectangle([x0, y0, x1, y1], outline=(40, 40, 40), width=2)
            cell_text = row[c_idx] if c_idx < len(row) else ""
            draw.text((x0 + 12, y0 + 14), cell_text, fill=(15, 15, 15), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=float(dpi))
    return buf.getvalue()


def make_blank_scanned_pdf(dpi: int = 150) -> bytes:
    """Render a completely blank scanned PDF page to test zero-hallucination handling."""
    width = int(8.27 * dpi)
    height = int(11.69 * dpi)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=float(dpi))
    return buf.getvalue()


DOC_TWO_COLUMN_LEFT: List[str] = [
    "Column A: Raft Election Safety",
    "Each server votes once per term.",
    "Majority overlap prevents split brain.",
]

DOC_TWO_COLUMN_RIGHT: List[str] = [
    "Column B: Log Compaction Snapshots",
    "Committed prefix moves into snapshot.",
    "InstallSnapshot syncs lagging peers.",
]

DOC_TABLE_ROWS: List[List[str]] = [
    ["Protocol", "Quorum Rule", "Failure Tolerance"],
    ["Raft", "Majority N/2 + 1", "Crash faults"],
    ["PBFT", "Quorum 2f + 1", "Byzantine faults"],
    ["Dynamo", "Read + Write > N", "Eventual sibling merge"],
]


CORRUPT_PDF_BYTES: bytes = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Truncated"


# ---------------------------------------------------------------------------
# Golden English Source Documents (Distributed Consensus & Fault-Tolerant Storage)
# ---------------------------------------------------------------------------

DOC_CONSENSUS_PAGES: List[List[str]] = [
    [
        "1. Distributed Consensus and State Machine Replication",
        "State machine replication requires deterministic servers to apply identical log commands in strict sequence.",
        "Every replica begins from an agreed genesis snapshot and transitions deterministically across committed entries.",
        "Consensus protocols preserve linearizability under crash faults provided a strict majority quorum survives.",
    ],
    [
        "2. Raft Leader Election and Randomized Timers",
        "Raft decomposes consensus into leader election, log replication, and safety invariants across discrete terms.",
        "A follower becomes a candidate when its randomized election timeout expires between 150 and 300 milliseconds.",
        "Randomized timeouts rapidly break split votes so only one candidate wins majority votes within a term.",
    ],
    [
        "3. Quorum Intersection and Split-Brain Prevention",
        "In a cluster of N servers, any two majorities of floor(N/2)+1 replicas must share at least one overlapping voter.",
        "Because every server grants at most one vote per election term, overlapping quorums prevent dual leaders.",
        "During network partitions, the minority partition cannot commit entries even if its old leader remains alive.",
    ],
    [
        "4. Log Replication and AppendEntries Heartbeats",
        "Clients send write requests strictly to the elected leader, which appends uncommitted commands locally first.",
        "The leader broadcasts AppendEntries RPCs containing prevLogIndex and prevLogTerm to verify prefix continuity.",
        "An entry becomes committed only after replication reaches a majority and belongs to the leader's current term.",
    ],
    [
        "5. Log Compaction via Copy-on-Write Snapshots",
        "Long-running clusters cannot store unbounded write-ahead logs without exhausting persistent disk storage.",
        "Each replica independently captures a compacted point-in-time state snapshot covering applied log prefixes.",
        "Slow followers falling behind the leader log tail synchronize rapidly using InstallSnapshot chunk transfers.",
    ],
    [
        "6. Linearizable Reads and ReadIndex Leases",
        "Serving strongly consistent reads safely prevents stale responses from partitioned deposed leaders.",
        "With ReadIndex optimization, the leader records commitIndex and verifies leadership via a heartbeat round.",
        "Once appliedIndex catches up to readIndex, local state reads return strictly linearizable results cleanly.",
    ],
]

DOC_STORAGE_PAGES: List[List[str]] = [
    [
        "7. Consistent Hashing and Virtual Ring Nodes",
        "Distributed key-value clusters assign shards across a 128-bit hash ring using consistent hashing placement.",
        "Virtual nodes distribute keys evenly across heterogeneous hardware and minimize key movement during scaling.",
        "Adding or removing a physical host remaps only 1/K fraction of total keys to adjacent successor replicas.",
    ],
    [
        "8. Quorum Intersection in Replicated Storage",
        "Fault-tolerant storage systems balance read quorum R and write quorum W against N total data replicas.",
        "Strong read-after-write consistency holds whenever the inequality R + W > N guarantees quorum overlap.",
        "Quorum intersection in storage mirrors majority voting in consensus to rule out stale sibling reads.",
    ],
    [
        "9. Vector Clocks and Causal Write Conflicts",
        "Dynamo-style multi-leader stores track partial causal ordering among concurrent mutations using vector clocks.",
        "When two writers update the same key concurrently without ancestry, conflicting siblings are preserved.",
        "Clients resolve diverged sibling values at read time using semantic merge rules instead of last-write-wins.",
    ],
    [
        "Appendix A: Errata.",
    ],
]

DOC_SCANNED_PAGES: List[List[str]] = [
    [
        "Lecture Scan 1: Two-Phase Commit Coordinator",
        "The transaction coordinator sends prepare messages to every shard participant.",
        "Each participant writes an undo-redo log record to stable storage before voting yes.",
        "If all cohorts vote yes, the coordinator persists commit and releases locks.",
    ],
    [
        "Lecture Scan 2: Blocking Failures Under Coordinator Crash",
        "Two-Phase Commit blocks participants holding exclusive locks if the coordinator crashes.",
        "Wait-free termination is impossible without an external consensus quorum.",
        "Three-Phase Commit reduces blocking only under synchronous network timeouts.",
    ],
]

DOC_MIXED_NATIVE_PAGE: List[str] = [
    "Mixed Lecture Page 1: CAP Theorem Fundamentals",
    "Eric Brewer's CAP theorem states a networked store chooses Consistency or Availability during a partition.",
    "Network partitions are inevitable in wide-area topologies, making CP vs AP the operational trade-off.",
]

DOC_MIXED_SCANNED_PAGE: List[str] = [
    "Mixed Lecture Page 2: PACELC Extends CAP Under Normal Operation",
    "PACELC specifies that during normal unpartitioned operation systems trade Latency against Consistency.",
    "Systems such as Dynamo favor PA/EL whereas Spanner enforces PC/EC guarantees.",
]

DOC_12_TOPIC_SYLLABUS_PAGES: List[List[str]] = [
    [
        f"Topic {idx}: {title}",
        f"{title} establishes specific architectural guarantees, failure models, and invariants for engineering.",
        f"System designers evaluate {title} alongside throughput budgets, tail latency limits, and disk recovery.",
    ]
    for idx, title in enumerate(
        [
            "Consensus Protocols",
            "Randomized Election Timers",
            "Quorum Intersection",
            "AppendEntries Heartbeats",
            "Copy-on-Write Snapshots",
            "ReadIndex Linearizable Reads",
            "Consistent Hashing Rings",
            "Vector Clock Ordering",
            "Two-Phase Commit",
            "CAP Partition Tradeoffs",
            "PACELC Latency Guarantees",
            "Write-Ahead Log Durability",
        ],
        start=1,
    )
]


# ---------------------------------------------------------------------------
# Golden English Question Benchmarks (30 Questions = 10 Lexical + 10 Paraphrase + 10 Out-of-Scope)
# ---------------------------------------------------------------------------

GOLDEN_LEXICAL_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "LEX-01",
        "query": "What randomized timeout interval does Raft use for follower leader election?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [2],
        "expected_keywords": ["150", "300", "timeout", "election"],
    },
    {
        "id": "LEX-02",
        "query": "How does quorum intersection of floor(N/2)+1 replicas prevent dual leaders?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [3],
        "expected_keywords": ["overlapping", "majority", "vote"],
    },
    {
        "id": "LEX-03",
        "query": "What fields does AppendEntries RPC use to verify log prefix continuity?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [4],
        "expected_keywords": ["prevlogindex", "prevlogterm", "appendentries"],
    },
    {
        "id": "LEX-04",
        "query": "How do slow followers synchronize using InstallSnapshot compaction?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [5],
        "expected_keywords": ["snapshot", "installsnapshot", "compacted"],
    },
    {
        "id": "LEX-05",
        "query": "How does ReadIndex guarantee linearizable local state reads?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [6],
        "expected_keywords": ["readindex", "heartbeat", "linearizable"],
    },
    {
        "id": "LEX-06",
        "query": "What does deterministic state machine replication require across replicas?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [1],
        "expected_keywords": ["deterministic", "genesis", "log"],
    },
    {
        "id": "LEX-07",
        "query": "Why do virtual nodes help distribute keys on a 128-bit hash ring?",
        "expected_doc": "storage_notes.pdf",
        "expected_pages": [1],
        "expected_keywords": ["virtual", "128-bit", "consistent hashing"],
    },
    {
        "id": "LEX-08",
        "query": "When does R + W > N guarantee strong read-after-write consistency?",
        "expected_doc": "storage_notes.pdf",
        "expected_pages": [2],
        "expected_keywords": ["quorum", "overlap", "replicas"],
    },
    {
        "id": "LEX-09",
        "query": "How do Dynamo-style stores handle conflicting concurrent write siblings with vector clocks?",
        "expected_doc": "storage_notes.pdf",
        "expected_pages": [3],
        "expected_keywords": ["vector clocks", "siblings", "causal"],
    },
    {
        "id": "LEX-10",
        "query": "What happens in the minority partition if an old leader stays alive?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [3],
        "expected_keywords": ["minority", "partition", "commit"],
    },
]

GOLDEN_PARAPHRASE_QUESTIONS: List[Dict[str, Any]] = [
    {
        "id": "PARA-01",
        "query": "Why can two nodes never both claim authority during the same term?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [3],
        "expected_keywords": ["vote", "majority", "overlapping"],
    },
    {
        "id": "PARA-02",
        "query": "How is an endless tie avoided when peers run for boss simultaneously?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [2],
        "expected_keywords": ["randomized", "split", "timeout"],
    },
    {
        "id": "PARA-03",
        "query": "Which strategy trims disk bloat from old operations on disk?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [5],
        "expected_keywords": ["snapshot", "unbounded", "compacted"],
    },
    {
        "id": "PARA-04",
        "query": "How can read traffic skip writing to disk while still avoiding outdated answers?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [6],
        "expected_keywords": ["readindex", "heartbeat", "stale"],
    },
    {
        "id": "PARA-05",
        "query": "When may an incoming client mutation officially count as permanent?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [4],
        "expected_keywords": ["committed", "majority", "term"],
    },
    {
        "id": "PARA-06",
        "query": "Why does resizing a server pool shuffle only a tiny share of stored keys?",
        "expected_doc": "storage_notes.pdf",
        "expected_pages": [1],
        "expected_keywords": ["1/k", "consistent", "successor"],
    },
    {
        "id": "PARA-07",
        "query": "What math formula forces readers to notice the freshest update?",
        "expected_doc": "storage_notes.pdf",
        "expected_pages": [2],
        "expected_keywords": ["r + w > n", "quorum", "consistency"],
    },
    {
        "id": "PARA-08",
        "query": "How are diverging edits reconciled instead of silently overwriting older timestamps?",
        "expected_doc": "storage_notes.pdf",
        "expected_pages": [3],
        "expected_keywords": ["semantic", "siblings", "last-write-wins"],
    },
    {
        "id": "PARA-09",
        "query": "Why must machines replay history deterministically from identical initial state?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [1],
        "expected_keywords": ["deterministic", "genesis", "identical"],
    },
    {
        "id": "PARA-10",
        "query": "Can an isolated leader keep accepting durable updates away from most nodes?",
        "expected_doc": "consensus_lecture.pdf",
        "expected_pages": [3],
        "expected_keywords": ["minority", "partition", "commit"],
    },
]

GOLDEN_OOS_QUESTIONS: List[Dict[str, Any]] = [
    {"id": "OOS-01", "query": "What safety gear is mandatory for whitewater raft kayaking tournaments?"},
    {"id": "OOS-02", "query": "How is the NHL team salary cap calculated for playoff rosters?"},
    {"id": "OOS-03", "query": "How do sourdough yeast cultures ferment during overnight cold proofing?"},
    {"id": "OOS-04", "query": "What shutter speed prevents motion blur in astro-landscape photography?"},
    {"id": "OOS-05", "query": "How do CRISPR-Cas9 guide RNAs locate target genomic sequences?"},
    {"id": "OOS-06", "query": "What brake fluid boiling point rating does DOT 5.1 specify for motorcycles?"},
    {"id": "OOS-07", "query": "How did Bronze Age tin trade routes connect Cornwall to the Mediterranean?"},
    {"id": "OOS-08", "query": "What tax deduction rules govern municipal bond coupons in California?"},
    {"id": "OOS-09", "query": "How do vector graphics engines tessellate cubic Bezier curves into triangles?"},
    {"id": "OOS-10", "query": "What fertilizer nitrogen ratio boosts early spring citrus blossoms?"},
]
