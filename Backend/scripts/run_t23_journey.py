"""Isolated synthetic scanned-PDF application journey; --live uses configured free OpenRouter.

No production database access, model download, or invented passing result. Reports stop points.
"""
import argparse
import json
import os
from pathlib import Path
import time
from uuid import uuid4


def wrapped_reference_pages():
    """Wrap the long native-reference lines before rasterizing; never clip reference text."""
    from Backend.tests.fixtures.v2_baseline_fixtures import DOC_CONSENSUS_PAGES, DOC_STORAGE_PAGES, _load_ocr_font
    font = _load_ocr_font(size=24)
    pages = []
    for source in DOC_CONSENSUS_PAGES + DOC_STORAGE_PAGES:
        lines = []
        for paragraph in source:
            current = ""
            for word in paragraph.split():
                candidate = (current + " " + word).strip()
                if font.getlength(candidate) > 1090 and current:
                    lines.append(current)
                    current = word
                else:
                    current = candidate
            if current:
                lines.append(current)
        assert all(font.getlength(line) <= 1090 for line in lines)
        assert 90 + 42 * len(lines) < int(11.69 * 150) - 90
        pages.append(lines)
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--resume-corrected-fixture", type=Path)
    parser.add_argument("--resume-approved", action="store_true", help="Retry later stages of the existing approved synthetic fixture without correcting sources")
    args = parser.parse_args()
    if args.resume_approved and not args.resume_corrected_fixture:
        parser.error("--resume-approved requires --resume-corrected-fixture")
    root = Path(__file__).resolve().parents[2]
    folder = (args.resume_corrected_fixture or (root / "scratch" / ("t23-journey-" + uuid4().hex))).resolve()
    if not folder.is_relative_to((root / "scratch").resolve()) or not folder.name.startswith("t23-journey-"):
        raise ValueError("Journey workspaces must stay inside this repository's scratch directory")
    folder.mkdir(parents=True, exist_ok=bool(args.resume_corrected_fixture))
    os.environ["EDUVANCE_DATABASE_URL"] = "sqlite:///" + (folder / "application.db").as_posix()
    os.environ["EDUVANCE_STORAGE_DIR"] = str(folder / "storage")
    os.environ["EDUVANCE_LLM_ENABLED"] = "true" if args.live else "false"
    os.environ["EDUVANCE_LLM_PROVIDER"] = "openrouter"
    os.environ["EDUVANCE_LLM_INFERENCE_POLICY"] = "cloud_only"

    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient
    import httpx
    from sqlalchemy import create_engine, select, func
    from sqlalchemy.orm import Session
    from Backend.core.config import Settings
    from Backend.main import create_app
    from Backend.tests.fixtures.v2_baseline_fixtures import make_scanned_pdf, DOC_CONSENSUS_PAGES, DOC_STORAGE_PAGES
    from Database.models.all_models import VideoAsset, LessonVersion

    cfg = Settings(SECRET_KEY="isolated-acceptance-" + uuid4().hex)
    report = {"date": "2026-12-04", "mode": "live_openrouter" if args.live else "offline",
              "fixture": "10 synthetic scanned English pages, not a human-reviewed textbook",
              "workspace": str(folder), "steps": {}, "status": "NOT_PASSED"}
    output = folder / "results.json"
    previous = json.loads(output.read_text(encoding="utf-8")) if args.resume_corrected_fixture else None
    if previous:
        report["prior_attempt"] = previous
        report["fixture_correction"] = "Known synthetic reference text through page correction API; not human review"
    def save():
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    def record(name, value):
        report["steps"][name] = value
        save()
        print(name + ": " + json.dumps(value), flush=True)
    if args.live:
        catalog = httpx.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
        model = next((m for m in catalog if m["id"] == cfg.OPENROUTER_MODEL), None)
        if not model or any(float(model["pricing"].get(k, "1")) != 0 for k in ("prompt", "completion")):
            raise RuntimeError("Configured model is not currently listed as free; no inference attempted")
    engine = create_engine(cfg.DATABASE_URL, connect_args={"check_same_thread": False})
    migration = Config(str(root / "alembic.ini"))
    with engine.begin() as connection:
        migration.attributes["connection"] = connection
        command.upgrade(migration, "head")

    def await_job(client, response, headers):
        if response.status_code != 202:
            return {"status": "HTTP_ERROR", "http_status": response.status_code}
        job = response.json()
        url = f"/api/v1/courses/{job['course_id']}/jobs/{job['job_id']}"
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            state = client.get(url, headers=headers).json()
            if state["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
                return state
            time.sleep(1)
        client.post(url + "/cancel", headers=headers)
        return {"status": "TIMEOUT_CANCEL_REQUESTED", "job_id": job["job_id"]}

    base = headers = None
    try:
        with TestClient(create_app(engine, cfg)) as client:
            credentials = {"email": "synthetic-t23@example.com", "password": "Synthetic-Acceptance-123!"}
            if not previous:
                registered = client.post("/api/v1/auth/register", json={**credentials, "full_name": "Synthetic T23 Learner"})
                record("registration", {"http_status": registered.status_code})
                assert registered.status_code == 201
            login = client.post("/api/v1/auth/login", json=credentials).json()
            headers = {"Authorization": "Bearer " + login["access_token"]}
            if previous:
                base = "/api/v1/courses/" + previous["steps"]["processing_job"]["course_id"]
                if not args.resume_approved:
                    pages = client.get(base + "/pages", headers=headers).json()["pages"]
                    reference = DOC_CONSENSUS_PAGES + DOC_STORAGE_PAGES
                    corrected = []
                    for page in pages:
                        response = client.patch(base + "/pages/" + page["id"], headers=headers, json={
                            "source_version": page["source_version"], "correction_version": page["correction_version"],
                            "text": "\n".join(reference[page["page_number"] - 1])})
                        assert response.status_code == 200
                        corrected.append(page["page_number"])
                    record("fixture_page_corrections", corrected)
            else:
                course = client.post("/api/v1/courses", headers=headers, json={"title": "Distributed Consensus and Storage", "domain": "Distributed Systems"}).json()
                base = "/api/v1/courses/" + course["id"]
                pdf = make_scanned_pdf(wrapped_reference_pages())
                upload = client.post(base + "/documents", headers=headers, files=[("files", ("synthetic-scan.pdf", pdf, "application/pdf"))])
                record("upload", {"http_status": upload.status_code, "bytes": len(pdf), "pages": 10})
                assert upload.status_code == 201
            if args.resume_approved:
                assert client.get(base, headers=headers).json()["status"] == "APPROVED"
                job = previous["steps"]["processing_job"]
                record("resumed_approved_fixture", True)
            else:
                job = await_job(client, client.post(base + "/process", headers=headers), headers)
            record("processing_job", job)
            pages = client.get(base + "/pages", headers=headers).json()
            record("page_retention", {k: pages.get(k) for k in ("total_pages", "completed_pages", "needs_review")})
            record("course_status", client.get(base, headers=headers).json()["status"])
            record("activity_before_restart", client.get(base + "/activity", headers=headers).json())
            if job["status"] != "COMPLETED":
                report["stop_reason"] = "Processing did not complete; downstream stages not bypassed"
                return 2
            outline = client.get(base + "/outline", headers=headers).json()
            record("outline", {"modules": len(outline["modules"]), "lessons": sum(len(m["lessons"]) for m in outline["modules"])})
            first = outline["modules"][0]["lessons"][0]
            lesson_id = first.get("lesson_id") or first.get("id")

        # New application/session instances over the same migrated database/checkpoints.
        with TestClient(create_app(engine, cfg)) as client:
            restored = client.get(base + "/outline", headers=headers)
            record("outline_restart", {"same_outline": restored.json() == outline, "http_status": restored.status_code})
            writer = await_job(client, client.post(base + "/generate-lessons", params={"lesson_id": lesson_id}, headers=headers), headers)
            record("writer_job", writer)
            content = client.get(base + f"/lessons/{lesson_id}/content", headers=headers).json()
            record("reader", {"status": content.get("status"), "version": content.get("version_number")})
            tutor = client.post(base + "/tutor/query", headers=headers, json={"query": "How do randomized election timeouts prevent split votes?"})
            record("tutor", {"http_status": tutor.status_code, "trace_id": tutor.headers.get("x-ai-run-id"), **tutor.json()})
            if content.get("status") != "ready":
                report["stop_reason"] = "Writer output is not reviewed/readable; video readiness gate respected"
                return 2
            video_headers = {**headers, "Idempotency-Key": "t23-single-video"}
            video = await_job(client, client.post(base + "/generate-videos", params={"lesson_id": lesson_id}, headers=video_headers), headers)
            record("video_job", video)
            with Session(engine) as session:
                record("artifact_counts", {"videos": session.scalar(select(func.count()).select_from(VideoAsset)),
                                           "lesson_versions": session.scalar(select(func.count()).select_from(LessonVersion))})
            record("activity_after_generation", client.get(base + "/activity", headers=headers).json())
            report["status"] = "PARTIAL"  # real textbook/human quality and full restart still require evaluation
            report["stop_reason"] = "Synthetic path recorded; do not equate this with full acceptance"
        with TestClient(create_app(engine, cfg)) as client:
            replay = client.post(base + "/generate-videos", params={"lesson_id": lesson_id}, headers=video_headers)
            restored_content = client.get(base + f"/lessons/{lesson_id}/content", headers=headers).json()
            metadata = client.get(base + f"/lessons/{lesson_id}/video", headers=headers)
            record("final_restart", {"reader_status": restored_content.get("status"), "video_http_status": metadata.status_code,
                                     "same_video_job": replay.json().get("job_id") == video.get("job_id")})
            if metadata.status_code == 200:
                for key in ("stream_url", "captions_url"):
                    url = metadata.json().get(key)
                    record(key, {"http_status": client.get(url, headers=headers).status_code if url else None})
    except Exception as exc:
        report["stop_reason"] = type(exc).__name__
        return 2
    finally:
        save()
        print("REPORT " + str(output), flush=True)
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
