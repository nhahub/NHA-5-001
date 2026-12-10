"""T09 correction lineage, progress and ownership through application routes."""
from sqlalchemy import select
from sqlalchemy.orm import Session
from Backend.tests.test_scope_acceptance import app, pdf
from Backend.tests.fixtures.v2_baseline_fixtures import make_scanned_pdf, DOC_SCANNED_PAGES
from AI_Modules.Extraction.ocr_runner import OCRRunner
from AI_Modules.Extraction.text_extractor import TextExtractor
from Database.models.all_models import DocumentPage, ContentChunk, Course, ProcessingJob

TEXT = ('Asset Management is defined as the systematic inventory and identification of organizational systems and data feeds.\n'
        'Risk Assessment refers to the evaluation of threats and vulnerabilities across infrastructure components.\n'
        'Risk Assessment requires Asset Management.')


def setup_pages(app, monkeypatch):
    client, engine, storage, headers, course = app
    snapshots = []
    def recognize(*args):
        with Session(engine) as session:
            snapshots.append(len(session.scalars(select(DocumentPage)).all()))
        return dict(text='Uncertain text', confidence=0.2, boxes=[], engine='test', version='1', blank=False)
    monkeypatch.setattr(OCRRunner, 'recognize', recognize)
    base = f'/api/v1/courses/{course}'
    assert client.post(base+'/documents', headers=headers[0], files=[('files', ('scan.pdf',
        make_scanned_pdf(DOC_SCANNED_PAGES), 'application/pdf'))]).status_code == 201
    assert client.post(base+'/process', headers=headers[0]).status_code == 202
    assert snapshots == [0, 1]  # Page 1 is committed before page 2 starts OCR.
    return base, client.get(base+'/pages', headers=headers[0]).json()


def payload(page, text=TEXT, **changes):
    return dict(text=text, source_version=page['source_version'], correction_version=page['correction_version'], **changes)


def test_corrections_reach_chunks_and_history_survives_reprocessing(app, monkeypatch):
    client, engine, storage, headers, course = app
    base, result = setup_pages(app, monkeypatch)
    assert (result['completed_pages'], result['total_pages'], result['needs_review']) == (2, 2, 2)
    first, second = result['pages']
    url = base+'/pages/'+first['id']
    saved = client.patch(url, headers=headers[0], json=payload(first))
    assert saved.status_code == 200, saved.text
    assert client.patch(url, headers=headers[0], json=payload(first)).status_code == 409
    assert client.post(base+'/process', headers=headers[0]).status_code == 202
    assert client.get(base+'/workflow', headers=headers[0]).json()['course_status'] == 'FAILED'
    assert client.patch(base+'/pages/'+second['id'], headers=headers[0], json=payload(second, '', confirm_blank=True)).status_code == 200
    assert client.post(base+'/process', headers=headers[0]).status_code == 202
    assert client.get(base+'/workflow', headers=headers[0]).json()['course_status'] == 'APPROVED'
    with Session(engine) as session:
        row = session.get(DocumentPage, first['id'])
        assert row.extracted_text == 'Uncertain text' and row.corrected_text == TEXT
        assert row.quality_flags_json['correction_history'][0]['text'] == TEXT
        chunks = session.scalars(select(ContentChunk)).all()
        assert chunks and all(c.metadata_json['correction_version'] == 1 for c in chunks)
        assert all('Uncertain text' not in c.text_content for c in chunks)
        assert any('Asset Management' in c.text_content for c in chunks)
    # Once finalized/approved, source pages are read-only and corrections are rejected.
    current = client.get(base+'/pages', headers=headers[0]).json()
    assert not current['can_correct']
    first = current['pages'][0]
    assert len(first['correction_history']) == 1
    assert client.patch(url, headers=headers[0], json=payload(first)).status_code == 409


def test_page_access_versions_and_blank_confirmation(app, monkeypatch):
    client, engine, storage, headers, course = app
    base, result = setup_pages(app, monkeypatch)
    page = result['pages'][0]; url = base+'/pages/'+page['id']
    assert client.get(base+'/pages', headers=headers[1]).status_code == 404
    assert client.patch(url, headers=headers[1], json=payload(page)).status_code == 404
    assert client.patch(url, headers=headers[0], json=payload(page, '')).status_code == 422
    body = payload(page); body['source_version'] += 1
    assert client.patch(url, headers=headers[0], json=body).status_code == 409


def test_page_progress_reports_each_completed_page():
    seen = []
    pages = TextExtractor().extract_pages(pdf(3), page_callback=lambda page: seen.append(page.page_number))
    assert seen == [1, 2, 3] and len(pages) == 3


def test_correction_blocks_active_job_and_foreign_page(app, monkeypatch):
    client, engine, storage, headers, course = app
    base, result = setup_pages(app, monkeypatch)
    page = result['pages'][0]
    other = client.post('/api/v1/courses', headers=headers[0], json={'title':'Other', 'domain':'Security'}).json()['id']
    assert client.patch(f'/api/v1/courses/{other}/pages/'+page['id'], headers=headers[0], json=payload(page)).status_code == 404
    # A running record is not dispatched again, making this lock test deterministic.
    with Session(engine) as session:
        session.add(ProcessingJob(course_id=course, user_id=session.get(Course, course).user_id,
                                  job_type='CONTENT', status='RUNNING'))
        session.commit()
    try:
        assert client.patch(base+'/pages/'+page['id'], headers=headers[0], json=payload(page)).status_code == 409
        assert client.get(base+'/pages', headers=headers[0]).json()['busy']
    finally:
        with Session(engine) as session:
            for job in session.scalars(select(ProcessingJob).where(ProcessingJob.status == 'RUNNING')):
                job.status = 'FAILED'
            session.commit()
