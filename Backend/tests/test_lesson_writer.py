"""T14 application drafting, isolation, provenance and checkpoint replay."""
import json
from copy import deepcopy
from types import SimpleNamespace
from uuid import uuid4
from sqlalchemy import select
from sqlalchemy.orm import Session
from Backend.tests.test_scope_acceptance import app, upload
from Backend.services import lesson_writer
from Backend.services.lesson_writer import LessonDraft, LessonWriter, run_lesson_batch
from Database.models.all_models import (
    AIRun,
    Course,
    GraphCheckpointRef,
    LessonVersion,
    ProcessingJob,
    ReviewResult,
)


class WriterGateway:
    settings = SimpleNamespace(LLM_ENABLED=True)
    def __init__(self, fail_first=False, bad_evidence=False):
        self.calls, self.review_calls, self.fail_first, self.bad_evidence = 0, 0, fail_first, bad_evidence
        self.last_telemetry = None
    def close(self): pass
    def generate_structured(self, **kwargs):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError('Simulated provider outage')
        context = json.loads(kwargs['user_prompt'])['lesson']
        source = context['sources'][0]
        last_source = context['sources'][-1]
        quote = source['text'][:80]
        last_quote = last_source['text'][:80]
        obj_terms = ' '.join(context['objectives'])
        sections = [
            dict(
                heading='Core Principles & Definitions',
                explanation=source['text'] + f' This foundational breakdown clarifies key concepts ({obj_terms}) cleanly.',
                key_points=['Use the documented definitions to classify core system concepts cleanly.'],
                examples=['Walk through an initial system classification using the documented definitions.'],
                question='What key scope does the documented definition establish?',
                answer=quote,
                objective_indices=list(range(len(context['objectives']))),
                evidence=[dict(chunk_id=str(uuid4()) if self.bad_evidence else source['chunk_id'], quote=quote)],
            ),
            dict(
                heading='Applied Workflows & Verification',
                explanation=last_source['text'] + f' Operational procedures translate theory into repeatable controls ({obj_terms}).',
                key_points=['Apply operational procedures systematically across inventory and audit controls.'],
                examples=['Trace a multi-step verification workflow from asset capture through control auditing.'],
                question='How are documented mechanisms applied in operational controls?',
                answer=last_quote,
                objective_indices=list(range(len(context['objectives']))),
                evidence=[dict(chunk_id=str(uuid4()) if self.bad_evidence else last_source['chunk_id'], quote=last_quote)],
            ),
        ]
        draft = LessonDraft.model_validate({'sections':sections})
        self.last_telemetry = {'provider':'mock-provider','model':'mock-writer','usage':{'output_tokens':500}}
        return kwargs['validator'](draft)


def prepare(app, approve=True, clean_lessons=False):
    client, engine, storage, headers, course = app
    base = f'/api/v1/courses/{course}'
    assert upload(client,headers[0],course).status_code == 201
    assert client.post(base+'/process',headers=headers[0]).status_code == 202
    outline = client.get(base+'/outline',headers=headers[0]).json()
    lessons = [l['id'] for m in outline['modules'] for l in m['lessons']]
    if clean_lessons:
        with Session(engine) as session:
            session.query(ReviewResult).filter(ReviewResult.course_id == course, ReviewResult.target_type == 'LESSON').delete()
            session.query(AIRun).filter(AIRun.course_id == course, AIRun.node_name.in_(('writer', 'reviewer'))).delete(synchronize_session=False)
            session.query(GraphCheckpointRef).filter(GraphCheckpointRef.course_id == course, GraphCheckpointRef.graph_name == 'lesson_writer').delete()
            if lessons:
                session.query(LessonVersion).filter(LessonVersion.lesson_id.in_(lessons)).delete(synchronize_session=False)
            session.query(ProcessingJob).filter(ProcessingJob.course_id == course, ProcessingJob.job_type == 'LESSON_WRITING').delete()
            session.commit()
    return base, lessons


def test_writer_requires_ready_course_and_source_only_fallback_is_explicit(app):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, approve=False)
    for lesson in lessons:
        auto_versions = client.get(base+f'/lessons/{lesson}/versions',headers=headers[0]).json()
        assert len(auto_versions) == 1
        assert auto_versions[0]['fallback_used'] and auto_versions[0]['status'] == 'NEEDS_REVIEW'
        assert not auto_versions[0]['is_active'] and 'Source-only notes' in auto_versions[0]['content_markdown']
    draft_course = client.post('/api/v1/courses',headers=headers[0],json={'title':'Draft course','domain':'Security'}).json()['id']
    assert client.post(f'/api/v1/courses/{draft_course}/generate-lessons',headers=headers[0]).status_code == 409
    response = client.post(base+'/generate-lessons',headers={**headers[0],'Idempotency-Key':'draft-batch'})
    assert response.status_code == 202
    job_id = response.json()['job_id']
    state = client.get(base+'/jobs/'+job_id,headers=headers[0]).json()
    assert state['status'] == 'COMPLETED' and state['completed_units'] == len(lessons)
    repeated = client.post(base+'/generate-lessons',headers={**headers[0],'Idempotency-Key':'draft-batch'})
    assert repeated.json()['job_id'] == job_id
    assert client.post(base+'/generate-lessons',headers=headers[1]).status_code == 404
    assert client.get(base+f'/lessons/{lessons[0]}/versions',headers=headers[1]).status_code == 404


def test_generated_drafts_preserve_active_versions_and_metadata(app, monkeypatch):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, clean_lessons=True)
    gateway = WriterGateway()
    monkeypatch.setattr(lesson_writer,'LLMGateway',lambda:gateway)
    path = base+'/generate-lessons?lesson_id='+lessons[0]
    response = client.post(path,headers=headers[0]); assert response.status_code == 202
    assert gateway.review_calls == 0
    versions_path = base+f'/lessons/{lessons[0]}/versions'
    version = client.get(versions_path,headers=headers[0]).json()[0]
    assert version['status'] == 'REVIEWED' and not version['fallback_used']
    assert version['review']['decision'] == 'APPROVED' and version['review']['passed'] is True
    assert version['model_provider'] == 'mock-provider' and len(version['sections']) == 2
    assert version['source_refs'][0]['page_number'] == 1
    assert version['source_refs'][0]['source_version'] == 1
    assert all(s['comprehension_check']['answer'] for s in version['sections'])
    with Session(engine) as session:
        saved = session.get(LessonVersion,version['id']); saved.is_active = True; saved.status='REVIEWED'; session.commit()
    assert client.post(path,headers=headers[0]).status_code == 202
    rows = client.get(versions_path,headers=headers[0]).json()
    assert [v['version_number'] for v in rows] == [2,1]
    assert not rows[0]['is_active'] and rows[1]['is_active']
    assert gateway.calls == 2


def test_partial_failure_keeps_success_and_retry_targets_unwritten(app, monkeypatch):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, clean_lessons=True)
    gateway = WriterGateway(fail_first=True)
    monkeypatch.setattr(lesson_writer,'LLMGateway',lambda:gateway)
    response = client.post(base+'/generate-lessons',headers=headers[0])
    state = client.get(base+'/jobs/'+response.json()['job_id'],headers=headers[0]).json()
    assert state['status'] == 'FAILED' and len(state['result_summary']['failed']) == 1
    assert state['completed_units'] == len(lessons)-1
    with Session(engine) as session:
        before = set(session.scalars(select(LessonVersion.id)))
        assert session.get(Course,course).status == 'APPROVED'
    assert client.post(base+'/generate-lessons',headers=headers[0]).status_code == 202
    with Session(engine) as session:
        after = set(session.scalars(select(LessonVersion.id)))
        assert before < after and len(after) == len(lessons)


def test_invalid_evidence_creates_no_draft(app, monkeypatch):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, clean_lessons=True)
    monkeypatch.setattr(lesson_writer,'LLMGateway',lambda:WriterGateway(bad_evidence=True))
    response = client.post(base+'/generate-lessons?lesson_id='+lessons[0],headers=headers[0])
    assert client.get(base+'/jobs/'+response.json()['job_id'],headers=headers[0]).json()['status'] == 'FAILED'
    with Session(engine) as session:
        assert not session.scalars(select(LessonVersion)).all()


def test_replay_after_version_commit_does_not_duplicate_or_call_model(app, monkeypatch):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, clean_lessons=True)
    gateway = WriterGateway()
    monkeypatch.setattr(lesson_writer,'LLMGateway',lambda:gateway)
    original = LessonWriter.persist
    def interrupted(self, state):
        original(self,state)
        raise RuntimeError('Crash after version and replay marker commit')
    monkeypatch.setattr(LessonWriter,'persist',interrupted)
    response = client.post(base+'/generate-lessons?lesson_id='+lessons[0],headers=headers[0])
    monkeypatch.setattr(LessonWriter,'persist',original)
    with Session(engine) as session:
        before = set(session.scalars(select(LessonVersion.id)))
        job = session.get(ProcessingJob,response.json()['job_id'])
        run_lesson_batch(session,job,lambda stage:None)
        assert set(session.scalars(select(LessonVersion.id))) == before
        assert session.scalar(select(GraphCheckpointRef).where(GraphCheckpointRef.graph_name=='lesson_writer')).status == 'COMPLETED'
    assert gateway.calls == 1


def test_batch_limit_and_cross_course_lesson_gate(app, monkeypatch):
    from Database.models.all_models import Lesson, Module
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, clean_lessons=True)
    with Session(engine) as session:
        mod = session.scalar(select(Module).where(Module.course_id == course))
        template = session.scalar(select(Lesson).where(Lesson.module_id == mod.id))
        seq = len(lessons)
        while seq < 6:
            seq += 1
            session.add(Lesson(module_id=mod.id, title=f'{template.title} Additional study {seq}',
                sequence_order=seq, estimated_minutes=template.estimated_minutes,
                learning_objectives=list(template.learning_objectives),
                target_concept_ids=list(template.target_concept_ids),
                source_chunk_ids=list(template.source_chunk_ids)))
        session.commit()
    gateway = WriterGateway(); monkeypatch.setattr(lesson_writer,'LLMGateway',lambda:gateway)
    response = client.post(base+'/generate-lessons',headers=headers[0])
    state = client.get(base+'/jobs/'+response.json()['job_id'],headers=headers[0]).json()
    assert state['total_units'] == state['completed_units'] == 5
    assert client.post(base+'/generate-lessons',headers=headers[0]).status_code == 202
    assert gateway.calls == 6
    other = client.post('/api/v1/courses',headers=headers[0],json={'title':'Other course','domain':'Security'}).json()['id']
    assert client.post(f'/api/v1/courses/{other}/generate-lessons?lesson_id={lessons[0]}',headers=headers[0]).status_code == 404
