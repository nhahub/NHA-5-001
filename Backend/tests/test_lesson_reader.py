"""Reviewed-only reading and progressive availability across independent sessions."""
from sqlalchemy import select
from sqlalchemy.orm import Session
from Backend.tests.test_scope_acceptance import app
from Backend.tests.test_lesson_writer import prepare
from Database.models.all_models import LessonVersion, ReviewResult, Lesson, ContentChunk, ProcessingJob, Course


def save_version(engine, lesson_id, number=1, status='REVIEWED', passed=True, active=False):
    with Session(engine) as session:
        lesson = session.get(Lesson, lesson_id)
        chunk = session.get(ContentChunk, lesson.source_chunk_ids[0])
        row = LessonVersion(lesson_id=lesson_id, version_number=number, title=lesson.title,
            status=status, is_active=active, objectives_json=lesson.learning_objectives, prerequisites_json=[],
            content_markdown='<script>not executable</script>',
            structured_sections_json=[{'heading':'Reading', 'explanation':'Reviewed source explanation',
                'key_points':['A point'], 'examples':['An example'], 'source_chunk_ids':[chunk.id],
                'comprehension_check':{'question':'Explain the topic?', 'answer':'Use the source evidence.'}}],
            source_refs_json=[{'chunk_id':chunk.id,'document_id':chunk.document_id,'page_number':chunk.page_number,'source_version':1}])
        session.add(row); session.flush()
        session.add(ReviewResult(course_id=lesson.module.course_id, lesson_id=lesson.id, lesson_version_id=row.id,
            target_type='LESSON', passed=passed, decision='APPROVED' if passed else 'NEEDS_REVIEW', findings_json=[], coverage_metrics_json={}))
        session.commit()
        return row.id


def test_only_passing_reviewed_versions_are_readable(app):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, clean_lessons=True)
    path = base+f'/lessons/{lessons[0]}/content'
    assert client.get(path,headers=headers[0]).json()['status'] == 'pending'
    save_version(engine,lessons[0],status='DRAFT',passed=False)
    hidden = client.get(path,headers=headers[0]).json()
    assert hidden['status'] == 'needs_review' and 'sections' not in hidden
    good = save_version(engine,lessons[0],number=2)
    content = client.get(path,headers=headers[0]).json()
    assert content['status']=='ready' and content['version_id']==good
    assert content['source_refs'][0]['page_number']==1 and content['source_refs'][0]['text']
    save_version(engine,lessons[0],number=3,status='NEEDS_REVIEW',passed=False)
    content = client.get(path,headers=headers[0]).json()
    assert content['version_id']==good and content['newer_draft']
    save_version(engine,lessons[0],number=4,status='REVIEWED',passed=False)
    assert client.get(path,headers=headers[0]).json()['version_id']==good
    assert client.get(path,headers=headers[1]).status_code == 404
    assert client.get(base+'/lesson-content',headers=headers[1]).status_code == 404


def test_ready_content_stays_available_during_partial_batch(app):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, clean_lessons=True)
    good = save_version(engine,lessons[0],active=True)
    with Session(engine) as session:
        job = ProcessingJob(course_id=course,user_id=session.get(Course,course).user_id,
            job_type='LESSON_WRITING',status='RUNNING',payload_json={'lesson_ids':lessons[1:]})
        session.add(job); session.commit(); job_id=job.id
    try:
        summary = client.get(base+'/lesson-content',headers=headers[0]).json()
        assert summary['busy'] and summary['ready']==1 and summary['total']==len(lessons)
        assert summary['lessons'][1]['status']=='generating'
        assert client.get(base+f'/lessons/{lessons[0]}/content',headers=headers[0]).json()['version_id']==good
        with Session(engine) as session:
            session.get(ProcessingJob,job_id).status='FAILED'; session.commit()
        summary = client.get(base+'/lesson-content',headers=headers[0]).json()
        assert summary['lessons'][1]['status']=='failed' and summary['ready']==1
    finally:
        with Session(engine) as session:
            session.get(ProcessingJob,job_id).status='FAILED'; session.commit()


def test_unapproved_or_foreign_course_cannot_read_and_bad_refs_fail_closed(app):
    client, engine, storage, headers, course = app
    base, lessons = prepare(app, approve=False, clean_lessons=True)
    other = client.post('/api/v1/courses',headers=headers[0],json={'title':'Other course','domain':'Security'}).json()['id']
    assert client.get(f'/api/v1/courses/{other}/lesson-content',headers=headers[0]).status_code == 409
    row_id = save_version(engine,lessons[0])
    with Session(engine) as session:
        session.get(Course,other).status='APPROVED'
        row=session.get(LessonVersion,row_id)
        row.source_refs_json=[{**row.source_refs_json[0],'page_number':999}]; session.commit()
    assert client.get(f'/api/v1/courses/{other}/lessons/{lessons[0]}/content',headers=headers[0]).status_code==404
    assert client.get(base+f'/lessons/{lessons[0]}/content',headers=headers[0]).status_code==409
