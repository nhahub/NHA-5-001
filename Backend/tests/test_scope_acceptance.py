"""Acceptance checks for the bounded PDF-to-approved-outline workflow."""
import io
import shutil
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch
import pytest
from Backend.tests.job_client import AwaitJobsClient as TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from Backend.main import create_app
from Backend.core.config import Settings
from Backend.services.storage_service import StorageService
from Database.models.all_models import Base, Course, Document, ContentChunk, Concept, WorkflowTask, Module, Lesson, Quiz, QuizQuestion, LearnerEvent, ConceptMastery
from AI_Modules.Extraction.pipeline import ContentExtractionPipeline
from AI_Modules.CourseDesign.course_designer import CourseDesigner
from AI_Modules.Extraction.schemas import ExtractedConcept, ExtractedChunk
from AI_Modules.Extraction.concept_extractor import ConceptExtractor


def pdf(pages=1):
    writer = PdfWriter()
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    for _ in range(pages):
        page = writer.add_blank_page(612,792)
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(b'BT /F1 12 Tf 40 700 Td (Asset Management is defined as the systematic inventory and identification of organizational systems and data feeds.) Tj 0 -30 Td (Risk Assessment refers to the evaluation of threats and vulnerabilities across infrastructure components.) Tj 0 -30 Td (Risk Assessment requires Asset Management.) Tj ET')
        page[NameObject('/Contents')] = writer._add_object(stream)
    output=io.BytesIO(); writer.write(output); return output.getvalue()


@pytest.fixture
def app():
    folder=Path.cwd()/('.acceptance-'+uuid4().hex); folder.mkdir()
    engine=create_engine('sqlite:///'+(folder/'test.db').as_posix(),connect_args={'check_same_thread':False})
    Base.metadata.create_all(engine)
    storage=StorageService(str(folder))
    with TestClient(create_app(engine,Settings(_env_file=None,SECRET_KEY='test-secret-'*8),storage)) as client:
        headers=[]
        for name in ['alice','bob']:
            credentials={'email':name+'@example.com','password':'safe-test-password'}
            assert client.post('/api/v1/auth/register',json={**credentials,'full_name':name}).status_code==201
            login=client.post('/api/v1/auth/login',json=credentials).json()
            headers.append({'Authorization':'Bearer '+login['access_token']})
        course=client.post('/api/v1/courses',headers=headers[0],json={'title':'Source Security Course','domain':'Security'}).json()['id']
        yield client,engine,storage,headers,course
    engine.dispose(); shutil.rmtree(folder)


def upload(client,headers,course,pages=1,count=1):
    return client.post(f'/api/v1/courses/{course}/documents',headers=headers,files=[('files',('source.pdf',pdf(pages),'application/pdf')) for _ in range(count)])


def test_real_upload_processing_edit_approval_and_isolation(app):
    client,engine,storage,headers,course=app; base=f'/api/v1/courses/{course}'
    assert upload(client,headers[1],course).status_code==404
    assert upload(client,headers[0],course,count=2).status_code==201
    docs=client.get(base+'/documents',headers=headers[0]).json()
    assert len({d['id'] for d in docs})==2
    assert client.get(docs[0]['download_url'],headers=headers[0]).content==pdf()
    assert client.post(base+'/process',headers=headers[0]).status_code==202
    status=client.get(base+'/workflow',headers=headers[0]).json()
    assert status['course_status']=='APPROVED',status
    assert status['completed_tasks']==3
    assert client.post(base+'/process',headers=headers[0]).status_code==409
    design=client.get(base+'/outline',headers=headers[0]).json()
    assert design['modules']
    assert client.post(base+'/approve',headers=headers[0]).status_code in (404, 405)
    assert client.put(base+'/outline',headers=headers[0],json=design).status_code in (404, 405)
    # Removed manual approval/outline-editing routes tested above
    # Verify read-only outline payload remains present
    assert design['modules'] is not None
    assert 'course_title' in design
    assert client.get(base+'/outline',headers=headers[0]).json()==design
    for suffix in ['', '/outline','/sources','/concepts','/progress','/workflow','/documents']:
        assert client.get(base+suffix,headers=headers[1]).status_code==404
    assert len(headers) == 2
    assert client.post(base+'/approve',headers=headers[1]).status_code in (404, 405)
    assert client.get(base,headers=headers[0]).json()['status']=='APPROVED'
    assert client.put(base+'/outline',headers=headers[0],json=design).status_code in (404, 405)
    with Session(engine) as session:
        assert session.query(ContentChunk).count()>0
        assert session.query(Concept).count()>0
        assert all(d.upload_status=='EXTRACTED' for d in session.query(Document))
        assert session.get(Course,course).status=='APPROVED'
    assert client.get('/app/').status_code==200


def test_aggregate_limits_and_invalid_upload_are_atomic(app):
    client,engine,storage,headers,course=app
    assert upload(client,headers[0],course,pages=25).status_code==201
    assert upload(client,headers[0],course,pages=26).status_code==400
    assert upload(client,headers[0],course,pages=24).status_code==201
    assert upload(client,headers[0],course).status_code==201
    assert upload(client,headers[0],course).status_code==400
    with Session(engine) as session:
        docs=session.query(Document).all(); assert len(docs)==3; assert sum(d.page_count for d in docs)==50
    assert len(list(storage.base_dir.rglob('*.pdf')))==3


def test_invalid_batch_rolls_back(app):
    client,engine,storage,headers,course=app
    for content in [b'not a PDF',pdf(51)]:
        response=client.post(f'/api/v1/courses/{course}/documents',headers=headers[0],files=[('files',('ok.pdf',pdf(),'application/pdf')),('files',('bad.pdf',content,'application/pdf'))])
        assert response.status_code==400
    with Session(engine) as session:
        assert session.query(Document).count()==0
        assert session.get(Course,course).status=='DRAFT'
    assert not list(storage.base_dir.rglob('*.pdf'))


def test_retries_execute_and_resume_saved_extraction(app):
    client,engine,storage,headers,course=app; base=f'/api/v1/courses/{course}'
    assert upload(client,headers[0],course).status_code==201
    original=ContentExtractionPipeline.process_course_documents
    calls=[]
    def transient(self,*args,**kwargs):
        calls.append(1)
        if len(calls)==1: raise RuntimeError('temporary failure')
        return original(self,*args,**kwargs)
    with patch.object(ContentExtractionPipeline,'process_course_documents',transient), patch.object(CourseDesigner,'generate_curriculum',side_effect=RuntimeError('unavailable')) as design:
        assert client.post(base+'/process',headers=headers[0]).status_code==202
        assert len(calls)==2
        assert design.call_count==3
    with Session(engine) as session:
        assert session.get(Course,course).status=='FAILED'
        ids={c.id for c in session.query(ContentChunk)}
        assert ids
        assert session.query(Module).count()==0
        assert session.query(WorkflowTask).filter_by(task_type='COURSE_DESIGN').one().status=='FAILED'
    with patch.object(ContentExtractionPipeline,'process_course_documents',side_effect=AssertionError('must reuse extraction')):
        assert client.post(base+'/process',headers=headers[0]).status_code==202
    with Session(engine) as session:
        assert session.get(Course,course).status=='APPROVED'
        assert ids=={c.id for c in session.query(ContentChunk)}


def test_prerequisite_chain_cycles_and_explicit_evidence():
    def concept(name, prerequisites, difficulty='BEGINNER'):
        return ExtractedConcept(name=name,description='A sufficient concept description',prerequisite_names=prerequisites,difficulty=difficulty)
    a=concept('Foundation',[],'ADVANCED'); b=concept('Application',['Foundation']); c=concept('Optimization',['Application'])
    designer=CourseDesigner()
    assert [x.name for x in designer._order_concepts_pedagogically([c,b,a])]==['Foundation','Application','Optimization']
    a.prerequisite_names=['Optimization']
    with pytest.raises(ValueError,match='Cyclic'): designer._order_concepts_pedagogically([a,b,c])
    chunk=ExtractedChunk(document_id=uuid4(),chunk_index=0,page_number=1,token_count=50,text_content='Asset Management is defined as inventory of physical resources. Risk Assessment refers to evaluation of threats. Risk Assessment requires Asset Management.')
    extracted=ConceptExtractor().extract_concepts([chunk])
    risk=next(c for c in extracted if c.name=='Risk Assessment')
    assert 'Asset Management' in risk.prerequisite_names


def test_scores_are_server_calculated_and_foreign_lessons_rejected(app):
    client,engine,storage,headers,course=app
    assert upload(client,headers[0],course).status_code==201
    client.post(f'/api/v1/courses/{course}/process',headers=headers[0])
    with Session(engine) as session:
        lesson=session.query(Lesson).first(); lid=lesson.id; cid=lesson.target_concept_ids[0]
        quiz=Quiz(lesson_id=lid,passing_score=70); session.add(quiz); session.flush()
        q=QuizQuestion(quiz_id=quiz.id,question_text='Is this true?',question_type='TRUE_FALSE',options=['True','False'],correct_answer='True',explanation='Evidence',target_concept_id=cid,sequence_order=1)
        session.add(q); session.commit(); qid=q.id
    payload={'course_id':course,'lesson_id':lid,'event_type':'QUIZ_ATTEMPT','payload':{'answers':{qid:'False'},'passed':True,'score_percentage':100,'concept_scores':{str(uuid4()):100}}}
    result=client.post('/api/v1/events',headers=headers[0],json=payload)
    assert result.status_code==201,result.text
    assert result.json()['payload']['score_percentage']==0
    assert result.json()['payload']['passed'] is False
    assert result.json()['payload']['concept_scores']=={cid:0}
    assert client.post('/api/v1/events',headers=headers[1],json=payload).status_code==404
    payload['lesson_id']=str(uuid4())
    assert client.post('/api/v1/events',headers=headers[0],json=payload).status_code==400
    with Session(engine) as session:
        assert session.query(LearnerEvent).count()==1
        assert session.query(ConceptMastery).one().mastery_score==0


def test_concurrent_uploads_cannot_exceed_course_limit(app):
    from concurrent.futures import ThreadPoolExecutor
    client,engine,storage,headers,course=app
    assert upload(client,headers[0],course,count=2).status_code==201
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(upload,client,headers[0],course) for _ in range(2)]
        assert sorted(f.result().status_code for f in futures)==[201,400]
    with Session(engine) as session:
        assert session.query(Document).count()==3
    assert len(list(storage.base_dir.rglob('*.pdf')))==3


def test_partial_persistence_is_rolled_back_before_retry(app):
    from AI_Modules.Extraction.persistence import ExtractionPersistenceService
    client,engine,storage,headers,course=app
    assert upload(client,headers[0],course).status_code==201
    original=ExtractionPersistenceService.save_extraction_output
    attempts=[]
    def fail_after_flush(self,session,result,commit=True):
        attempts.append(1)
        original(self,session,result,commit=commit)
        if len(attempts)==1:
            raise RuntimeError('Failure after output flush')
    with patch.object(ExtractionPersistenceService,'save_extraction_output',fail_after_flush):
        client.post(f'/api/v1/courses/{course}/process',headers=headers[0])
    with Session(engine) as session:
        assert len(attempts)==2
        assert session.get(Course,course).status=='APPROVED'
        assert session.query(ContentChunk).count()==1
        assert session.query(Concept).count()==2


def test_recovery_marks_only_interrupted_work_failed(app):
    from Backend.scripts.recover_workflows import recover
    client,engine,storage,headers,course=app
    with Session(engine) as session:
        session.get(Course,course).status='DESIGNING_COURSE'
        done=WorkflowTask(course_id=course,task_type='EXTRACTION',status='COMPLETED')
        pending=WorkflowTask(course_id=course,task_type='COURSE_DESIGN',status='RUNNING')
        session.add_all([done,pending]); session.commit()
        assert recover(session)==1
        assert done.status=='COMPLETED'
        assert pending.status=='FAILED'
        assert session.get(Course,course).status=='FAILED'
        assert recover(session)==0
