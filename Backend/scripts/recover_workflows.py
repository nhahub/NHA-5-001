"""Recover interrupted content jobs after stopping ALL application workers.

Usage: python -m Backend.scripts.recover_workflows
Completed outputs are retained. Owners can then retry from the course studio.
"""
from sqlalchemy.orm import Session
from Database.session import engine
from Database.models.all_models import Course, WorkflowTask, _utcnow
from Backend.services.job_coordinator import recover_jobs


def recover(session):
    recovered_jobs = recover_jobs(session)
    from Database.models.all_models import ProcessingJob
    active_courses = session.query(ProcessingJob.course_id).filter(
        ProcessingJob.status.in_(["QUEUED", "RUNNING"]))
    courses = session.query(Course).filter(Course.status.in_(['EXTRACTING', 'EXTRACTED', 'DESIGNING_COURSE']),
        Course.id.notin_(active_courses)).all()
    for course in courses:
        for task in session.query(WorkflowTask).filter(WorkflowTask.course_id == course.id, WorkflowTask.status.in_(['PENDING', 'RUNNING'])):
            task.status = 'FAILED'
            task.completed_at = _utcnow()
            task.error_log = 'Worker interrupted. Saved completed stages will be reused on retry.'
        course.status = 'FAILED'
    session.commit()
    return len(courses) + recovered_jobs


if __name__ == '__main__':
    with Session(engine) as session:
        print(f'Recovered {recover(session)} interrupted course workflows. Restart the server and retry them.')
