"""
Security tests for Update Plan Task P2.1:
Centralized Lesson Ownership Verification (`owned_lesson`).

Verifies that:
1. A user owning BOTH Course A and Course B cannot access Lesson B through Course A's URL (404).
2. A foreign user cannot access another user's lesson across any lesson endpoint (404).
3. WorkflowController.run_video_generation and run_assessment_generation reject cross-course lesson_id.
"""

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.workflow_controller import WorkflowController
from Database.models.all_models import (
    Concept,
    ContentChunk,
    Course,
    Document,
    Lesson,
    Module,
    PracticalExercise,
    Quiz,
    QuizQuestion,
    VideoAsset,
)


@pytest.fixture
def cross_course_env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    settings = Settings(_env_file=None, SECRET_KEY="test-only-p21-security-key-" * 2)
    with TestClient(create_app(engine, settings)) as client:
        alice_cred = {"email": "alice_sec@example.com", "password": "valid-password-123"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice"})
        alice_id = reg_alice.json()["id"]
        alice_token = client.post("/api/v1/auth/login", json=alice_cred).json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}

        bob_cred = {"email": "bob_sec@example.com", "password": "valid-password-123"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob"})
        bob_id = reg_bob.json()["id"]
        bob_token = client.post("/api/v1/auth/login", json=bob_cred).json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}

        course_a_id = client.post(
            "/api/v1/courses", headers=alice_headers, json={"title": "Course A", "domain": "CS"}
        ).json()["id"]
        course_b_id = client.post(
            "/api/v1/courses", headers=alice_headers, json={"title": "Course B", "domain": "Math"}
        ).json()["id"]
        bob_course_id = client.post(
            "/api/v1/courses", headers=bob_headers, json={"title": "Bob Course", "domain": "Bio"}
        ).json()["id"]

        with Session(engine) as session:
            # Approve all courses and seed Course B and Bob's course with lessons & assets
            for cid in (course_a_id, course_b_id, bob_course_id):
                c = session.get(Course, cid)
                c.status = "APPROVED"

            doc_a = Document(
                course_id=course_a_id,
                filename="a.pdf",
                file_path="uploads/a.pdf",
                file_hash_sha256="a" * 64,
                page_count=1,
                file_size_bytes=1024,
                upload_status="EXTRACTED",
            )
            doc_b = Document(
                course_id=course_b_id,
                filename="b.pdf",
                file_path="uploads/b.pdf",
                file_hash_sha256="b" * 64,
                page_count=1,
                file_size_bytes=1024,
                upload_status="EXTRACTED",
            )
            session.add_all([doc_a, doc_b])
            session.flush()

            chunk_a = ContentChunk(
                document_id=doc_a.id,
                chunk_index=0,
                page_number=1,
                text_content="Course A primary source passage describing algorithms and complexity.",
                token_count=15,
            )
            chunk_b = ContentChunk(
                document_id=doc_b.id,
                chunk_index=0,
                page_number=1,
                text_content="Course B calculus derivation and limits source passage with examples.",
                token_count=15,
            )
            session.add_all([chunk_a, chunk_b])
            session.flush()

            concept_a = Concept(course_id=course_a_id, name="Algorithms", description="Sorting and searching.", source_chunk_ids=[chunk_a.id])
            concept_b = Concept(course_id=course_b_id, name="Limits", description="Calculus limits.", source_chunk_ids=[chunk_b.id])
            session.add_all([concept_a, concept_b])
            session.flush()

            mod_a = Module(course_id=course_a_id, title="Mod A", sequence_order=1)
            mod_b = Module(course_id=course_b_id, title="Mod B", sequence_order=1)
            session.add_all([mod_a, mod_b])
            session.flush()

            lesson_a = Lesson(
                module_id=mod_a.id,
                title="Lesson A",
                sequence_order=1,
                target_concept_ids=[concept_a.id],
                source_chunk_ids=[chunk_a.id],
            )
            lesson_b = Lesson(
                module_id=mod_b.id,
                title="Lesson B",
                sequence_order=1,
                target_concept_ids=[concept_b.id],
                source_chunk_ids=[chunk_b.id],
            )
            session.add_all([lesson_a, lesson_b])
            session.flush()

            quiz_b = Quiz(lesson_id=lesson_b.id, passing_score=70)
            session.add(quiz_b)
            session.flush()
            q_b_items = [
                QuizQuestion(
                    quiz_id=quiz_b.id,
                    question_text=f"Calculus question {idx}: What is a limit property?",
                    question_type="TRUE_FALSE",
                    options=["True", "False"],
                    correct_answer="True",
                    explanation="Basic calculus truth.",
                    target_concept_id=concept_b.id,
                    source_chunk_id=chunk_b.id,
                    sequence_order=idx,
                )
                for idx in range(1, 5)
            ]
            session.add_all(q_b_items)
            session.flush()
            q_b = q_b_items[0]
            ex_b = PracticalExercise(
                lesson_id=lesson_b.id,
                prompt="Evaluate limit expressions accurately.",
                deliverable_description="Submitted derivation.",
                rubric_criteria=[
                    {"criterion": "Accuracy", "points": 50, "description": "Correct limit steps."},
                    {"criterion": "Clarity", "points": 50, "description": "Clear explanation."},
                ],
            )
            va_b = VideoAsset(
                lesson_id=lesson_b.id,
                slide_deck_json=[{"title": "Slide 1"}],
                script_json=[{"text": "Hello"}],
                video_path="/tmp/nonexistent_demo.mp4",
                generation_status="COMPLETED",
            )
            session.add_all([ex_b, va_b])
            session.commit()

            yield {
                "client": client,
                "engine": engine,
                "alice_headers": alice_headers,
                "bob_headers": bob_headers,
                "alice_id": alice_id,
                "bob_id": bob_id,
                "course_a_id": course_a_id,
                "course_b_id": course_b_id,
                "lesson_a_id": lesson_a.id,
                "lesson_b_id": lesson_b.id,
                "question_b_id": q_b.id,
            }


def test_cross_course_lesson_id_returns_404_across_all_endpoints(cross_course_env):
    """
    Alice owns both Course A and Course B, yet requesting Course B's lesson_b_id
    under Course A's URL must return 404 across every lesson-scoped route.
    """
    env = cross_course_env
    client = env["client"]
    headers = env["alice_headers"]
    course_a = env["course_a_id"]
    lesson_b = env["lesson_b_id"]

    get_paths = [
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/progress",
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/video",
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/video/stream",
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/video/captions",
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/assessment",
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/quiz",
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/quiz/result",
        f"/api/v1/courses/{course_a}/lessons/{lesson_b}/exercise",
    ]
    for path in get_paths:
        res = client.get(path, headers=headers)
        assert res.status_code == 404, f"Expected 404 for cross-course GET {path}, got {res.status_code}"

    post_cases = [
        (f"/api/v1/courses/{course_a}/generate-videos?lesson_id={lesson_b}", None),
        (f"/api/v1/courses/{course_a}/generate-assessments?lesson_id={lesson_b}", None),
        (
            f"/api/v1/courses/{course_a}/lessons/{lesson_b}/quiz/submit",
            {"lesson_id": lesson_b, "answers": {env["question_b_id"]: "True"}},
        ),
        (
            f"/api/v1/courses/{course_a}/lessons/{lesson_b}/exercise/submit",
            {"lesson_id": lesson_b, "submission_text": "Attempted cross-course exercise submission"},
        ),
        (
            f"/api/v1/courses/{course_a}/tutor/query",
            {"query": "What is a limit?", "lesson_id": lesson_b},
        ),
    ]
    for path, body in post_cases:
        res = client.post(path, headers=headers, json=body)
        assert res.status_code == 404, f"Expected 404 for cross-course POST {path}, got {res.status_code}"


def test_workflow_controller_rejects_cross_course_lesson_id(cross_course_env):
    """WorkflowController must verify lesson belongs to course_id in video & assessment generation."""
    env = cross_course_env
    controller = WorkflowController()

    with Session(env["engine"]) as session:
        with pytest.raises(ValueError, match="not found in course"):
            controller.run_video_generation(
                session=session,
                course_id=UUID(env["course_a_id"]),
                lesson_id=UUID(env["lesson_b_id"]),
            )
        with pytest.raises(ValueError, match="not found in course"):
            controller.run_assessment_generation(
                session=session,
                course_id=UUID(env["course_a_id"]),
                lesson_id=UUID(env["lesson_b_id"]),
            )


def test_pre_submission_quiz_and_assessment_strip_correct_answers(cross_course_env):
    """
    Task P2.2: GET .../quiz and GET .../assessment must NOT leak `correct_answer`
    or pre-submission `explanation`. `QuizEvaluator` still scores accurately on submit.
    """
    env = cross_course_env
    client = env["client"]
    headers = env["alice_headers"]
    course_b = env["course_b_id"]
    lesson_b = env["lesson_b_id"]

    # 1. GET .../quiz returns PublicQuizSpec without secret keys
    quiz_resp = client.get(f"/api/v1/courses/{course_b}/lessons/{lesson_b}/quiz", headers=headers)
    assert quiz_resp.status_code == 200
    quiz_json = quiz_resp.json()
    assert len(quiz_json["questions"]) == 4
    for q in quiz_json["questions"]:
        assert "correct_answer" not in q
        assert "explanation" not in q
        assert "question_text" in q
        assert "options" in q

    # 2. GET .../assessment returns PublicAssessmentPackageOutput without secret keys
    assess_resp = client.get(f"/api/v1/courses/{course_b}/lessons/{lesson_b}/assessment", headers=headers)
    assert assess_resp.status_code == 200
    assess_json = assess_resp.json()
    assert len(assess_json["quiz"]["questions"]) == 4
    for q in assess_json["quiz"]["questions"]:
        assert "correct_answer" not in q
        assert "explanation" not in q

    # 3. Server-side QuizEvaluator still retains correct_answer internally and scores accurately
    answers = {str(q["id"]): "True" for q in quiz_json["questions"]}
    submit_resp = client.post(
        f"/api/v1/courses/{course_b}/lessons/{lesson_b}/quiz/submit",
        headers=headers,
        json={"lesson_id": lesson_b, "answers": answers},
    )
    assert submit_resp.status_code == 200
    submit_json = submit_resp.json()
    assert submit_json["score_percentage"] == 100.0
    assert submit_json["passed"] is True
    assert all("correct_answer" in ev and "explanation" in ev for ev in submit_json["evaluations"])


def test_frontend_xss_remediation_no_innerhtml_and_safe_escaping():
    """
    Task P2.4: Frontend/app.js must contain zero unsafe HTML-injection sinks (`innerHTML`, etc.)
    and `displayQuizResult` must render `<img src=x onerror=alert(1)>` strictly as text nodes.
    """
    import json
    import subprocess

    app_js_path = Path(__file__).resolve().parents[2] / "Frontend" / "app.js"
    js_text = app_js_path.read_text(encoding="utf-8")

    for forbidden_sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert forbidden_sink not in js_text, f"Unsafe DOM sink '{forbidden_sink}' found in Frontend/app.js"

    # Execute `el` + `displayQuizResult` in Node with a stub DOM verifying literal text node creation
    xss_payload = "<img src=x onerror=alert(1)>"
    node_script = """
    const fs = require('fs');
    const vm = require('vm');
    const code = fs.readFileSync(process.argv[1], 'utf8');

    class FakeNode {
      constructor(tag) {
        this.tagName = tag;
        this.children = [];
        this.style = {};
        this._text = '';
      }
      set textContent(v) { this._text = String(v); }
      get textContent() {
        return this._text + this.children.map(c => c.textContent).join('');
      }
      append(...nodes) {
        for (const n of nodes) this.children.push(n);
      }
      replaceChildren() { this.children = []; }
      scrollIntoView() {}
    }

    const elements = new Map();
    const getNode = (id) => {
      if (!elements.has(id)) elements.set(id, new FakeNode('div'));
      return elements.get(id);
    };

    const document = {
      getElementById: getNode,
      createElement: (tag) => new FakeNode(tag),
      createTextNode: (txt) => {
        const t = new FakeNode('#text');
        t.textContent = txt;
        return t;
      },
      querySelectorAll: () => [],
    };
    const sandbox = {
      document,
      window: { location: { origin: 'http://localhost' } },
      fetch: () => Promise.resolve({ ok: true, json: async () => ({}) }),
      FormData: class {},
      URL: { createObjectURL: () => '', revokeObjectURL: () => {} },
      clearTimeout: () => {},
      setTimeout: () => 0,
      console,
    };
    vm.runInNewContext(code, sandbox);

    const payload = %s;
    sandbox.displayQuizResult({
      score_percentage: 0,
      correct_count: 0,
      total_questions: 1,
      passed: false,
      recommendation_message: payload,
      evaluations: [{
        question_number: 1,
        is_correct: false,
        question_text: payload,
        selected_answer: payload,
        correct_answer: payload,
        explanation: payload,
      }],
    });

    const reviewList = getNode('quizQuestionReviewList');
    const tags = [];
    const walk = (node) => {
      tags.push(node.tagName);
      for (const ch of node.children) walk(ch);
    };
    walk(reviewList);
    if (tags.includes('img') || tags.includes('script')) {
      throw new Error('XSS element created: ' + JSON.stringify(tags));
    }
    if (!reviewList.textContent.includes(payload)) {
      throw new Error('Escaped text missing from reviewList');
    }
    console.log('XSS_SAFE_OK');
    """ % json.dumps(xss_payload)

    proc = subprocess.run(
        ["node", "-e", node_script, str(app_js_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "XSS_SAFE_OK" in proc.stdout
