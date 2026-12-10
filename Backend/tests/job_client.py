"""End-to-end clients wait for durable jobs before asserting generated outputs.

Coordinator concurrency/HTTP latency tests use the ordinary TestClient instead.
"""
import time
from fastapi.testclient import TestClient


class AwaitJobsClient(TestClient):
    def post(self, url, **kwargs):
        response = super().post(url, **kwargs)
        if response.status_code == 202 and "job_id" in response.json():
            job = response.json()
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                state = self.get(f"/api/v1/courses/{job['course_id']}/jobs/{job['job_id']}",
                                 headers=kwargs.get("headers")).json()
                if state["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
                    return response
                time.sleep(0.02)
            raise AssertionError(f"Job did not terminate: {job['job_id']}")
        return response
