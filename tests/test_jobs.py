import json
import logging
import os
import subprocess
import sys
import threading
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from portopt import decision, jobs, portfolio, telemetry
from portopt.api import app
from portopt.jobs import Runner, Unavailable, UnknownJob, Work, fingerprint

client = TestClient(app)


def wait_for(runner, name):
    for _ in range(600):
        progress = runner.look_up(name)
        if progress.status != "working":
            return progress
        time.sleep(0.05)
    raise AssertionError("The job never finished.")


class Counted:
    """Work that waits until released, and counts how often it runs."""

    def __init__(self):
        self.calls, self.release = 0, threading.Event()

    def __call__(self, value):
        self.calls += 1
        self.release.wait(10)
        return value


def test_identical_work_runs_once_but_each_caller_gets_their_own_reply(in_thread):
    slow = Counted()
    names = [
        in_thread.submit(Work("same", slow, (10,), finish=lambda result, n=n: result + n))
        for n in range(5)
    ]
    assert len(set(names)) == 5
    assert in_thread.look_up(names[0]).status == "working"
    slow.release.set()
    assert [wait_for(in_thread, name).result for name in names] == [10, 11, 12, 13, 14]
    assert slow.calls == 1


def test_failed_work_is_tried_again(in_thread):
    calls = []

    def fail():
        calls.append(1)
        raise ValueError("too little history")

    for _ in range(2):
        with pytest.raises(ValueError, match="too little history"):
            in_thread.run(Work("bad", fail, ()))
    assert len(calls) == 2
    assert wait_for(in_thread, in_thread.submit(Work("bad", fail, ()))).problem


def test_refuses_new_work_when_too_much_is_waiting():
    runner, slow = Runner(workers=0, max_unfinished=2), Counted()
    try:
        runner.submit(Work("a", slow, (1,)))
        runner.submit(Work("b", slow, (1,)))
        with pytest.raises(Unavailable, match="Too many"):
            runner.submit(Work("c", slow, (1,)))
        runner.submit(Work("a", slow, (1,)))  # sharing adds no work, so it is allowed
    finally:
        slow.release.set()
        runner.close()


def test_jobs_and_results_do_not_pile_up(in_thread, monkeypatch):
    monkeypatch.setattr(jobs, "KEEP_JOBS", 3)
    monkeypatch.setattr(jobs, "KEEP_RESULTS", 2)
    names = []
    for n in range(6):
        names.append(in_thread.submit(Work(str(n), abs, (n,))))
        wait_for(in_thread, names[-1])
    assert len(in_thread._jobs) == 3 and len(in_thread._runs) <= 3
    with pytest.raises(UnknownJob):
        in_thread.look_up(names[0])
    monkeypatch.setattr(jobs, "JOB_SECONDS", 0)
    with pytest.raises(UnknownJob):
        in_thread.look_up(names[-1])


def test_fingerprint_changes_with_any_input():
    frame = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
    same = fingerprint(frame, 0.05)
    assert same == fingerprint(frame.copy(), 0.05)
    others = [
        (frame.rename(columns={"A": "C"}), 0.05),
        (frame.set_axis([5, 6]), 0.05),
        (frame + 1e-12, 0.05),
        (frame, 0.06),
    ]
    assert same not in {fingerprint(*parts) for parts in others}


def test_same_mix_is_shared_whatever_the_amounts():
    held = portfolio.demo()
    key = decision.work(held, 0.06, 0.35, 12).key
    assert key == decision.work(portfolio.demo(), 0.06, 0.35, 12.0).key
    assert key != decision.work(held, 0.06, 0.40, 12).key


def test_worker_processes_give_the_same_answer_and_survive_a_crash():
    held = portfolio.demo()
    work = decision.work(held, 0.06, 0.35, 12)
    runner = Runner(workers=1)
    try:
        assert runner.run(Work("pid", os.getpid, ())) != os.getpid()
        found = runner.run(work)
        with threadpool_limits(1):  # as in a worker: rounding depends on the number of cores
            direct = decision.compare(held, 0.06, 0.35, 12)
        pd.testing.assert_frame_equal(found.verdict, direct.verdict)
        with pytest.raises(Unavailable, match="interrupted"):
            runner.run(Work("crash", os._exit, (1,)))
        assert runner.run(Work("after", abs, (-3,))) == 3
    finally:
        runner.close()


def test_workers_stop_when_the_app_is_killed():
    code = (
        "import os, time; from portopt.jobs import Runner, Work\n"
        "if __name__ == '__main__':\n"
        "    print(Runner(workers=1).run(Work('pid', os.getpid, ())), flush=True); time.sleep(60)"
    )
    app_process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert app_process.stdout
    worker = int(app_process.stdout.readline())
    app_process.kill()
    app_process.wait()
    for _ in range(100):
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise AssertionError("The worker is still running.")


def test_worker_setting(monkeypatch):
    monkeypatch.setenv("PORTOPT_WORKERS", "3")
    assert jobs.worker_count() == 3
    monkeypatch.setenv("PORTOPT_WORKERS", "many")
    with pytest.raises(ValueError, match="PORTOPT_WORKERS"):
        jobs.worker_count()


@pytest.fixture
def body(prices):
    return {
        "prices": {
            "dates": [d.date().isoformat() for d in prices.index],
            "assets": {name: prices[name].tolist() for name in prices.columns},
        },
        "strategies": ["Minimum variance"],
    }


def test_job_over_http_matches_the_waiting_version(body, in_thread):
    reply = client.post("/backtest/jobs", json=body)
    assert reply.status_code == 202, reply.text
    wait_for(in_thread, reply.json()["id"])
    answer = client.get(reply.json()["url"]).json()
    assert answer["status"] == "done"
    assert answer["result"] == client.post("/backtest", json=body).json()


def test_job_errors_over_http(body, in_thread):
    assert client.get("/jobs/nope").status_code == 404
    assert client.post("/backtest/jobs", json={**body, "strategies": ["x"]}).status_code == 422
    reply = client.post("/backtest/jobs", json={**body, "window": 2000}).json()
    wait_for(in_thread, reply["id"])
    answer = client.get(reply["url"]).json()
    assert answer["status"] == "failed" and "needs more" in answer["detail"]


def test_busy_server_says_when_to_come_back(body, in_thread, monkeypatch):
    monkeypatch.setattr(in_thread, "_max_unfinished", 0)
    reply = client.post("/backtest", json=body)
    assert reply.status_code == 503
    assert int(reply.headers["Retry-After"]) > 0


def test_request_ids_and_metrics(caplog):
    assert client.get("/health", headers={"X-Request-ID": "abc-1"}).headers["X-Request-ID"] == (
        "abc-1"
    )
    unsafe = 'x"} {"fake": 1'
    assert client.get("/health", headers={"X-Request-ID": unsafe}).headers["X-Request-ID"] != unsafe
    client.get("/jobs/secret-id")
    text = client.get("/metrics").text
    assert 'route="/health"' in text and 'route="/jobs/{name}"' in text
    assert "secret-id" not in text


def test_log_lines_are_json():
    record = logging.LogRecord("portopt", logging.INFO, "", 0, 'said "%s"', ("hi",), None)
    record.fields = {"status": 200}
    line = json.loads(telemetry.JsonLines().format(record))
    assert line["message"] == 'said "hi"' and line["status"] == 200 and line["request_id"] == "-"
