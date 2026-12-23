"""Run the slow test outside the web process, and run identical requests only once.

The test is pure calculation, and Python threads take turns at that. Eight at once in
threads took longer than eight in a row. Here they queue for a few worker processes.

Everything lives in memory: a restart forgets it, and each web process has its own.
"""

import hashlib
import multiprocessing
import os
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import (
    BrokenExecutor,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
)
from dataclasses import dataclass
from typing import Any

import pandas as pd
from threadpoolctl import threadpool_limits

from portopt import telemetry

MAX_UNFINISHED = 20  # beyond this a caller is told to come back, not left to wait
KEEP_RESULTS = 64
KEEP_JOBS = 200
JOB_SECONDS = 900


class Unavailable(Exception):
    """The work was not done, through no fault of the request. Trying again may help."""


class UnknownJob(Exception):
    """No job has this ID, or it has expired."""


@dataclass(frozen=True)
class Work:
    """A slow calculation, and a quick last step that is specific to one request.

    Work with the same key is calculated once. `function` and `arguments` go to another
    process, so they must be picklable; `finish` stays here and need not be.
    """

    key: str
    function: Callable[..., Any]
    arguments: tuple
    finish: Callable[[Any], Any] = lambda result: result


@dataclass(frozen=True)
class Job:
    work: Work
    run: Future
    created: float


@dataclass(frozen=True)
class Progress:
    status: str  # "working", "done" or "failed"
    result: Any = None
    problem: str | None = None


def fingerprint(*parts: Any) -> str:
    """A key that is the same whenever the inputs are the same."""
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, pd.DataFrame | pd.Series):
            names = part.columns if isinstance(part, pd.DataFrame) else [part.name]
            digest.update(repr(list(names)).encode())
            digest.update(pd.util.hash_pandas_object(part).to_numpy().tobytes())
        else:
            digest.update(repr(part).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def worker_count() -> int:
    """PORTOPT_WORKERS, or one per core up to two. 0 uses a thread, to save memory."""
    text = os.environ.get("PORTOPT_WORKERS", "")
    if not text:
        return min(2, os.cpu_count() or 1)
    if not text.isdecimal():
        raise ValueError("PORTOPT_WORKERS must be a whole number, 0 or more.")
    return int(text)


def _prepare_worker() -> None:
    """Import the slow libraries early, and keep each worker to one core."""
    from portopt import decision  # noqa: F401

    threadpool_limits(1)
    threading.Thread(target=_stop_with_parent, daemon=True).start()


def _stop_with_parent() -> None:
    """Without this, a worker would live on in memory after the app is stopped or killed."""
    parent = multiprocessing.parent_process()
    if parent:
        parent.join()
        os._exit(1)


def _ready() -> None:
    """Nothing to calculate: sending it is enough to start the workers."""


def _new_pool(workers: int) -> Executor:
    if workers == 0:
        return ThreadPoolExecutor(1, thread_name_prefix="study")
    # Not fork: copying a process that has running threads can leave the copy stuck.
    context = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(workers, mp_context=context, initializer=_prepare_worker)


class Runner:
    def __init__(self, workers: int | None = None, max_unfinished: int = MAX_UNFINISHED) -> None:
        self._workers = workers
        self._max_unfinished = max_unfinished
        self._pool: Executor | None = None
        self._runs: OrderedDict[str, Future] = OrderedDict()
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()

    def warm_up(self, most: int | None = None) -> None:
        """Start the workers now, so the first person does not wait for them."""
        workers = worker_count() if self._workers is None else self._workers
        workers = workers if most is None else min(workers, most)
        with self._lock:
            for _ in range(workers):  # one is started for each task that finds none free
                self._send(Work("", _ready, ()))

    def run(self, work: Work) -> Any:
        """Wait for the answer. Errors raised by the calculation are raised here."""
        return self._answer(work, self._start(work))

    def submit(self, work: Work) -> str:
        """Start the work and return an ID to ask about later."""
        run = self._start(work)
        # Random, not the key: the ID is all that protects one user's result from another.
        name, now = uuid.uuid4().hex, time.monotonic()
        with self._lock:
            self._forget_old_jobs(now)
            self._jobs[name] = Job(work, run, now)
            if len(self._jobs) > KEEP_JOBS:
                self._jobs.popitem(last=False)
        return name

    def look_up(self, name: str) -> Progress:
        with self._lock:
            self._forget_old_jobs(time.monotonic())
            job = self._jobs.get(name)
        if job is None:
            raise UnknownJob(name)
        if not job.run.done():
            return Progress("working")
        try:
            return Progress("done", self._answer(job.work, job.run))
        except (ValueError, RuntimeError, OSError, Unavailable) as error:
            return Progress("failed", problem=str(error))

    def close(self) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
            self._runs.clear()
            self._jobs.clear()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _answer(work: Work, run: Future) -> Any:
        try:
            result = run.result()
        except BrokenExecutor as error:
            raise Unavailable("The calculation was interrupted. Please try again.") from error
        return work.finish(result)

    def _start(self, work: Work) -> Future:
        with self._lock:
            earlier = self._runs.get(work.key)
            if earlier and not (earlier.done() and earlier.exception()):
                self._runs.move_to_end(work.key)
                telemetry.study_requests.labels("shared").inc()
                return earlier
            if sum(not run.done() for run in self._runs.values()) >= self._max_unfinished:
                telemetry.study_requests.labels("refused").inc()
                raise Unavailable("Too many tests are waiting. Please try again in a minute.")
            run = self._send(work)
            self._runs[work.key] = run
            self._runs.move_to_end(work.key)
            for key in [k for k, r in self._runs.items() if r.done()][: -KEEP_RESULTS or None]:
                del self._runs[key]
        telemetry.study_requests.labels("started").inc()
        telemetry.studies_unfinished.inc()
        asked = time.perf_counter()

        def record(_: Future) -> None:
            telemetry.studies_unfinished.dec()
            telemetry.study_seconds.observe(time.perf_counter() - asked)

        run.add_done_callback(record)
        return run

    def _send(self, work: Work) -> Future:
        if self._pool is None:
            self._pool = _new_pool(worker_count() if self._workers is None else self._workers)
        try:
            return self._pool.submit(work.function, *work.arguments)
        except BrokenExecutor:
            # A worker was killed, usually for memory. The pool cannot be used again.
            self._pool = _new_pool(worker_count() if self._workers is None else self._workers)
            return self._pool.submit(work.function, *work.arguments)

    def _forget_old_jobs(self, now: float) -> None:
        while self._jobs:
            oldest = next(iter(self._jobs.values()))
            if now - oldest.created < JOB_SECONDS:
                break
            self._jobs.popitem(last=False)


runner = Runner()
