from __future__ import annotations

from collections import deque
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from typing import Callable


class QueueError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


@dataclass
class Request:
    request_id: str
    execute: Callable
    future: Future = field(default_factory=Future)
    canceled: Event = field(default_factory=Event)

    def ensure_active(self) -> None:
        if self.canceled.is_set():
            raise CancelledError("请求已取消")


class ComputeQueue:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self._condition = Condition()
        self._pending = deque()
        self._requests: dict[str, Request] = {}
        self._active: Request | None = None
        self._closed = False
        self._worker = Thread(target=self._run, name="indextts-compute", daemon=True)
        self._worker.start()

    def submit(self, request_id: str, execute: Callable) -> Future:
        with self._condition:
            if self._closed:
                raise QueueError("计算队列已经关闭", 503)
            if request_id in self._requests:
                raise QueueError(f"请求正在执行：{request_id}", 409)
            if len(self._pending) >= self.max_size:
                raise QueueError("计算队列已满", 503)
            request = Request(request_id, execute)
            self._requests[request_id] = request
            self._pending.append(request)
            self._condition.notify()
            return request.future

    def cancel(self, request_id: str) -> Future:
        with self._condition:
            if request_id not in self._requests:
                raise QueueError(f"没有正在执行或等待的请求：{request_id}", 404)
            request = self._requests[request_id]
            request.canceled.set()
            if request is not self._active:
                self._pending.remove(request)
                del self._requests[request_id]
                request.future.set_exception(CancelledError("请求已取消"))
            return request.future

    def close(self) -> None:
        with self._condition:
            self._closed = True
            for request in self._pending:
                request.future.set_exception(CancelledError("服务正在退出"))
                del self._requests[request.request_id]
            self._pending.clear()
            if self._active is not None:
                self._active.canceled.set()
            self._condition.notify_all()
        self._worker.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._closed)
                if self._closed:
                    return
                request = self._pending.popleft()
                self._active = request
            try:
                request.ensure_active()
                result = request.execute(request.ensure_active)
            except BaseException as error:
                request.future.set_exception(error)
            else:
                # 已完成持久化的请求不能被最后到达的取消信号反转。
                request.future.set_result(result)
            finally:
                with self._condition:
                    self._active = None
                    del self._requests[request.request_id]
