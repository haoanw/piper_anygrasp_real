"""让 Brain 在另一个进程里算：它忙的时候，控制手臂的这一边每 20 毫秒一次的节拍不受影响。

两边都用同一种问法：ask(方法名, 参数...) 立刻返回一个 Later，算好以后从里面取结果。
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Protocol

from .brain import Brain
from .config import BenchConfig


class Later(Protocol):
    """以后才有的结果。"""

    def done(self) -> bool: ...
    def result(self) -> Any: ...


class Ready:
    """已经有了的结果（或者出的错）。"""

    def __init__(self, value: Any = None, error: Exception | None = None) -> None:
        self.value, self.error = value, error

    @classmethod
    def of(cls, fn, *args: Any, **kw: Any) -> "Ready":
        try:
            return cls(fn(*args, **kw))
        except Exception as exc:
            return cls(error=exc)

    def done(self) -> bool:
        return True

    def result(self) -> Any:
        if self.error is not None:
            raise self.error
        return self.value


class SameProcess:
    """不另开进程，问的时候就地算完：命令行离线规划用。"""

    def __init__(self, cfg: BenchConfig) -> None:
        self.brain = Brain(cfg)

    def ask(self, what: str, *args: Any, **kw: Any) -> Later:
        return Ready.of(getattr(self.brain, what), *args, **kw)

    def close(self) -> None:
        pass


_brain: Brain | None = None


def _wake(cfg: BenchConfig, parent: int) -> None:
    global _brain

    def leave_with_parent() -> None:          # 主程序没了就跟着退出，不占着显存
        while os.getppid() == parent:
            time.sleep(1.0)
        os._exit(0)

    threading.Thread(target=leave_with_parent, daemon=True).start()
    _brain = Brain(cfg)


def _answer(what: str, args: tuple, kw: dict[str, Any]) -> Any:
    return getattr(_brain, what)(*args, **kw)


class OtherProcess:
    """在一个单独的进程里算，按问的先后一件一件来。"""

    def __init__(self, cfg: BenchConfig) -> None:
        self.cfg = cfg
        self._start()

    def _start(self) -> None:
        self._pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), initializer=_wake, initargs=(self.cfg, os.getpid()))
        self.warm: Future = self._pool.submit(_answer, "warm_up", (), {})

    def ask(self, what: str, *args: Any, **kw: Any) -> Later:
        try:
            return self._pool.submit(_answer, what, args, kw)
        except BrokenProcessPool:
            self._start()                     # 它挂了（多半是内存不够）：重开一个。之前认过的都没了，要重新拍照
            return Ready(error=RuntimeError("识别和规划的进程出错退出了，已经重开，请再点一次"))

    def close(self) -> None:
        workers = list((getattr(self._pool, "_processes", None) or {}).values())
        self._pool.shutdown(wait=False, cancel_futures=True)
        for p in workers:
            p.terminate()
