from __future__ import annotations

import json
import queue
import subprocess
import threading
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any

from .errors import KordocProcessError


REQUIRED_CAPABILITIES = frozenset(
    {"parse", "options", "transport.images.files"}
)


class KordocProcess:
    """Serialize requests through one restartable Kordoc protocol-v2 worker."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        expected_version: str,
        timeout_seconds: float,
        startup_timeout_seconds: float = 5.0,
    ) -> None:
        if not command or any(not str(part).strip() for part in command):
            raise ValueError("Kordoc command must not be empty")
        if timeout_seconds <= 0 or startup_timeout_seconds <= 0:
            raise ValueError("Kordoc timeouts must be positive")
        self.command = tuple(str(part) for part in command)
        self.expected_version = expected_version
        self.timeout_seconds = timeout_seconds
        self.startup_timeout_seconds = startup_timeout_seconds
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._start()

    def _start(self) -> None:
        try:
            process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="strict",
                bufsize=1,
            )
        except OSError as exc:
            raise KordocProcessError("Kordoc process could not be started") from exc
        self._process = process
        self._lines = queue.Queue()
        self._reader = threading.Thread(
            target=self._read_lines,
            args=(process,),
            name="kordoc-stdout",
            daemon=True,
        )
        self._reader.start()
        try:
            ready = self._read_json(self.startup_timeout_seconds)
            capabilities = set(ready.get("capabilities", ()))
            if (
                ready.get("ready") is not True
                or ready.get("version") != self.expected_version
                or ready.get("protocol") != 2
                or not REQUIRED_CAPABILITIES.issubset(capabilities)
            ):
                raise KordocProcessError("Kordoc handshake is incompatible")
        except KordocProcessError:
            self._discard_process()
            raise
        except (EOFError, TimeoutError, ValueError, TypeError):
            self._discard_process()
            raise KordocProcessError("Kordoc handshake is incompatible") from None

    def _read_lines(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                self._lines.put(line)
        finally:
            self._lines.put(None)

    def _read_json(self, timeout: float) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError from exc
        if line is None:
            raise EOFError
        try:
            value = json.loads(line)
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError from exc
        if not isinstance(value, dict):
            raise ValueError
        return value

    def request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._process is None:
                self._start()
            process = self._process
            assert process is not None and process.stdin is not None
            request_id = self._next_id
            self._next_id += 1
            message = {**payload, "id": request_id}
            try:
                process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
                process.stdin.flush()
                response = self._read_json(self.timeout_seconds)
                if response.get("id") != request_id:
                    raise ValueError
                return response
            except (BrokenPipeError, EOFError, TimeoutError, ValueError, OSError):
                self._discard_process()
                raise KordocProcessError(
                    "Kordoc process did not return a valid response"
                ) from None

    def _discard_process(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            with suppress(OSError):
                process.terminate()
            with suppress(OSError, subprocess.TimeoutExpired):
                process.wait(timeout=1)
            if process.poll() is None:
                with suppress(OSError):
                    process.kill()
                with suppress(OSError, subprocess.TimeoutExpired):
                    process.wait(timeout=1)
        if process.stdin is not None:
            with suppress(OSError):
                process.stdin.close()
        if process.stdout is not None:
            with suppress(OSError):
                process.stdout.close()

    def close(self) -> None:
        with self._lock:
            process = self._process
            if process is None:
                return
            if process.poll() is None and process.stdin is not None:
                try:
                    process.stdin.write('{"cmd":"quit"}\n')
                    process.stdin.flush()
                    process.wait(timeout=1)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    pass
            self._discard_process()

    def __enter__(self) -> KordocProcess:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
