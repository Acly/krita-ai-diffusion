from __future__ import annotations

import asyncio
import json
import os
from asyncio import Future
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

from PyQt6.QtCore import QBuffer, QByteArray, QFile, QUrl
from PyQt5.QtNetwork import (
    QNetworkAccessManager,
    QNetworkReply,
    QNetworkRequest,
    QSslError,
    QSslSocket,
    QTcpSocket,
)

from ..localization import translate as _
from ..util import client_logger as log


class NetworkError(Exception):
    code: int | QNetworkReply.NetworkError
    message: str
    url: str
    status: int | None = None
    data: dict | None = None

    def __init__(
        self,
        code: int | QNetworkReply.NetworkError,
        msg: str,
        url: str,
        status: int | None = None,
        data: dict | None = None,
    ):
        self.code = code
        self.message = msg
        self.url = url
        self.status = status
        self.data = data
        super().__init__(self, msg)

    def __str__(self):
        return self.message

    @staticmethod
    def from_reply(reply: QNetworkReply):
        code = reply.error()
        url = reply.url().toString()
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        if reply.isReadable():
            try:  # extract detailed information from the payload
                data = json.loads(reply.readAll().data())
                error = data.get("error", "Network error")
                return NetworkError(code, f"{error} ({reply.errorString()})", url, status, data)
            except Exception:
                try:
                    text = reply.readAll().data().decode("utf-8")
                    if text:
                        return NetworkError(code, f"{text} ({reply.errorString()})", url, status)
                except Exception:  # noqa
                    pass
        if code == QNetworkReply.NetworkError.OperationCanceledError:
            return NetworkError(
                code, "Connection timed out, the server took too long to respond", url
            )
        return NetworkError(code, reply.errorString(), url, status)


class OutOfMemoryError(NetworkError):
    def __init__(self, code, msg, url):
        super().__init__(code, msg, url)


class Disconnected(Exception):
    def __init__(self):
        super().__init__(self, "Disconnected")


class Request(NamedTuple):
    url: str
    future: asyncio.Future
    buffer: QBuffer | None = None


Headers = list[tuple[str, str]]

class _SocketPutRequest:
    def __init__(
        self,
        manager: "RequestManager",
        url: str,
        data: QByteArray,
        timeout: float | None,
        bearer: str | None,
        expect_continue: bool,
    ):
        self._manager = manager
        self._loop = asyncio.get_running_loop()
        self._url = QUrl(url)
        self._is_https = self._url.scheme().lower() == "https"
        self._data = bytes(data)
        self._timeout = timeout
        self._bearer = bearer
        self._expect_continue = expect_continue
        self._future = self._loop.create_future()

        self._socket = QSslSocket() if self._is_https else QTcpSocket()
        self._buffer = bytearray()
        self._headers_sent = False
        self._waiting_for_continue = False
        self._final_status: int | None = None
        self._final_headers: dict[str, str] = {}
        self._final_body = bytearray()
        self._final_content_length: int | None = None
        self._upload_started = False
        self._upload_offset = 0

        self._connect_signals()
        self._connect_socket()

    @property
    def future(self) -> asyncio.Future:
        return self._future

    def _connect_signals(self):
        if self._is_https and isinstance(self._socket, QSslSocket):
            self._socket.encrypted.connect(self._on_connected)
            self._socket.sslErrors.connect(self._on_ssl_errors)
        else:
            self._socket.connected.connect(self._on_connected)
        self._socket.readyRead.connect(self._on_ready_read)
        self._socket.bytesWritten.connect(self._on_bytes_written)
        self._socket.errorOccurred.connect(self._on_socket_error)
        self._socket.disconnected.connect(self._on_disconnected)

    def _connect_socket(self):
        host = self._url.host()
        default_port = 443 if self._is_https else 80
        port = self._url.port(default_port)
        if self._is_https and isinstance(self._socket, QSslSocket):
            log.debug(f"Connecting securely to {host}:{port} for PUT request")
            self._socket.connectToHostEncrypted(host, port)
        else:
            log.debug(f"Connecting to {host}:{port} for PUT request")
            self._socket.connectToHost(host, port)

    def _on_connected(self):
        log.debug(f"Connected to {self._url.host()} for PUT request")
        if self._future.done():
            return
        
        log.debug(f"Sending HTTP PUT request to {self._url.toString()}")
        path = self._url.path() or "/"
        if self._url.hasQuery():
            path += f"?{self._url.query()}"

        host = self._url.host()
        default_port = 443 if self._is_https else 80
        port = self._url.port(default_port)
        host_header = f"{host}:{port}" if port != default_port else host

        headers: list[tuple[str, str]] = [
            ("Host", host_header),
            ("User-Agent", "krita-ai-diffusion"),
            ("Accept", "*/*"),
            ("Content-Type", "application/octet-stream"),
            ("Content-Length", str(len(self._data))),
        ]
        if self._expect_continue:
            log.debug("Adding Expect: 100-continue header for PUT request")
            headers.append(("Expect", "100-continue"))

        headers.extend(self._manager.socket_headers(self._bearer))

        request = [f"PUT {path} HTTP/1.1"]
        request.extend([f"{k}: {v}" for k, v in headers])
        request_bytes = "\r\n".join(request).encode("utf-8") + b"\r\n\r\n"

        self._socket.write(request_bytes)
        self._headers_sent = True
        self._waiting_for_continue = self._expect_continue

        if self._expect_continue:
            # Some servers ignore Expect: 100-continue and expect the payload immediately.
            # Wait long enough for a round-trip even on slow internet/cloud connections.
            self._loop.call_later(2.0, self._ensure_upload_started)
        else:
            self._start_upload()
        if self._timeout is not None:
            self._loop.call_later(self._timeout, self._on_timeout)

    def _on_timeout(self):
        if self._future.done():
            return
        self._socket.abort()
        self._fail(
            NetworkError(
                int(QNetworkReply.NetworkError.TimeoutError),
                "Connection timed out, the server took too long to respond",
                self._url.toString(),
            )
        )

    def _ensure_upload_started(self):
        if self._future.done() or self._upload_started or self._final_status is not None:
            return
        self._start_upload()

    def _start_upload(self):
        if self._future.done() or self._upload_started or self._final_status is not None:
            return
        self._upload_started = True
        self._waiting_for_continue = False
        self._pump_upload()

    def _on_bytes_written(self, _count: int):
        if self._future.done() or not self._upload_started:
            return
        self._pump_upload()

    def _pump_upload(self):
        if self._future.done() or self._final_status is not None:
            return

        # Keep outgoing buffer bounded so incoming data can be processed quickly.
        max_inflight = 256 * 1024
        chunk_size = 64 * 1024

        log.debug(f"Upload pump for {self._url.toString()}: offset {self._upload_offset}/{len(self._data)} bytes, bytesToWrite={self._socket.bytesToWrite()}")
        while self._socket.bytesToWrite() < max_inflight and self._upload_offset < len(self._data):
            end = min(self._upload_offset + chunk_size, len(self._data))
            chunk = self._data[self._upload_offset : end]
            log.debug(f"Uploading chunk of size {len(chunk)} bytes at offset {self._upload_offset}/{len(self._data)} bytes.")
            self._upload_offset = end
            self._socket.write(chunk)
            log.debug(f"Chunk upload complete, offset {self._upload_offset}/{len(self._data)} bytes, bytesToWrite={self._socket.bytesToWrite()}")
        log.debug(f"Upload pump for {self._url.toString()} complete, offset {self._upload_offset}/{len(self._data)} bytes, bytesToWrite={self._socket.bytesToWrite()}")

    def _on_ready_read(self):
        if self._future.done():
            return

        self._buffer.extend(bytes(self._socket.readAll()))
        try:
            self._process_http_stream()
        except Exception as e:
            self._fail(e)

    def _process_http_stream(self):
        log.debug(f"Processing HTTP stream from {self._url.toString()}, buffer size {len(self._buffer)} bytes")
        while True:
            if self._final_status is None:
                parsed = self._try_parse_response_headers()
                if parsed is None:
                    return
                
                status, headers = parsed
                log.debug(f"Received HTTP response with status {status} from {self._url.toString()}")   
                if status == 100:
                    log.debug(f"Received 100 Continue from {self._url.toString()}")
                    self._waiting_for_continue = False
                    self._start_upload()
                    continue

                self._final_status = status
                self._final_headers = headers
                content_length = headers.get("content-length")
                if content_length is not None:
                    try:
                        self._final_content_length = int(content_length)
                    except ValueError:
                        self._final_content_length = None

            if self._final_content_length is None:
                log.debug(f"No Content-Length for response from {self._url.toString()}, buffering until disconnect")
                # Body length unknown; wait for disconnect to complete.
                self._final_body.extend(self._buffer)
                self._buffer.clear()
                return

            if len(self._buffer) < self._final_content_length:
                return

            self._final_body.extend(self._buffer[: self._final_content_length])
            del self._buffer[: self._final_content_length]
            self._complete_from_final_response()
            return

    def _try_parse_response_headers(self) -> tuple[int, dict[str, str]] | None:
        marker = self._buffer.find(b"\r\n\r\n")
        if marker < 0:
            return None

        raw_header = bytes(self._buffer[:marker])
        del self._buffer[: marker + 4]
        lines = raw_header.decode("latin-1", errors="replace").split("\r\n")
        if not lines or not lines[0].startswith("HTTP/"):
            raise RuntimeError(f"Invalid HTTP response from {self._url.toString()}")

        status_parts = lines[0].split(" ", 2)
        try:
            status = int(status_parts[1])
        except Exception as e:
            raise RuntimeError(f"Invalid HTTP status from {self._url.toString()}") from e

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
        return status, headers

    def _on_disconnected(self):
        if self._future.done():
            return

        if self._final_status is not None:
            self._final_body.extend(self._buffer)
            self._buffer.clear()
            self._complete_from_final_response()
            return

        self._fail(
            NetworkError(
                int(QNetworkReply.NetworkError.RemoteHostClosedError),
                "Connection closed before response was received",
                self._url.toString(),
            )
        )

    def _on_socket_error(self, _error: QTcpSocket.SocketError):
        if self._future.done():
            return

        # If final HTTP response was already seen, a disconnect error is expected.
        if self._final_status is not None:
            return

        self._fail(
            NetworkError(
                int(QNetworkReply.NetworkError.NetworkSessionFailedError),
                self._socket.errorString(),
                self._url.toString(),
            )
        )

    def _on_ssl_errors(self, errors: list[QSslError]):
        if self._future.done():
            return
        error_text = "; ".join(error.errorString() for error in errors) or "SSL handshake failed"
        self._fail(
            NetworkError(
                int(QNetworkReply.NetworkError.SslHandshakeFailedError),
                error_text,
                self._url.toString(),
            )
        )

    def _complete_from_final_response(self):
        if self._future.done() or self._final_status is None:
            log.warning(f"Attempted to complete request for {self._url.toString()} but final status is not set")
            return

        status = self._final_status
        data = bytes(self._final_body)
        log.debug(f"Final response from {self._url.toString()}: status {status}, body size {len(data)} bytes")
        if 200 <= status < 300:
            content_type = self._final_headers.get("content-type", "")
            if "application/json" in content_type:
                self._future.set_result(json.loads(data or b"{}"))
                log.debug(f"Parsed JSON response from {self._url.toString()}: {self._future.result()}")
            else:
                self._future.set_result(data)
            self._socket.abort()
            self._manager.release_socket_put(self)
            return

        msg = data.decode("utf-8", errors="replace") if data else f"HTTP {status}"
        self._fail(
            NetworkError(
                int(QNetworkReply.NetworkError.UnknownServerError),
                msg,
                self._url.toString(),
                status,
            )
        )

    def _fail(self, error: Exception):
        if not self._future.done():
            self._future.set_exception(error)
        self._socket.abort()
        self._manager.release_socket_put(self)

class RequestManager:
    def __init__(self):
        self._net = QNetworkAccessManager()
        self._net.finished.connect(self._finished)
        self._net.sslErrors.connect(self._handle_ssl_errors)
        self._requests: dict[QNetworkReply, Request] = {}
        self._upload_future: Future[tuple[int, int]] | None = None
        self._socket_puts: set[_SocketPutRequest] = set()
        self._additional_headers: list[tuple[bytes, bytes]] = []
        self._bearer_token: str | None = None

    def add_header(self, key: str, value: str):
        self._additional_headers.append((key.encode("utf-8"), value.encode("utf-8")))

    def set_auth(self, bearer: str):
        self._bearer_token = bearer

    def _prepare_request(self, url: str, timeout: float | None = None, bearer: str | None = None):
        request = QNetworkRequest(QUrl(url))
        request.setAttribute(
            QNetworkRequest.Attribute.RedirectPolicyAttribute,
            QNetworkRequest.RedirectPolicy.NoLessSafeRedirectPolicy,
        )
        bearer_token = bearer or self._bearer_token
        if bearer_token:
            request.setRawHeader(b"Authorization", f"Bearer {bearer_token}".encode())
        for key, value in self._additional_headers:
            request.setRawHeader(key, value)
        if timeout is not None:
            request.setTransferTimeout(int(timeout * 1000))
        return request

    def socket_headers(self, bearer: str | None = None):
        headers: list[tuple[str, str]] = []
        bearer_token = bearer or self._bearer_token
        if bearer_token:
            headers.append(("Authorization", f"Bearer {bearer_token}"))
        for key, value in self._additional_headers:
            headers.append((key.decode("utf-8"), value.decode("utf-8")))
        return headers

    def release_socket_put(self, request: _SocketPutRequest):
        self._socket_puts.discard(request)

    def http(
        self,
        method,
        url: str,
        data: dict | QByteArray | bytes | None = None,
        timeout: float | None = None,
        bearer: str | None = None,
    ):
        self._cleanup()

        request = self._prepare_request(url, timeout, bearer)

        assert method in ["GET", "POST", "PUT", "HEAD"]
        if method == "POST":
            data = data or {}
            data_bytes = QByteArray(json.dumps(data).encode("utf-8"))
            request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
            request.setHeader(QNetworkRequest.KnownHeaders.ContentLengthHeader, data_bytes.size())
            reply = self._net.post(request, data_bytes)
        elif method == "PUT":
            if isinstance(data, bytes):
                data = QByteArray(data)
            assert isinstance(data, QByteArray)
            request.setHeader(
                QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/octet-stream"
            )
            request.setHeader(QNetworkRequest.KnownHeaders.ContentLengthHeader, data.size())
            reply = self._net.put(request, data)
        elif method == "HEAD":
            reply = self._net.head(request)
        else:
            reply = self._net.get(request)

        assert reply is not None, f"Network request for {url} failed: reply is None"
        future = asyncio.get_running_loop().create_future()
        self._requests[reply] = Request(url, future)
        return future

    def get(self, url: str, timeout: float | None = None, bearer: str | None = None):
        return self.http("GET", url, timeout=timeout, bearer=bearer)

    def post(self, url: str, data: dict, bearer: str | None = None):
        return self.http("POST", url, data, bearer=bearer)

    def put(
        self,
        url: str,
        data: QByteArray | bytes,
        timeout: float | None = None,
        use_socket: bool = False,
        expect_continue: bool = False,
        bearer: str | None = None,
    ):
        # When Expect: 100-continue is requested, prefer socket transport so early
        # final responses can be handled before full payload upload.
        if use_socket or expect_continue:
            return self.put_socket(
                url,
                data,
                timeout=timeout,
                bearer=bearer,
                expect_continue=expect_continue,
            )
        if not isinstance(data, QByteArray):
            data = QByteArray(bytes(data))
        return self.http("PUT", url, data, timeout=timeout, bearer=bearer)

    def put_socket(
        self,
        url: str,
        data: QByteArray | bytes,
        timeout: float | None = None,
        bearer: str | None = None,
        expect_continue: bool = True,
    ):
        self._cleanup()
        if not isinstance(data, QByteArray):
            data = QByteArray(bytes(data))
        assert isinstance(data, QByteArray)

        request = _SocketPutRequest(self, url, data, timeout, bearer, expect_continue)
        self._socket_puts.add(request)
        return request.future

    def head(self, url: str, timeout: float | None = None, bearer: str | None = None):
        return self.http("HEAD", url, timeout=timeout, bearer=bearer)

    async def upload(self, url: str, data: QByteArray | bytes, sha256: str | None = None):
        self._cleanup()
        if isinstance(data, bytes):
            data = QByteArray(data)
        assert isinstance(data, QByteArray)

        request = QNetworkRequest(QUrl(url))
        request.setAttribute(
            QNetworkRequest.Attribute.RedirectPolicyAttribute,
            QNetworkRequest.RedirectPolicy.NoLessSafeRedirectPolicy,
        )
        if sha256:
            request.setRawHeader(b"x-amz-checksum-sha256", sha256.encode("utf-8"))
        request.setHeader(
            QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/octet-stream"
        )
        request.setHeader(QNetworkRequest.KnownHeaders.ContentLengthHeader, data.size())
        reply = self._net.put(request, data)
        assert reply is not None, f"Network request for {url} failed: reply is None"

        reply.uploadProgress.connect(self._upload_progress)
        self._upload_future = asyncio.get_running_loop().create_future()
        finished_future = asyncio.get_running_loop().create_future()
        self._requests[reply] = Request(url, finished_future)
        while self._upload_future is not None:
            fut = next(asyncio.as_completed([self._upload_future, finished_future]))
            progress = await fut
            if isinstance(progress, tuple) and progress[0] != progress[1]:
                self._upload_future = asyncio.get_running_loop().create_future()
                yield progress
            else:
                yield (len(data), len(data))
                break

    def download(self, url: str, timeout: float | None = None):
        self._cleanup()
        request = self._prepare_request(url, timeout)
        reply = self._net.get(request)
        assert reply is not None, f"Network request for {url} failed: reply is None"

        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.WriteOnly)

        def write(bytes_received, bytes_total):
            buffer.write(reply.readAll().data())

        future = asyncio.get_running_loop().create_future()
        tracker = Request(url, future, buffer)
        reply.downloadProgress.connect(write)
        self._requests[reply] = tracker
        return future

    def _upload_progress(self, bytes_sent: int, bytes_total: int):
        if bytes_total == 0:
            return
        if self._upload_future is None or self._upload_future.done():
            return
        if not self._upload_future.cancelled():
            self._upload_future.set_result((bytes_sent, bytes_total))
        self._upload_future = None

    def _finished(self, reply: QNetworkReply):
        future = None
        try:
            code = reply.error()
            tracker = self._requests[reply]
            future = tracker.future
            if future.cancelled():
                return  # operation was cancelled, discard result
            if code == QNetworkReply.NetworkError.NoError:
                if tracker.buffer is not None:
                    tracker.buffer.write(reply.readAll().data())
                    future.set_result(tracker.buffer.data())
                else:
                    content_type = reply.header(QNetworkRequest.KnownHeaders.ContentTypeHeader)
                    data = reply.readAll().data()
                    if content_type and ("application/json" in content_type):
                        future.set_result(json.loads(data))
                    else:
                        future.set_result(data)
            else:
                future.set_exception(NetworkError.from_reply(reply))
        except Exception as e:
            if future is not None:
                future.set_exception(e)

    def _cleanup(self):
        self._requests = {
            reply: request for reply, request in self._requests.items() if not reply.isFinished()
        }

    def _handle_ssl_errors(self, reply: QNetworkReply, errors: list[QSslError]):
        for error in errors:
            log.warning(f"SSL error: {error.errorString()} [{error.error()}]")


class DownloadProgress(NamedTuple):
    received: float  # in mb
    total: float  # in mb
    speed: float  # in mb/s
    value: float  # in [0, 1]


class DownloadHelper:
    _initial = 0.0
    _total = 0.0
    _received = 0.0
    _time: datetime | None = None

    def __init__(self, resume_from: int = 0):
        self._initial = resume_from / 10**6

    def update(self, received_bytes: int, total_bytes: int = 0):
        received = received_bytes / 10**6
        total = total_bytes / 10**6
        diff = received - self._received
        now = datetime.now(timezone.utc)
        speed = 0
        self._received = received
        self._total = max(self._total, total)
        if self._time is not None:
            speed = diff / max((now - self._time).total_seconds(), 0.0001)
        self._time = now
        current = self._initial + self._received
        total = 0
        progress = -1
        if self._total > 0:
            total = self._initial + self._total
            progress = current / total
        return DownloadProgress(current, total, speed, progress)

    def final(self):
        return DownloadProgress(self._initial + self._received, self._initial + self._total, 0, 1)

    def seconds_since_last_update(self):
        if self._time is None:
            return 0
        return (datetime.now(timezone.utc) - self._time).total_seconds()


def _write_file_chunks(file: QFile, reply: QNetworkReply):
    chunk_size = 4 * (1024**2)
    while not reply.atEnd():
        data = reply.read(chunk_size)
        file.write(data)


async def _try_download(network: QNetworkAccessManager, url: str, path: Path):
    out_file = QFile(str(path) + ".part")
    rwa = QFile.OpenModeFlag.ReadOnly | QFile.OpenModeFlag.WriteOnly | QFile.OpenModeFlag.Append
    if not out_file.open(rwa):
        raise RuntimeError(
            _("Error during download: could not open {path} for writing", path=out_file.fileName())
        )

    request = QNetworkRequest(QUrl(_map_host(url)))
    request.setAttribute(
        QNetworkRequest.Attribute.RedirectPolicyAttribute,
        QNetworkRequest.RedirectPolicy.NoLessSafeRedirectPolicy,
    )
    if out_file.size() > 0:
        log.info(f"Found {path}.part, resuming download from {out_file.size()} bytes")
        request.setRawHeader(b"Range", f"bytes={out_file.size()}-".encode())
    reply = network.get(request)
    assert reply is not None, f"Network request for {url} failed: reply is None"

    progress_future = asyncio.get_running_loop().create_future()
    finished_future = asyncio.get_running_loop().create_future()
    progress_helper = DownloadHelper(resume_from=out_file.size())

    def handle_progress(bytes_received, bytes_total):
        _write_file_chunks(out_file, reply)
        result = progress_helper.update(bytes_received, bytes_total)
        if not progress_future.done():
            progress_future.set_result(result)

    def handle_finished():
        _write_file_chunks(out_file, reply)
        out_file.close()
        if finished_future.cancelled():
            return  # operation was cancelled, discard result
        if reply.error() == QNetworkReply.NetworkError.NoError:
            finished_future.set_result(path)
        elif reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) == 416:
            # 416 = Range Not Satisfiable
            finished_future.set_exception(NetworkError(416, "Resume not supported", url))
        else:
            finished_future.set_exception(NetworkError.from_reply(reply))

    reply.downloadProgress.connect(handle_progress)
    reply.finished.connect(handle_finished)

    while not reply.isFinished():
        await asyncio.wait([progress_future, finished_future], return_when=asyncio.FIRST_COMPLETED)
        if progress_future.done():
            progress = progress_future.result()
            yield progress
            await asyncio.sleep(0.02)  # don't starve UI
            progress_future = asyncio.get_running_loop().create_future()

        if progress_helper.seconds_since_last_update() > 30:
            reply.abort()
            raise NetworkError(
                QNetworkReply.NetworkError.TimeoutError,
                "Connection timed out, the server took too long to respond",
                url,
            )

    if e := finished_future.exception():
        raise e

    out_file.rename(str(path))
    yield progress_helper.final()


async def download(network: QNetworkAccessManager, url: str, path: Path):
    for retry in range(3, 0, -1):
        try:
            async for progress in _try_download(network, url, path):
                yield progress
            break
        except NetworkError as e:
            if e.code == 416:  # Range Not Satisfiable
                log.info("Download received code 416: Resume not supported, restarting")
                QFile.remove(str(path) + ".part")
            elif e.code in [
                QNetworkReply.NetworkError.RemoteHostClosedError,
                QNetworkReply.NetworkError.TemporaryNetworkFailureError,
                QNetworkReply.NetworkError.TimeoutError,
            ]:
                log.warning(f"Download interrupted: {e}")
                if retry == 1:
                    raise
                await asyncio.sleep(1)
            else:
                raise NetworkError(e.code, _("Failed to download") + f" {url}: {e.message}", url)
        except Exception as e:
            raise RuntimeError(_("Failed to download") + f" {url}: {e}") from e

        log.info(f"Retrying download of {url}, {retry - 1} attempts left")


HOSTMAP_LOCAL = {  # for testing
    "https://huggingface.co": "http://localhost:51222",
    "https://civitai.com": "http://localhost:51222",
}
HOSTMAP = HOSTMAP_LOCAL if os.environ.get("HOSTMAP") else {}


def _map_host(url: str):
    for host, mapped in HOSTMAP.items():
        if url.startswith(host):
            return mapped + url[len(host) :]
    return url
