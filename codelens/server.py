"""Local-only HTTP & Server-Sent Events (SSE) Workbench for CodeLens V6.

Imports target repositories strictly as read-only text/AST data and streams live
agent step telemetry (`thinking`, `tool`, `compaction`, `validating`, `result`)
under a strict self-only Content-Security-Policy.
"""

from __future__ import annotations

import json
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Any
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .agent import analyze
from .model import BudgetGuard, ModelClient
from .repository import Repository

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], data_dir: str | Path | None = None) -> None:
        super().__init__(address, WorkbenchHandler)
        self.repositories: dict[str, Repository] = {}
        self.repo_lock = threading.Lock()
        self.analysis_slots = threading.BoundedSemaphore(2)
        self.import_slots = threading.BoundedSemaphore(2)
        self.data_dir = Path(data_dir or PROJECT_ROOT / "data").resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def import_repository(self, data: dict[str, Any]) -> dict[str, Any]:
        source = data.get("source", "sample")
        if source == "sample":
            path = PROJECT_ROOT / "sample_repo"
        elif source == "local":
            raw = data.get("path")
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("请输入本地仓库的绝对路径。")
            path = Path(raw.strip()).expanduser()
            if not path.is_absolute():
                raise ValueError("本地仓库必须使用绝对路径。")
        elif source == "github":
            url = data.get("url", "")
            if not isinstance(url, str) or not re.fullmatch(
                r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?/?", url
            ):
                raise ValueError("请输入公开 GitHub 仓库根地址，例如 https://github.com/owner/repo。")
            path = self.data_dir / f"repo-{uuid.uuid4().hex[:12]}"
            env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
            import shutil

            git_bin = os.environ.get("GIT_EXECUTABLE") or shutil.which("git")
            if not git_bin:
                for candidate in (
                    r"C:\Program Files\Git\cmd\git.exe",
                    r"C:\Program Files (x86)\Git\cmd\git.exe",
                ):
                    if Path(candidate).is_file():
                        git_bin = candidate
                        break
            if not git_bin:
                raise ValueError("未找到 Git，请先安装 Git 或直接导入本地仓库目录。")
            git_cmd = [
                git_bin,
                "-c", "credential.helper=",
                "-c", "core.hooksPath=",
                "-c", "protocol.file.allow=never",
                "-c", "http.followRedirects=false",
            ]
            if os.name == "nt":
                git_cmd.extend(["-c", "http.sslBackend=schannel"])
            git_cmd.extend(["clone", "--depth", "1", "--", url.rstrip("/"), str(path)])
            try:
                proc = subprocess.run(
                    git_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120,
                    env=env,
                    check=False,
                )
            except FileNotFoundError:
                raise ValueError("未找到 Git，请先安装 Git 或直接导入本地仓库目录。") from None
            except subprocess.TimeoutExpired:
                raise ValueError("GitHub 克隆超过 120 秒，请先本地克隆再导入。") from None
            if proc.returncode:
                raise ValueError("GitHub 克隆失败，请确认仓库公开且网络可用。") from None
        else:
            raise ValueError("未知的仓库导入来源。")

        repository = Repository(path)
        index = repository.list_files(limit=500)
        if not index["files"]:
            raise ValueError("目录中没有可读取的源码文件。")
        identifier = uuid.uuid4().hex
        with self.repo_lock:
            if len(self.repositories) >= 40:
                oldest = next(iter(self.repositories))
                self.repositories.pop(oldest, None)
            self.repositories[identifier] = repository

        return {
            "id": identifier,
            "name": repository.root.name,
            "path": str(repository.root),
            "source": source,
            "file_count": index["total_matching"],
            "directory_counts": index["directory_counts"],
            "files": index["files"],
            "truncated": index["truncated"],
        }


class WorkbenchHandler(BaseHTTPRequestHandler):
    server: AppServer

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress query-string path logging for privacy.
        pass

    def _security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )

    def _respond(
        self, status: int, body: Any, content_type: str = "application/json; charset=utf-8"
    ) -> None:
        raw = (
            body
            if isinstance(body, bytes)
            else json.dumps(body, ensure_ascii=False).encode("utf-8")
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self._security_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _allowed(self) -> bool:
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "") not in hosts:
            self._respond(403, {"error": "仅允许通过本机 127.0.0.1 / localhost 访问。"})
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{h}" for h in hosts}:
            self._respond(403, {"error": "拒绝跨站 Origin 请求。"})
            return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._respond(403, {"error": "拒绝跨站请求。"})
            return False
        return True

    def _repository(self, identifier: Any) -> Repository:
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("repository_id 必须为非空字符串。")
        with self.server.repo_lock:
            repository = self.server.repositories.get(identifier)
        if repository is None:
            raise KeyError("仓库不存在或会话已刷新，请重新导入仓库。")
        return repository

    def do_GET(self) -> None:
        if not self._allowed():
            return
        url = urllib.parse.urlsplit(self.path)
        try:
            if url.path == "/api/status":
                client = ModelClient()
                from .graph import HAS_LANGGRAPH

                self._respond(
                    200,
                    {
                        "engine": "LangGraph" if HAS_LANGGRAPH else "StateGraph-Native",
                        "model_available": client.available,
                        "model": client.model or None,
                        "version": __version__,
                    },
                )
            elif url.path == "/api/file":
                query = urllib.parse.parse_qs(url.query)
                repository = self._repository(query.get("repository_id", [""])[0])
                rel_path = query.get("path", [""])[0]
                start = int(query.get("start_line", ["1"])[0])
                end = int(query.get("end_line", [str(start + 139)])[0])
                if end - start >= 400:
                    raise ValueError("单次最多读取 400 行。")
                result = repository.read_file(rel_path, start, end)
                try:
                    result["outline"] = repository.outline_file(rel_path, max_symbols=80)["symbols"]
                except ValueError:
                    result["outline"] = []
                self._respond(200, result)
            else:
                assets = {
                    "/": "index.html",
                    "/index.html": "index.html",
                    "/app.js": "app.js",
                    "/styles.css": "styles.css",
                }
                if url.path not in assets:
                    self._respond(404, {"error": "页面不存在。"})
                    return
                asset_path = PROJECT_ROOT / "web" / assets[url.path]
                mime = mimetypes.guess_type(str(asset_path))[0] or "application/octet-stream"
                self._respond(200, asset_path.read_bytes(), mime + "; charset=utf-8")
        except KeyError as exc:
            self._respond(404, {"error": str(exc)})
        except (ValueError, OSError) as exc:
            self._respond(400, {"error": str(exc)[:500]})

    def do_POST(self) -> None:
        if not self._allowed():
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("请求必须使用 application/json。")
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 48_000:
                raise ValueError("请求体为空或超过 48 KB 上限。")
            try:
                data = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError):
                raise ValueError("请求体不是合法 JSON。") from None
            if not isinstance(data, dict):
                raise ValueError("JSON 请求体必须为对象。")

            route = urllib.parse.urlsplit(self.path).path
            if route == "/api/import":
                if not self.server.import_slots.acquire(blocking=False):
                    self._respond(429, {"error": "已有两个仓库正在导入，请稍后重试。"})
                    return
                try:
                    result = {"repository": self.server.import_repository(data)}
                finally:
                    self.server.import_slots.release()
                self._respond(200, result)
                return

            if route in {"/api/analyze", "/api/analyze/stream"}:
                repository = self._repository(data.get("repository_id", ""))
                if not self.server.analysis_slots.acquire(blocking=False):
                    self._respond(429, {"error": "已有两个分析任务运行中，请稍后重试。"})
                    return
                mode = str(data.get("mode", "bm25"))
                max_cost = float(data.get("max_cost_cny", 2.0))
                client = ModelClient(budget=BudgetGuard(max_requests=28, max_cost_cny=max_cost))

                if route == "/api/analyze":
                    try:
                        res = analyze(repository, data.get("issue", ""), mode=mode, model_client=client)
                        res["repository"] = {"id": data["repository_id"], "name": repository.root.name}
                    finally:
                        self.server.analysis_slots.release()
                    self._respond(200, res)
                    return

                # SSE Streaming Route
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Connection", "close")
                self._security_headers()
                self.end_headers()

                def send_sse(event_name: str, payload: dict[str, Any]) -> None:
                    msg = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()

                try:
                    res = analyze(
                        repository,
                        data.get("issue", ""),
                        mode=mode,
                        model_client=client,
                        on_event=lambda ev: send_sse("step", ev),
                    )
                    res["repository"] = {"id": data["repository_id"], "name": repository.root.name}
                    send_sse("result", res)
                except Exception as exc:
                    send_sse("error", {"error": str(exc)[:500]})
                finally:
                    self.server.analysis_slots.release()
                return

            self._respond(404, {"error": "未知 API 路径。"})
        except KeyError as exc:
            self._respond(404, {"error": str(exc)})
        except (ValueError, OSError) as exc:
            self._respond(400, {"error": str(exc)[:500]})
        except Exception as exc:
            self._respond(500, {"error": f"分析内部错误：{str(exc)[:300]}"})


def create_server(
    host: str = "127.0.0.1", port: int = 0, data_dir: str | Path | None = None
) -> AppServer:
    if host != "127.0.0.1":
        raise ValueError("安全策略限制仅绑定 127.0.0.1。")
    return AppServer((host, port), data_dir)
