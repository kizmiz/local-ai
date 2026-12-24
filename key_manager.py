#!/usr/bin/env python3
"""Per-user/per-agent API key manager, web UI, and streaming OpenAI proxy.

Stores only SHA-256 hashes of issued keys in SQLite (chmod 0600).
SGLang/vLLM stays bound to 127.0.0.1:<upstream-port> with an internal key;
this gateway sits in front on <host>:<port>, validates per-user Bearer keys,
tracks request counts, streams SSE responses without buffering, and serves a
minimal admin-token-protected UI at /keys (plus SSH CLI commands).

CLI examples:
  # Issue a key over SSH
  python3 key_manager.py issue --name agent-01

  # List keys
  python3 key_manager.py list

  # Revoke a key by ID or name
  python3 key_manager.py revoke agent-01

  # Run gateway proxy + UI
  python3 key_manager.py serve \
    --port 30000 --upstream-port 30001 \
    --upstream-api-key INTERNAL_KEY \
    --admin-token ADMIN_SECRET \
    --model Muse-Glimmer-1.5-30B-NVFP4
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import http.server
import json
import os
import secrets
import shlex
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlparse

DEFAULT_DB = "/tmp/local-ai-deploy/keys.db"
DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB
DEFAULT_RATE_LIMIT_RPM = 120
ADMIN_MAX_FAILURES = 5
ADMIN_LOCKOUT_SECONDS = 60
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class KeyStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        try:
            self.db_path.chmod(0o600)
        except OSError:
            pass

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    revoked_at TEXT,
                    request_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at TEXT
                )
                """
            )
            self._conn.commit()

    def issue(self, name: str) -> Dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Key name cannot be empty.")
        raw_key = "lai-" + secrets.token_urlsafe(32)
        prefix = raw_key[:12]
        digest = hash_key(raw_key)
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO api_keys (name, prefix, key_hash, created_at) VALUES (?, ?, ?, ?)",
                (clean_name, prefix, digest, now),
            )
            self._conn.commit()
            key_id = int(cur.lastrowid)
        return {
            "id": key_id,
            "name": clean_name,
            "prefix": prefix,
            "api_key": raw_key,
            "created_at": now,
        }

    def list_keys(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, name, prefix, created_at, revoked_at, request_count, last_used_at
                FROM api_keys
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def revoke(self, identifier: str) -> int:
        now = utc_now_iso()
        with self._lock:
            if identifier.isdigit():
                cur = self._conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                    (now, int(identifier)),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE name = ? AND revoked_at IS NULL",
                    (now, identifier),
                )
            self._conn.commit()
            return int(cur.rowcount)

    def verify_and_touch(self, raw_key: str) -> Optional[Dict[str, Any]]:
        if not raw_key:
            return None
        digest = hash_key(raw_key)
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, key_hash, revoked_at FROM api_keys WHERE key_hash = ?",
                (digest,),
            ).fetchone()
            if not row:
                return None
            if not hmac.compare_digest(row["key_hash"], digest):
                return None
            if row["revoked_at"] is not None:
                return None
            now = utc_now_iso()
            self._conn.execute(
                "UPDATE api_keys SET request_count = request_count + 1, last_used_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            self._conn.commit()
            return {"id": row["id"], "name": row["name"]}


UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Local AI — API Key Manager</title>
  <style>
    :root { color-scheme: dark; --bg:#0f1115; --card:#171a21; --border:#2a303c; --text:#e6e9ef; --muted:#9aa4b2; --accent:#4f8cff; --danger:#e5534b; --ok:#3fb950; }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 32px 16px; font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
    .wrap { max-width: 860px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 22px; }
    p.sub { margin: 0 0 24px; color: var(--muted); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 18px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
    input[type="text"], input[type="password"] { flex: 1; min-width: 220px; padding: 9px 12px; border-radius: 7px; border: 1px solid var(--border); background: #0c0e12; color: var(--text); font: inherit; }
    button { padding: 9px 15px; border-radius: 7px; border: 1px solid transparent; background: var(--accent); color: #fff; font: inherit; font-weight: 600; cursor: pointer; }
    button.sec { background: transparent; border-color: var(--border); color: var(--text); }
    button.danger { background: var(--danger); padding: 5px 10px; font-size: 12px; }
    .hidden { display: none; }
    .notice { padding: 12px; border-radius: 8px; border: 1px solid var(--ok); background: rgba(63,185,80,0.08); margin-top: 14px; }
    .err { color: #ff7b72; margin-top: 10px; font-size: 13px; }
    code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }
    pre { margin: 10px 0 0; padding: 10px; border-radius: 7px; background: #0c0e12; border: 1px solid var(--border); overflow-x: auto; white-space: pre-wrap; word-break: break-all; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--border); font-size: 13px; }
    th { color: var(--muted); font-weight: 600; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11.5px; }
    .badge.active { background: rgba(63,185,80,0.16); color: var(--ok); }
    .badge.revoked { background: rgba(229,83,75,0.16); color: #ff7b72; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Local AI — API Key Manager</h1>
    <p class="sub">Issue and revoke OpenAI-compatible Bearer keys for this instance.</p>

    <div id="auth-card" class="card">
      <div class="row">
        <input id="admin-token" type="password" placeholder="Enter admin token (from terminal / endpoint.json)" autocomplete="off" />
        <button id="unlock-btn">Unlock</button>
      </div>
      <div id="auth-err" class="err hidden"></div>
    </div>

    <div id="panel" class="hidden">
      <div class="card">
        <div class="row">
          <input id="key-name" type="text" placeholder="Label (e.g. alice, agent-01, staging)" />
          <button id="issue-btn">Issue API Key</button>
          <button id="refresh-btn" class="sec">Refresh</button>
          <button id="lock-btn" class="sec">Lock</button>
        </div>
        <div id="panel-err" class="err hidden"></div>
        <div id="issued-box" class="notice hidden">
          <div class="row" style="justify-content: space-between;">
            <strong>New key created — copy it now (shown only once):</strong>
            <button id="copy-key-btn" class="sec">Copy Key</button>
          </div>
          <pre id="issued-key"></pre>
          <pre id="issued-curl"></pre>
        </div>
      </div>

      <div class="card">
        <strong>Issued Keys</strong>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Name</th>
              <th>Prefix</th>
              <th>Status</th>
              <th>Requests</th>
              <th>Last Used</th>
              <th></th>
            </tr>
          </thead>
          <tbody id="keys-body"></tbody>
        </table>
      </div>
    </div>
  </div>

<script>
(() => {
  const SKEY = "local_ai_admin_token";
  const authCard = document.getElementById("auth-card");
  const panel = document.getElementById("panel");
  const tokenInput = document.getElementById("admin-token");
  const authErr = document.getElementById("auth-err");
  const panelErr = document.getElementById("panel-err");
  const issuedBox = document.getElementById("issued-box");
  const issuedKey = document.getElementById("issued-key");
  const issuedCurl = document.getElementById("issued-curl");
  const keysBody = document.getElementById("keys-body");
  let lastIssuedKey = "";
  let servedModel = "";

  function getToken() { return sessionStorage.getItem(SKEY) || ""; }
  function showErr(el, msg) { el.textContent = msg; el.classList.remove("hidden"); }
  function clearErr(el) { el.textContent = ""; el.classList.add("hidden"); }

  async function api(path, opts = {}) {
    const headers = Object.assign({}, opts.headers || {}, {
      "X-Admin-Token": getToken(),
      "Content-Type": "application/json",
    });
    const res = await fetch(path, Object.assign({}, opts, { headers }));
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error((data.error && data.error.message) || ("HTTP " + res.status));
    return data;
  }

  function renderKeys(rows) {
    keysBody.replaceChildren();
    if (!rows.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.style.color = "#9aa4b2";
      td.textContent = "No API keys issued yet.";
      tr.appendChild(td);
      keysBody.appendChild(tr);
      return;
    }
    for (const r of rows) {
      const tr = document.createElement("tr");
      const cols = [
        String(r.id),
        r.name,
        r.prefix + "...",
      ];
      for (const val of cols) {
        const td = document.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      }
      const stTd = document.createElement("td");
      const badge = document.createElement("span");
      const active = !r.revoked_at;
      badge.className = "badge " + (active ? "active" : "revoked");
      badge.textContent = active ? "active" : "revoked";
      stTd.appendChild(badge);
      tr.appendChild(stTd);

      const reqTd = document.createElement("td");
      reqTd.textContent = String(r.request_count || 0);
      tr.appendChild(reqTd);

      const usedTd = document.createElement("td");
      usedTd.textContent = r.last_used_at || "never";
      tr.appendChild(usedTd);

      const actTd = document.createElement("td");
      if (active) {
        const btn = document.createElement("button");
        btn.className = "danger";
        btn.textContent = "Revoke";
        btn.addEventListener("click", async () => {
          clearErr(panelErr);
          try {
            await api("/api/keys/" + r.id + "/revoke", { method: "POST" });
            await refresh();
          } catch (e) { showErr(panelErr, e.message); }
        });
        actTd.appendChild(btn);
      }
      tr.appendChild(actTd);
      keysBody.appendChild(tr);
    }
  }

  async function refresh() {
    const data = await api("/api/keys");
    servedModel = data.model || "";
    renderKeys(data.keys || []);
  }

  async function unlock(tok) {
    clearErr(authErr);
    sessionStorage.setItem(SKEY, tok);
    try {
      await refresh();
      authCard.classList.add("hidden");
      panel.classList.remove("hidden");
    } catch (e) {
      sessionStorage.removeItem(SKEY);
      showErr(authErr, "Invalid admin token or server error: " + e.message);
    }
  }

  document.getElementById("unlock-btn").addEventListener("click", () => {
    unlock(tokenInput.value.trim());
  });
  tokenInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") unlock(tokenInput.value.trim());
  });
  document.getElementById("lock-btn").addEventListener("click", () => {
    sessionStorage.removeItem(SKEY);
    issuedBox.classList.add("hidden");
    panel.classList.add("hidden");
    authCard.classList.remove("hidden");
    tokenInput.value = "";
  });
  document.getElementById("refresh-btn").addEventListener("click", () => {
    clearErr(panelErr);
    refresh().catch((e) => showErr(panelErr, e.message));
  });
  document.getElementById("issue-btn").addEventListener("click", async () => {
    clearErr(panelErr);
    const name = document.getElementById("key-name").value.trim() || "unnamed";
    try {
      const data = await api("/api/keys", {
        method: "POST",
        body: JSON.stringify({ name }),
      });
      lastIssuedKey = data.api_key;
      issuedKey.textContent = data.api_key;
      const baseUrl = window.location.origin + "/v1";
      const model = servedModel || "<model>";
      issuedCurl.textContent =
        "curl " + baseUrl + "/chat/completions \\\n" +
        '  -H "Authorization: Bearer ' + data.api_key + '" \\\n' +
        '  -H "Content-Type: application/json" \\\n' +
        "  -d '{\"model\":\"" + model + "\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}'";
      issuedBox.classList.remove("hidden");
      document.getElementById("key-name").value = "";
      await refresh();
    } catch (e) {
      showErr(panelErr, e.message);
    }
  });
  document.getElementById("copy-key-btn").addEventListener("click", async () => {
    if (!lastIssuedKey) return;
    await navigator.clipboard.writeText(lastIssuedKey);
  });

  if (getToken()) unlock(getToken());
})();
</script>
</body>
</html>
"""


class SlidingWindowLimiter:
    """Thread-safe per-key sliding-window RPM rate limiter."""

    def __init__(self, rpm: int, window_s: float = 60.0) -> None:
        self.rpm = max(0, int(rpm))
        self.window_s = window_s
        self._lock = threading.Lock()
        self._events: Dict[int, Deque[float]] = {}

    def allow(self, key_id: int) -> Tuple[bool, int]:
        if self.rpm <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - self.window_s
        with self._lock:
            dq = self._events.setdefault(key_id, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.rpm:
                retry_after = max(1, int(self.window_s - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0


class AdminLockout:
    """Locks out a client IP temporarily after repeated failed admin-token attempts."""

    def __init__(
        self, max_failures: int = ADMIN_MAX_FAILURES, window_s: float = ADMIN_LOCKOUT_SECONDS
    ) -> None:
        self.max_failures = max_failures
        self.window_s = window_s
        self._lock = threading.Lock()
        self._failures: Dict[str, Deque[float]] = {}

    def check_locked(self, client_ip: str) -> int:
        now = time.monotonic()
        cutoff = now - self.window_s
        with self._lock:
            dq = self._failures.get(client_ip)
            if not dq:
                return 0
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                del self._failures[client_ip]
                return 0
            if len(dq) >= self.max_failures:
                return max(1, int(self.window_s - (now - dq[0])) + 1)
            return 0

    def record_failure(self, client_ip: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_s
        with self._lock:
            dq = self._failures.setdefault(client_ip, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            dq.append(now)

    def clear(self, client_ip: str) -> None:
        with self._lock:
            self._failures.pop(client_ip, None)


class AuditLogger:
    """Append-only JSONL audit log (never records prompt text or raw API keys)."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                self.path.touch()
            try:
                self.path.chmod(0o600)
            except OSError:
                pass

    def write(self, event: Dict[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(event, separators=(",", ":")) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fp:
                fp.write(line)


class IdleTracker:
    """Thread-safe tracker for /v1/* inactivity (ignores /health probes)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_activity = time.monotonic()
        self._active_requests = 0

    def touch(self) -> None:
        with self._lock:
            self._last_activity = time.monotonic()

    def request_started(self) -> None:
        with self._lock:
            self._active_requests += 1
            self._last_activity = time.monotonic()

    def request_finished(self) -> None:
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            self._last_activity = time.monotonic()

    def snapshot(self) -> Tuple[int, float]:
        with self._lock:
            if self._active_requests > 0:
                return self._active_requests, 0.0
            return 0, max(0.0, time.monotonic() - self._last_activity)


def make_handler(
    store: KeyStore,
    upstream_host: str,
    upstream_port: int,
    upstream_api_key: Optional[str],
    admin_token: str,
    model_name: str,
    *,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    rate_limit_rpm: int = DEFAULT_RATE_LIMIT_RPM,
    audit_log_path: Optional[Path] = None,
    idle_tracker: Optional[IdleTracker] = None,
):
    limiter = SlidingWindowLimiter(rate_limit_rpm)
    lockout = AdminLockout()
    audit = AuditLogger(audit_log_path)

    class GatewayHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[key_manager] {self.address_string()} - {fmt % args}\n")

        def _client_ip(self) -> str:
            cf_ip = self.headers.get("CF-Connecting-IP", "").strip()
            if cf_ip:
                return cf_ip
            return self.client_address[0] if self.client_address else "unknown"

        def _send_json(
            self, code: int, obj: Dict[str, Any], *, extra_headers: Optional[Dict[str, str]] = None
        ) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _read_bounded_body(self, limit: int) -> Tuple[Optional[bytes], Optional[Tuple[int, str]]]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None or raw_len.strip() == "":
                return b"", None
            try:
                length = int(raw_len)
            except ValueError:
                return None, (400, "Invalid Content-Length header.")
            if length < 0:
                return None, (400, "Negative Content-Length header.")
            if limit > 0 and length > limit:
                return None, (413, f"Request body exceeds maximum size of {limit} bytes.")
            return (self.rfile.read(length) if length > 0 else b""), None

        def _extract_bearer(self) -> str:
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            return ""

        def _is_admin(self) -> bool:
            if not admin_token:
                return False
            supplied = self.headers.get("X-Admin-Token", "").strip() or self._extract_bearer()
            if not supplied:
                return False
            return hmac.compare_digest(supplied, admin_token)

        def _audit(
            self,
            *,
            path: str,
            status: int,
            start_t: float,
            key_info: Optional[Dict[str, Any]] = None,
            note: Optional[str] = None,
        ) -> None:
            event: Dict[str, Any] = {
                "ts": utc_now_iso(),
                "client_ip": self._client_ip(),
                "method": self.command,
                "path": path,
                "status": status,
                "duration_ms": round((time.perf_counter() - start_t) * 1000.0, 1),
            }
            if key_info:
                event["key_id"] = key_info["id"]
                event["key_name"] = key_info["name"]
            if note:
                event["note"] = note
            audit.write(event)

        def _handle_ui(self) -> None:
            body = UI_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _handle_admin_api(self, path: str, method: str, start_t: float) -> None:
            client_ip = self._client_ip()
            retry_after = lockout.check_locked(client_ip)
            if retry_after > 0:
                self._audit(path=path, status=429, start_t=start_t, note="admin_lockout")
                self._send_json(
                    429,
                    {"error": {"message": "Too many failed admin auth attempts. Try again later.", "type": "rate_limit_error"}},
                    extra_headers={"Retry-After": str(retry_after)},
                )
                return

            if not self._is_admin():
                lockout.record_failure(client_ip)
                self._audit(path=path, status=401, start_t=start_t, note="admin_auth_failed")
                self._send_json(
                    401,
                    {"error": {"message": "Invalid or missing admin token.", "type": "authentication_error"}},
                )
                return
            lockout.clear(client_ip)
            if idle_tracker is not None:
                idle_tracker.touch()

            if method == "GET" and path == "/api/keys":
                self._audit(path=path, status=200, start_t=start_t, note="admin_list_keys")
                self._send_json(200, {"model": model_name, "keys": store.list_keys()})
                return

            if method == "POST" and path == "/api/keys":
                raw, err = self._read_bounded_body(min(max_body_bytes, 65536))
                if err is not None:
                    code, msg = err
                    self._audit(path=path, status=code, start_t=start_t, note="admin_body_error")
                    self._send_json(code, {"error": {"message": msg, "type": "invalid_request_error"}})
                    return
                try:
                    data = json.loads((raw or b"{}").decode("utf-8"))
                    name = str(data.get("name", "")).strip() or "unnamed"
                    issued = store.issue(name)
                except Exception as exc:
                    self._audit(path=path, status=400, start_t=start_t, note="admin_issue_error")
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                self._audit(path=path, status=201, start_t=start_t, key_info=issued, note="admin_issue_key")
                self._send_json(201, issued)
                return

            if method == "POST" and path.startswith("/api/keys/") and path.endswith("/revoke"):
                parts = path.split("/")
                if len(parts) == 5 and parts[3]:
                    changed = store.revoke(parts[3])
                    self._audit(path=path, status=200, start_t=start_t, note=f"admin_revoke:{parts[3]}:{changed}")
                    self._send_json(200, {"revoked": changed})
                    return

            self._audit(path=path, status=404, start_t=start_t)
            self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

        def _proxy_upstream(self, *, path: str, require_auth: bool, start_t: float) -> None:
            key_info: Optional[Dict[str, Any]] = None
            if require_auth:
                token = self._extract_bearer()
                key_info = store.verify_and_touch(token) if token else None
                if key_info is None:
                    self._audit(path=path, status=401, start_t=start_t, note="invalid_api_key")
                    self._send_json(
                        401,
                        {
                            "error": {
                                "message": "Invalid, missing, or revoked API key.",
                                "type": "authentication_error",
                                "code": "invalid_api_key",
                            }
                        },
                    )
                    return

                allowed, retry_after = limiter.allow(int(key_info["id"]))
                if not allowed:
                    self._audit(path=path, status=429, start_t=start_t, key_info=key_info, note="rate_limited")
                    self._send_json(
                        429,
                        {
                            "error": {
                                "message": f"Rate limit exceeded ({rate_limit_rpm} req/min per key).",
                                "type": "rate_limit_error",
                                "code": "rate_limit_exceeded",
                            }
                        },
                        extra_headers={"Retry-After": str(retry_after)},
                    )
                    return

            body, err = self._read_bounded_body(max_body_bytes)
            if err is not None:
                code, msg = err
                self._audit(path=path, status=code, start_t=start_t, key_info=key_info, note="body_rejected")
                self._send_json(code, {"error": {"message": msg, "type": "invalid_request_error"}})
                return

            fwd_headers: Dict[str, str] = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in HOP_BY_HOP or lk == "authorization":
                    continue
                fwd_headers[k] = v
            if upstream_api_key:
                fwd_headers["Authorization"] = f"Bearer {upstream_api_key}"

            conn = http.client.HTTPConnection(upstream_host, upstream_port, timeout=600)
            tracked = require_auth and idle_tracker is not None
            if tracked:
                idle_tracker.request_started()
            try:
                conn.request(self.command, self.path, body=body or None, headers=fwd_headers)
                resp = conn.getresponse()

                resp_headers: List[Tuple[str, str]] = []
                upstream_cl: Optional[str] = None
                for k, v in resp.getheaders():
                    lk = k.lower()
                    if lk in HOP_BY_HOP:
                        continue
                    if lk == "content-length":
                        upstream_cl = v
                        continue
                    resp_headers.append((k, v))

                self.send_response(resp.status, resp.reason)
                for k, v in resp_headers:
                    self.send_header(k, v)

                if upstream_cl is not None:
                    self.send_header("Content-Length", upstream_cl)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read1(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    # Stream SSE/unknown-length responses with proper HTTP/1.1 chunked framing
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                if require_auth:
                    self._audit(path=path, status=resp.status, start_t=start_t, key_info=key_info)
            except (BrokenPipeError, ConnectionResetError):
                if require_auth:
                    self._audit(
                        path=path, status=499, start_t=start_t, key_info=key_info, note="client_disconnected"
                    )
            except Exception as exc:
                if require_auth:
                    self._audit(path=path, status=502, start_t=start_t, key_info=key_info, note="upstream_error")
                try:
                    self._send_json(
                        502,
                        {"error": {"message": f"Upstream inference error: {exc}", "type": "api_error"}},
                    )
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                if tracked:
                    idle_tracker.request_finished()
                conn.close()

        def _dispatch(self) -> None:
            start_t = time.perf_counter()
            path = urlparse(self.path).path
            if self.command == "GET" and path in ("/", "/keys"):
                self._handle_ui()
                return
            if path.startswith("/api/keys"):
                self._handle_admin_api(path, self.command, start_t)
                return
            if path in ("/health", "/healthz"):
                self._proxy_upstream(path=path, require_auth=False, start_t=start_t)
                return
            if path.startswith("/v1/"):
                self._proxy_upstream(path=path, require_auth=True, start_t=start_t)
                return
            self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})

        def do_GET(self) -> None:
            self._dispatch()

        def do_POST(self) -> None:
            self._dispatch()

        def do_DELETE(self) -> None:
            self._dispatch()

        def do_PUT(self) -> None:
            self._dispatch()

    return GatewayHandler


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="API key manager, UI, and OpenAI proxy for local AI.")
    ap.add_argument("--db", default=DEFAULT_DB, help="SQLite database path.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_issue = sub.add_parser("issue", help="Issue a new API key (prints raw key once).")
    p_issue.add_argument("--name", required=True, help="Label for user or agent.")
    p_issue.add_argument("--json", action="store_true", help="Print JSON output.")

    p_list = sub.add_parser("list", help="List issued API keys.")
    p_list.add_argument("--json", action="store_true", help="Print JSON output.")

    p_rev = sub.add_parser("revoke", help="Revoke an API key by ID or name.")
    p_rev.add_argument("target", help="Key ID or exact name.")

    p_serve = sub.add_parser("serve", help="Run the auth proxy and /keys web UI.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=30000)
    p_serve.add_argument("--upstream-host", default="127.0.0.1")
    p_serve.add_argument("--upstream-port", type=int, default=30001)
    p_serve.add_argument(
        "--upstream-api-key",
        default=os.environ.get("UPSTREAM_API_KEY"),
        help="Internal Bearer key used to authenticate against SGLang/vLLM.",
    )
    p_serve.add_argument(
        "--admin-token",
        default=os.environ.get("KEY_MANAGER_ADMIN_TOKEN"),
        required=False,
        help="Admin token required to unlock the /keys UI and /api/keys routes.",
    )
    p_serve.add_argument("--model", default="", help="Served model name shown in UI curl snippets.")
    p_serve.add_argument(
        "--max-body-bytes",
        type=int,
        default=DEFAULT_MAX_BODY_BYTES,
        help="Max HTTP request body size in bytes (0 disables).",
    )
    p_serve.add_argument(
        "--rate-limit-rpm",
        type=int,
        default=DEFAULT_RATE_LIMIT_RPM,
        help="Per-key sliding-window rate limit in requests/minute (0 disables).",
    )
    p_serve.add_argument(
        "--audit-log",
        default=None,
        help="Optional JSONL audit log path (metadata only; never logs prompt text or raw keys).",
    )
    p_serve.add_argument(
        "--idle-shutdown-minutes",
        type=float,
        default=0.0,
        help="Shut down cleanly after this many minutes without /v1/* traffic (0 disables; ignores /health).",
    )
    p_serve.add_argument(
        "--idle-shutdown-pid",
        type=int,
        default=None,
        help="Optional upstream server PID to SIGTERM on idle shutdown.",
    )
    p_serve.add_argument(
        "--idle-shutdown-cmd",
        action="append",
        default=[],
        help="Optional command(s) executed on idle shutdown (parsed without shell; may be repeated).",
    )

    args = ap.parse_args(argv)
    store = KeyStore(Path(args.db))

    if args.cmd == "issue":
        row = store.issue(args.name)
        if args.json:
            print(json.dumps(row))
        else:
            print(f"Issued key #{row['id']} ({row['name']}):")
            print(row["api_key"])
            print("(Save this now — only its SHA-256 hash is stored.)")
        return 0

    if args.cmd == "list":
        rows = store.list_keys()
        if args.json:
            print(json.dumps(rows, indent=2))
        elif not rows:
            print("No API keys issued yet.")
        else:
            print(f"{'ID':<5} {'NAME':<20} {'PREFIX':<15} {'STATUS':<9} {'REQS':<7} LAST USED")
            for r in rows:
                status = "revoked" if r["revoked_at"] else "active"
                print(
                    f"{r['id']:<5} {r['name'][:19]:<20} {r['prefix'] + '...':<15} "
                    f"{status:<9} {r['request_count']:<7} {r['last_used_at'] or 'never'}"
                )
        return 0

    if args.cmd == "revoke":
        count = store.revoke(args.target)
        print(f"Revoked {count} key(s) matching {args.target!r}.")
        return 0 if count > 0 else 1

    if args.cmd == "serve":
        admin_token = args.admin_token or ""
        if not admin_token:
            raise SystemExit(
                "--admin-token (or KEY_MANAGER_ADMIN_TOKEN) is required so the /keys UI is not exposed publicly."
            )
        idle_minutes = float(args.idle_shutdown_minutes or 0.0)
        if idle_minutes < 0:
            raise SystemExit("--idle-shutdown-minutes must be >= 0.")
        audit_path = Path(args.audit_log) if args.audit_log else None
        idle_tracker = IdleTracker() if idle_minutes > 0 else None
        handler = make_handler(
            store=store,
            upstream_host=args.upstream_host,
            upstream_port=args.upstream_port,
            upstream_api_key=args.upstream_api_key,
            admin_token=admin_token,
            model_name=args.model,
            max_body_bytes=args.max_body_bytes,
            rate_limit_rpm=args.rate_limit_rpm,
            audit_log_path=audit_path,
            idle_tracker=idle_tracker,
        )
        srv = http.server.ThreadingHTTPServer((args.host, args.port), handler)
        stop_event = threading.Event()
        if idle_tracker is not None:
            threshold_s = idle_minutes * 60.0
            poll_s = min(30.0, max(0.5, threshold_s / 10.0))

            def _idle_watchdog() -> None:
                while not stop_event.wait(poll_s):
                    active, idle_s = idle_tracker.snapshot()
                    if active == 0 and idle_s >= threshold_s:
                        sys.stderr.write(
                            f"[key_manager] Idle for {idle_s / 60.0:.2f} min with 0 active requests; shutting down.\n"
                        )
                        sys.stderr.flush()
                        if audit_path is not None:
                            AuditLogger(audit_path).write(
                                {
                                    "ts": utc_now_iso(),
                                    "client_ip": "system",
                                    "method": "SYSTEM",
                                    "path": "/__idle_shutdown__",
                                    "status": 0,
                                    "duration_ms": round(idle_s * 1000.0, 1),
                                    "note": f"idle_shutdown:{idle_minutes:g}m",
                                }
                            )
                        if args.idle_shutdown_pid:
                            try:
                                os.kill(args.idle_shutdown_pid, signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                            except OSError as exc:
                                sys.stderr.write(
                                    f"[key_manager] Failed to SIGTERM pid {args.idle_shutdown_pid}: {exc}\n"
                                )
                                sys.stderr.flush()
                        for raw_cmd in args.idle_shutdown_cmd:
                            argv_cmd = shlex.split(raw_cmd)
                            if not argv_cmd:
                                continue
                            try:
                                subprocess.run(argv_cmd, check=False, timeout=120)
                            except Exception as exc:
                                sys.stderr.write(
                                    f"[key_manager] Idle shutdown command failed ({raw_cmd!r}): {exc}\n"
                                )
                                sys.stderr.flush()
                        srv.shutdown()
                        return

            watchdog = threading.Thread(target=_idle_watchdog, name="idle-watchdog", daemon=True)
            watchdog.start()

        print(
            f"[key_manager] Listening on http://{args.host}:{args.port} "
            f"(UI: /keys, upstream: http://{args.upstream_host}:{args.upstream_port}, "
            f"db: {args.db}, rpm={args.rate_limit_rpm}, max_body={args.max_body_bytes}, "
            f"audit={args.audit_log or 'off'}, "
            f"idle_shutdown={f'{idle_minutes:g}m' if idle_minutes > 0 else 'off'})",
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
            srv.server_close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
