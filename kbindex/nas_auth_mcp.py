"""Authenticated, bounded HTTP MCP resource server. Never run the local HTTP endpoint publicly."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit

import anyio
import jwt
from starlette.responses import JSONResponse, Response

from .search import Searcher
from . import embed

SCOPE = "read:kb-index"
MAX_BODY = 32768
MAX_TOOL_RESULT = 48 * 1024
MAX_HTTP_RESPONSE = 128 * 1024
TOOL_DEADLINE = 30.0
AUTH_DEADLINE = 3.0
JWKS_RETRY_AFTER = 30


def https_url(value: str) -> bool:
    p = urlsplit(value)
    return (p.scheme == "https" and bool(p.hostname) and not p.username and not p.password
            and not p.query and not p.fragment and all(32 < ord(c) < 127 and c not in '"\\' for c in value))


@dataclass(frozen=True)
class Config:
    issuer: str
    audience: str
    jwks_url: str
    resource_url: str
    authorization_server: str
    allowed_subject: str

    def __post_init__(self):
        if not all(https_url(x) for x in (self.issuer, self.jwks_url, self.resource_url, self.authorization_server)):
            raise ValueError("issuer, JWKS, resource and authorization server URLs must be explicit HTTPS URLs")
        if urlsplit(self.resource_url).path != "/mcp" or not self.audience.strip():
            raise ValueError("resource URL must end in /mcp and audience must be configured")
        # RFC 7519 subject identifiers are case-sensitive ASCII strings of at most 255 characters.
        # Whitespace and controls are never accepted as an identity or silently normalized.
        if (not isinstance(self.allowed_subject, str) or not 1 <= len(self.allowed_subject) <= 255
                or any(not 33 <= ord(c) <= 126 for c in self.allowed_subject)):
            raise ValueError("one explicit allowed subject is required")

    @property
    def metadata_url(self):
        return self.resource_url[:-4] + "/.well-known/oauth-protected-resource/mcp"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class SigningKeysUnavailable(Exception):
    """The request could not obtain a usable set of signing keys."""


class Verifier:
    """Bounded JWKS fetch; an unknown kid triggers at most one refresh per 30 seconds."""
    def __init__(self, config: Config, deadline: float = AUTH_DEADLINE):
        self.config = config
        self.deadline = deadline
        self.lock = threading.Lock()
        self.keys = {}
        self.loaded = 0.0
        self.last_attempt = float("-inf")

    def _fetch(self, timeout):
        # The network read runs in a process: a peer that sends a byte before every socket
        # timeout cannot keep an authentication thread or its lock indefinitely.
        until = time.monotonic() + timeout
        process = subprocess.Popen([sys.executable, "-m", "kbindex.nas_auth_jwks", self.config.jwks_url],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            try:
                data, _ = process.communicate(timeout=max(0.0, until - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise TimeoutError("JWKS deadline exceeded") from None
            if process.returncode != 0 or len(data) > 65536:
                raise ValueError("JWKS unavailable")
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        keys = json.loads(data)["keys"]
        if not isinstance(keys, list) or not 1 <= len(keys) <= 32:
            raise ValueError("invalid JWKS")
        result = {}
        for key in keys:
            kid = key.get("kid")
            if key.get("kty") != "RSA" or key.get("use", "sig") != "sig" or key.get("alg", "RS256") != "RS256":
                continue
            if not isinstance(kid, str) or not kid or len(kid) > 256 or kid in result:
                raise ValueError("invalid key id")
            # Validate encoded sizes before asking the crypto backend to construct a key;
            # otherwise a small JWKS can carry an enormous modulus or exponent.
            modulus, exponent = key.get("n"), key.get("e")
            if (not isinstance(modulus, str) or not 342 <= len(modulus) <= 1366
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", modulus)):
                raise ValueError("invalid RSA key size")
            if (not isinstance(exponent, str) or not 1 <= len(exponent) <= 6
                    or not re.fullmatch(r"[A-Za-z0-9_-]+", exponent)):
                raise ValueError("invalid RSA exponent")
            if time.monotonic() >= until:
                raise TimeoutError("JWKS deadline exceeded")
            public_key = jwt.PyJWK.from_dict(key, algorithm="RS256").key
            if not 2048 <= public_key.key_size <= 8192:
                raise ValueError("invalid RSA key size")
            result[kid] = public_key
        if not result:
            raise ValueError("no signing keys")
        return result

    def verify(self, token: str) -> bool:
        try:
            if len(token) > 8192:
                return False
            header = jwt.get_unverified_header(token)
            kid = header.get("kid")
            if header.get("alg") != "RS256" or header.get("typ") != "at+jwt" or not isinstance(kid, str) or not kid:
                return False
            until = time.monotonic() + self.deadline
            if not self.lock.acquire(timeout=max(0.0, until - time.monotonic())):
                raise SigningKeysUnavailable
            try:
                now = time.monotonic()
                if not self.keys or now - self.loaded > 300 or kid not in self.keys:
                    if now - self.last_attempt >= JWKS_RETRY_AFTER:
                        self.last_attempt = now
                        remaining = until - time.monotonic()
                        if remaining <= 0:
                            raise SigningKeysUnavailable
                        try:
                            keys = self._fetch(remaining)
                        except (OSError, ValueError, TypeError, KeyError, AttributeError, jwt.PyJWTError):
                            if kid not in self.keys or time.monotonic() - self.loaded > 300:
                                raise SigningKeysUnavailable from None
                            keys = None
                        if time.monotonic() >= until:
                            raise SigningKeysUnavailable
                        if keys is not None:
                            self.keys = keys
                            self.loaded = time.monotonic()
                if not self.keys or time.monotonic() - self.loaded > 300:
                    raise SigningKeysUnavailable
                key = self.keys.get(kid)
            finally:
                self.lock.release()
            if key is None or time.monotonic() >= until:
                return False
            claims = jwt.decode(token, key, algorithms=["RS256"], issuer=self.config.issuer,
                                audience=self.config.audience, leeway=30,
                                options={"require": ["exp", "iss", "aud", "sub"]})
            subject = claims.get("sub")
            if not isinstance(subject, str) or not hmac.compare_digest(
                    subject.encode("utf-8"), self.config.allowed_subject.encode("ascii")):
                return False
            scope = claims.get("scope", "")
            scp = claims.get("scp", "")
            return time.monotonic() < until and any(SCOPE in x.split() for x in (scope, scp) if isinstance(x, str))
        except SigningKeysUnavailable:
            raise
        except Exception:
            return False


def _input(value, name, limit=256, minimum=1):
    if not isinstance(value, str) or not minimum <= len(value) <= limit:
        raise ValueError(f"invalid {name}")
    return value


def _filters(values):
    if values is None:
        return None
    if not isinstance(values, list) or len(values) > 16:
        raise ValueError("invalid filter")
    return [_input(x, "filter", 128) for x in values]


class BoundedEmbedder:
    """Reuse configured providers, with one bounded HTTP request and no retries."""
    def __init__(self, meta):
        self.meta = meta
        self.client = None

    def embed_query(self, query):
        if self.client is None:
            self.client = embed.from_meta(self.meta)
        c = self.client
        if isinstance(c, embed.HashEmbedder):
            return c.embed_query(query)
        if isinstance(c, embed.GeminiEmbedder):
            url = f"{embed.GEMINI_BASE}/{c.model}:embedContent"
            body = {"model": f"models/{c.model}", "content": {"parts": [{"text": query}]},
                    "outputDimensionality": c.dim, "taskType": "RETRIEVAL_QUERY"}
            data = self._post(url, body, {"x-goog-api-key": c.key})
            return embed._norm(data["embedding"]["values"])
        if isinstance(c, embed.OpenAIEmbedder):
            body = {"model": c.model, "input": [c.query_prefix + query]}
            if c.send_dimensions and c.dim:
                body["dimensions"] = c.dim
            headers = {"Authorization": f"Bearer {c.key}"} if c.key else {}
            data = self._post(f"{c.base_url}/embeddings", body, headers)
            vector = embed._norm(data["data"][0]["embedding"])
            if c.dim and vector.shape[0] != c.dim:
                raise ValueError("embedding dimension mismatch")
            return vector
        raise ValueError("unsupported embedding provider")

    @staticmethod
    def _post(url, body, headers):
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={**headers, "Content-Type": "application/json"})
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=10) as response:
            data = response.read(1048577)
        if len(data) > 1048576:
            raise ValueError("embedding response too large")
        return json.loads(data)


class StaleSnapshotError(RuntimeError):
    pass


class _IndexReader:
    """Read an index and reject a result if the published DB changed mid-call."""
    def __init__(self, path, *, load_vectors=True):
        self.path = path
        self.load_vectors = load_vectors
        self.lock = threading.Lock()
        self.identity = None
        self.searcher = None

    def _new_searcher(self):
        searcher = Searcher(self.path, load_vectors=self.load_vectors)
        searcher._embedder = BoundedEmbedder(searcher.meta)
        return searcher

    def _identity(self):
        s = os.stat(self.path)
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

    def call(self, operation, *args, _offset=None, _max_chars=None, _snapshot=None, **kwargs):
        with self.lock:
            for _ in range(2):
                before = self._identity()
                snapshot = hashlib.sha256(repr(before).encode("ascii")).hexdigest()
                if _snapshot is not None and not hmac.compare_digest(_snapshot, snapshot):
                    raise StaleSnapshotError("index changed; restart pagination")
                if before != self.identity:
                    self.searcher = self._new_searcher()
                    self.identity = before
                try:
                    if operation == "read_doc" and _offset is not None:
                        result = self.searcher.read_doc(*args, max_chars=_offset + _max_chars, **kwargs)
                        if result.get("found"):
                            result["text"] = result["text"][_offset:]
                            result["offset"] = _offset
                            result["next_offset"] = (_offset + len(result["text"])) if result["truncated"] else None
                            result["snapshot"] = snapshot
                    else:
                        result = getattr(self.searcher, operation)(*args, **kwargs)
                except Exception:
                    if before != self._identity():
                        self.identity = None
                        continue
                    raise RuntimeError("query failed") from None
                if before == self._identity():
                    return json.dumps(result, ensure_ascii=False)
                self.identity = None
            raise RuntimeError("index changed during query; retry")



class Index:
    """Run queries in bounded, killable children; queueing counts against each deadline."""
    def __init__(self, path, deadline=TOOL_DEADLINE):
        self.path = str(path)
        self.deadline = deadline
        self.lock = threading.Lock()
        self.grep_slots = threading.BoundedSemaphore(3)

    def call(self, operation, *args, **kwargs):
        until = time.monotonic() + self.deadline
        slot = self.grep_slots if operation == "grep" else self.lock
        if not slot.acquire(timeout=max(0.0, until - time.monotonic())):
            raise RuntimeError("query deadline exceeded")
        process = None
        try:
            remaining = until - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("query deadline exceeded")
            request = json.dumps({"path": self.path, "operation": operation, "args": args, "kwargs": kwargs},
                                 ensure_ascii=False).encode("utf-8")
            if len(request) > MAX_BODY:
                raise RuntimeError("query request too large")
            env = os.environ.copy()
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            process = subprocess.Popen([sys.executable, "-m", "kbindex.nas_auth_worker"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       env=env)
            try:
                stdout, _ = process.communicate(request, timeout=max(0.0, until - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()  # Reap before releasing the slot; no abandoned workers or reader threads.
                raise RuntimeError("query deadline exceeded") from None
            if time.monotonic() > until:
                raise RuntimeError("query deadline exceeded")
            if process.returncode != 0 or len(stdout) > MAX_HTTP_RESPONSE:
                raise RuntimeError("query failed")
            reply = json.loads(stdout)
            if reply.get("error") == "response too large":
                raise RuntimeError("response too large; narrow the query")
            if reply.get("error") == "index changed":
                raise RuntimeError("index changed; restart pagination")
            if reply.get("error") or not isinstance(reply.get("value"), str):
                raise RuntimeError("query failed")
            if time.monotonic() > until:
                raise RuntimeError("query deadline exceeded")
            return reply["value"]
        except (OSError, ValueError, TypeError):
            raise RuntimeError("query failed") from None
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.communicate()
            slot.release()


def build_server(path):
    # The subprocess only reads the index and does not need to import the MCP SDK.
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    # Open only the SQLite schema here; vector loading and every tool call happen in the bounded child.
    from .store import Store
    st = Store(path, readonly=True)
    try:
        st.db.execute("select key from meta limit 1").fetchone()
    finally:
        st.close()
    index = Index(path)
    server = MCPServer("kb-index", instructions="Read-only knowledge base search. Search results may contain sensitive content.")
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)

    @server.tool(description="Hybrid search. Query length <= 512, k <= 20.", annotations=read_only)
    def search(query: str, k: int = 5, repos: list[str] | None = None, domains: list[str] | None = None, expand: bool = False) -> str:
        _input(query, "query", 512)
        if not 1 <= k <= 20:
            raise ValueError("invalid k")
        return index.call("search", query, k=k, repos=_filters(repos), domains=_filters(domains), expand=expand)

    @server.tool(description="Case-insensitive literal text search, at least 3 characters; no regex.", annotations=read_only)
    def grep(pattern: str, k: int = 20, repos: list[str] | None = None, domains: list[str] | None = None) -> str:
        _input(pattern, "pattern", 128, 3)
        if not re.search(r"[^\W_]{3}", pattern, re.UNICODE):
            raise ValueError("pattern must contain at least three consecutive letters or digits")
        if not 1 <= k <= 50:
            raise ValueError("invalid k")
        # Searcher uses regex; escaping prevents pathological regex execution.
        return index.call("grep", re.escape(pattern), k=k, repos=_filters(repos), domains=_filters(domains))

    @server.tool(description="Find links and related documents for an indexed path.", annotations=read_only)
    def neighbors(path: str, repo: str | None = None) -> str:
        return index.call("neighbors", _input(path, "path", 512), _input(repo, "repo", 128) if repo is not None else None)

    @server.tool(description="Read a document page. Continue with next_offset and snapshot; offsets count Unicode characters.", annotations=read_only)
    def read_doc(path: str, repo: str | None = None, offset: int = 0, max_chars: int = 40000,
                 snapshot: str | None = None) -> str:
        if not 0 <= offset <= 9_007_199_254_740_991 or not 1 <= max_chars <= 40000:
            raise ValueError("invalid document page")
        if (offset and snapshot is None) or (snapshot is not None and not re.fullmatch(r"[0-9a-f]{64}", snapshot)):
            raise ValueError("valid snapshot required for subsequent pages")
        try:
            return index.call("read_doc", _input(path, "path", 512), _input(repo, "repo", 128) if repo is not None else None,
                              _offset=offset, _max_chars=max_chars, _snapshot=snapshot)
        except RuntimeError as exc:
            # Only fixed, non-sensitive messages are exposed; unexpected exceptions remain generic.
            if str(exc) in ("index changed; restart pagination", "response too large; narrow the query",
                            "query deadline exceeded"):
                raise ToolError(str(exc)) from None
            raise

    return server


class App:
    def __init__(self, config, server, verifier=None):
        self.config = config
        self.verifier = verifier or Verifier(config)
        self.mcp = server.streamable_http_app(stateless_http=True, json_response=True, host="0.0.0.0")
        self.slots = anyio.Semaphore(10)
        self.rate_lock = threading.Lock()
        self.rate_window = time.monotonic()
        self.rate_count = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.mcp(scope, receive, send)
            return
        path = scope["path"]
        if path in ("/.well-known/oauth-protected-resource", "/.well-known/oauth-protected-resource/mcp") and scope["method"] == "GET":
            await JSONResponse({"resource": self.config.resource_url, "authorization_servers": [self.config.authorization_server],
                                "scopes_supported": [SCOPE], "bearer_methods_supported": ["header"]})(scope, receive, send)
            return
        if path != "/mcp":
            await Response(status_code=404)(scope, receive, send)
            return
        if scope["method"] not in ("POST", "DELETE"):
            await Response(status_code=405, headers={"Allow": "POST, DELETE", "Cache-Control": "no-store"})(scope, receive, send)
            return
        try:
            self.slots.acquire_nowait()
        except anyio.WouldBlock:
            await Response(status_code=429, headers={"Retry-After": "1"})(scope, receive, send)
            return
        try:
            headers = scope.get("headers", [])
            auth = [v for k, v in headers if k.lower() == b"authorization"]
            token = ""
            if len(auth) == 1:
                try:
                    scheme, token = auth[0].decode("ascii").split(" ", 1)
                    if scheme.lower() != "bearer":
                        token = ""
                except (ValueError, UnicodeError):
                    token = ""
            try:
                valid_token = token and await anyio.to_thread.run_sync(self.verifier.verify, token)
            except SigningKeysUnavailable:
                await rpc_error(503, -32603, "Authorization service temporarily unavailable",
                                {"Retry-After": str(JWKS_RETRY_AFTER)})(scope, receive, send)
                return
            if not valid_token:
                challenge = f'Bearer resource_metadata="{self.config.metadata_url}", scope="{SCOPE}"'
                if token:
                    challenge += ', error="invalid_token"'
                await rpc_error(401, -32000, "A valid bearer access token is required",
                                {"WWW-Authenticate": challenge})(scope, receive, send)
                return
            with self.rate_lock:
                now = time.monotonic()
                if now - self.rate_window >= 60:
                    self.rate_window, self.rate_count = now, 0
                self.rate_count += 1
                allowed = self.rate_count <= 60
            if not allowed:
                await Response(status_code=429, headers={"Retry-After": "60"})(scope, receive, send)
                return
            if scope["method"] == "DELETE":
                if any(key.lower() == b"mcp-session-id" for key, _ in headers):
                    await rpc_error(404, -32001, "Session not found")(scope, receive, send)
                else:
                    await Response(status_code=204, headers={"Cache-Control": "no-store"})(scope, receive, send)
                return
            body = bytearray()
            try:
                with anyio.fail_after(10):
                    while True:
                        message = await receive()
                        if message["type"] != "http.request":
                            return
                        body.extend(message.get("body", b""))
                        if len(body) > MAX_BODY:
                            await Response(status_code=413)(scope, receive, send)
                            return
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await Response(status_code=408)(scope, receive, send)
                return
            # Feed the buffered request exactly once. A listener waiting for a
            # disconnect must yield to the transport rather than spin on the body.
            consumed = False

            async def replay():
                nonlocal consumed
                if consumed:
                    return await receive()
                consumed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            # Buffer the complete serialized MCP response, including SDK-added metadata and escaping.
            # Nothing is sent until its total size is known.
            response_start = None
            response_body = bytearray()
            overflow = False
            async def bounded_send(message):
                nonlocal response_start, overflow
                if message["type"] == "http.response.start":
                    response_start = message
                elif message["type"] == "http.response.body":
                    chunk = message.get("body", b"")
                    if len(response_body) + len(chunk) > MAX_HTTP_RESPONSE:
                        overflow = True
                    if not overflow:
                        response_body.extend(chunk)
                    if not message.get("more_body", False):
                        if overflow:
                            try:
                                request = json.loads(body)
                                request_id = request.get("id") if isinstance(request, dict) else None
                                if not isinstance(request_id, (str, int)) or isinstance(request_id, bool):
                                    request_id = None
                                if isinstance(request_id, str) and len(request_id) > 128:
                                    request_id = None
                            except (ValueError, UnicodeDecodeError):
                                request_id = None
                            error = {"jsonrpc": "2.0", "id": request_id,
                                     "error": {"code": -32603, "message": "Response exceeds limit"}}
                            await JSONResponse(error)(scope, receive, send)
                        else:
                            await send(response_start)
                            await send({"type": "http.response.body", "body": bytes(response_body), "more_body": False})
                else:
                    raise RuntimeError("unexpected MCP response")
            await self.mcp(scope, replay, bounded_send)
        finally:
            self.slots.release()


def rpc_error(status, code, message, headers=None):
    return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": code, "message": message}},
                        status_code=status, headers={"Cache-Control": "no-store", **(headers or {})})


def main():
    import uvicorn
    p = argparse.ArgumentParser(description="nas-auth protected read-only kb-index MCP")
    p.add_argument("--db", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=47292)
    p.add_argument("--issuer", required=True)
    p.add_argument("--audience", required=True)
    p.add_argument("--jwks-url", required=True)
    p.add_argument("--resource-url", required=True)
    p.add_argument("--authorization-server", required=True)
    p.add_argument("--allowed-subject", required=True, help="exact nas-auth sub allowed to use this service")
    a = p.parse_args()
    cfg = Config(a.issuer, a.audience, a.jwks_url, a.resource_url, a.authorization_server, a.allowed_subject)
    # The MCP SDK may log validation exceptions including input values; disable all process logging.
    logging.disable(logging.CRITICAL)
    uvicorn.run(App(cfg, build_server(a.db)), host=a.host, port=a.port, access_log=False, log_config=None)


if __name__ == "__main__":
    main()
