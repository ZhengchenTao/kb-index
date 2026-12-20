from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from threading import Event
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from starlette.testclient import TestClient

from kbindex.nas_auth_mcp import App, Config, Index, _IndexReader, SCOPE, SigningKeysUnavailable, Verifier, build_server


@pytest.fixture
def auth():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    cfg = Config("https://auth.example", "kb-index", "https://auth.example/jwks", "https://kb.example/mcp", "https://auth.example", "user")
    verifier = Verifier(cfg)
    verifier.keys = {"key1": key.public_key()}
    verifier.loaded = verifier.last_attempt = time.monotonic()
    def token(**changes):
        claims = {"iss": cfg.issuer, "aud": cfg.audience, "exp": time.time()+300, "sub": "user", "scope": SCOPE}
        claims.update(changes)
        return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "key1", "typ": "at+jwt"})
    return cfg, verifier, token, key


def test_auth_fail_closed(auth):
    cfg, verify, token, key = auth
    assert verify.verify(token())
    assert verify.verify(token(scope="other", scp="other " + SCOPE))
    assert not verify.verify(token(scope=""))
    assert not verify.verify(token(sub=""))
    assert not verify.verify(token(sub="User"))
    assert verify.verify(token(sub="user", role="admin"))
    assert not verify.verify(token(sub="other-admin", role="admin"))
    assert not verify.verify(token(aud="wrong"))
    assert not verify.verify(token(iss="https://wrong.example"))
    assert not verify.verify(token(exp=time.time()-120))
    assert not verify.verify(jwt.encode({"iss":cfg.issuer,"aud":cfg.audience,"exp":time.time()+300,"sub":"user","scope":SCOPE}, key, algorithm="RS256", headers={"kid":"key1", "typ":"JWT"}))
    assert not verify.verify("garbage")
    verify.loaded = time.monotonic() - 301
    verify._fetch = lambda timeout: (_ for _ in ()).throw(OSError("secret upstream response"))
    with pytest.raises(SigningKeysUnavailable):
        verify.verify(token())


def test_config_requires_https():
    with pytest.raises(ValueError):
        Config("http://auth.example", "x", "https://auth.example/jwks", "https://kb.example/mcp", "https://auth.example", "user")


def test_discovery_and_mcp_auth(built, auth):
    cfg, verify, token, _ = auth
    with TestClient(App(cfg, build_server(str(built["index"])), verify), raise_server_exceptions=False) as client:
        meta = client.get("/.well-known/oauth-protected-resource/mcp")
        assert meta.status_code == 200 and meta.json()["scopes_supported"] == [SCOPE]
        assert meta.json()["resource"] == cfg.resource_url
        denied = client.post("/mcp", json={})
        assert denied.status_code == 401 and cfg.metadata_url in denied.headers["www-authenticate"]
        assert denied.json()["error"]["code"] == -32000
        assert client.post("/mcp", headers={"Authorization": "Bearer " + token(scope="wrong")}, json={}).status_code == 401
        other_admin = token(sub="other-admin", role="admin")
        assert client.post("/mcp", headers={"Authorization": "Bearer " + other_admin}, json={}).status_code == 401
        headers = {"Authorization": "Bearer " + token(), "Accept": "application/json, text/event-stream"}
        get = client.get("/mcp", headers={"Accept-Encoding": "gzip"})
        assert get.status_code == 405 and get.headers["allow"] == "POST, DELETE" and not get.content
        initialized = client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}})
        assert initialized.status_code == 200 and "mcp-session-id" not in initialized.headers
        headers["MCP-Protocol-Version"] = initialized.json()["result"]["protocolVersion"]
        ready = client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert ready.status_code == 202 and not ready.content
        request = {"jsonrpc":"2.0", "id":1, "method":"tools/list", "params":{}}
        response = client.post("/mcp", headers=headers, json=request)
        assert response.status_code == 200, response.text
        tools = {x["name"]: x for x in response.json()["result"]["tools"]}
        assert set(tools) == {"search", "grep", "neighbors", "read_doc"}
        for tool in tools.values():
            annotations = tool["annotations"]
            assert annotations["readOnlyHint"] is True
            assert annotations["destructiveHint"] is False
            assert annotations["idempotentHint"] is True
            assert annotations.get("openWorldHint") is not False
        request = {"jsonrpc":"2.0", "id":2, "method":"tools/call", "params":{"name":"search", "arguments":{"query":"restore the latest dump"}}}
        response = client.post("/mcp", headers=headers, json=request)
        assert response.status_code == 200
        assert json.loads(response.json()["result"]["content"][0]["text"])["found"]
        assert client.post("/mcp", headers=headers, content=b"x"*32769).status_code == 413
        assert client.delete("/mcp", headers=headers).status_code == 204
        assert client.delete("/mcp", headers={**headers, "Mcp-Session-Id": "unknown"}).status_code == 404


def test_bounded_tools_and_no_query_logs(built, caplog):
    server = build_server(str(built["index"]))
    def call(name, args):
        return asyncio.run(server.call_tool(name, args))
    result = call("grep", {"pattern": "8081"})
    assert json.loads(result.content[0].text)["matches"]
    for name, args in [("grep", {"pattern":"a"}), ("grep", {"pattern":"x", "k":1000}), ("search", {"query":"x"*513})]:
        with pytest.raises(Exception):
            call(name, args)
    secret = "sensitive-search-that-must-not-be-logged"
    call("grep", {"pattern": secret})
    assert secret not in caplog.text


def test_text_only_grep_preserves_results_without_loading_vectors_or_graph(built, monkeypatch):
    from kbindex import search

    path = str(built["index"])
    expected = json.loads(_IndexReader(path).call("grep", "8081"))
    assert expected["matches"]

    def unexpected_load(*args, **kwargs):
        raise AssertionError("grep loaded snapshot-wide search data")

    monkeypatch.setattr(search, "blob_to_vec", unexpected_load)
    monkeypatch.setattr(search.Searcher, "graph", unexpected_load)
    monkeypatch.setattr(search.Searcher, "doc_metadata", unexpected_load)
    assert json.loads(_IndexReader(path, load_vectors=False).call("grep", "8081")) == expected


def test_atomic_index_replacement_seen(built, tmp_path):
    index = Index(str(built["index"]))
    before = json.loads(index.call("read_doc", "deploy.md", "handbook"))
    assert before["found"]
    # Copy then modify an independent test database before atomic replacement.
    import shutil
    import sqlite3
    new = tmp_path / "replacement.db"
    shutil.copyfile(built["index"], new)
    with closing(sqlite3.connect(new)) as db, db:
        db.execute("update chunks set text=? where repo=? and path=?", ("NEW_INDEX_VERSION", "handbook", "deploy.md"))
    os.replace(new, built["index"])
    after = json.loads(index.call("read_doc", "deploy.md", "handbook"))
    assert "NEW_INDEX_VERSION" in after["text"]


def test_rate_limit(built, auth):
    cfg, verify, token, _ = auth
    app = App(cfg, build_server(str(built["index"])), verify)
    app.rate_count = 60
    with TestClient(app) as client:
        response = client.post("/mcp", headers={"Authorization": "Bearer " + token()}, json={})
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "60"


def test_grep_burst_accepts_ten_requests(built, auth):
    cfg, verify, token, _ = auth
    app = App(cfg, build_server(str(built["index"])), verify)
    mcp = app.mcp
    arrived = 0
    filled = Event()
    release = Event()

    async def hold_until_full(scope, receive, send):
        nonlocal arrived
        if scope["type"] == "http":
            arrived += 1
            if arrived == 10:
                filled.set()
            await asyncio.to_thread(release.wait, 10)
        await mcp(scope, receive, send)

    app.mcp = hold_until_full
    headers = {"Authorization": "Bearer " + token(), "Accept": "application/json, text/event-stream",
               "MCP-Protocol-Version": "2025-11-25"}
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=10) as pool:
        def grep(request_id):
            return client.post("/mcp", headers=headers, json={"jsonrpc": "2.0", "id": request_id,
                "method": "tools/call", "params": {"name": "grep", "arguments": {"pattern": "8081"}}})

        requests = [pool.submit(grep, request_id) for request_id in range(10)]
        try:
            assert filled.wait(5)
            excess = grep(10)
            assert excess.status_code == 429
            assert excess.headers["Retry-After"] == "1"
        finally:
            release.set()

        for request in requests:
            response = request.result(timeout=35)
            assert response.status_code == 200
            assert json.loads(response.json()["result"]["content"][0]["text"])["matches"]


def test_embedding_is_bounded(monkeypatch):
    from kbindex.nas_auth_mcp import BoundedEmbedder
    captured = {}
    def fake_post(url, body, headers):
        captured.update(url=url, body=body, headers=headers)
        return {"embedding": {"values": [3, 4]}}
    monkeypatch.setattr(BoundedEmbedder, "_post", staticmethod(fake_post))
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    vec = BoundedEmbedder({"provider": "gemini", "model": "test", "dim": "2"}).embed_query("query")
    assert list(vec) == pytest.approx([0.6, 0.8])
    assert captured["body"]["content"]["parts"][0]["text"] == "query"


def test_jwks_rotation_and_invalid_signature(auth):
    cfg, verify, token, _ = auth
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    claims = {"iss":cfg.issuer, "aud":cfg.audience, "exp":time.time()+300, "sub":"user", "scope":SCOPE}
    rotated = jwt.encode(claims, other, algorithm="RS256", headers={"kid":"key2", "typ":"at+jwt"})
    assert not verify.verify(rotated)
    verify.last_attempt = time.monotonic() - 31
    verify._fetch = lambda timeout: {"key2": other.public_key()}
    assert verify.verify(rotated)
    forged = jwt.encode(claims, other, algorithm="RS256", headers={"kid":"key1", "typ":"at+jwt"})
    verify.keys = {"key1": rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key()}
    assert not verify.verify(forged)


def test_change_during_call_retries(built, tmp_path):
    import shutil
    import sqlite3
    index = _IndexReader(str(built["index"]))
    old_searcher = index._new_searcher()
    index.searcher = old_searcher
    index.identity = index._identity()
    old_read = old_searcher.read_doc
    replacement = tmp_path / "next.db"
    shutil.copyfile(built["index"], replacement)
    with closing(sqlite3.connect(replacement)) as db, db:
        db.execute("update chunks set text=? where repo=? and path=?", ("NEW_ON_RETRY", "handbook", "deploy.md"))
    def replace_during_call(*args, **kwargs):
        result = old_read(*args, **kwargs)
        os.replace(replacement, built["index"])
        return result
    old_searcher.read_doc = replace_during_call
    assert "NEW_ON_RETRY" in json.loads(index.call("read_doc", "deploy.md", "handbook"))["text"]


def test_large_metadata_cannot_escape_complete_http_response(built, auth):
    import sqlite3
    from kbindex.nas_auth_mcp import MAX_HTTP_RESPONSE
    with sqlite3.connect(built["index"]) as db:
        db.execute("update meta set value=? where key=?", ("X" * 400_000, "rule:handbook"))
    cfg, verify, token, _ = auth
    headers = {"Authorization": "Bearer " + token(), "Accept": "application/json, text/event-stream"}
    request = {"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {
        "name": "read_doc", "arguments": {"path": "deploy.md", "repo": "handbook"}}}
    with TestClient(App(cfg, build_server(str(built["index"])), verify), raise_server_exceptions=False) as client:
        response = client.post("/mcp", headers=headers, json=request)
    assert len(response.content) <= MAX_HTTP_RESPONSE
    assert b"X" * 1000 not in response.content
    assert response.status_code == 200
    assert response.json().get("error") or response.json()["result"].get("isError")


def test_incoming_body_is_consumed_once_and_disconnect_propagates(auth):
    """ASGI disconnect listeners must not see an endless stream of request bodies."""
    seen = []
    class Receiver:
        def streamable_http_app(self, **kwargs):
            async def handler(scope, receive, send):
                seen.append(await receive())
                seen.append(await receive())
            return handler

    async def simulate():
        cfg, verify, token, _ = auth
        app = App(cfg, Receiver(), verify)
        events = iter([{"type":"http.request", "body":b"a", "more_body":True},
                       {"type":"http.request", "body":b"b"}, {"type":"http.disconnect"}])
        async def receive():
            return next(events)
        async def send(message):
            raise AssertionError("unexpected send")
        await app({"type":"http", "path":"/mcp", "method":"POST",
                   "headers":[(b"authorization", ("Bearer " + token()).encode())]}, receive, send)
    asyncio.run(simulate())
    assert seen == [{"type":"http.request", "body":b"ab", "more_body":False},
                    {"type":"http.disconnect"}]


def test_http_response_guard_limits_all_serialized_fields(auth):
    from kbindex.nas_auth_mcp import MAX_HTTP_RESPONSE
    class FakeServer:
        def streamable_http_app(self, **kwargs):
            async def handler(scope, receive, send):
                await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": b"a" * (MAX_HTTP_RESPONSE // 2), "more_body": True})
                await send({"type": "http.response.body", "body": b"b" * (MAX_HTTP_RESPONSE // 2 + 1), "more_body": False})
            return handler
    cfg, verify, token, _ = auth
    app = App(cfg, FakeServer(), verify)
    headers = {"Authorization": "Bearer " + token()}
    response = TestClient(app).post("/mcp", headers=headers, json={"jsonrpc":"2.0", "id":17})
    assert response.status_code == 200
    assert len(response.content) <= MAX_HTTP_RESPONSE
    assert response.json()["id"] == 17
    assert response.json()["error"]["message"] == "Response exceeds limit"
    assert TestClient(app).post("/mcp", json={"id": 18}).status_code == 401


def test_deadline_kills_dripping_embedding_process_and_slot_recovers(built, monkeypatch):
    import http.server
    import sqlite3
    import threading
    import kbindex.nas_auth_mcp as module
    started = threading.Event()
    stopping = threading.Event()
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            started.set()
            try:
                while not stopping.is_set():
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self, *args):
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    server_thread.start()
    processes = []
    original_popen = module.subprocess.Popen
    def tracking_popen(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        processes.append(child)
        return child
    monkeypatch.setattr(module.subprocess, "Popen", tracking_popen)
    with sqlite3.connect(built["index"]) as db:
        for key, value in (("provider", "openai"), ("base_url", f"http://127.0.0.1:{httpd.server_port}")):
            db.execute("insert into meta(key,value) values(?,?) on conflict(key) do update set value=excluded.value", (key,value))
    try:
        index = Index(str(built["index"]), deadline=1.5)
        for _ in range(2):
            started.clear()
            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match="deadline"):
                index.call("search", "example query")
            assert started.is_set(), "mock embedding server was not reached"
            assert time.monotonic() - t0 < 4
            assert all(p.poll() is not None for p in processes)
        assert len(processes) == 2
        # Repeated timeouts must not leave the lock or workers behind.
        index.deadline = 5
        assert json.loads(index.call("read_doc", "deploy.md", "handbook"))["found"]
        assert len(processes) == 3 and all(p.poll() is not None for p in processes)
    finally:
        stopping.set()
        httpd.shutdown()
        httpd.server_close()
        server_thread.join(timeout=2)


@pytest.mark.parametrize(("operation", "capacity"), [("read_doc", 1), ("grep", 3)])
def test_waiting_for_index_slot_counts_toward_deadline(built, monkeypatch, operation, capacity):
    import kbindex.nas_auth_mcp as module
    index = Index(str(built["index"]), deadline=0.2)
    def forbidden_spawn(*args, **kwargs):
        raise AssertionError("must not spawn a worker while the slot is occupied")
    monkeypatch.setattr(module.subprocess, "Popen", forbidden_spawn)
    slots = index.grep_slots if operation == "grep" else index.lock
    for _ in range(capacity):
        assert slots.acquire(blocking=False)
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="deadline"):
            index.call(operation, "deploy.md", "handbook")
        assert 0.15 <= time.monotonic() - t0 < 1.5
    finally:
        for _ in range(capacity):
            slots.release()


def test_jwks_drip_fails_closed_reaps_worker_and_recovers(built, tmp_path, monkeypatch):
    import datetime
    import http.server
    import ipaddress
    import ssl
    import threading
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.x509.oid import NameOID
    import kbindex.nas_auth_mcp as module

    tls_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(tls_key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
            .sign(tls_key, hashes.SHA256()))
    cert_file, key_file = tmp_path / "cert.pem", tmp_path / "test-key.pem"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(tls_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
    signing = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(signing.public_key(), as_dict=True)
    jwk.update(kid="test-key", use="sig", alg="RS256")
    jwks = json.dumps({"keys": [jwk]}).encode()
    started, normal, stop = threading.Event(), threading.Event(), threading.Event()
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if normal.is_set():
                self.send_header("Content-Length", str(len(jwks)))
                self.end_headers()
                self.wfile.write(jwks)
                return
            self.send_header("Content-Length", "65536")
            self.end_headers()
            started.set()
            try:
                while not stop.is_set():
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError, ssl.SSLError):
                pass
        def log_message(self, *args):
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert_file), str(key_file))
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("SSL_CERT_FILE", str(cert_file))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    children = []
    original = module.subprocess.Popen
    def track(*args, **kwargs):
        proc = original(*args, **kwargs)
        children.append(proc)
        return proc
    monkeypatch.setattr(module.subprocess, "Popen", track)
    cfg = Config("https://auth.example", "kb-index", f"https://127.0.0.1:{httpd.server_port}/jwks",
                 "https://kb.example/mcp", "https://auth.example", "user")
    verifier = Verifier(cfg, deadline=1.2)
    claims = {"iss":cfg.issuer, "aud":cfg.audience, "exp":time.time()+300, "sub":"user", "scope":SCOPE}
    token = jwt.encode(claims, signing, algorithm="RS256", headers={"kid":"test-key", "typ":"at+jwt"})
    headers = {"Authorization":"Bearer " + token, "Accept":"application/json, text/event-stream"}
    query = {"jsonrpc":"2.0", "id":1, "method":"tools/list", "params":{}}
    try:
        with TestClient(App(cfg, build_server(str(built["index"])), verifier), raise_server_exceptions=False) as client:
            for _ in range(2):
                started.clear()
                verifier.last_attempt = time.monotonic() - 31
                t0 = time.monotonic()
                denied = client.post("/mcp", headers=headers, json=query)
                assert started.is_set(), "mock JWKS server was not reached"
                assert denied.status_code == 503 and denied.headers["retry-after"] == "30"
                assert denied.json()["error"]["code"] == -32603
                assert time.monotonic() - t0 < 4
                assert all(p.poll() is not None for p in children)
            assert len(children) == 2
            # Simulate the end of the 30-second refresh backoff without delaying the test.
            normal.set()
            verifier.last_attempt = time.monotonic() - 31
            accepted = client.post("/mcp", headers=headers, json=query)
            assert accepted.status_code == 200
            assert "tools" in accepted.json()["result"]
            assert len(children) == 3 and all(p.poll() is not None for p in children)
    finally:
        stop.set()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_auth_lock_wait_has_deadline(auth, monkeypatch):
    cfg, verify, token, _ = auth
    verify.deadline = 0.2
    verify.lock.acquire()
    try:
        started = time.monotonic()
        with pytest.raises(SigningKeysUnavailable):
            verify.verify(token())
        assert 0.15 <= time.monotonic() - started < 1.5
    finally:
        verify.lock.release()


def test_read_doc_pages_preserve_unicode_and_complete_response_limit(built, auth):
    import sqlite3
    from kbindex.nas_auth_mcp import MAX_HTTP_RESPONSE
    from kbindex.search import Searcher
    repo, path = "notes", "recipes/sourdough.md"
    text = ('甲乙🙂\\\n' * 6000)
    with sqlite3.connect(built["index"]) as db:
        db.execute("update chunks set text=? where id=(select id from chunks where repo=? and path=? order by ord limit 1)",
                   (text, repo, path))
    expected = Searcher(str(built["index"])).read_doc(path, repo, max_chars=100000)["text"]
    cfg, verify, token, _ = auth
    headers = {"Authorization":"Bearer " + token(), "Accept":"application/json, text/event-stream"}
    parts, offset, snapshot = [], 0, None
    with TestClient(App(cfg, build_server(str(built["index"])), verify), raise_server_exceptions=False) as client:
        for n in range(20):
            args = {"path":path, "repo":repo}
            if offset:
                args.update(offset=offset, snapshot=snapshot)
            req = {"jsonrpc":"2.0", "id":n+1, "method":"tools/call", "params":{"name":"read_doc", "arguments":args}}
            response = client.post("/mcp", headers=headers, json=req)
            assert response.status_code == 200 and len(response.content) <= MAX_HTTP_RESPONSE
            value = response.json()["result"]
            assert not value.get("isError")
            page = json.loads(value["content"][0]["text"])
            assert page["offset"] == offset
            assert snapshot is None or page["snapshot"] == snapshot
            snapshot = page["snapshot"]
            parts.append(page["text"])
            if page["next_offset"] is None:
                break
            assert page["next_offset"] == offset + len(page["text"]) and page["truncated"]
            offset = page["next_offset"]
        else:
            pytest.fail("pagination did not end")
    assert len(parts) > 1
    assert ''.join(parts) == expected


def test_read_doc_pagination_rejects_changed_index(built, tmp_path):
    import shutil
    index = Index(str(built["index"]))
    first = json.loads(index.call("read_doc", "deploy.md", "handbook", _offset=0, _max_chars=10))
    assert first["next_offset"] == 10
    replacement = tmp_path / "new.db"
    shutil.copyfile(built["index"], replacement)
    os.replace(replacement, built["index"])
    with pytest.raises(RuntimeError, match="index changed"):
        index.call("read_doc", "deploy.md", "handbook", _offset=10, _max_chars=10, _snapshot=first["snapshot"])


def test_jwks_rejects_small_rsa_key(auth, monkeypatch):
    import kbindex.nas_auth_mcp as module
    _, verifier, _, _ = auth
    key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwk.update(kid="weak", use="sig", alg="RS256")
    class FakeProcess:
        returncode = 0
        def communicate(self, *args, **kwargs):
            return json.dumps({"keys": [jwk]}).encode(), None
        def poll(self):
            return 0
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    with pytest.raises(ValueError, match="RSA key size"):
        verifier._fetch(1)


def test_read_doc_continuation_requires_snapshot(built, auth):
    cfg, verify, token, _ = auth
    headers = {"Authorization":"Bearer " + token(), "Accept":"application/json, text/event-stream"}
    request = {"jsonrpc":"2.0", "id":2, "method":"tools/call", "params":{
        "name":"read_doc", "arguments":{"path":"deploy.md", "repo":"handbook", "offset":10}}}
    with TestClient(App(cfg, build_server(str(built["index"])), verify), raise_server_exceptions=False) as client:
        response = client.post("/mcp", headers=headers, json=request)
        value = response.json()
        assert value.get("error") or value["result"].get("isError")


def test_http_document_continuation_rejects_changed_index(built, tmp_path, auth):
    import shutil
    cfg, verify, token, _ = auth
    headers = {"Authorization":"Bearer " + token(), "Accept":"application/json, text/event-stream"}
    args = {"path":"deploy.md", "repo":"handbook", "max_chars":10}
    def request(ident, params):
        return {"jsonrpc":"2.0", "id":ident, "method":"tools/call", "params":{"name":"read_doc", "arguments":params}}
    with TestClient(App(cfg, build_server(str(built["index"])), verify), raise_server_exceptions=False) as client:
        first = client.post("/mcp", headers=headers, json=request(1,args)).json()
        page = json.loads(first["result"]["content"][0]["text"])
        assert page["next_offset"] == 10
        replacement = tmp_path / "next-index.db"
        shutil.copyfile(built["index"], replacement)
        os.replace(replacement, built["index"])
        args.update(offset=page["next_offset"], snapshot=page["snapshot"])
        second = client.post("/mcp", headers=headers, json=request(2,args)).json()
        assert second.get("error") or second["result"].get("isError")
        assert "index changed" in json.dumps(second).lower()


def test_jwks_rejects_oversized_key_before_crypto(auth, monkeypatch):
    import kbindex.nas_auth_mcp as module
    _, verifier, _, _ = auth
    jwk = {"kty":"RSA", "kid":"huge", "n":"A" * 60000, "e":"AQAB"}
    class FakeProcess:
        returncode = 0
        def communicate(self, *args, **kwargs):
            return json.dumps({"keys": [jwk]}).encode(), None
        def poll(self):
            return 0
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
    def forbidden_crypto(*args, **kwargs):
        raise AssertionError("oversized key reached the crypto backend")
    monkeypatch.setattr(module.jwt.PyJWK, "from_dict", forbidden_crypto)
    with pytest.raises(ValueError, match="RSA key size"):
        verifier._fetch(1)


def test_missing_or_invalid_subject_configuration_fails_closed():
    args = ("https://auth.example", "kb-index", "https://auth.example/jwks",
            "https://kb.example/mcp", "https://auth.example")
    with pytest.raises(TypeError):
        Config(*args)
    for invalid in ("", " ", "user\n", " user", "user ", "x" * 256, "\u00e9"):
        with pytest.raises(ValueError, match="allowed subject"):
            Config(*args, invalid)
    assert Config(*args, "valid-sub-123").allowed_subject == "valid-sub-123"


def test_cli_requires_subject_before_opening_database(tmp_path):
    import subprocess
    import sys
    args = [sys.executable, "-m", "kbindex.nas_auth_mcp", "--db", str(tmp_path / "nonexistent.db"),
            "--issuer", "https://auth.example", "--audience", "kb-index", "--jwks-url", "https://auth.example/jwks",
            "--resource-url", "https://kb.example/mcp", "--authorization-server", "https://auth.example"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "--allowed-subject" in result.stderr
    assert not (tmp_path / "nonexistent.db").exists()
    empty = subprocess.run(args + ["--allowed-subject", ""], capture_output=True, text=True, timeout=10)
    assert empty.returncode != 0
    assert "allowed subject" in empty.stderr
    assert not (tmp_path / "nonexistent.db").exists()
