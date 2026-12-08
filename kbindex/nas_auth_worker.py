"""Single-request child process for nas-auth MCP queries; stdin/stdout are private pipes."""
from __future__ import annotations

import json
import logging
import sys

from .nas_auth_mcp import MAX_BODY, MAX_TOOL_RESULT, StaleSnapshotError, _IndexReader


def serialize_result(result, operation):
    """Limit all metadata and body; trim only document text and provide a continuation."""
    encoded = json.dumps(result, ensure_ascii=False)
    if len(encoded.encode("utf-8")) <= MAX_TOOL_RESULT:
        return encoded
    if operation != "read_doc" or not result.get("found") or not result.get("text"):
        raise ValueError("response too large")
    original = result["text"]
    result["truncated"] = True
    lo, hi, best = 0, len(original), 0
    while lo <= hi:
        n = (lo + hi) // 2
        result["text"] = original[:n]
        result["next_offset"] = result["offset"] + n
        candidate = json.dumps(result, ensure_ascii=False)
        if len(candidate.encode("utf-8")) <= MAX_TOOL_RESULT:
            best = n
            lo = n + 1
        else:
            hi = n - 1
    if best == 0:
        raise ValueError("response too large")
    result["text"] = original[:best]
    result["next_offset"] = result["offset"] + best
    return json.dumps(result, ensure_ascii=False)


def main():
    logging.disable(logging.CRITICAL)
    try:
        raw = sys.stdin.buffer.read(MAX_BODY + 1)
        if len(raw) > MAX_BODY:
            raise ValueError("request too large")
        request = json.loads(raw)
        operation = request["operation"]
        if operation not in ("search", "grep", "neighbors", "read_doc"):
            raise ValueError("invalid operation")
        reader = _IndexReader(request["path"], load_vectors=operation != "grep")
        raw_result = reader.call(operation, *request["args"], **request["kwargs"])
        try:
            result = serialize_result(json.loads(raw_result), operation)
            reply = {"value": result}
        except ValueError:
            reply = {"error": "response too large"}
    except StaleSnapshotError:
        reply = {"error": "index changed"}
    except Exception:
        reply = {"error": "query failed"}
    sys.stdout.buffer.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
