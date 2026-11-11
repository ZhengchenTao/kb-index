"""Single JWKS fetch in a killable process. stdout contains only the public JWKS."""
from __future__ import annotations

import sys
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def main():
    try:
        req = urllib.request.Request(sys.argv[1], headers={"Accept": "application/json"})
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=5) as response:
            data = response.read(65537)
        if len(data) > 65536:
            raise ValueError("JWKS too large")
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    except Exception:
        sys.exit(1)


if __name__ == "__main__":
    main()
