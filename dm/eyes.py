"""Local SAM 3 transport used by the tabletop pipeline."""
from __future__ import annotations

import io
import time
import urllib.error
import urllib.request

import numpy as np

SAM3 = "http://127.0.0.1:8115"


def _post(url: str, **arrays):
    """POST an .npz, the reply's .npz back; on a connection or HTTP error again after 5, 15, 40 s (a service restarted
    under the loop, as SAM 3 is to free its cache), then give up."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    for wait in (5, 15, 40, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=buf.getvalue(), method="POST"), timeout=60) as r:
                return np.load(io.BytesIO(r.read()))
        except (urllib.error.URLError, ConnectionError):
            if wait is None:
                raise
            time.sleep(wait)
