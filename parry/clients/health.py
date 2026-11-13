# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Startup reachability check for OpenAI-compatible model servers."""

import urllib.error
import urllib.request


def check_url_health(url: str, name: str, timeout: float = 10.0, api_key: str | None = None) -> None:
    """Raise RuntimeError unless ``url`` answers on /health or /v1/models."""
    base_url = url.rstrip("/")
    if not base_url.startswith(("http://", "https://")):
        base_url = f"http://{base_url}"
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]

    last_error = None
    for endpoint in (f"{base_url}/health", f"{base_url}/v1/models"):
        try:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            request = urllib.request.Request(endpoint, headers=headers, method="GET")
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError, ValueError) as e:
            last_error = e
    raise RuntimeError(f"{name} is not reachable at {url} (last error: {last_error})")
