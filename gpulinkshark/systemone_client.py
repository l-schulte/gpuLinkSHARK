"""HTTP client for System One decision models (/v1/systemone)."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class SystemOneRequestError(RuntimeError):
    """Raised when the HTTP request fails."""


class SystemOneProtocolError(ValueError):
    """Raised when the response violates the expected /v1/systemone schema."""


class SystemOneClient:
    """Minimal synchronous client for /v1/systemone decision endpoints."""

    def __init__(self, endpoint_url: str, model: str, timeout_s: float = 30.0) -> None:
        self._endpoint_url = endpoint_url
        self._model = model
        self._timeout_s = timeout_s

    def health_url(self) -> str:
        """Derive the /health URL from the /v1/systemone endpoint URL."""
        parts = urllib.parse.urlsplit(self._endpoint_url)
        return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/health", "", ""))

    def wait_until_ready(self, timeout_s: float = 180.0, poll_interval_s: float = 2.0) -> None:
        """Poll the /health endpoint until it returns HTTP 200 or raise SystemOneRequestError."""
        url = self.health_url()
        deadline = time.monotonic() + timeout_s
        last_error: Exception | None = None

        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=min(2.0, self._timeout_s)) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last_error = exc
            time.sleep(poll_interval_s)

        raise SystemOneRequestError(f"Model server not ready at {url} within {timeout_s:.0f}s: {last_error}")

    def decide_nouls(
        self,
        state: str,
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, float]:
        """Submit state and noul questions to /v1/systemone and return validated probabilities."""
        if not questions:
            raise ValueError("questions must not be empty")

        payload = json.dumps(
            {
                "model": self._model,
                "state": state,
                "questions": questions,
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            self._endpoint_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                if response.status != 200:
                    raise SystemOneRequestError(f"Unexpected HTTP status {response.status} from {self._endpoint_url}")
                raw_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise SystemOneRequestError(f"Model server HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise SystemOneRequestError(f"Failed to reach endpoint {self._endpoint_url}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise SystemOneRequestError(f"No response from {self._endpoint_url} within {self._timeout_s:.0f}s") from exc

        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise SystemOneProtocolError(f"Model server returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
            raise SystemOneProtocolError(f"Model response missing 'answers' object: {data!r}")

        answers_raw: dict[str, Any] = data["answers"]
        parsed: dict[str, float] = {}

        for key in questions:
            if key not in answers_raw:
                raise SystemOneProtocolError(f"Model response missing answer for question {key!r}")
            ans = answers_raw[key]
            if not isinstance(ans, dict) or ans.get("type") != "noul":
                raise SystemOneProtocolError(f"Expected 'noul' answer for {key!r}, got: {ans!r}")

            prob = ans.get("noul")
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not 0.0 <= float(prob) <= 1.0:
                raise SystemOneProtocolError(f"Invalid 'noul' probability {prob!r} for {key!r}")

            parsed[key] = float(prob)

        return parsed
