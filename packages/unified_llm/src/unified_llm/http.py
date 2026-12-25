from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import socket
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from unified_llm.errors import ProviderTimeoutError, ProviderTransientError


@dataclass(frozen=True)
class HTTPResponse:
    status_code: int
    headers: dict[str, str]
    body: str


Transport = Callable[[str, dict[str, str], dict[str, Any], float], HTTPResponse]


def make_urllib_transport(provider_name: str) -> Transport:
    def _transport(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout_seconds: float,
    ) -> HTTPResponse:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib_request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=timeout_seconds) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return HTTPResponse(
                    status_code=resp.status,
                    headers=resp_headers,
                    body=resp.read().decode("utf-8", errors="replace"),
                )
        except urllib_error.HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            return HTTPResponse(status_code=exc.code, headers=resp_headers, body=body)
        except (TimeoutError, socket.timeout) as exc:
            raise ProviderTimeoutError(
                f"{provider_name} request timed out.", provider=provider_name
            ) from exc
        except urllib_error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ProviderTimeoutError(
                    f"{provider_name} request timed out.", provider=provider_name
                ) from exc
            raise ProviderTransientError(
                f"Network error communicating with {provider_name}.", provider=provider_name
            ) from exc

    return _transport
