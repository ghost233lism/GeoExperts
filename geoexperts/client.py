"""OpenAI-compatible vLLM client shared by inference and frozen GRPO rewards."""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from geoexperts import AC_MODEL
from geoexperts.iar import parse_iar
from geoexperts.outputs import RG_FORMAT
from geoexperts.prompts import AC_PROMPT, RG_PROMPT, rg_query


def _is_local(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class ChatClient:
    base_url: str
    api_key: str = field(default="EMPTY", repr=False)
    timeout: float = 120.0
    seed: int = 20260801
    use_schema: bool = True
    disable_thinking: bool = True

    def generate(
        self,
        model: str,
        system: str,
        query: str,
        *,
        max_tokens: int,
        schema: dict | None = None,
        **sampling,
    ) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": query.strip()},
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "seed": self.seed,
            "stream": False,
            **sampling,
        }
        if schema and self.use_schema:
            payload["response_format"] = schema
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        # Local vLLM services should never be sent through a system proxy.
        open_url = urllib.request.urlopen
        if _is_local(self.base_url):
            open_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        try:
            with open_url(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{model} HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"{model} connection failed: {exc}") from exc
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"{model} returned no chat completion") from exc
        if not isinstance(content, str):
            raise RuntimeError(f"{model} returned a non-text completion")
        return content


@dataclass(frozen=True)
class RegionalGeocoder:
    """Use AC on SG to select exactly one RG adapter for the address."""

    client: ChatClient
    rg_max_tokens: int = 64
    ac_max_tokens: int = 8
    ac_model: str = AC_MODEL

    def geocode(self, address: str) -> tuple[str, str]:
        label = self.client.generate(
            self.ac_model, AC_PROMPT, address, max_tokens=self.ac_max_tokens
        )
        iar = parse_iar(label)
        response = self.client.generate(
            iar, RG_PROMPT, rg_query(address), max_tokens=self.rg_max_tokens, schema=RG_FORMAT
        )
        return iar, response
