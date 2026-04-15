import base64
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from PIL import Image

from .tool import execute_tool, get_registered_tools


_JSON_RE = re.compile(r"\{[\s\S]*\}")


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


def _maybe_parse_json_blob(text: str) -> Optional[dict[str, Any]]:
    """
    Best-effort extraction of a JSON object from model text.

    Supports:
    - raw JSON object
    - JSON wrapped in <tool_call>...</tool_call> or fenced code blocks
    """
    t = text.strip()
    if not t:
        return None

    # Prefer the largest JSON-like blob; this is intentionally permissive.
    m = _JSON_RE.search(t)
    if not m:
        return None

    blob = m.group(0)
    try:
        return json.loads(blob)
    except Exception:
        return None


def parse_tool_calls(text: str) -> list[ToolCall]:
    payload = _maybe_parse_json_blob(text)
    if not payload:
        return []

    tool_calls = payload.get("tool_calls")
    if not isinstance(tool_calls, list):
        return []

    out: list[ToolCall] = []
    for item in tool_calls:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("tool") or item.get("function")
        args = item.get("arguments") or item.get("args") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            continue
        out.append(ToolCall(name=name, arguments=args))
    return out


def get_tool_schemas(*, tool_names: Optional[list[str]] = None) -> list[dict[str, Any]]:
    schemas = get_registered_tools()
    if tool_names is None:
        return schemas
    wanted = set(tool_names)
    return [s for s in schemas if s.get("function", {}).get("name") in wanted]


def data_url_to_image(data_url: str) -> Image.Image:
    if not data_url.startswith("data:image/"):
        raise ValueError("expected data:image/* data URL")
    header, b64 = data_url.split(",", 1)
    if ";base64" not in header:
        raise ValueError("expected base64 data URL")
    raw = base64.b64decode(b64)
    from io import BytesIO

    img = Image.open(BytesIO(raw))
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def run_tool_call(
    call: ToolCall,
    *,
    image: Optional[Image.Image] = None,
    extra_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    ctx = {}
    if extra_context:
        ctx.update(extra_context)
    if image is not None:
        ctx["image"] = image
    return execute_tool(call.name, call.arguments, context=ctx)

