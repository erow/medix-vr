import base64
import io
import json
from typing import Any


_TOOL_REGISTRY: dict[str, dict[str, Any]] = {}


def register_tool(*, name: str | None = None, description: str | None = None, parameters: dict | None = None, strict: bool = True):
    """Register a callable tool with a minimal JSON schema."""

    def decorator(func):
        tool_name = name or func.__name__
        doc = (func.__doc__ or "").strip().splitlines()
        tool_description = description or (doc[0] if doc else f"Tool: {tool_name}")
        if parameters is None:
            raise ValueError(f"Tool {tool_name} must define parameters")

        _TOOL_REGISTRY[tool_name] = {
            "func": func,
            "schema": {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": tool_description,
                    "parameters": parameters,
                    "strict": strict,
                },
            },
        }
        return func

    return decorator


def get_registered_tools() -> list[dict[str, Any]]:
    return [entry["schema"] for entry in _TOOL_REGISTRY.values()]


def execute_tool(name: str, args: dict[str, Any], *, context: dict[str, Any] | None = None) -> dict[str, Any]:
    if name not in _TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {name}")
    return _TOOL_REGISTRY[name]["func"](context=context or {}, **args)


def _image_to_data_url(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/jpeg;base64,{encoded}"


def _bbox_to_pixels(bbox: list[float], *, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(x) for x in bbox]
    scale_hint = max(abs(x1), abs(y1), abs(x2), abs(y2))
    
    x1, x2 = x1 * width / 1000, x2 * width / 1000
    y1, y2 = y1 * height / 1000, y2 * height / 1000

    x1, x2 = sorted((round(x1), round(x2)))
    y1, y2 = sorted((round(y1), round(y2)))

    x1 = min(max(x1, 0), width - 1)
    y1 = min(max(y1, 0), height - 1)
    x2 = min(max(x2, x1 + 1), width)
    y2 = min(max(y2, y1 + 1), height)
    return x1, y1, x2, y2


@register_tool(
    description="Crop the current image to inspect a local region before answering.",
    parameters={
        "type": "object",
        "properties": {
            "bbox": {
                "type": "array",
                "description": "Bounding box [x1, y1, x2, y2]. Use normalized coordinates in [0, 1000]. x1 < x2, y1 < y2. x1, y1 is the top-left corner, x2, y2 is the bottom-right corner. 0<=x1,y1,x2,y2<=1000.",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
            }
        },
        "required": ["bbox"],
        "additionalProperties": False,
    },
)
def crop_image(bbox: list[float], *, context: dict[str, Any]) -> dict[str, Any]:
    """Crop a region from the current image and return metadata plus the crop."""
    image = context.get("image")
    if image is None:
        raise ValueError("crop_image requires an image in the tool context")

    x1, y1, x2, y2 = _bbox_to_pixels(bbox, width=image.width, height=image.height)
    cropped = image.crop((x1, y1, x2, y2))
    result = {
        "status": "success",
        "bbox_input": bbox,
        "bbox_pixels": [x1, y1, x2, y2],
        "original_size": [image.width, image.height],
        "crop_size": [cropped.width, cropped.height],
        "cropped_image_url": _image_to_data_url(cropped),
    }
    result["content"] = json.dumps(
        {
            "status": result["status"],
            "bbox_pixels": result["bbox_pixels"],
            "original_size": result["original_size"],
            "crop_size": result["crop_size"],
        },
        ensure_ascii=False,
    )
    return result
    