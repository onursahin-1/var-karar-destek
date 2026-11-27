"""Ortak JSON olay şeması ve doğrulayıcı.

Her olay (event) bir pozisyonu temsil eder: 1-3 kamera açısı, temas anı,
faul / faul değil kararı, faul türü ve sertlik bilgisi.
"""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator

SCHEMA_VERSION = "0.3.0"

ACTION_CLASSES = [
    "tackling",
    "standing_tackling",
    "high_leg",
    "holding",
    "pushing",
    "elbowing",
    "challenge",
    "dive",
    "handball",
]

OFFENCE_CLASSES = ["offence", "no_offence", "between"]
SEVERITY_CLASSES = [
    "none",
    "no_card",
    "borderline_no_yellow",
    "yellow",
    "borderline_yellow_red",
    "red",
]
MAX_VIEWS = 4
SPLITS = ["train", "val", "test", "independent"]

EVENT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "FaulOlayi",
    "type": "object",
    "required": ["event_id", "group_id", "source", "split", "views", "label"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"type": "string"},
        "event_id": {"type": "string", "minLength": 1},
        "group_id": {"type": "string", "minLength": 1},
        "source": {"type": "string", "minLength": 1},
        "split": {"enum": SPLITS},
        "views": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_VIEWS,
            "items": {
                "type": "object",
                "required": ["view_id", "path"],
                "additionalProperties": False,
                "properties": {
                    "view_id": {"type": "integer", "minimum": 0},
                    "path": {"type": "string", "minLength": 1},
                    "fps": {"type": "number", "exclusiveMinimum": 0},
                    "contact_frame": {"type": "integer", "minimum": 0},
                    "start_frame": {"type": "integer", "minimum": 0},
                    "end_frame": {"type": "integer", "minimum": 0},
                    "camera_type": {"type": "string"},
                    "replay_speed": {"type": "number", "exclusiveMinimum": 0},
                },
            },
        },
        "label": {
            "type": "object",
            "required": ["offence"],
            "additionalProperties": False,
            "properties": {
                "offence": {"enum": OFFENCE_CLASSES},
                "action": {"enum": ACTION_CLASSES},
                "severity": {"enum": SEVERITY_CLASSES},
                "handball": {"type": "boolean"},
            },
        },
        "source_info": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "match": {"type": "string"},
                "competition": {"type": "string"},
                "date": {"type": "string"},
                "minute": {"type": "string"},
                "url": {"type": "string"},
            },
        },
        "annotator": {"type": "string"},
        "rule_refs": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
}

_VALIDATOR = Draft202012Validator(EVENT_SCHEMA)


def validate_event(event: dict[str, Any]) -> list[str]:
    """Olayı şemaya göre doğrular; hata mesajlarının listesini döndürür (boşsa geçerli)."""
    errors = sorted(_VALIDATOR.iter_errors(event), key=lambda e: list(e.path))
    messages = []
    for err in errors:
        loc = "/".join(str(p) for p in err.path) or "<kök>"
        messages.append(f"{loc}: {err.message}")
    return messages


def is_valid(event: dict[str, Any]) -> bool:
    """Olay şemaya uyuyorsa True döndürür."""
    return not validate_event(event)
