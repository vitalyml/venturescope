"""JSON domain profile loading."""

from __future__ import annotations

import json
from pathlib import Path


def load_profile(name: str) -> dict:
    profile_path = Path(__file__).with_name(f"{name}.json")
    with profile_path.open(encoding="utf-8") as profile_file:
        return json.load(profile_file)
