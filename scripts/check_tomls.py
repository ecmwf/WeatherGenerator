#!/usr/bin/env -S uv run

"""
Checks that all pyproject.toml files are consistent for select sections
USAGE EXAMPLE: ./scripts/actions.sh toml-check from the root of the repo
"""

import tomllib
from pathlib import Path

_REPO_ROOT = Path(__file__).parent.parent


def read_checked_fields(path):
    with open(path, "rb") as toml_file:
        metadata = tomllib.load(toml_file)

    fields = {}
    for field in ("build-system", "project.requires-python"):
        value = metadata
        for key in field.split("."):
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"{path}: missing {field}")
            value = value[key]
        fields[field] = value
    return fields


def check_tomls(main_toml, *tomls):
    expected = read_checked_fields(main_toml)
    mismatches = []
    for path in tomls:
        for field, value in read_checked_fields(path).items():
            if value != expected[field]:
                mismatches.append(
                    f"{path}: {field} is {value!r}, expected {expected[field]!r} from {main_toml}"
                )
    if mismatches:
        raise ValueError("\n".join(mismatches))


if __name__ == "__main__":
    main_toml = _REPO_ROOT / "pyproject.toml"
    sub_packages = ["evaluate", "common", "metrics", "readers_extra"]
    tomls = [_REPO_ROOT / "packages" / package / "pyproject.toml" for package in sub_packages]
    try:
        check_tomls(main_toml, *tomls)
    except ValueError as error:
        raise SystemExit(str(error)) from error
