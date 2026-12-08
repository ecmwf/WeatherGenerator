# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import os
from pathlib import Path

_REPO_ROOT = Path(
    __file__
).parent.parent.parent.parent.parent.parent  # TODO use importlib for resources


def get_platform_env_script() -> Path | None:
    """
    Returns the path of hpc/platform-env.py in the WeatherGenerator private repository.

    The repository is taken from WEATHERGEN_PRIVATE_REPO_PATH if set, and is otherwise expected
    next to this repository. Without the environment variable, a missing repository is not an
    error: None is returned, as in the public setup.
    """
    if "WEATHERGEN_PRIVATE_REPO_PATH" in os.environ:
        path = Path(os.environ["WEATHERGEN_PRIVATE_REPO_PATH"]).resolve()
        if not path.is_dir():
            msg = f"WEATHERGEN_PRIVATE_REPO_PATH is not a directory: {path}"
            raise FileNotFoundError(msg)
    else:
        path = (_REPO_ROOT.parent / "WeatherGenerator-private").resolve()
        if not path.is_dir():
            return None
    return path / "hpc" / "platform-env.py"
