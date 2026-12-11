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
    Returns the path of the HPC platform script hpc/platform-env.py, or None in the public setup.

    With the WeatherGenerator private repository, the script is looked up in the directory given
    by WEATHERGEN_PRIVATE_REPO_PATH or, if that variable is not set, in WeatherGenerator-private
    next to this repository. The returned path is not checked for existence.

    Without the private repository, None is returned, so callers can fall back to the public
    setup. A WEATHERGEN_PRIVATE_REPO_PATH that is not a directory raises FileNotFoundError.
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
