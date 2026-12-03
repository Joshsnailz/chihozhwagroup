"""Where the project keeps its data.

Built data, run outputs and traces live under one folder, set by `CHIHOZHWA_DATA_DIR`
in the environment or in a `.env` file beside `pyproject.toml`. With neither, it is the
`data` folder in the repo, which is what the hosted checks use.

Commands and their defaults write paths as `data/...`. Such a path means "inside the
data folder", wherever that is. Any other path is used as given.

The folder can be on an external drive. If that drive is not mounted, the command stops
with a message. It does not quietly write to a folder of the same name on the internal
disk.
"""

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# The `.env` file is looked for beside `pyproject.toml`, wherever a command is run from.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHIHOZHWA_", env_file=ENV_FILE, extra="ignore")

    data_dir: Path = Path("data")


def data_dir() -> Path:
    """The data folder, after checking that its drive is there."""
    folder = Settings().data_dir.expanduser()
    parts = folder.parts
    if len(parts) > 2 and parts[1] == "Volumes":
        drive = Path(*parts[:3])
        if not os.path.ismount(drive):
            raise SystemExit(
                f"The data folder is set to {folder}, but the drive {drive} is not mounted. "
                "Connect the drive, or change CHIHOZHWA_DATA_DIR."
            )
    return folder


def data_path(value: str) -> Path:
    """A command-line path. One that starts with `data/` is placed in the data folder."""
    path = Path(value)
    if not path.is_absolute() and path.parts[:1] == ("data",):
        return data_dir().joinpath(*path.parts[1:])
    return path
