"""Thin wrappers around the DVC Python API."""

import logging
from pathlib import Path

from dvc.exceptions import DvcException
from dvc.repo import Repo

from clickbait_detector.constants import PROJECT_ROOT

logger = logging.getLogger(__name__)


def dvc_file_for(path: Path) -> Path:
    return path.with_name(f"{path.name}.dvc")


def pull_from_dvc(path: Path, remote: str) -> bool:
    """Restore `path` from a DVC remote. Returns True when the pull succeeded."""
    dvc_file = dvc_file_for(path)
    if not dvc_file.exists():
        logger.info("%s is not tracked by DVC yet, nothing to pull", path)
        return False
    logger.info("Pulling %s from DVC remote '%s'", path, remote)
    try:
        with Repo(str(PROJECT_ROOT)) as repo:
            repo.pull(targets=[str(dvc_file)], remote=remote)
    except DvcException as error:
        logger.warning("DVC pull from '%s' failed: %s", remote, error)
        return False
    return path.exists()


def push_to_dvc(path: Path, remote: str) -> None:
    """Track `path` with DVC (writes <path>.dvc) and upload it to a DVC remote."""
    logger.info("Pushing %s to DVC remote '%s'", path, remote)
    with Repo(str(PROJECT_ROOT)) as repo:
        repo.add(str(path))
        repo.push(targets=[str(dvc_file_for(path))], remote=remote)
