"""Getting the raw headlines: DVC remote first, public source as a fallback."""

import gzip
import logging
from pathlib import Path

import requests
from dvc.exceptions import DvcException
from omegaconf import DictConfig

from clickbait_detector.constants import PROJECT_ROOT
from clickbait_detector.dvc_storage import pull_from_dvc, push_to_dvc

logger = logging.getLogger(__name__)


def raw_file_path(raw_dir: Path, class_name: str) -> Path:
    return raw_dir / f"{class_name}.txt"


def download_data(sources: dict[str, str], raw_dir: Path, timeout_seconds: float) -> None:
    """Download the gzipped headline lists from their public source.

    Writes one clean text file per class: one unique headline per line.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    for class_name, url in sources.items():
        logger.info("Downloading %s headlines from %s", class_name, url)
        response = requests.get(url, timeout=timeout_seconds)
        response.raise_for_status()
        text = gzip.decompress(response.content).decode("utf-8")
        stripped_lines = (line.strip() for line in text.splitlines())
        headlines = list(dict.fromkeys(line for line in stripped_lines if line))
        # Keep the DVC hash identical on Windows and Unix.
        raw_file_path(raw_dir, class_name).write_text(
            "\n".join(headlines) + "\n", encoding="utf-8", newline="\n"
        )
        logger.info("Saved %d %s headlines", len(headlines), class_name)


def ensure_data(data_cfg: DictConfig) -> Path:
    """Make sure the raw data is on disk and return its directory.

    Order: local copy -> `dvc pull` from the data remote -> download from the
    public source (and push the result to the DVC remote for next time).
    """
    raw_dir = PROJECT_ROOT / data_cfg.raw_dir
    expected_files = [raw_file_path(raw_dir, name) for name in data_cfg.class_names]

    def data_present() -> bool:
        return all(path.exists() for path in expected_files)

    if data_present():
        return raw_dir
    if pull_from_dvc(raw_dir, data_cfg.dvc_remote) and data_present():
        return raw_dir

    download_data(dict(data_cfg.sources), raw_dir, data_cfg.download_timeout_seconds)
    try:
        push_to_dvc(raw_dir, data_cfg.dvc_remote)
    except DvcException as error:
        logger.warning("Could not push the data to DVC remote: %s", error)
    return raw_dir
