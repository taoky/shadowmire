import json
import logging
from pathlib import Path

from ..constants import IGNORE_THRESHOLD
from ..database import LocalVersionKV
from ..filesystem import overwrite
from ..http import create_requests_session, download
from ..pypi import PyPI
from .base import SyncBase, UpdateDisposition

logger = logging.getLogger(__name__)


class SyncPyPI(SyncBase):
    def __init__(
        self, basedir: Path, local_db: LocalVersionKV, sync_packages: bool = False
    ) -> None:
        self.pypi = PyPI()
        self.session = create_requests_session()
        self.last_serial: int | None = None
        self.remote_packages: dict[str, int] | None = None
        super().__init__(basedir, local_db, sync_packages)

    def fetch_remote_versions(self) -> tuple[int, dict[str, int]]:
        self.last_serial = self.pypi.changelog_last_serial()
        self.remote_packages = self.pypi.list_packages_with_serial()
        logger.info("Remote has %s packages", len(self.remote_packages))
        with overwrite(self.basedir / "remote.json") as f:
            json.dump(self.remote_packages, f)
            logger.info("File saved to remote.json.")
        return self.last_serial, self.remote_packages

    def get_package_metadata(self, package_name: str) -> dict:
        return self.pypi.get_package_metadata(package_name)

    def get_package_simple(self, package_name: str) -> dict:
        return self.pypi.get_package_simple(package_name)

    def handle_missing_project(self, package_name: str) -> UpdateDisposition:
        recorded = (
            self.remote_packages.get(package_name) if self.remote_packages else None
        )
        project_dir = self.simple_dir / package_name
        if (
            recorded is not None
            and self.last_serial is not None
            and abs(recorded - self.last_serial) < IGNORE_THRESHOLD
            and not (project_dir / "index.v1_json").is_file()
            and not (project_dir / "index.html").is_file()
            and not (project_dir / "index.v1_html").is_file()
        ):
            logger.warning(
                "%s missing from upstream (serial %s, latest %s), try next time",
                package_name,
                recorded,
                self.last_serial,
            )
            return UpdateDisposition.DEFERRED

        logger.warning(
            "%s missing from upstream (serial %s, latest %s), removing and ignoring it",
            package_name,
            recorded,
            self.last_serial,
        )
        return self.reject_project(package_name)

    def download_package_file(self, url: str, dest: Path) -> bool:
        logger.info("downloading %s -> %s", url, dest)
        success, _ = download(self.session, url, dest)
        return success

    def publish_project(
        self, project_dir: Path, original: dict, filtered: dict, core_metadata: dict
    ) -> None:
        self.write_meta_to_simple(project_dir, filtered, core_metadata)
        with overwrite(self.jsonmeta_dir / project_dir.name) as f:
            json.dump(original, f)
