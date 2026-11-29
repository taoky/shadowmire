import json
import logging
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from ..constants import LOCAL_DB_SERIAL_NAME, LOCAL_JSON_NAME
from ..database import LocalVersionKV
from ..errors import PackageNotFoundError
from ..filesystem import fast_readall, overwrite
from ..http import create_requests_session, download
from ..pypi import PyPI
from .base import SyncBase

logger = logging.getLogger(__name__)


class SyncPlainHTTP(SyncBase):
    def __init__(
        self,
        upstream: str,
        basedir: Path,
        local_db: LocalVersionKV,
        sync_packages: bool = False,
        use_pypi_index: bool = False,
    ) -> None:
        self.upstream = upstream
        self.session = create_requests_session()
        self.pypi: PyPI | None
        if use_pypi_index:
            self.pypi = PyPI()
        else:
            self.pypi = None
        super().__init__(basedir, local_db, sync_packages)

    def fetch_remote_versions(self) -> tuple[int, dict[str, int]]:
        remote_pkgs: dict[str, int]
        if not self.pypi:
            remote_pkg_db_url = urljoin(self.upstream, LOCAL_JSON_NAME)
            resp = self.session.get(remote_pkg_db_url)
            resp.raise_for_status()
            remote_pkgs = resp.json()
            # first fallback to max serial in remote_pkgs
            serial = max(remote_pkgs.values()) if remote_pkgs else -1
            # then try to get last serial from remote
            remote_last_serial_url = urljoin(self.upstream, LOCAL_DB_SERIAL_NAME)
            try:
                resp = self.session.get(remote_last_serial_url)
                resp.raise_for_status()
                serial = int(resp.text.strip())
            except (requests.RequestException, ValueError):
                logger.warning(
                    f"cannot get last_serial from upstream, fallback to max package serial in {LOCAL_JSON_NAME}",
                    exc_info=True,
                )
        else:
            serial = self.pypi.changelog_last_serial()
            remote_pkgs = self.pypi.list_packages_with_serial()
        logger.info("Remote has %s packages", len(remote_pkgs))
        with overwrite(self.basedir / "remote.json") as f:
            json.dump(remote_pkgs, f)
            logger.info("File saved to remote.json.")
        return serial, remote_pkgs

    def get_package_metadata(self, package_name: str) -> dict:
        file_url = urljoin(self.upstream, f"json/{package_name}")
        dest = self.jsonmeta_dir / (package_name + ".new")
        success, resp = download(self.session, file_url, dest)
        if not success:
            logger.error(
                "download %s JSON meta fails with code %s",
                package_name,
                resp.status_code if resp is not None else None,
            )
            raise PackageNotFoundError
        # download() streams the body to dest, so it cannot be read from resp
        return json.loads(fast_readall(dest))

    def get_package_simple(self, package_name: str) -> dict:
        if not self.pypi:
            # Use shadowmire static file first for less consumption
            req = self.session.get(
                urljoin(self.upstream, f"simple/{package_name}/index.v1_json")
            )
            if req.status_code == 404:
                raise PackageNotFoundError
            return req.json()
        else:
            return self.pypi.get_package_simple(package_name)

    def download_package_file(self, url: str, dest: Path) -> bool:
        mirror_url = urljoin(self.upstream, urlsplit(url).path.lstrip("/"))
        logger.info("downloading %s -> %s", mirror_url, dest)
        success, resp = download(self.session, mirror_url, dest)
        if (
            not success
            and resp is not None
            and resp.status_code == 404
            and mirror_url != url
        ):
            logger.warning(
                "cannot find %s at upstream, falling back to %s", mirror_url, url
            )
            success, _ = download(self.session, url, dest)
        return success

    def publish_project(
        self, project_dir: Path, original: dict, filtered: dict, core_metadata: dict
    ) -> None:
        json_path = self.jsonmeta_dir / project_dir.name
        json_path.with_name(json_path.name + ".new").rename(json_path)
        self.write_meta_to_simple(project_dir, original, core_metadata)
