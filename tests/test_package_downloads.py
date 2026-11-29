import json
from io import BytesIO
from unittest.mock import Mock

import pytest
from requests import Response
from urllib3.response import HTTPResponse

from shadowmire.constants import PACKAGE_FILES_PENDING
from shadowmire.database import LocalVersionKV
from shadowmire.errors import PackageNotFoundError
from shadowmire.filters import (
    PACKAGE_FILTER,
    FileInclusionChecker,
    PackageInclusionChecker,
)
from shadowmire.sync.base import Updated, UpdateDisposition
from shadowmire.sync.plain_http import SyncPlainHTTP
from shadowmire.sync.pypi import SyncPyPI

MIRROR = "https://mirror.example/pypi/"
PYPI = "https://files.pythonhosted.org/"
PROJECT = "demo"
FILE_FILTER = FileInclusionChecker((), (), False, False, None, 0)
INCLUDE = PackageInclusionChecker((), ())


def release(version, serial, core_metadata):
    filename = f"demo-{version}-py3-none-any.whl"
    path = f"packages/ab/cd/{filename}"
    file = {
        "filename": filename,
        "url": PYPI + path,
        "size": 5,
        "digests": {"sha256": "abc"},
    }
    meta = {
        "info": {"name": PROJECT},
        "last_serial": serial,
        "releases": {version: [file]},
    }
    simple = {"files": [{"filename": filename, "core-metadata": core_metadata}]}
    return path, meta, simple


@pytest.fixture
def upstream(tmp_path):
    db = LocalVersionKV(tmp_path / "local.db", tmp_path / "local.json")

    def setup(backend):
        if backend is SyncPlainHTTP:
            syncer = SyncPlainHTTP(MIRROR, tmp_path, db, sync_packages=True)
        else:
            syncer = SyncPyPI(tmp_path, db, sync_packages=True)
        routes = {}

        def get(url, **kwargs):
            body = routes[url]
            response = Response()
            response.status_code = body if isinstance(body, int) else 200
            response.raw = HTTPResponse(
                body=BytesIO(b"" if isinstance(body, int) else body),
                preload_content=False,
            )
            return response

        syncer.session.get = Mock(side_effect=get)

        def advertise(version, serial, *, unhashed=False):
            core_metadata = True if unhashed else {"sha256": "def"}
            path, meta, simple = release(version, serial, core_metadata)
            if isinstance(syncer, SyncPlainHTTP):
                routes[MIRROR + "json/demo"] = json.dumps(meta).encode()
                routes[MIRROR + "simple/demo/index.v1_json"] = json.dumps(
                    simple
                ).encode()
                url = MIRROR + path
            else:
                syncer.get_package_metadata = Mock(return_value=meta)
                syncer.get_package_simple = Mock(return_value=simple)
                url = PYPI + path
            syncer.fetch_remote_versions = Mock(
                return_value=(serial, {PROJECT: serial})
            )
            routes[url] = b"wheel"
            routes[url + ".metadata"] = b"metadata"
            return url, tmp_path / path

        return syncer, routes, advertise

    yield setup
    db.conn.close()


@pytest.mark.parametrize("backend", [SyncPyPI, SyncPlainHTTP])
def test_failed_replacement_keeps_published_files_until_retry(upstream, backend):
    syncer, routes, advertise = upstream(backend)
    _, old = advertise("1.0", 41)
    assert syncer.do_update(PROJECT, FILE_FILTER, True) == Updated(41)
    index = syncer.simple_dir / PROJECT / "index.v1_json"
    published = [index, index.with_name("index.v1_html"), syncer.jsonmeta_dir / PROJECT]
    before = [path.read_bytes() for path in published]
    url, new = advertise("1.1", 42)
    # Plain HTTP tries both sources before giving up on an advertised sidecar.
    routes[url + ".metadata"] = 404
    if backend is SyncPlainHTTP:
        routes[PYPI + url.removeprefix(MIRROR) + ".metadata"] = 404

    assert not syncer.parallel_update([PROJECT], INCLUDE, FILE_FILTER)
    assert syncer.local_db.get(PROJECT) == 41
    assert [path.read_bytes() for path in published] == before
    assert old.read_bytes() == b"wheel"
    assert old.with_suffix(".whl.metadata").read_bytes() == b"metadata"
    assert new.read_bytes() == b"wheel"

    del routes[url]  # A retry must reuse the wheel already on disk.
    routes[url + ".metadata"] = b"metadata"
    assert syncer.parallel_update([PROJECT], INCLUDE, FILE_FILTER)
    assert syncer.local_db.get(PROJECT) == 42
    assert json.loads(index.read_bytes())["files"][0]["filename"] == new.name
    assert not old.exists()
    assert not old.with_suffix(".whl.metadata").exists()


@pytest.mark.parametrize("backend", [SyncPyPI, SyncPlainHTTP])
@pytest.mark.parametrize("scan", ["verify", "reconcile"])
def test_failed_same_serial_repair_is_in_next_incremental_plan(upstream, backend, scan):
    syncer, routes, advertise = upstream(backend)
    url, wheel = advertise("1.0", 42)
    db = syncer.local_db
    assert syncer.do_update(PROJECT, FILE_FILTER, True) == Updated(42)
    wheel.with_suffix(".whl.metadata").unlink()
    # Reconciliation scans retained projects when the package policy filters files.
    checker = PackageInclusionChecker(
        (), (), (PACKAGE_FILTER.convert("include:^demo$", None, None),)
    )

    def plan(reconcile=False):
        return syncer.determine_sync_plan(
            db.dump(),
            checker,
            reconcile_package_files=reconcile,
            local_file_serials=db.dump_file_serials(),
        )

    routes[url + ".metadata"] = 500
    assert plan().update == []
    if scan == "reconcile":
        assert not syncer.do_sync_plan(plan(True), checker, FILE_FILTER)
    else:
        assert not syncer.check_and_update(
            [PROJECT], checker, FILE_FILTER, {PROJECT}, {str(wheel)}, False
        )
    assert db.get(PROJECT) == 42
    assert db.dump_file_serials()[PROJECT] == PACKAGE_FILES_PENDING
    assert plan().update == [PROJECT]
    del routes[url]
    routes[url + ".metadata"] = b"metadata"
    assert syncer.do_sync_plan(plan(), checker, FILE_FILTER)
    assert db.dump_file_serials()[PROJECT] == 42
    assert plan().update == []


def test_transient_404_after_failed_first_download(upstream):
    syncer, routes, advertise = upstream(SyncPyPI)
    url, _ = advertise("1.0", 42)
    routes[url + ".metadata"] = 500
    assert not syncer.parallel_update([PROJECT], INCLUDE, FILE_FILTER)
    # Older versions leave the project directory behind on an interrupted update.
    project_dir = syncer.simple_dir / PROJECT
    project_dir.mkdir(exist_ok=True)
    syncer.remote_packages = {PROJECT: 42}
    syncer.last_serial = 43
    syncer.get_package_metadata = Mock(side_effect=PackageNotFoundError)
    assert syncer.do_update(PROJECT, FILE_FILTER, True) is UpdateDisposition.DEFERRED
    assert syncer.parallel_update([PROJECT], INCLUDE, FILE_FILTER)
    assert syncer.local_db.get(PROJECT) is None

    # A published legacy HTML index still activates the removal policy.
    (project_dir / "index.html").write_text("<html></html>")
    assert syncer.do_update(PROJECT, FILE_FILTER, True) is UpdateDisposition.IGNORED
    assert syncer.local_db.get(PROJECT) == -1


@pytest.mark.parametrize("missing", ["wheel", "sidecar"])
def test_plain_http_artifacts_fall_back_independently(upstream, missing):
    syncer, routes, advertise = upstream(SyncPlainHTTP)
    mirror_url, wheel = advertise("1.0", 42)
    original_url = PYPI + mirror_url.removeprefix(MIRROR)
    if missing == "wheel":
        routes[mirror_url] = 404
        routes[original_url] = b"wheel"
        expected = [mirror_url, original_url, mirror_url + ".metadata"]
    else:
        wheel.parent.mkdir(parents=True)
        wheel.write_bytes(b"wheel")
        routes[mirror_url + ".metadata"] = 404
        routes[original_url + ".metadata"] = b"metadata"
        expected = [mirror_url + ".metadata", original_url + ".metadata"]

    assert syncer.do_update(PROJECT, FILE_FILTER, True) == Updated(42)
    assert [call.args[0] for call in syncer.session.get.call_args_list][2:] == expected


@pytest.mark.parametrize("backend", [SyncPyPI, SyncPlainHTTP])
def test_wrong_size_wheel_reuses_existing_sidecar(upstream, backend):
    syncer, routes, advertise = upstream(backend)
    url, wheel = advertise("1.0", 42, unhashed=True)
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"short download")
    wheel.with_suffix(".whl.metadata").write_bytes(b"existing metadata")
    del routes[url + ".metadata"]
    assert syncer.do_update(PROJECT, FILE_FILTER, True) == Updated(42)
    assert wheel.read_bytes() == b"wheel"
    assert wheel.with_suffix(".whl.metadata").read_bytes() == b"existing metadata"
