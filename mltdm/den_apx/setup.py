# -*- coding: utf-8 -*-
"""Download, verify and install the den_apx model archive (``apx_model.tar.gz``)
and the driver-feature store (``apx_feat.hdf``).

The Zenodo record holds both as separate files. The archive (built by
``tools/package_apx.py``) holds::

    apx_model/VERSION.json
    apx_model/hXX/...            one folder per trained horizon
    apx_feat.hdf                 (optional, older archives only) prebuilt driver-feature store
    SHA256SUMS                   "<sha256>  <path>" for every file above

:func:`setup` installs it as ``data_dir/apx_model`` (mltdm.yaml ``apx_model_dir``)
and downloads the store as ``data_dir/apx_feat.hdf`` (``apx_feat``) with
:func:`apx_feat.download_feat`, falling back to the archive's store if the
archive carries one.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
import zlib
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from urllib.parse import urljoin

import numpy as np
import requests

import mltdm
from mltdm.io import dl_file
from mltdm.den_apx import _zenodo
from mltdm.den_apx import apx_feat as _af
from mltdm.den_apx import apx_model as _am

__all__ = ["setup"]

HORIZONS = _am.HORIZONS
ARCHIVE_NAME = "apx_model.tar.gz"
_MODEL_TOP = "apx_model"            # top-level folder inside the archive
_FEAT_NAME = "apx_feat.hdf"         # optional store at the archive root
_SUMS = "SHA256SUMS"
_TMP_PREFIX = ".apx_setup_"
_STALE_TMP_S = 3600                 # temp folders older than this are leftovers of a crash
_DISK_MARGIN = 200 * 2**20          # bytes kept free while extracting
_REPLACE_TRIES, _REPLACE_WAIT_S = 5, 0.5


class _BadArchive(RuntimeError):
    """The archive itself is corrupt or fails verification (a download of it is deleted)."""


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────
def _hash(path, algo="sha256", bufsize=1 << 22) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def _check_horizons(horizons) -> list:
    """Sorted unique horizons; a scalar (int, numpy integer, 0-d array, '6') is one horizon.

    Each horizon is validated by :func:`apx_model._check_horizon`, so
    ``setup`` and ``load_horizon`` accept the same values.
    """
    if horizons is None:
        return list(HORIZONS)
    if isinstance(horizons, (str, bytes)) or not isinstance(horizons, Iterable) \
            or (isinstance(horizons, np.ndarray) and horizons.ndim == 0):
        horizons = [horizons]
    return sorted({_am._check_horizon(h) for h in horizons})


def _hdir(h) -> str:
    return f"h{int(h):02d}"


def _installed(mdir: Path) -> list:
    """Horizons with a complete-looking folder (manifest.json) in an installation."""
    return [h for h in HORIZONS if (mdir / _hdir(h) / "manifest.json").is_file()]


def _read_version(mdir: Path) -> dict | None:
    try:
        return json.loads((mdir / "VERSION.json").read_text())
    except (OSError, ValueError):
        return None


def _same_build(a: dict | None, b: dict | None) -> bool:
    """Can horizon folders from installations a and b be mixed?"""
    if not a or not b:
        return False
    key = lambda v: (v.get("model"), v.get("model_format"),            # noqa: E731
                     (v.get("ref") or {}).get("artifacts_git_commit"))
    return key(a) == key(b)


def _is_url(s) -> bool:
    return isinstance(s, str) and s.lower().startswith(("http://", "https://"))


def _record_url(c=None) -> str:
    """URL of the Zenodo record (``mltdm.yaml`` 'zenodo'), ending in '/' (see :mod:`._zenodo`)."""
    return _zenodo.record_url(c)


def _zenodo_md5(zenodo_url: str, name: str):
    """md5 of ``name`` in the Zenodo record, from the REST API; None if unavailable."""
    return _zenodo.zenodo_md5(zenodo_url, name)


_DRIVE = re.compile(r"^[A-Za-z]:")


def _member_path(ti: tarfile.TarInfo, root: Path) -> PurePosixPath | None:
    """Relative path of a safe archive member (regular file or folder); None for '.' entries.

    Raises _BadArchive for links, devices, absolute paths, '..', backslashes,
    drive letters or any path resolving outside ``root``.
    """
    name = ti.name
    bad = (not (ti.isfile() or ti.isdir()) or "\\" in name or _DRIVE.match(name))
    p = PurePosixPath(name)
    bad = bad or p.is_absolute() or ".." in p.parts or any(":" in part for part in p.parts)
    if not bad and p.parts:
        bad = not (root / Path(*p.parts)).resolve().is_relative_to(root)
    if bad:
        raise _BadArchive(f"unsafe or unexpected archive member {name!r}")
    return p if p.parts else None


def _extract(archive: Path, dest: Path, horizons: list) -> None:
    """Extract VERSION.json, the requested horizons, the store and SHA256SUMS into ``dest``.

    One streaming pass over the archive. Before each file the free disk space
    is checked against the bytes still to be written plus a margin.
    """
    want = {_hdir(h) for h in horizons}

    def keep(p: PurePosixPath) -> bool:
        if p.parts[0] != _MODEL_TOP or len(p.parts) < 2:
            return True                         # SHA256SUMS, apx_feat.hdf, the top folder itself
        return not re.fullmatch(r"h\d\d", p.parts[1]) or p.parts[1] in want

    dest = Path(dest)
    root = dest.resolve()
    kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    free0 = shutil.disk_usage(dest).free
    written = 0
    try:
        with tarfile.open(archive, "r|gz") as tar:
            for ti in tar:
                p = _member_path(ti, root)
                if p is None or not keep(p):
                    continue
                if ti.isfile():
                    written += ti.size
                    if written + _DISK_MARGIN > free0:
                        raise OSError(
                            f"not enough free disk space in {dest.parent} to extract the model "
                            f"({free0 / 2**30:.2f} GiB free, more than "
                            f"{(written + _DISK_MARGIN) / 2**30:.2f} GiB needed); free some space "
                            f"or install fewer horizons (setup(horizons=[...])). Nothing was installed.")
                tar.extract(ti, dest, **kw)
    except (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile) as err:
        raise _BadArchive(f"{archive} is not a readable .tar.gz archive "
                          f"({type(err).__name__}: {err}); nothing was installed") from err


def _verify(root: Path, horizons: list) -> int:
    """Check every SHA256SUMS entry that was extracted; every extracted file must be listed.

    Entries of horizon folders that were not requested (not extracted) are skipped.
    Raises _BadArchive (a RuntimeError) on any mismatch or a malformed
    SHA256SUMS. Returns the number of files checked.
    """
    sums = root / _SUMS
    if not sums.is_file():
        raise _BadArchive(f"the archive has no {_SUMS}")
    want = {_hdir(h) for h in horizons}
    listed, bad, n = set(), [], 0
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        try:
            digest, rel = line.split(maxsplit=1)
        except ValueError:
            raise _BadArchive(f"malformed {_SUMS} line {line!r}") from None
        rel = rel.strip().lstrip("*")
        parts = PurePosixPath(rel).parts
        if not re.fullmatch(r"[0-9a-fA-F]{64}", digest) or not parts or ".." in parts:
            raise _BadArchive(f"malformed {_SUMS} line {line!r}")
        listed.add(rel)
        if (len(parts) > 2 and parts[0] == _MODEL_TOP and re.fullmatch(r"h\d\d", parts[1])
                and parts[1] not in want):
            continue
        p = root / rel
        n += 1
        if not p.is_file():
            bad.append(f"{rel} (missing)")
        elif _hash(p) != digest.lower():
            bad.append(f"{rel} (checksum mismatch)")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {_SUMS}
    bad += [f"{rel} (not listed in {_SUMS})" for rel in sorted(present - listed)]
    if bad:
        raise _BadArchive("archive verification FAILED; nothing was installed:\n\t" + "\n\t".join(bad))
    return n


def _replace(src: Path, dst: Path, busy: Path) -> None:
    """os.replace, retried on PermissionError (Windows: a file or folder in use)."""
    for i in range(_REPLACE_TRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError as err:
            if i + 1 == _REPLACE_TRIES:
                raise PermissionError(
                    f"could not move {src} to {dst} ({err}). Close programs using {busy} "
                    f"(Explorer windows, terminals or Python sessions with it open) and run "
                    f"setup() again.") from err
            time.sleep(_REPLACE_WAIT_S)


def _old_dir(mdir: Path) -> Path:
    return mdir.with_name(mdir.name + ".old")


def _recover(mdir: Path) -> None:
    """Restore ``<mdir>.old`` if an interrupted swap left no ``mdir``."""
    old = _old_dir(mdir)
    if old.is_dir() and not mdir.exists():
        print(f"Restoring {mdir} from {old} (left by an interrupted setup).")
        _replace(old, mdir, mdir.parent)


def _clean_stale_tmp(*dirs) -> None:
    """Remove ``.apx_setup_*`` temp folders older than an hour (left by a crashed setup)."""
    now = time.time()
    for d in {Path(x) for x in dirs}:
        if not d.is_dir():
            continue
        for p in d.glob(_TMP_PREFIX + "*"):
            try:
                if p.is_dir() and now - p.stat().st_mtime > _STALE_TMP_S:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass


def _swap_in(new: Path, mdir: Path, keep_old: list) -> None:
    """Replace ``mdir`` by ``new``, keeping the old horizon folders ``keep_old``.

    The kept folders are moved into ``new`` first (same filesystem), so the
    final rename is the only step that replaces the installation. On any
    failure the previous state is restored.
    """
    old = _old_dir(mdir)
    moved = []
    try:
        for h in keep_old:
            src, dst = mdir / _hdir(h), new / _hdir(h)
            if src.is_dir() and not dst.exists():
                _replace(src, dst, mdir)
                moved.append(h)
        had_old = mdir.exists()
        if had_old:
            if old.exists():                     # leftover of an earlier, completed swap
                shutil.rmtree(old)
            _replace(mdir, old, mdir)
        try:
            _replace(new, mdir, mdir)
        except BaseException:
            if had_old:
                os.replace(old, mdir)           # roll back
            raise
    except BaseException:
        for h in moved:                         # put the kept horizons back
            try:
                os.replace(new / _hdir(h), mdir / _hdir(h))
            except OSError:
                pass                            # setup() rescues them from the temp folder
        raise
    shutil.rmtree(old, ignore_errors=True)


def _update_store(feat: Path) -> None:
    print(f"Updating the driver-feature store {feat} ...")
    try:
        _af.update_feat(path=feat)
    except (RuntimeError, OSError, ValueError, requests.exceptions.RequestException) as err:
        print(f"Warning: could not update {feat} ({type(err).__name__}: {err}).")
        print("\tThe store is usable as is; it is updated automatically when a prediction needs")
        print("\tnewer drivers, or run den_apx.update_feat() later.")


def _install_store(feat: Path, force: bool, archive_store: Path | None = None) -> None:
    """Obtain the driver-feature store ``feat`` if it is missing (or ``force``).

    1. :func:`apx_feat.download_feat` from the Zenodo record (``force``: the
       old store is saved as ``<store>.bak``);
    2. if that fails, the archive's ``apx_feat.hdf`` (older archives, or
       ``setup(archive=...)`` with an archive that carries one);
    3. else a hint: the store is built on first use.

    Failures are reported, never raised (the model installation stands).
    """
    if feat.exists() and not force:
        if archive_store is not None and archive_store.is_file():
            print(f"Keeping the existing driver-feature store {feat} "
                  f"(setup(force=True) replaces it).")
        return
    try:
        _af.download_feat(path=feat, force=force)
        return
    except Exception as err:            # noqa: BLE001 - fall back below
        print(f"Could not download the driver-feature store from Zenodo "
              f"({type(err).__name__}: {err}).")
    if archive_store is not None and archive_store.is_file():
        lock = _af._lock_path(feat)
        if not _af._acquire_lock(lock):
            print(f"{feat} is being written by another process ({_af._lock_owner(lock)}); "
                  f"not installing the archive's store.")
            return
        try:
            feat.parent.mkdir(parents=True, exist_ok=True)
            if feat.exists():
                bak = feat.with_name(feat.name + ".bak")
                os.replace(feat, bak)
                shutil.move(str(archive_store), str(feat))
                print(f"Replaced the driver-feature store {feat} by the archive's "
                      f"(previous one saved as {bak})")
            else:
                shutil.move(str(archive_store), str(feat))
                print(f"Installed the driver-feature store {feat} (from the archive)")
        finally:
            _af._release_lock(lock)
    elif not feat.exists():
        print(f"No driver-feature store {feat}: it is downloaded or built from "
              f"OMNI2/Kyoto/CelesTrak on first use (or run den_apx.build_feat()).")


def _download(url: str, dest: Path, record: str | None, name: str) -> None:
    """Download ``url`` to ``dest`` via ``dest.part``; a 404 raises FileNotFoundError."""
    part = dest.with_name(dest.name + ".part")
    print(f"Downloading den_apx model archive {url}")
    try:
        dl_file(url, part)
    except requests.exceptions.HTTPError as err:
        part.unlink(missing_ok=True)
        if getattr(err.response, "status_code", None) == 404:
            if record:
                raise FileNotFoundError(
                    f"{name} is not in Zenodo record {record}; use setup(archive=...) with a "
                    f"local copy or URL of the archive") from err
            raise FileNotFoundError(f"archive {url} not found (HTTP 404)") from err
        raise
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)


# ─────────────────────────────────────────────────────────────────────────────
# setup
# ─────────────────────────────────────────────────────────────────────────────
def setup(horizons=None, force=False, archive=None, keep_archive=False):
    """Download, verify and install the den_apx model (and its driver-feature store).

    Parameters
    ----------
    horizons : int or list of int, optional
        Trained horizons (h) to install, from (0, 1, 2, 3, 6, 9, 12, 18, 24, 36, 48);
        default all. Horizons installed earlier are kept (a later call adds more),
        unless ``force``.
    force : bool
        Re-install even if the requested horizons are present; replace the
        whole model folder (dropping other horizons) and download the
        feature store again (the old one is kept as ``apx_feat.hdf.bak``).
    archive : str or Path, optional
        A local ``apx_model.tar.gz`` or a URL to use instead of the Zenodo
        record (offline installs, or before the archive is on Zenodo).
    keep_archive : bool
        Keep a downloaded archive (``data_dir/apx_model.tar.gz``); default delete it.

    Driver-feature store: if ``data_dir/apx_feat.hdf`` does not exist (or
    ``force``), it is downloaded from the Zenodo record, where it is a file
    of its own (:func:`apx_feat.download_feat`); if that fails and the
    archive carries an ``apx_feat.hdf`` (older archives), that one is
    installed; otherwise it is downloaded or built on first use. An
    existing store is then updated (:func:`apx_feat.update_feat`; a failure
    is reported, not raised).

    Every file is checked against the archive's SHA256SUMS (and a Zenodo
    download against the record's md5, when the Zenodo API answers) before
    anything is installed; on a mismatch a RuntimeError is raised, the
    download is deleted and the existing installation is left untouched.
    After any other failure a downloaded archive is kept and reused by the
    next ``setup()`` (after checking it against the Zenodo md5, or the
    SHA256SUMS if the Zenodo API does not answer).

    If the requested horizons are installed and only the driver-feature store
    is missing, only the store is downloaded (not the model archive).
    """
    c = mltdm.c_dat
    hz = _check_horizons(horizons)
    d = Path(c["data_dir"])
    mdir = _am.model_dir()
    feat = _af.store_path()
    name = c.get("apx_model", ARCHIVE_NAME)
    d.mkdir(parents=True, exist_ok=True)
    mdir.parent.mkdir(parents=True, exist_ok=True)
    _clean_stale_tmp(d, mdir.parent)
    _recover(mdir)

    have = _installed(mdir) if (mdir / "VERSION.json").is_file() else []
    if not force and set(hz) <= set(have):
        if feat.is_file():
            print(f"den_apx model ({', '.join(_hdir(h) for h in hz)}) already installed in {mdir};")
            print(f"driver-feature store {feat} present. Use setup(force=True) to re-install.")
            print("Setup Complete")
            return
        if archive is None or _is_url(archive):
            print(f"den_apx model ({', '.join(_hdir(h) for h in hz)}) already installed in {mdir}; "
                  f"no model download needed.")
            print(f"The driver-feature store {feat} is missing; downloading only the store.")
            _install_store(feat, False)
            if feat.is_file():
                _update_store(feat)
            print("Setup Complete")
            return
        # a local archive: install from it (an older archive may carry a prebuilt store)

    # ── get the archive ─────────────────────────────────────────────────────
    downloaded = None
    if archive is None or _is_url(archive):
        record = _record_url(c) if archive is None else None
        url = urljoin(urljoin(record, "files/"), name) if record else str(archive)
        downloaded = d / (Path(url.split("?")[0]).name or name)
        md5 = _zenodo_md5(record, name) if record else None
        reuse = False
        if record and downloaded.is_file():
            if md5 is None:
                print(f"Reusing the existing {downloaded} (Zenodo md5 not available; "
                      f"it is checked against its {_SUMS}).")
                reuse = True
            elif _hash(downloaded, "md5") == md5:
                print(f"Reusing the existing {downloaded} (md5 matches the Zenodo record).")
                reuse = True
            else:
                print(f"The existing {downloaded} does not match the Zenodo record; downloading again.")
                downloaded.unlink()
        if not reuse:
            _download(url, downloaded, record, name)
            if record:
                if md5 is None:
                    print("Zenodo md5 not available; relying on the archive's SHA256SUMS.")
                else:
                    got = _hash(downloaded, "md5")
                    if got != md5:
                        downloaded.unlink(missing_ok=True)
                        raise _BadArchive(f"md5 of the downloaded {name} ({got}) does not match "
                                          f"Zenodo ({md5}); nothing was installed")
                    print("Download md5 matches the Zenodo record.")
        arch = downloaded
    else:
        arch = Path(archive).expanduser()
        if not arch.is_file():
            raise FileNotFoundError(f"archive {arch} not found")
        print(f"Installing den_apx model from {arch}")

    # ── extract, verify, install ────────────────────────────────────────────
    tmp = Path(tempfile.mkdtemp(prefix=_TMP_PREFIX, dir=mdir.parent))   # same drive as mdir
    new = tmp / _MODEL_TOP
    keep_old, ok, bad = [], False, False
    try:
        print(f"Extracting {', '.join(_hdir(h) for h in hz)} ...", flush=True)
        _extract(arch, tmp, hz)
        n = _verify(tmp, hz)
        print(f"Verified {n} files against {_SUMS}.")
        ver = _read_version(new)
        if ver is None:
            raise RuntimeError(f"the archive has no {_MODEL_TOP}/VERSION.json")
        missing = [h for h in hz if not (new / _hdir(h) / "manifest.json").is_file()]
        if missing:
            raise RuntimeError(f"horizons {missing} are not in the archive "
                               f"(it holds {ver.get('horizons_h')}); nothing was installed")

        if have and not force:
            if _same_build(_read_version(mdir), ver):
                keep_old = [h for h in have if h not in hz]
            else:
                print(f"Warning: the installed model in {mdir} is from a different build; "
                      f"replacing it (horizons {have} are dropped).")
        _swap_in(new, mdir, keep_old)
        _am.clear_cache()
        print(f"Installed {', '.join(_hdir(h) for h in sorted(set(hz) | set(keep_old)))} in {mdir}")

        _install_store(feat, force, tmp / _FEAT_NAME)
        ok = True
    except _BadArchive:
        bad = True
        raise
    finally:
        stranded = [h for h in keep_old
                    if (new / _hdir(h)).is_dir() and not (mdir / _hdir(h)).exists()]
        if stranded:
            rescue = mdir.with_name(f"{mdir.name}.rescued_{time.strftime('%Y%m%dT%H%M%S')}")
            try:
                os.replace(tmp, rescue)
                where = rescue / _MODEL_TOP
            except OSError:
                where = new
            print(f"Warning: previously installed horizons {stranded} could not be moved back; "
                  f"they are in {where}. Move them into {mdir} by hand.")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        if downloaded is not None and downloaded.exists():
            if bad or (ok and not keep_archive):
                downloaded.unlink(missing_ok=True)
            elif not ok:
                print(f"The downloaded archive is kept as {downloaded}; setup() reuses it "
                      f"(or pass archive='{downloaded}').")

    if feat.is_file():
        _update_store(feat)
    print("Setup Complete")
