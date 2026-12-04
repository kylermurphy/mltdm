# -*- coding: utf-8 -*-
"""Download, verify and install the den_apx model archive (``apx_model.tar.gz``).

The archive (built by ``tools/package_apx.py``) holds::

    apx_model/VERSION.json
    apx_model/hXX/...            one folder per trained horizon
    apx_feat.hdf                 (optional) prebuilt driver-feature store
    SHA256SUMS                   "<sha256>  <path>" for every file above

:func:`setup` installs it as ``data_dir/apx_model`` (mltdm.yaml ``apx_model_dir``)
and ``data_dir/apx_feat.hdf`` (``apx_feat``).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urljoin

import requests

import mltdm
from mltdm.io import dl_file
from mltdm.den_apx import apx_feat as _af
from mltdm.den_apx import apx_model as _am

__all__ = ["setup"]

HORIZONS = _am.HORIZONS
ARCHIVE_NAME = "apx_model.tar.gz"
_MODEL_TOP = "apx_model"            # top-level folder inside the archive
_FEAT_NAME = "apx_feat.hdf"         # optional store at the archive root
_SUMS = "SHA256SUMS"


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
    if horizons is None:
        return list(HORIZONS)
    if isinstance(horizons, (int, float, str)):
        horizons = [horizons]
    out = []
    for h in horizons:
        try:
            hi = int(h)
        except (TypeError, ValueError):
            raise ValueError(f"horizon {h!r} is not an integer; trained horizons are {list(HORIZONS)}")
        if hi != h and str(hi) != str(h):
            raise ValueError(f"horizon {h!r} is not an integer; trained horizons are {list(HORIZONS)}")
        if hi not in HORIZONS:
            raise ValueError(f"horizon {h!r} is not trained; trained horizons are {list(HORIZONS)}")
        out.append(hi)
    return sorted(set(out))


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


def _zenodo_md5(zenodo_url: str, name: str):
    """md5 of ``name`` in the Zenodo record, from the REST API; None if unavailable."""
    m = re.search(r"/records?/(\d+)", zenodo_url) or re.search(r"zenodo\.(\d+)", zenodo_url)
    if not m:
        return None
    try:
        r = requests.get(f"https://zenodo.org/api/records/{m.group(1)}", timeout=15)
        r.raise_for_status()
        for f in r.json().get("files", []):
            if f.get("key") == name or f.get("filename") == name:
                ck = str(f.get("checksum", ""))
                return ck.split(":", 1)[1] if ck.startswith("md5:") else None
    except (requests.exceptions.RequestException, ValueError, KeyError, TypeError):
        return None
    return None


def _safe_members(tar: tarfile.TarFile, keep):
    """Archive members to extract: regular files/dirs with safe relative paths, filtered by ``keep``."""
    out = []
    for ti in tar.getmembers():
        p = PurePosixPath(ti.name)
        if p.is_absolute() or ".." in p.parts or not (ti.isfile() or ti.isdir()):
            raise RuntimeError(f"unsafe or unexpected archive member {ti.name!r}")
        if keep(p):
            out.append(ti)
    return out


def _extract(archive: Path, dest: Path, horizons: list) -> None:
    """Extract VERSION.json, the requested horizons, the store and SHA256SUMS into ``dest``."""
    want = {_hdir(h) for h in horizons}

    def keep(p: PurePosixPath) -> bool:
        if p.parts[0] != _MODEL_TOP or len(p.parts) < 2:
            return True                         # SHA256SUMS, apx_feat.hdf, the top folder itself
        return not re.fullmatch(r"h\d\d", p.parts[1]) or p.parts[1] in want

    with tarfile.open(archive, "r:gz") as tar:
        members = _safe_members(tar, keep)
        kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(dest, members=members, **kw)


def _verify(root: Path, horizons: list) -> int:
    """Check every SHA256SUMS entry that was extracted; every extracted file must be listed.

    Entries of horizons that were not requested (not extracted) are skipped.
    Raises RuntimeError on any mismatch. Returns the number of files checked.
    """
    sums = root / _SUMS
    if not sums.is_file():
        raise RuntimeError(f"the archive has no {_SUMS}")
    skip = {_hdir(h) for h in HORIZONS} - {_hdir(h) for h in horizons}
    listed, bad, n = set(), [], 0
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        want, rel = line.split(maxsplit=1)
        rel = rel.strip().lstrip("*")
        listed.add(rel)
        parts = PurePosixPath(rel).parts
        if len(parts) > 2 and parts[0] == _MODEL_TOP and parts[1] in skip:
            continue
        p = root / rel
        n += 1
        if not p.is_file():
            bad.append(f"{rel} (missing)")
        elif _hash(p) != want.lower():
            bad.append(f"{rel} (checksum mismatch)")
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {_SUMS}
    bad += [f"{rel} (not listed in {_SUMS})" for rel in sorted(present - listed)]
    if bad:
        raise RuntimeError("archive verification FAILED; nothing was installed:\n\t" + "\n\t".join(bad))
    return n


def _swap_in(new: Path, mdir: Path, keep_old: list) -> None:
    """Replace ``mdir`` by ``new``; move the old horizon folders ``keep_old`` into it."""
    old = mdir.with_name(mdir.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    had_old = mdir.exists()
    if had_old:
        os.replace(mdir, old)
    try:
        os.replace(new, mdir)
    except BaseException:
        if had_old:
            os.replace(old, mdir)               # roll back
        raise
    if had_old:
        for h in keep_old:
            src = old / _hdir(h)
            if src.is_dir() and not (mdir / _hdir(h)).exists():
                os.replace(src, mdir / _hdir(h))
        shutil.rmtree(old, ignore_errors=True)


def _update_store(feat: Path) -> None:
    print(f"Updating the driver-feature store {feat} ...")
    try:
        _af.update_feat(path=feat)
    except (RuntimeError, OSError, ValueError, requests.exceptions.RequestException) as err:
        print(f"Warning: could not update {feat} ({type(err).__name__}: {err}).")
        print("\tThe store is usable as is; it is updated automatically when a prediction needs")
        print("\tnewer drivers, or run den_apx.update_feat() later.")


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
        whole model folder (dropping other horizons) and replace an existing
        feature store by the archive's (the old one is kept as ``apx_feat.hdf.bak``).
    archive : str or Path, optional
        A local ``apx_model.tar.gz`` or a URL to use instead of the Zenodo
        record (offline installs, or before the archive is on Zenodo).
    keep_archive : bool
        Keep a downloaded archive (``data_dir/apx_model.tar.gz``); default delete it.

    Every file is checked against the archive's SHA256SUMS (and a Zenodo
    download against the record's md5, when the Zenodo API answers) before
    anything is installed; on a mismatch a RuntimeError is raised and the
    existing installation is left untouched.
    """
    c = mltdm.c_dat
    hz = _check_horizons(horizons)
    d = Path(c["data_dir"])
    mdir = _am.model_dir()
    feat = _af.store_path()
    name = c.get("apx_model", ARCHIVE_NAME)
    d.mkdir(parents=True, exist_ok=True)

    have = _installed(mdir) if (mdir / "VERSION.json").is_file() else []
    if not force and set(hz) <= set(have) and feat.is_file():
        print(f"den_apx model ({', '.join(_hdir(h) for h in hz)}) already installed in {mdir};")
        print(f"driver-feature store {feat} present. Use setup(force=True) to re-install.")
        print("Setup Complete")
        return

    # ── get the archive ─────────────────────────────────────────────────────
    downloaded = None
    if archive is None or _is_url(archive):
        url = urljoin(urljoin(c["zenodo"], "files/"), name) if archive is None else str(archive)
        downloaded = d / (Path(url.split("?")[0]).name or name)
        part = downloaded.with_name(downloaded.name + ".part")
        print(f"Downloading den_apx model archive {url}")
        try:
            dl_file(url, part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        os.replace(part, downloaded)
        arch = downloaded
        if archive is None:
            md5 = _zenodo_md5(c["zenodo"], name)
            if md5 is None:
                print("Zenodo md5 not available; relying on the archive's SHA256SUMS.")
            else:
                got = _hash(arch, "md5")
                if got != md5:
                    arch.unlink(missing_ok=True)
                    raise RuntimeError(f"md5 of the downloaded {name} ({got}) does not match "
                                       f"Zenodo ({md5}); nothing was installed")
                print("Download md5 matches the Zenodo record.")
    else:
        arch = Path(archive).expanduser()
        if not arch.is_file():
            raise FileNotFoundError(f"archive {arch} not found")
        print(f"Installing den_apx model from {arch}")

    # ── extract, verify, install ────────────────────────────────────────────
    tmp = Path(tempfile.mkdtemp(prefix=".apx_setup_", dir=d))
    try:
        print(f"Extracting {', '.join(_hdir(h) for h in hz)} ...", flush=True)
        _extract(arch, tmp, hz)
        n = _verify(tmp, hz)
        print(f"Verified {n} files against {_SUMS}.")
        new = tmp / _MODEL_TOP
        ver = _read_version(new)
        if ver is None:
            raise RuntimeError(f"the archive has no {_MODEL_TOP}/VERSION.json")
        missing = [h for h in hz if not (new / _hdir(h) / "manifest.json").is_file()]
        if missing:
            raise RuntimeError(f"horizons {missing} are not in the archive "
                               f"(it holds {ver.get('horizons_h')}); nothing was installed")

        keep_old = []
        if have and not force:
            if _same_build(_read_version(mdir), ver):
                keep_old = [h for h in have if h not in hz]
            else:
                print(f"Warning: the installed model in {mdir} is from a different build; "
                      f"replacing it (horizons {have} are dropped).")
        _swap_in(new, mdir, keep_old)
        _am.clear_cache()
        print(f"Installed {', '.join(_hdir(h) for h in sorted(set(hz) | set(keep_old)))} in {mdir}")

        src_feat = tmp / _FEAT_NAME
        if src_feat.is_file():
            if not feat.exists():
                feat.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src_feat), str(feat))
                print(f"Installed the driver-feature store {feat}")
            elif force:
                bak = feat.with_name(feat.name + ".bak")
                os.replace(feat, bak)
                shutil.move(str(src_feat), str(feat))
                print(f"Replaced the driver-feature store {feat} (previous one saved as {bak})")
            else:
                print(f"Keeping the existing driver-feature store {feat} "
                      f"(setup(force=True) replaces it by the archive's).")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if downloaded is not None and not keep_archive:
            Path(downloaded).unlink(missing_ok=True)

    if feat.is_file():
        _update_store(feat)
    else:
        print(f"No driver-feature store {feat}: it is built from OMNI2/Kyoto/CelesTrak on first "
              f"use (or run den_apx.build_feat()).")
    print("Setup Complete")
