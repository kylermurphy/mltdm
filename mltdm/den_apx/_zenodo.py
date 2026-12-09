# -*- coding: utf-8 -*-
"""Zenodo record helpers shared by :mod:`.setup` (model archive) and
:mod:`.apx_feat` (driver-feature store). Private."""
from __future__ import annotations

import re
from urllib.parse import urljoin

import requests

import mltdm


def record_url(c=None) -> str:
    """URL of the Zenodo record (``mltdm.yaml`` 'zenodo'), ending in '/'.

    mltdm resolves the DOI link at import; if that happened offline the
    unresolved doi.org link is resolved here (and remembered in ``c``).
    """
    c = mltdm.c_dat if c is None else c
    z = str(c["zenodo"])
    if re.search(r"zenodo\.org/(?:api/)?records?/\d+", z):
        return z.rstrip("/") + "/"
    try:
        with requests.get(z, timeout=30, allow_redirects=True, stream=True) as r:
            status, url = r.status_code, r.url
    except requests.exceptions.RequestException as err:
        raise RuntimeError(f"Could not resolve the Zenodo record {z} ({type(err).__name__}); check "
                           f"the network connection, or install from a local copy of the archive "
                           f"with setup(archive=...)") from err
    if status >= 400:
        raise RuntimeError(f"Resolving the Zenodo record {z} failed (HTTP {status}); install from "
                           f"a local copy of the archive with setup(archive=...)")
    url = url.rstrip("/") + "/"
    c["zenodo"] = url
    return url


def file_url(record: str, name: str) -> str:
    """Download URL of file ``name`` in the Zenodo record ``record``."""
    return urljoin(urljoin(record, "files/"), name)


def zenodo_md5(zenodo_url: str, name: str):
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


def is_404(err) -> bool:
    """True if ``err`` is an HTTPError with status 404."""
    return (isinstance(err, requests.exceptions.HTTPError)
            and getattr(err.response, "status_code", None) == 404)
