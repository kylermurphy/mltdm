# -*- coding: utf-8 -*-

import os

from urllib.parse import urljoin

from mltdm.config import config
from mltdm.io import dl_file


def setup(force: bool=False, verify: bool=False):
    """Download the den_fx files missing from data_dir (mltdm.yaml).

    The two model files and the feature file fx_den_feat.hdf come from the
    Zenodo record (mltdm.yaml 'zenodo'). Downloads are atomic (a partial
    download never replaces a file).

    Parameters
    ----------
    force : bool
        Download all three files again, replacing the existing ones.
    verify : bool
        Check the md5 of the model files (and of a feature file downloaded
        now) against the Zenodo record; RuntimeError on a mismatch. The
        stored feature file is not checked: it is extended locally.
    """
    import mltdm
    from mltdm import io

    # get the config data
    c_d = mltdm.c_dat

    #check if models exist
    # if they don't download them
    d = c_d['data_dir']
    z_url = urljoin(c_d['zenodo'],'files/')

    os.makedirs(d, exist_ok=True)

    m1 = os.path.join(d,c_d['fx_m'])
    m2 = os.path.join(d,c_d['fxnoAE_m'])
    #check for feature file
    ft_f = 'fx_den_feat.hdf'
    ft_d = os.path.join(d,ft_f)

    check = []
    for name, path, model in [(c_d['fx_m'], m1, True), (c_d['fxnoAE_m'], m2, True),
                              (ft_f, ft_d, False)]:
        new = force or not os.path.exists(path)
        if new:
            url = urljoin(z_url, name)
            dl_file(url, path)
        if verify and (model or new):
            check.append((name, path))

    bad = []
    for name, path in check:
        ref = io.zenodo_md5(c_d['zenodo'], name)
        if ref is None:
            print(f'Could not get the md5 of {name} from Zenodo; not verified.')
            continue
        md5 = io.file_md5(path)
        if md5 != ref:
            bad.append(f'{path} (md5 {md5}, Zenodo {ref})')
        else:
            print(f'{name}: md5 OK')
    if bad:
        raise RuntimeError('md5 mismatch: ' + '; '.join(bad) +
                           '. Download again with setup(force=True).')

    print('Setup Complete')


from mltdm.config import config

from mltdm import c_dat
