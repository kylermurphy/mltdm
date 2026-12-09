# -*- coding: utf-8 -*-

import yaml
import mltdm

from pathlib import Path
import requests

#: variables the package expects in the configuration
REQ_KEYS = ['data_dir', 'fx_m', 'fxnoAE_m', 'fism_flare', 'omni', 'zenodo',
            'apx_model', 'apx_model_dir', 'apx_feat', 'omni2', 'kyoto_rt',
            'kyoto_prov', 'f107_rt', 'apx_device']


class config():
    """mltdm configuration.

    The packaged ``mltdm/mltdm.yaml`` gives the defaults; a user file
    ``~/mltdm.yaml`` (if present) is laid over it, its values winning, so it
    only needs the variables to change (e.g. ``data_dir``). ``yaml`` is the
    file whose values are in effect (the user file if present, else the
    packaged one), ``files`` all files read (packaged first), ``dat`` the
    merged dictionary.

    Importing mltdm creates this once (``mltdm.c_dat``) and resolves the
    Zenodo DOI link to the latest record with one web request (timeout
    10 s; offline, the unresolved link is kept).
    """

    def __init__(self):

        self.yaml = self.get_config()
        self.dat = self.load_config()

    @staticmethod
    def _files():
        """(user file, packaged file) paths."""
        config_filename = 'mltdm.yaml'
        user = Path.home() / config_filename
        pkg = (Path(mltdm.__file__) / '..' / config_filename).resolve()
        return user, pkg

    def get_config(self):
        """Return the location of the configuration file in effect.

        In order
        1. ~/mltdm.yaml (laid over the packaged file)
        2. mltdm.yaml in the installation folder of mltdm

        Returns
        -------
        loc : string or None
            File path of the configuration file (None if neither exists)
        """
        for f in self._files():
            if f.is_file():
                return str(f)
        return None

    @staticmethod
    def _read(f):
        """Dictionary from a YAML file; {} (with a message) if unreadable or not a mapping."""
        try:
            with open(f) as stream:
                dat = yaml.safe_load(stream)
        except (OSError, yaml.YAMLError) as exc:
            print(f'Could not read the configuration file {f}:')
            print(exc)
            print('Its values are ignored.\n')
            return {}
        if dat is None:
            return {}
        if not isinstance(dat, dict):
            print(f'The configuration file {f} does not hold "name: value" entries; '
                  'its contents are ignored.\n')
            return {}
        return dat

    def load_config(self):
        """Read the configuration needed for downloading and loading data and
        loading ML models: the packaged file overlaid with ``~/mltdm.yaml``.

        Returns
        -------
        config_dic : dict
            Dictionary containing all options from the configuration files.
        """
        user, pkg = self._files()
        self.files = [str(f) for f in (pkg, user) if f.is_file()]
        if not self.files:
            print(f'No mltdm configuration file found (looked for {user} and {pkg}).')
            print('Create ~/mltdm.yaml with at least data_dir; see the README.\n')

        dat = {}
        for f in self.files:
            dat.update(self._read(f))

        # the zenodo link points to the most
        # recent release
        # need to resolve the redirect so we
        # can download all the needed files
        # fall back to the unresolved link if offline/slow or on an HTTP
        # error so that importing mltdm never hangs or fails without a network
        if dat.get('zenodo'):
            try:
                z_url = requests.get(dat['zenodo'], timeout=10)
                z_url.raise_for_status()
                dat['zenodo'] = z_url.url+'/'
            except requests.exceptions.RequestException:
                print(f"Could not resolve {dat['zenodo']} (offline?); using the unresolved link.")
                dat['zenodo'] = str(dat['zenodo']).rstrip('/')+'/'

        missing = [k for k in REQ_KEYS if k not in dat]
        if missing and self.files:
            print('The configuration file(s) ' + ', '.join(self.files))
            print('are missing required variables which')
            print('may limit functionality.\n')
            print('Add the missing variables to the config file to')
            print('ensure everything works.\n')
            print('Missing variables are:')
            for k in missing:
                print(f'\t{k}')

        return dat
