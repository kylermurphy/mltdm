# -*- coding: utf-8 -*-
"""mltdm.den_apx: the altitude-PCA-XGBoost (OH_sur) thermospheric density model.

ln rho(h, X) = mu(h) + sum_k a_k(X) v_k(h)        density surrogate (PCA, 10 modes)
             + delta_O(X) * f_O(h, X)             oxygen-fraction correction
             + delta_H(X) * g(h)                  heating-mode correction

The prediction engine lives in :mod:`mltdm.den_apx.apx_model`
(``load_horizon(h).predict_points(X, alt)`` / ``.predict_profile(X, alts)``).
"""
