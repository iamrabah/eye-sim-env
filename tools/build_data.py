"""Builds the CSV tables in data/.

python tools/build_data.py
    writes data/cie1931_2deg_xyz.csv and data/illuminants.csv (the CIE's tables, as carried by the colour-science
    package, BSD-3-Clause) and a LOCAL copy of the 2 degree cone fundamentals (data/cone_fundamentals_2deg.csv), which
    may not be redistributed and is git-ignored.
python tools/build_data.py --fetch-cie
    downloads the CIE 2006 LMS 2 degree dataset (CC BY-SA 4.0, DOI 10.25039/CIE.DS.tijidesg) to
    data/cie/CIE_lms_cf_2deg.csv, trying the CIE's address and then the Internet Archive's copy of it, and prints the
    largest difference from the local copy. The environment uses the CIE file whenever it is present.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")


def main():
    import colour
    wl = np.arange(380.0, 781.0, 1.0)
    shape = colour.SpectralShape(380, 780, 1)

    def table(sd):
        return np.nan_to_num(sd.copy().align(shape, extrapolator_kwargs={"method": "Constant", "left": 0.0, "right": 0.0}).values)

    os.makedirs(OUT, exist_ok=True)
    tabs = {
        "cie1931_2deg_xyz.csv": ("x_bar,y_bar,z_bar", table(colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"])),
        "cone_fundamentals_2deg.csv": ("l_bar,m_bar,s_bar", table(colour.MSDS_CMFS["Stockman & Sharpe 2 Degree Cone Fundamentals"])),
        "illuminants.csv": ("D65,A", np.stack([table(colour.SDS_ILLUMINANTS["D65"]), table(colour.SDS_ILLUMINANTS["A"])], axis=1)),
    }
    for name, (head, vals) in tabs.items():
        vals = vals.reshape(len(wl), -1)
        np.savetxt(os.path.join(OUT, name), np.column_stack([wl, vals]), delimiter=",", header="wavelength_nm," + head,
                   comments="", fmt="%.6g")
        print("wrote", name, vals.shape)


CIE_URLS = (
    "https://files.cie.co.at/CIE_lms_cf_2deg.csv",
    "http://web.archive.org/web/2026id_/https://files.cie.co.at/CIE_lms_cf_2deg.csv",
)


def fetch_cie():
    import urllib.request
    os.makedirs(os.path.join(OUT, "cie"), exist_ok=True)
    dest = os.path.join(OUT, "cie", "CIE_lms_cf_2deg.csv")
    body = None
    for url in CIE_URLS:
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                body = r.read()
            print("fetched", url, len(body), "bytes")
            break
        except Exception as e:  # pragma: no cover
            print("failed", url, e)
    if body is None:
        raise SystemExit("the CIE file could not be fetched; the environment needs it (see DATA-LICENCES.md)")
    arr = np.genfromtxt(body.decode("utf-8").splitlines(), delimiter=",")
    if arr.ndim != 2 or arr.shape[1] < 4 or not (380 <= np.nanmin(arr[:, 0]) <= 400):
        raise SystemExit("the fetched file is not the expected table (wavelength, l, m, s)")
    with open(dest, "wb") as f:
        f.write(body)
    local = os.path.join(OUT, "cone_fundamentals_2deg.csv")
    if os.path.exists(local):
        ref = np.loadtxt(local, delimiter=",", skiprows=1)
        a = np.nan_to_num(arr[~np.isnan(arr[:, 0])])
        common = np.intersect1d(a[:, 0], ref[:, 0])
        d = max(float(np.max(np.abs(a[np.isin(a[:, 0], common), k] - ref[np.isin(ref[:, 0], common), k]))) for k in (1, 2, 3))
        print("largest difference from the local copy: %.3g" % d)
    print("wrote", dest)


if __name__ == "__main__":
    import sys
    if "--fetch-cie" in sys.argv:
        fetch_cie()
    else:
        main()
