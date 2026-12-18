# download the source data from Tosi et al. 2023

import os
import requests

base = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(base, "tosi_data", "source_data")
os.makedirs(outdir, exist_ok=True)

url = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41550-023-02107-5/MediaObjects/41550_2023_2107_"
files = {
    "MOESM5_ESM.txt": "fig1b_global_average_spectrum.txt",
    "MOESM6_ESM.txt": "fig2_slit_spectra.txt",
    "MOESM7_ESM.txt": "fig3_band_depths_and_geometry.txt",
    "MOESM8_ESM.xlsx": "extended_data_table1_compounds.xlsx",
    "MOESM1_ESM.pdf": "supplementary_information.pdf",
}

for name, newname in files.items():
    path = os.path.join(outdir, newname)
    if os.path.exists(path):
        print("already have", newname)
        continue
    r = requests.get(url + name, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    if r.status_code != 200:
        print("failed", name, r.status_code)
        continue
    with open(path, "wb") as f:
        f.write(r.content)
    print("saved", newname)

# check the file with the band depths
with open(os.path.join(outdir, "fig3_band_depths_and_geometry.txt"), errors="ignore") as f:
    for i, line in enumerate(f):
        if i >= 10:
            break
        print(line.rstrip()[:150])
