# Ganymede ammonium – AS311 term project

Code for "On the Origin of Ganymede's Regional Ammonium Enrichment and its Implications for Habitability"
(Madison Noll & Mariana Navarrete, AS311 Planetary Physics, Fall 2026).

Data: band depths from Tosi et al. (2023, Nature Astronomy) and the USGS geologic map of Ganymede (Collins et al. 2013).

## How to run

```
pip install -r requirements.txt
python download_tosi_data.py
```

Then run any of the scripts. Plots are saved in `plots/`.
The USGS map is downloaded the first time `test2_terrain.py` runs.

## Scripts

| script | what it does |
|---|---|
| `download_tosi_data.py` | downloads the Tosi et al. source data |
| `ganymede_bfield.py` | magnetic field model (dipole + Jupiter + ocean), field lines and boundary map |
| `test1_ammonium_vs_nacl.py` | ammonium vs hydrated NaCl, with averaging and sun-angle detrend |
| `test2_terrain.py` | ammonium on each terrain type |
| `test3_magnetic_exposure.py` | ammonium in shielded vs exposed zones |
| `test4_ammonium_partners.py` | ammonium vs NaCl, ammonium sulfate and carbonates |
| `test5_salt_vs_carbonates.py` | hydrated NaCl vs carbonates |
| `test6_endo_vs_exo.py` | endogenic vs exogenic compounds in slit 3 |
| `ocean_ph.py` | pH where all the salts can form |

Code developed with the help of Claude (Anthropic); run, checked and interpreted by Mariana Navarrete.
