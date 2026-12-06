# Data licences

The code in this repository is under the MIT licence (`LICENSE`). The data tables are not. Each table keeps its own
licence, listed here.

| file | what it is | source | licence |
|---|---|---|---|
| `data/cie1931_2deg_xyz.csv` | CIE 1931 2 degree colour-matching functions, 1 nm | CIE 018:2019, Table 6; CIE dataset DOI 10.25039/CIE.DS.xvudnb9b | CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Attribution: "CIE (2019): CIE 1931 colour-matching functions, 2 degree observer (data table), International Commission on Illumination (CIE), Vienna, Austria, DOI:10.25039/CIE.DS.xvudnb9b". |
| `data/illuminants.csv` | CIE standard illuminants D65 and A, 1 nm | CIE datasets: D65, DOI 10.25039/CIE.DS.hjfjmt59; A, DOI 10.25039/CIE.DS.8jsxjrsn | CC BY-SA 4.0, attribution to the CIE with the DOIs given here. |
| `data/cie/CIE_lms_cf_2deg.csv` | CIE 2006 LMS cone fundamentals, 2 degree field, energy units, the CIE's own file unchanged | CIE dataset, DOI 10.25039/CIE.DS.tijidesg (CIE 170-1:2006; the same functions as Stockman and Sharpe 2000); fetched by `python tools/build_data.py --fetch-cie` | CC BY-SA 4.0. Attribution: "CIE (2006): CIE 2006 LMS cone fundamentals, 2 degree field size, in terms of energy (data table), International Commission on Illumination (CIE), Vienna, Austria, DOI:10.25039/CIE.DS.tijidesg". This is the cone table the environment uses whenever it is present. |
| `data/cone_density_mean4_mm.csv` | human cone density against eccentricity (mm from the point of peak density), the mean of four meridians, 12 values | read from Figure 6 of Curcio, Sloan, Kalina and Hendrickson 1990, "Human photoreceptor topography", J Comp Neurol 292:497-523, doi 10.1002/cne.902920402 | The paper is the publisher's and is not reproduced here. The file holds 12 measured values read from its figure, given with this citation; no image, text or table of the paper is copied. Cite the paper when using them. |
| `data/rod_density_mean4_mm.csv` | human rod density against eccentricity (mm from the foveal centre), the mean of four meridians, 27 values from 0 to 15.9 mm; 0 inside the rod-free centre | read from Figure 9A of Curcio, Sloan, Kalina and Hendrickson 1990 (as above); the rod-free centre from its text, p. 511 (rods first appear 100 to 200 um from the centre) | As for the cone density table: measured values read from the paper's figure, given with this citation; no image, text or table of the paper is copied. Cite the paper when using them. |
| `data/displays/oled_asus_pg27aqdm.csv`, `data/displays/lcd_lg_27gn950.csv`, `data/displays/projector_vpixx_propixx.csv` | measured spectral radiance of each display's red, green and blue at full drive, 380 to 730 nm in 10 nm steps, on an arbitrary common scale (the loader scales to the chosen peak) | Abu Haila, Kunst, Khanh and Wallis (2024), "[Data] Recent consumer OLED monitors can be suitable for vision science", Zenodo, DOI 10.5281/zenodo.13970348 (i1Pro spectrophotometer; the files named `*_Primaries_Spectral_*.csv` in the record) | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: the red, green and blue rows written as columns; small negative readings set to 0; the source's white and black rows left out. |
| `data/cone_fundamentals_2deg.csv` | a local fallback copy of the same functions, built by `tools/build_data.py` | another distribution of the same functions, whose terms allow use but do not grant redistribution | **Not published.** The file is named in `.gitignore` and stays on the machine that built it. |

Tables under CC BY-SA 4.0 may be shared and adapted with attribution. Changes to them are shared under the same licence.
The interpolation onto a 1 nm grid, where a table is coarser, is such a change.

Data that may not be redistributed (some measured tables, larger image sets) is not stored here. A download script
fetches it from its source, and its terms stay with that source.
