# Cheminformatics and proteomics with Python

Working exercises in analytical chemistry and mass spectrometry, written in Python.
Each script runs on its own, prints its results as it goes, and checks itself against
published values.

**Irfan Baig, Ph.D.** — analytical chemist, LC-MS/MS and proteomics.
[LinkedIn](https://www.linkedin.com/in/irfan-baig-b2b43083)

## Contents

### `lesson1_rdkit.py` — small molecules
A panel of pain medications, of the kind run in a clinical toxicology laboratory.

- SMILES parsed with RDKit, with the molecular formula checked against ChEMBL
- Average mass against monoisotopic mass, and why the difference matters
- Precursor ions: `[M+H]+` and `[M+Na]+`
- Mass accuracy in ppm, against a 5 ppm acceptance limit
- cLogP, TPSA, hydrogen bond donors and acceptors, Lipinski's rule of five
- Morgan fingerprints and a Tanimoto similarity matrix

Calculated precursor ions match the transitions used in published LC-MS/MS methods:
morphine 286.14, oxycodone 316.15, methadone 310.22, fentanyl 337.23.

### `lesson2_proteomics.py` — proteins and peptides
Human ubiquitin, a standard used to check intact-mass methods.

- Monoisotopic and average intact mass, checked against the published 8559.6 and 8564.8 Da
- The electrospray charge envelope, 5+ to 13+
- Deconvolution from two adjacent peaks, done by hand
- In-silico tryptic digest with missed cleavages, and the 1+, 2+ and 3+ ions
- Sequence coverage, with a coverage map
- Modification mass shifts: carbamidomethyl, oxidation, deamidation, phospho, acetyl
- A b and y fragment ion ladder

## Running them

```bash
conda create -n chem python=3.11
conda activate chem
pip install rdkit pyteomics pandas numpy matplotlib

python lesson1_rdkit.py
python lesson2_proteomics.py
```

## Notes

Structures and SMILES are taken from ChEMBL rather than from memory. Where a published
value exists, the script asserts against it, so a wrong answer stops the run instead of
printing quietly.

No laboratory, client or employer data appears in this repository.
