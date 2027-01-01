"""
Lesson 1 - RDKit + pandas for an LC-MS chemist
==============================================
A pain-medication panel, like the ones you ran at Alcala.
Everything here is ordinary Python: pandas for the table, RDKit for the chemistry.

Run it with:    python lesson1_rdkit.py
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Draw, Crippen
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs

PROTON = 1.007276   # mass of a proton, for [M+H]+
SODIUM = 22.989218  # Na+ (sodium atom mass minus one electron), for [M+Na]+

# ----------------------------------------------------------------------
# PART 1 - the data, as a pandas DataFrame
# ----------------------------------------------------------------------
# SMILES are text descriptions of a structure. These came from ChEMBL,
# not from memory. Always take SMILES from a database you can cite.
#
# "formula_chembl" is what ChEMBL says the formula is. We keep it so we
# can check RDKit against an independent source in Part 2.

panel = pd.DataFrame([
    ("Morphine",  "CHEMBL70",      "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",      "C17H19NO3"),
    ("Codeine",   "CHEMBL485",     "COc1ccc2c3c1O[C@H]1[C@@H](O)C=C[C@H]4[C@@H](C2)N(C)CC[C@@]341", "C18H21NO3"),
    ("Oxycodone", "CHEMBL656",     "COc1ccc2c3c1O[C@H]1C(=O)CC[C@@]4(O)[C@@H](C2)N(C)CC[C@]314",    "C18H21NO4"),
    ("Naloxone",  "CHEMBL80",      "C=CCN1CC[C@]23c4c5ccc(O)c4O[C@H]2C(=O)CC[C@@]3(O)[C@H]1C5",     "C19H21NO4"),
    ("Fentanyl",  "CHEMBL596",     "CCC(=O)N(c1ccccc1)C1CCN(CCc2ccccc2)CC1",                        "C22H28N2O"),
    ("Methadone", "CHEMBL651",     "CCC(=O)C(CC(C)N(C)C)(c1ccccc1)c1ccccc1",                        "C21H27NO"),
    ("Tramadol",  "CHEMBL1237044", "COc1cccc(C2(O)CCCCC2CN(C)C)c1",                                 "C16H25NO2"),
], columns=["name", "chembl_id", "smiles", "formula_chembl"])

print("PART 1 - the table we start from")
print(panel[["name", "chembl_id", "formula_chembl"]].to_string(index=False))
print()

# ----------------------------------------------------------------------
# PART 2 - turn text into molecules, then CHECK the result
# ----------------------------------------------------------------------
# Chem.MolFromSmiles returns a molecule object, or None if the text is bad.
# A silent None is how most RDKit scripts go wrong, so test for it.

panel["mol"] = panel["smiles"].apply(Chem.MolFromSmiles)

failed = panel[panel["mol"].isna()]
if len(failed):
    raise ValueError(f"SMILES that RDKit could not read: {list(failed['name'])}")
print(f"PART 2 - all {len(panel)} SMILES parsed")

# Now the validation step: does RDKit agree with ChEMBL about the formula?
panel["formula_rdkit"] = panel["mol"].apply(rdMolDescriptors.CalcMolFormula)
panel["formula_ok"] = panel["formula_rdkit"] == panel["formula_chembl"]
print(panel[["name", "formula_chembl", "formula_rdkit", "formula_ok"]].to_string(index=False))
print(f"   formulas agreeing with ChEMBL: {panel['formula_ok'].sum()} of {len(panel)}")
print()

# ----------------------------------------------------------------------
# PART 3 - the numbers you actually use on an LC-MS
# ----------------------------------------------------------------------
# Descriptors.MolWt       = average mass (what a balance weighs)
# Descriptors.ExactMolWt  = monoisotopic mass (what the mass spec measures)
# They are NOT the same number, and mixing them up is a classic error.

panel["mw_average"] = panel["mol"].apply(Descriptors.MolWt)
panel["mass_mono"] = panel["mol"].apply(Descriptors.ExactMolWt)
panel["mz_MH"] = panel["mass_mono"] + PROTON      # [M+H]+
panel["mz_MNa"] = panel["mass_mono"] + SODIUM     # [M+Na]+

print("PART 3 - masses and precursor ions")
print(panel[["name", "mw_average", "mass_mono", "mz_MH", "mz_MNa"]].round(4).to_string(index=False))
print("   Check these [M+H]+ against your own methods. Fentanyl should be 337.23,")
print("   oxycodone 316.15, methadone 310.22, morphine 286.14.")
print()

# ----------------------------------------------------------------------
# PART 4 - mass accuracy in ppm
# ----------------------------------------------------------------------
# ppm error = (measured - theoretical) / theoretical * 1e6
# This is a one-line function you will reuse constantly.

def ppm_error(measured, theoretical):
    """Mass error in parts per million."""
    return (measured - theoretical) / theoretical * 1e6

# Pretend these are what a high-resolution run reported.
measured = pd.Series([286.1442, 300.1593, 316.1550, 328.1549, 337.2270, 310.2160, 264.1958])
panel["mz_measured"] = measured
panel["ppm"] = ppm_error(panel["mz_measured"], panel["mz_MH"])
panel["pass_5ppm"] = panel["ppm"].abs() <= 5

print("PART 4 - mass accuracy against a 5 ppm limit")
print(panel[["name", "mz_MH", "mz_measured", "ppm", "pass_5ppm"]].round(4).to_string(index=False))
print()

# ----------------------------------------------------------------------
# PART 5 - physicochemical properties and Lipinski's rule of five
# ----------------------------------------------------------------------
panel["clogp"] = panel["mol"].apply(Crippen.MolLogP)
panel["tpsa"] = panel["mol"].apply(Descriptors.TPSA)
panel["hbd"] = panel["mol"].apply(rdMolDescriptors.CalcNumHBD)
panel["hba"] = panel["mol"].apply(rdMolDescriptors.CalcNumHBA)
panel["rotb"] = panel["mol"].apply(rdMolDescriptors.CalcNumRotatableBonds)

def lipinski_violations(row):
    """Count how many of Lipinski's four limits a molecule breaks."""
    return int(row["mw_average"] > 500) + int(row["clogp"] > 5) \
         + int(row["hbd"] > 5) + int(row["hba"] > 10)

panel["ro5_violations"] = panel.apply(lipinski_violations, axis=1)

print("PART 5 - drug-like properties")
print(panel[["name", "clogp", "tpsa", "hbd", "hba", "rotb", "ro5_violations"]].round(2).to_string(index=False))
print("   Higher cLogP means more lipophilic: expect it to elute later on a C18 column.")
print()

# ----------------------------------------------------------------------
# PART 6 - fingerprints and similarity (this is where numpy earns its place)
# ----------------------------------------------------------------------
# A Morgan fingerprint is a bit vector describing which fragments a molecule
# contains. Tanimoto similarity compares two of those vectors: 1.0 is identical.

generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [generator.GetFingerprint(m) for m in panel["mol"]]

n = len(fps)
similarity = np.zeros((n, n))
for i in range(n):
    similarity[i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)

sim_table = pd.DataFrame(similarity, index=panel["name"], columns=panel["name"])
print("PART 6 - Tanimoto similarity matrix")
print(sim_table.round(2).to_string())

# Who is closest to morphine, apart from morphine itself?
to_morphine = sim_table["Morphine"].drop("Morphine").sort_values(ascending=False)
print(f"\n   Closest to morphine: {to_morphine.index[0]} ({to_morphine.iloc[0]:.2f})")
print(f"   Furthest from morphine: {to_morphine.index[-1]} ({to_morphine.iloc[-1]:.2f})")
print("   The morphinan opiates group together; fentanyl and methadone sit apart,")
print("   which is why they need their own extraction and transitions.")
print()

# ----------------------------------------------------------------------
# PART 7 - save the results
# ----------------------------------------------------------------------
out = panel.drop(columns=["mol"])          # a molecule object cannot go in a CSV
out.to_csv("panel_properties.csv", index=False)

img = Draw.MolsToGridImage(
    list(panel["mol"]),
    legends=[f"{r['name']}  m/z {r['mz_MH']:.2f}" for _, r in panel.iterrows()],
    molsPerRow=4, subImgSize=(300, 260),
    useSVG=False, returnPNG=False,
)
img.save("panel_structures.png")        # a Pillow image object

print("PART 7 - wrote panel_properties.csv and panel_structures.png")

# ----------------------------------------------------------------------
# YOUR TURN
# ----------------------------------------------------------------------
# 1. Add hydrocodone and hydromorphone. Look up their SMILES in ChEMBL first.
# 2. Codeine and hydrocodone have the same molecular formula. Print both
#    [M+H]+ values and show why the mass alone cannot tell them apart.
# 3. Sort the panel by cLogP and compare that order with the retention order
#    you remember from your own C18 method. Where does it disagree, and why?
# 4. Change ppm_error so it returns the error in millidaltons instead.
