"""
Lesson 2 - Python for intact mass and peptide mapping
=====================================================
Everything here is work you already do on the Orbitrap Astral, written out
in Python so you can see the arithmetic behind the software.

Protein: human ubiquitin, 76 residues, a standard many labs use to check
an intact-mass method. Published masses are 8559.6 monoisotopic and
8564.8 average, so the script can check itself in Part 2.

Install once:   pip install pyteomics pandas numpy
Run it with:    python lesson2_proteomics.py
"""

import pandas as pd
import numpy as np
from pyteomics import mass, parser

PROTON = 1.007276

UBIQUITIN = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQR"
    "LIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)

# ----------------------------------------------------------------------
# PART 1 - the sequence as data
# ----------------------------------------------------------------------
print(f"PART 1 - ubiquitin, {len(UBIQUITIN)} residues\n")

composition = pd.Series(list(UBIQUITIN)).value_counts().sort_index()
print("Residue counts:")
print(composition.to_string())
print(f"\n   Cysteines: {composition.get('C', 0)}  (none, so no disulfides to reduce)")
print(f"   Methionines: {composition.get('M', 0)}  (oxidation is possible)")
print(f"   K + R: {composition.get('K', 0) + composition.get('R', 0)}  (tryptic cleavage sites)")
print()

# ----------------------------------------------------------------------
# PART 2 - monoisotopic against average mass
# ----------------------------------------------------------------------
# Monoisotopic: all carbon is 12C, all nitrogen 14N. This is the mass you
#   measure at high resolution on a peptide.
# Average: every element weighted by natural isotope abundance. This is what
#   a low-resolution instrument reports for a whole protein, because the
#   isotope peaks blur into one envelope.
# For a 76-residue protein the two differ by about 5 Da. For a 150 kDa
#   antibody they differ by around 100 Da, which is why the distinction matters.

mono = mass.calculate_mass(sequence=UBIQUITIN)
avg = mass.calculate_mass(sequence=UBIQUITIN, average=True)

print("PART 2 - intact mass")
print(f"   monoisotopic : {mono:10.4f} Da   (published 8559.6)")
print(f"   average      : {avg:10.4f} Da   (published 8564.8)")
print(f"   difference   : {avg - mono:10.4f} Da")

assert abs(mono - 8559.6) < 0.1, "monoisotopic mass does not match the published value"
assert abs(avg - 8564.8) < 0.1, "average mass does not match the published value"
print("   both agree with the published values\n")

# ----------------------------------------------------------------------
# PART 3 - the charge state envelope
# ----------------------------------------------------------------------
# Electrospray does not give you one peak. It gives a series, one per charge
# state: m/z = (M + z * proton) / z

charges = np.arange(5, 14)
envelope = pd.DataFrame({
    "charge": charges,
    "mz": (mono + charges * PROTON) / charges,
})

print("PART 3 - what electrospray actually shows you")
print(envelope.round(3).to_string(index=False))
print("   On an Orbitrap in a 600-2000 m/z window you would see roughly")
print("   the 5+ to 13+ states, with the most intense around 9+ or 10+.\n")

# ----------------------------------------------------------------------
# PART 4 - deconvolution by hand
# ----------------------------------------------------------------------
# Two adjacent peaks are enough to work out both the charge and the mass.
# If m1 and m2 are adjacent peaks with m1 > m2, and p is the proton mass:
#     z1 = (m2 - p) / (m1 - m2)
#     M  = z1 * (m1 - p)
# This is the whole idea behind every deconvolution algorithm.

def deconvolute(m1, m2):
    """Charge and neutral mass from two adjacent charge states, m1 > m2."""
    z1 = (m2 - PROTON) / (m1 - m2)
    z1_rounded = round(z1)
    neutral = z1_rounded * (m1 - PROTON)
    return z1, z1_rounded, neutral

peak_9 = envelope.loc[envelope["charge"] == 9, "mz"].iat[0]
peak_10 = envelope.loc[envelope["charge"] == 10, "mz"].iat[0]
raw_z, z, neutral = deconvolute(peak_9, peak_10)

print("PART 4 - deconvolution from two peaks")
print(f"   peaks at m/z {peak_9:.3f} and {peak_10:.3f}")
print(f"   calculated charge : {raw_z:.3f}  ->  {z}+")
print(f"   neutral mass      : {neutral:.4f} Da")
print(f"   error against the true mass: {neutral - mono:+.4f} Da\n")

# ----------------------------------------------------------------------
# PART 5 - the in-silico tryptic digest
# ----------------------------------------------------------------------
# Trypsin cuts after K or R, but not before P. Missed cleavages happen when
# the enzyme skips a site, so a real search allows one or two.

peptides = sorted(parser.cleave(UBIQUITIN, "trypsin", missed_cleavages=1))

digest = pd.DataFrame({"peptide": peptides})
digest["length"] = digest["peptide"].str.len()
digest["missed"] = digest["peptide"].apply(
    lambda p: sum(1 for i, aa in enumerate(p[:-1]) if aa in "KR" and p[i + 1] != "P")
)
digest["mass_mono"] = digest["peptide"].apply(lambda p: mass.calculate_mass(sequence=p))
digest["mz_1+"] = digest["mass_mono"] + PROTON
digest["mz_2+"] = (digest["mass_mono"] + 2 * PROTON) / 2
digest["mz_3+"] = (digest["mass_mono"] + 3 * PROTON) / 3

# Peptides too short or too long are not usually identified.
digest["detectable"] = digest["length"].between(6, 30)

print(f"PART 5 - tryptic digest, {len(digest)} peptides with up to 1 missed cleavage")
print(digest[digest["detectable"]][
    ["peptide", "length", "missed", "mass_mono", "mz_2+"]
].round(4).to_string(index=False))
print(f"\n   {(~digest['detectable']).sum()} peptides fall outside 6-30 residues")
print("   and would normally be lost: too short to be unique, or too long to fly well.\n")

# ----------------------------------------------------------------------
# PART 6 - sequence coverage
# ----------------------------------------------------------------------
# Coverage is the fraction of residues covered by the peptides you actually
# identified. Mark each covered position, then count.

observed = ["TLTGKTITLEVEPSDTIENVK", "LIFAGK", "TLSDYNIQK", "ESTLHLVLR"]

covered = np.zeros(len(UBIQUITIN), dtype=bool)
for pep in observed:
    start = UBIQUITIN.find(pep)
    if start == -1:
        print(f"   warning: {pep} is not in this sequence")
        continue
    covered[start:start + len(pep)] = True

coverage = covered.mean() * 100
print("PART 6 - sequence coverage")
print(f"   {len(observed)} peptides identified, covering {covered.sum()} of {len(UBIQUITIN)} residues")
print(f"   coverage: {coverage:.1f}%")

# A coverage map, the way a report shows it: upper case covered, lower case not.
cov_map = "".join(aa if hit else aa.lower() for aa, hit in zip(UBIQUITIN, covered))
for i in range(0, len(cov_map), 40):
    print(f"   {i + 1:>3}  {cov_map[i:i + 40]}")
print()

# ----------------------------------------------------------------------
# PART 7 - modifications are just mass shifts
# ----------------------------------------------------------------------
MODS = {
    "Carbamidomethyl (C)": 57.021464,
    "Oxidation (M)": 15.994915,
    "Deamidation (N, Q)": 0.984016,
    "Phospho (S, T, Y)": 79.966331,
    "Acetyl (K, N-term)": 42.010565,
}

target = "ESTLHLVLR"
base = mass.calculate_mass(sequence=target)

rows = [{"form": "unmodified", "delta": 0.0, "mass": base, "mz_2+": (base + 2 * PROTON) / 2}]
for name, delta in MODS.items():
    rows.append({
        "form": name, "delta": delta,
        "mass": base + delta, "mz_2+": (base + delta + 2 * PROTON) / 2,
    })

print(f"PART 7 - mass shifts on peptide {target}")
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("   Deamidation is only +0.98 Da. On a 2+ ion that is +0.49 in m/z,")
print("   which is why you need resolution and good chromatography to call it.\n")

# ----------------------------------------------------------------------
# PART 8 - b and y fragment ions
# ----------------------------------------------------------------------
# In MS/MS the backbone breaks at the amide bond. Fragments keeping the
# N-terminus are b ions; those keeping the C-terminus are y ions.
# This ladder is what a search engine matches your spectrum against.

def fragment_ladder(peptide, charge=1):
    rows = []
    for i in range(1, len(peptide)):
        rows.append({
            "i": i,
            "b_seq": peptide[:i],
            "b_ion": mass.calculate_mass(sequence=peptide[:i], ion_type="b", charge=charge),
            "y_seq": peptide[-i:],
            "y_ion": mass.calculate_mass(sequence=peptide[-i:], ion_type="y", charge=charge),
        })
    return pd.DataFrame(rows)

ladder = fragment_ladder(target)
print(f"PART 8 - singly charged b and y ions for {target}")
print(ladder.round(4).to_string(index=False))
print("   The gap between consecutive b ions is one residue mass.")
print(f"   b2 - b1 = {ladder['b_ion'][1] - ladder['b_ion'][0]:.4f} Da, which is serine (87.0320).\n")

# ----------------------------------------------------------------------
# PART 9 - save the results
# ----------------------------------------------------------------------
digest.to_csv("ubiquitin_peptides.csv", index=False)
envelope.to_csv("ubiquitin_charge_envelope.csv", index=False)
print("PART 9 - wrote ubiquitin_peptides.csv and ubiquitin_charge_envelope.csv")

# ----------------------------------------------------------------------
# YOUR TURN
# ----------------------------------------------------------------------
# 1. Replace the sequence with a protein from one of your own projects and
#    rerun. Does the digest match the peptides your search engine reported?
# 2. Add a missed_cleavages=2 digest. How many more peptides, and how many
#    of those are detectable?
# 3. Write a function that takes a measured m/z, a charge and the peptide
#    table, and returns every peptide within 10 ppm. That is the core of
#    a peptide-mapping search.
# 4. A protein has 6 cysteines, all carbamidomethylated. By how much does
#    the intact mass move? Check your answer against Part 7.
