#!/usr/bin/env python3
import os, sys, itertools, tempfile, subprocess, shutil, time
from pathlib import Path
import math
import numpy as np

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

from .symmetry import has_inversion_center

# Optional: OpenBabel-free XYZ/PDB loading when obabel is unavailable
try:
    from rdkit.Chem import rdmolfiles as _rdmolfiles
    from rdkit.Chem import rdDetermineBonds as _rdDetermineBonds
    _HAS_RD_DETERMINE_BONDS = True
except Exception:
    _HAS_RD_DETERMINE_BONDS = False

RDLogger.DisableLog("rdApp.*")

# Module-level verbosity flag (set by main() from --outver)
_VERBOSE = 1

# progress bar (graceful fallback if tqdm is unavailable)
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x

# -------------------- Config --------------------
FRAG_SMILES = {
    "F":"[*:1]F","Cl":"[*:1]Cl","Br":"[*:1]Br","I":"[*:1]I",
    "NH2":"[*:1]N","OH":"[*:1]O","COOH":"[*:1]C(=O)O","NO2":"[*:1]N(=O)=O",
    "CF3":"[*:1]C(F)(F)(F)","CN":"[*:1]C#N"
}

DIP_ROWS = []
_DEBYE_PER_E_ANG = 4.80320427  # 1 e·Å in Debye

# -------------------- Distance-based XYZ→RDKit (metal-safe) --------------------
# Used as fallback when both obabel and DetermineBonds fail (e.g. metalloporphyrins).
_COVALENT_R = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B":  0.84, "C":  0.76,
    "N": 0.71, "O":  0.66, "F":  0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P":  1.07, "S":  1.05, "Cl": 1.02, "Ar": 1.06,
    "K":  2.03, "Ca": 1.76, "Ti": 1.60, "V":  1.53, "Cr": 1.39, "Mn": 1.61,
    "Fe": 1.52, "Co": 1.50, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Br": 1.20,
    "Ru": 1.44, "Pd": 1.39, "Ag": 1.45, "I":  1.39, "Pt": 1.36, "Au": 1.36,
}
_BOND_TOL  = 0.45   # Å tolerance added to sum of covalent radii
_BOND_TOL_METAL = 0.55  # wider tolerance for M–L coordinate bonds
_METAL_SYMS = frozenset({
    "Li","Na","K","Rb","Cs","Mg","Ca","Sr","Ba",
    "Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Ru","Rh","Pd","Ag","Os","Ir","Pt","Au","Al","Ga","In",
})


def _xyz_to_mol_distance(path: str) -> "Chem.Mol":
    """Build an RDKit Mol from XYZ using distance-based bond perception.

    This is the safest fallback for metal-containing molecules (porphyrins,
    metallocenes, coordination complexes) where ``DetermineBonds`` fails
    because it cannot assign formal oxidation states to the metal.

    Bond orders are left as SINGLE throughout — sufficient for geometry
    generation and dipole estimation.  Aromaticity perception is run with
    SANITIZE_KEKULIZE disabled so PAH rings are handled gracefully.
    """
    from rdkit.Chem import RWMol as _RWMol

    lines = open(path).readlines()
    n_atoms = int(lines[0])
    syms, xyz = [], []
    for line in lines[2: 2 + n_atoms]:
        parts = line.split()
        syms.append(parts[0])
        xyz.append([float(x) for x in parts[1:4]])
    xyz = np.array(xyz, dtype=float)

    rw = _RWMol()
    conf = Chem.Conformer(n_atoms)
    for i, sym in enumerate(syms):
        rw.AddAtom(Chem.Atom(sym))
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(*xyz[i]))

    metal_idx = {i for i, s in enumerate(syms) if s in _METAL_SYMS}
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            ri = _COVALENT_R.get(syms[i], 0.77)
            rj = _COVALENT_R.get(syms[j], 0.77)
            tol = (_BOND_TOL_METAL
                   if (i in metal_idx or j in metal_idx)
                   else _BOND_TOL)
            if float(np.linalg.norm(xyz[i] - xyz[j])) <= ri + rj + tol:
                rw.AddBond(i, j, Chem.BondType.SINGLE)

    rw.AddConformer(conf, assignId=True)
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(
            mol,
            sanitizeOps=(Chem.SanitizeFlags.SANITIZE_ALL
                         ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                         ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES))
    except Exception as _e:
        pass  # partial sanitize is fine; geometry is what matters
    return mol


# -------------------- Loading --------------------
def load_mol(path: str) -> Chem.Mol:
    """
    Load molecule from file.

    If input is XYZ and Open Babel (obabel) is unavailable, fall back to
    RDKit XYZ parsing + rdDetermineBonds bond perception, and *cache* the
    bonded structure to <input>.cached.sdf so subsequent runs are fast.

    For fused aromatics we avoid forced kekulization during sanitization.
    """
    ext = os.path.splitext(path)[1].lower()

    # ---------- XYZ cache ----------
    root, _ = os.path.splitext(path)
    cache_sdf = root + ".cached.sdf"
    if ext == ".xyz" and os.path.exists(cache_sdf):
        m = Chem.MolFromMolFile(cache_sdf, removeHs=False, sanitize=False)
        if not m:
            raise RuntimeError(f"Cached SDF exists but cannot be read: {cache_sdf}")
        try:
            Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except Exception:
            pass
        return m

    # ---------- RDKit native bonded formats ----------
    if ext in (".sdf", ".mol", ".mol2"):
        m = Chem.MolFromMolFile(path, removeHs=False, sanitize=False)
        if not m:
            raise RuntimeError(f"Failed to read {path}")
        m = Chem.AddHs(m, addCoords=False)
        try:
            Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except Exception:
            pass
        return m

    # ---------- Try Open Babel if available ----------
    ob = shutil.which("obabel")
    if ob:
        with tempfile.TemporaryDirectory() as td:
            sdf = os.path.join(td, "tmp.sdf")
            subprocess.run(
                [ob, f"-i{ext[1:]}", path, "-osdf", "-O", sdf, "--addhs"],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            m = Chem.MolFromMolFile(sdf, removeHs=False, sanitize=False)
            if not m:
                raise RuntimeError(f"OpenBabel conversion succeeded but RDKit failed to read: {path}")
            m = Chem.AddHs(m, addCoords=False)
            try:
                Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            except Exception:
                pass

            # Write cache for XYZ inputs
            if ext == ".xyz" and (not os.path.exists(cache_sdf)):
                try:
                    with open(cache_sdf, "w") as f:
                        f.write(Chem.MolToMolBlock(m, kekulize=False))
                        f.write("\n$$$$\n")
                    print(f"[OK] Wrote SDF cache: {cache_sdf}")
                except Exception as e:
                    print(f"[WARN] Could not write SDF cache: {e}")
            return m

    # ---------- No obabel: RDKit fallbacks ----------
    if ext == ".xyz":
        if not _HAS_RD_DETERMINE_BONDS:
            raise RuntimeError(
                "XYZ requires Open Babel (obabel) OR an RDKit build with rdDetermineBonds. "
                "Please provide an SDF/MOL input or install obabel."
            )
        print("[WARN] Open Babel (obabel) not found. Falling back to RDKit XYZ + DetermineBonds (no obabel).")
        xyz = Path(path).read_text()
        m = _rdmolfiles.MolFromXYZBlock(xyz)
        if not m:
            raise RuntimeError(f"RDKit failed to parse XYZ: {path}")
        # Try a range of charges; metalloporphyrins and coordination compounds
        # can have non-zero formal charge that DetermineBonds must know.
        _bonded = False
        for _charge in [0, -2, 2, -1, 1, -4, 4]:
            try:
                _rdDetermineBonds.DetermineBonds(Chem.RWMol(m), charge=_charge)
                _rdDetermineBonds.DetermineBonds(m, charge=_charge)
                _bonded = True
                if _charge != 0:
                    print(f"[INFO] DetermineBonds succeeded with charge={_charge}")
                break
            except Exception:
                m = _rdmolfiles.MolFromXYZBlock(xyz)  # reload fresh copy
        if not _bonded:
            # Final fallback: distance-based bond perception (metal-safe).
            # Bond orders are single throughout; sufficient for geometry use.
            if _VERBOSE >= 2: print("[WARN] DetermineBonds failed for all charges; "
                  "using distance-based bond perception (metal-safe mode).")
            m = _xyz_to_mol_distance(path)
            # skip the AddHs / cache block below — mol already has coords
            return m
        m = Chem.AddHs(m, addCoords=False)
        try:
            Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except Exception:
            pass

        if not os.path.exists(cache_sdf):
            try:
                with open(cache_sdf, "w") as f:
                    f.write(Chem.MolToMolBlock(m, kekulize=False))
                    f.write("\n$$$$\n")
                print(f"[OK] Wrote SDF cache: {cache_sdf}")
            except Exception as e:
                print(f"[WARN] Could not write SDF cache: {e}")
        return m

    if ext == ".pdb":
        m = Chem.MolFromPDBFile(path, removeHs=False, sanitize=False)
        if not m:
            raise RuntimeError(f"RDKit failed to read PDB: {path}. Convert to SDF/MOL or install obabel.")
        m = Chem.AddHs(m, addCoords=False)
        try:
            Chem.SanitizeMol(m, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        except Exception:
            pass
        return m

    raise RuntimeError(f"Unsupported input format: {path}")

# -------------------- Site detection --------------------
def find_aromatic_CH_sites(m: Chem.Mol):
    """
    Prefer aromatic [cH]. Fallback to "carbon with explicit H neighbor"
    (helps when aromaticity is not perceived from XYZ->DetermineBonds).
    """
    patt = Chem.MolFromSmarts("[cH]")
    hits = [ix[0] for ix in m.GetSubstructMatches(patt)]
    if hits:
        return hits

    hits = []
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 6:
            continue
        if any(n.GetAtomicNum() == 1 for n in a.GetNeighbors()):
            hits.append(a.GetIdx())
    return hits

# -------------------- Fragment caching (big speed win) --------------------
_FRAG_CACHE = {}

def _prep_fragment(label: str):
    smi = FRAG_SMILES[label]
    frag = Chem.MolFromSmiles(smi)
    if frag is None:
        raise RuntimeError(f"Bad fragment SMILES for {label}: {smi}")

    dummy = None
    for i, a in enumerate(frag.GetAtoms()):
        if a.HasProp("molAtomMapNumber") and a.GetProp("molAtomMapNumber") == "1":
            dummy = i
            break
    if dummy is None:
        raise RuntimeError(f"Fragment {label} has no [*:1] anchor.")

    neigh = [n.GetIdx() for n in frag.GetAtomWithIdx(dummy).GetNeighbors()]
    if len(neigh) != 1:
        raise RuntimeError(f"Fragment {label} anchor should have exactly one neighbor.")
    anchor = neigh[0]
    return frag, dummy, anchor

def get_fragment(label: str):
    if label not in _FRAG_CACHE:
        _FRAG_CACHE[label] = _prep_fragment(label)
    return _FRAG_CACHE[label]

# -------------------- Fast attach --------------------
def attach_fragment_graph(base: Chem.Mol, site: int, label: str) -> Chem.Mol:
    """
    Pure-graph substitution:
      1) remove one H bound to C 'site'
      2) combine with fragment containing [*:1]
      3) add bond between site and fragment anchor; remove dummy

    IMPORTANT: no sanitize here (fast). We sanitize only for final kept molecules.
    """
    rw = Chem.RWMol(base)
    C = rw.GetAtomWithIdx(site)

    hidx = None
    for n in C.GetNeighbors():
        if rw.GetAtomWithIdx(n.GetIdx()).GetAtomicNum() == 1:
            hidx = n.GetIdx()
            break
    if hidx is None:
        raise RuntimeError("No C–H at site.")
    rw.RemoveAtom(hidx)
    base2 = rw.GetMol()
    if hidx < site:
        site -= 1

    frag, dummy, anchor = get_fragment(label)

    combo = Chem.CombineMols(base2, frag)
    baseN = base2.GetNumAtoms()
    new_anchor = baseN + anchor
    new_dummy  = baseN + dummy

    em = Chem.EditableMol(combo)
    em.AddBond(site, new_anchor, Chem.BondType.SINGLE)
    combo2 = em.GetMol()

    rw2 = Chem.RWMol(combo2)
    rw2.RemoveAtom(new_dummy)
    return rw2.GetMol()

# -------------------- Fast dedup key --------------------
def mol_key_fast(m: Chem.Mol) -> str:
    """
    Very fast dedup key:
      - remove H WITHOUT sanitize (important)
      - canonical smiles (no isomeric needed for this use)
    """
    mh = Chem.RemoveHs(m, sanitize=False)
    return Chem.MolToSmiles(mh, canonical=True, isomericSmiles=False)


# ============================================================
# VdW radii (Bondi, 1964 / Alvarez, 2013) used for clash detection
# ============================================================
_VDW_RADII = {
    "H":  1.20, "He": 1.40,
    "Li": 1.82, "B":  1.92, "C":  1.70, "N":  1.55, "O":  1.52,
    "F":  1.47, "Ne": 1.54, "Na": 2.27, "Mg": 1.73, "Al": 2.00,
    "Si": 2.10, "P":  1.80, "S":  1.80, "Cl": 1.75, "Ar": 1.88,
    "K":  2.75, "Ca": 2.31, "Br": 1.85, "Kr": 2.02, "I":  1.98,
    "Xe": 2.16, "Zn": 1.22, "Se": 1.90,
}
_VDW_DEFAULT = 1.70
# Minimum non-bonded distance = VDW_SCALE * (r_i + r_j)
# 0.75 is a permissive threshold that allows close contacts without
# producing obviously wrong geometries.
_VDW_SCALE = 0.75


def _vdw_min_dist(sym1: str, sym2: str) -> float:
    r1 = _VDW_RADII.get(sym1, _VDW_DEFAULT)
    r2 = _VDW_RADII.get(sym2, _VDW_DEFAULT)
    return _VDW_SCALE * (r1 + r2)


def _build_excluded_pairs(mol) -> set:
    """Return set of frozenset({i,j}) for all 1-2 and 1-3 atom pairs.

    These pairs are excluded from the clash check: bonded distances are
    always shorter than any VdW threshold, and 1-3 distances are often
    shorter too (e.g. C-C-C angle ~120° gives ~2.5 Å which is < 2.55 Å
    for two non-bonded carbons).
    """
    excl = set()
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        excl.add(frozenset((i, j)))
        # 1-3 through i
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            k = nb.GetIdx()
            if k != j:
                excl.add(frozenset((j, k)))
        # 1-3 through j
        for nb in mol.GetAtomWithIdx(j).GetNeighbors():
            k = nb.GetIdx()
            if k != i:
                excl.add(frozenset((i, k)))
    return excl


# -------------------- 3D + scaffold/template helpers --------------------

def _best_fit_plane_project(points):
    arr = np.asarray(points, dtype=float)
    if arr.shape[0] < 3:
        return arr
    centroid = arr.mean(axis=0)
    xc = arr - centroid
    _u, _s, vt = np.linalg.svd(xc, full_matrices=False)
    normal = vt[-1]
    proj = arr - np.outer(np.dot(xc, normal), normal)
    return proj


def _copy_atom_coords(src_mol, dst_mol, src_indices, dst_indices,
                      src_confId=0, dst_confId=0):
    src_conf = src_mol.GetConformer(src_confId)
    dst_conf = dst_mol.GetConformer(dst_confId)
    for si, di in zip(src_indices, dst_indices):
        p = src_conf.GetAtomPosition(int(si))
        dst_conf.SetAtomPosition(int(di),
                                 Chem.rdGeometry.Point3D(
                                     float(p.x), float(p.y), float(p.z)))



def _position_based_backbone_match(prod_mol, ref_pose, ref_heavy_indices):
    """Fallback backbone matching by nearest-atom 3D proximity.

    Used when the substructure scaffold match fails (e.g. for metal-containing
    backbones like MgPc where coordinate-bond perception confuses SMILES/SMARTS
    matching).

    For each reference heavy atom (in ref_pose), finds the closest heavy atom
    in prod_mol that has the same element symbol.  Returns a list of product
    indices (parallel to ref_heavy_indices) if all reference atoms are matched
    within 0.5 Å, otherwise returns None.
    """
    import math
    conf_ref = ref_pose.GetConformer()
    if prod_mol.GetNumConformers() == 0:
        return None
    conf_prod = prod_mol.GetConformer()

    n_prod = prod_mol.GetNumAtoms()
    prod_syms = [prod_mol.GetAtomWithIdx(i).GetSymbol() for i in range(n_prod)]

    match = []
    used = set()
    for ri in ref_heavy_indices:
        rsym = ref_pose.GetAtomWithIdx(ri).GetSymbol()
        rp   = conf_ref.GetAtomPosition(ri)
        best_d = 1e9
        best_j = None
        for j in range(n_prod):
            if j in used or prod_syms[j] != rsym:
                continue
            pp = conf_prod.GetAtomPosition(j)
            d = math.sqrt((pp.x-rp.x)**2 + (pp.y-rp.y)**2 + (pp.z-rp.z)**2)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is None or best_d > 0.5:
            return None   # match failed
        match.append(best_j)
        used.add(best_j)
    return match


def _get_scaffold_match(product_no_h, base_no_h):
    hit = product_no_h.GetSubstructMatch(base_no_h)
    return list(hit) if hit else []


def _optimize_with_frozen_atoms(mol, frozen_atom_indices, maxIters=200):
    ff = None
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol)
    except Exception:
        ff = None
    if ff is None:
        try:
            props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        except Exception:
            ff = None
    if ff is None:
        return mol
    for idx in frozen_atom_indices:
        try:
            ff.AddFixedPoint(int(idx))
        except Exception:
            pass
    try:
        ff.Initialize()
    except Exception:
        pass
    try:
        ff.Minimize(maxIts=int(maxIters))
    except Exception:
        pass
    return mol


def _resolve_global_overlaps_frozen(mol, frozen_atom_indices=None,
                                    max_iter=60):
    """VdW-aware clash resolver that respects frozen atoms.

    Differences from the old version:
    * The exclusion threshold is derived from per-element VdW radii instead
      of a single hard-coded 0.8 Å.  This catches real clashes (e.g. two
      carbons at 2.1 Å) while ignoring normal bonded distances.
    * Bonded (1-2) and 1-3 atom pairs are *excluded* from the check so that
      we never push apart atoms that are legitimately close because they share
      a bond or an angle.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return mol
    frozen = set(int(i) for i in (frozen_atom_indices or []))
    excl = _build_excluded_pairs(mol)
    conf = mol.GetConformer()
    syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumAtoms())]

    for _ in range(max_iter):
        moved = 0
        for i in range(mol.GetNumAtoms()):
            pi = conf.GetAtomPosition(i)
            for j in range(i + 1, mol.GetNumAtoms()):
                if frozenset((i, j)) in excl:
                    continue
                pj = conf.GetAtomPosition(j)
                dx = pj.x - pi.x
                dy = pj.y - pi.y
                dz = pj.z - pi.z
                d2 = dx*dx + dy*dy + dz*dz
                if d2 < 1e-8:
                    # Exact overlap: nudge j slightly off
                    conf.SetAtomPosition(
                        j, Chem.rdGeometry.Point3D(pj.x + 0.1, pj.y, pj.z))
                    moved += 1
                    continue
                d = math.sqrt(d2)
                min_d = _vdw_min_dist(syms[i], syms[j])
                if d < min_d:
                    ux, uy, uz = dx/d, dy/d, dz/d
                    push = 0.5 * (min_d - d)
                    move_i = i not in frozen
                    move_j = j not in frozen
                    if move_i and move_j:
                        conf.SetAtomPosition(
                            i, Chem.rdGeometry.Point3D(
                                pi.x - push*ux, pi.y - push*uy,
                                pi.z - push*uz))
                        conf.SetAtomPosition(
                            j, Chem.rdGeometry.Point3D(
                                pj.x + push*ux, pj.y + push*uy,
                                pj.z + push*uz))
                        moved += 1
                    elif move_i:
                        conf.SetAtomPosition(
                            i, Chem.rdGeometry.Point3D(
                                pi.x - 2.0*push*ux, pi.y - 2.0*push*uy,
                                pi.z - 2.0*push*uz))
                        moved += 1
                    elif move_j:
                        conf.SetAtomPosition(
                            j, Chem.rdGeometry.Point3D(
                                pj.x + 2.0*push*ux, pj.y + 2.0*push*uy,
                                pj.z + 2.0*push*uz))
                        moved += 1
        if moved == 0:
            break
    return mol


def _init_substituent_positions(mol, backbone_set: set):
    """Geometric initialisation of substituent atom positions.

    Places each non-backbone atom at a chemically sensible starting position
    BEFORE the plane-snap and MM relaxation steps.

    Key improvements over the simple BFS version:
    - NH2 groups: the two H atoms are placed at ±60° from the N-backbone
      direction (tetrahedral geometry) so they start at distinct positions.
    - COOH groups: the C=O and C-OH atoms are placed at the correct sp2
      angles (~120°) so they don't collapse onto each other after plane-snap.
    - Halogens and single-H groups: simple outward direction (unchanged).
    """
    if mol.GetNumConformers() == 0:
        return
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(n)]

    # Typical covalent bond lengths (Å) for rough placement
    BOND_LEN = {
        ("C","C"): 1.52, ("C","N"): 1.47, ("C","O"): 1.43, ("C","F"): 1.35,
        ("C","Cl"): 1.77, ("C","Br"): 1.94, ("C","I"): 2.14, ("C","H"): 1.09,
        ("N","H"): 1.01, ("O","H"): 0.96, ("C","S"): 1.82,
    }
    def _blen(s1, s2):
        return BOND_LEN.get((s1,s2), BOND_LEN.get((s2,s1), 1.50))

    def _pos(idx):
        p = conf.GetAtomPosition(idx)
        return np.array([p.x, p.y, p.z])

    def _set(idx, v):
        conf.SetAtomPosition(idx, Chem.rdGeometry.Point3D(float(v[0]), float(v[1]), float(v[2])))

    def _perp_in_plane(v):
        """Unit vector perpendicular to v in the XY plane."""
        p = np.array([-v[1], v[0], 0.0])
        n = np.linalg.norm(p)
        if n < 1e-9:
            p = np.array([0.0, 1.0, 0.0])
            n = 1.0
        return p / n

    # BFS from the backbone boundary outward
    from collections import deque
    placed = set(backbone_set)
    queue = deque()

    # Seed: non-backbone atoms directly bonded to the backbone
    for i in range(n):
        if i in backbone_set:
            continue
        for nb in mol.GetAtomWithIdx(i).GetNeighbors():
            if nb.GetIdx() in backbone_set:
                queue.append((i, nb.GetIdx()))
                break

    while queue:
        idx, parent = queue.popleft()
        if idx in placed:
            continue

        parent_pos = _pos(parent)
        sym = syms[idx]
        parent_sym = syms[parent]

        # Direction: outward from the backbone along the ring edge
        nbr_backbone = [nb.GetIdx() for nb in mol.GetAtomWithIdx(parent).GetNeighbors()
                        if nb.GetIdx() in placed and nb.GetIdx() != idx]
        if nbr_backbone:
            centroid = np.mean([_pos(k) for k in nbr_backbone], axis=0)
            direction = parent_pos - centroid
        else:
            com = np.mean([_pos(k) for k in backbone_set], axis=0)
            direction = parent_pos - com

        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            direction = np.array([1.0, 0.0, 0.0])
            norm = 1.0
        direction /= norm

        bl = _blen(parent_sym, sym)

        # ── Special handling for multi-atom groups ────────────────────────────
        # Count non-backbone neighbors of this atom that are not yet placed
        new_children = [nb.GetIdx() for nb in mol.GetAtomWithIdx(idx).GetNeighbors()
                        if nb.GetIdx() not in placed and nb.GetIdx() != parent]
        placed_heavy_nbrs = [nb.GetIdx() for nb in mol.GetAtomWithIdx(parent).GetNeighbors()
                              if nb.GetIdx() in placed and nb.GetIdx() != idx]

        # Place the atom itself
        _set(idx, parent_pos + direction * bl)
        placed.add(idx)

        # ── Place children with correct geometry immediately ──────────────────
        perp = _perp_in_plane(direction)
        cos30 = math.cos(math.radians(30))
        sin30 = math.sin(math.radians(30))
        cos60 = math.cos(math.radians(60))
        sin60 = math.sin(math.radians(60))

        if sym == "N" and len(new_children) == 2:
            # NH2: place two H atoms at ±60° from the N-backbone bond direction
            # in the XY plane, giving ~120° H-N-H angle (aniline-like)
            for k, child in enumerate(new_children):
                sign = 1.0 if k == 0 else -1.0
                h_dir = direction * cos60 + perp * (sign * sin60)
                h_dir /= max(np.linalg.norm(h_dir), 1e-9)
                h_bl = _blen(sym, syms[child])
                _set(child, _pos(idx) + h_dir * h_bl)
                placed.add(child)

        elif sym == "C" and len(new_children) == 2:
            # Carboxyl C (COOH): O1 and O2 at ±60° from C-backbone direction
            # gives 120° O-C-O angle (correct for sp2 carboxyl)
            for k, child in enumerate(new_children):
                sign = 1.0 if k == 0 else -1.0
                o_dir = direction * cos60 + perp * (sign * sin60)
                o_dir /= max(np.linalg.norm(o_dir), 1e-9)
                o_bl = _blen(sym, syms[child])
                _set(child, _pos(idx) + o_dir * o_bl)
                placed.add(child)
                # If this O has an H (hydroxyl), place it too
                oh_children = [nb.GetIdx() for nb in mol.GetAtomWithIdx(child).GetNeighbors()
                                if nb.GetIdx() not in placed]
                for hc in oh_children:
                    h_dir = o_dir  # continue in same direction
                    _set(hc, _pos(child) + h_dir * _blen(syms[child], syms[hc]))
                    placed.add(hc)

        else:
            # All other atoms: simple BFS (single children enqueued normally)
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
                nj = nb.GetIdx()
                if nj not in placed:
                    queue.append((nj, idx))


def _project_substituents_to_plane(mol, frozen_heavy_set: set):
    """Snap all non-backbone atoms to the molecular plane (z ≈ 0).

    After ``make_reference_pose`` the backbone lies in the XY plane (z ≈ 0).
    After ``_copy_atom_coords`` pins the backbone to those reference coords,
    all substituent atoms should also start near z=0 before the MM relaxation.
    This eliminates the most common source of out-of-plane initial geometries
    that produce clashes with backbone H atoms.

    The z=0 projection is the correct starting point for every substituent
    type:
    * Halogens (F, Cl, Br, I): sp3 directly bonded — MM keeps them in-plane.
    * CN, NO2, OH: sp2/sp3 attachment — MM keeps the heavy atoms in-plane.
    * NH2: N is projected to z=0; MM naturally pushes the two H atoms
      slightly out of plane to their correct aniline-like geometry.
    * COOH: sp2 C — MM keeps the entire carboxyl group in-plane.
    * CF3: sp3 C — after z=0 start, MM rotates to a staggered conformation.

    Backbone H atoms (not in frozen_heavy_set) are also projected because
    their reference z-coords should already be ≈0 for a planar molecule.
    """
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        if i in frozen_heavy_set:
            continue
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(p.x, p.y, 0.0))


# -------------------- 3D + helpers --------------------

def _has_metal(mol) -> bool:
    """Return True if the molecule contains any transition/main-group metal atom."""
    return any(a.GetIdx() for a in mol.GetAtoms()
               if a.GetSymbol() in _METAL_SYMS)



def _fix_backbone_implicit_hs(m, backbone_heavy_indices):
    """Set NoImplicit=True on backbone heavy atoms to prevent AddHs from
    adding duplicate Hs on atoms that already have explicit H neighbors
    or have no valence available (inner-ring aromatic C adjacent to N).
    
    Fragment atoms (substituent) retain their implicit-H count so that
    AddHs correctly places NH2 hydrogens, COOH hydroxyl H, etc.
    """
    rw = Chem.RWMol(Chem.Mol(m))
    for idx in backbone_heavy_indices:
        rw.GetAtomWithIdx(idx).SetNoImplicit(True)
    return rw.GetMol()


def embed_xyz(mol, seed=0xF00D, coordMap=None):
    """Generate 3D coordinates via ETKDGv3.

    For metal-containing molecules ETKDGv3's bounds-matrix builder fails
    because it requires complete bond-order information for every atom.
    In that case we skip ETKDG entirely and build coordinates by:
      1. Copying whatever conformer is already present in *mol* for the
         known atoms (backbone + metal).
      2. Placing new substituent heavy atoms at the attachment-bond vector
         direction, 1.5 Å from the attachment carbon.
      3. Adding H atoms at standard positions using AllChem.AddHs with
         addCoords=True (works without full bond orders).
    The clash resolvers and frozen-atom MM relaxation downstream handle
    the rest.
    """
    # ── Metal-safe path ──────────────────────────────────────────────────
    if _has_metal(mol):
        m3 = Chem.AddHs(mol, addCoords=True)
        if m3.GetNumConformers() == 0:
            # No reference coords at all: last resort 2D layout
            AllChem.Compute2DCoords(m3)
        # Place any new atoms that have no coordinates yet (0,0,0 exactly)
        # at a sensible starting position along the bond direction.
        conf = m3.GetConformer()
        placed = set()
        for atom in m3.GetAtoms():
            i = atom.GetIdx()
            p = conf.GetAtomPosition(i)
            if abs(p.x) < 1e-6 and abs(p.y) < 1e-6 and abs(p.z) < 1e-6:
                # Atom at origin — likely a new substituent H or heavy atom
                for nbr in atom.GetNeighbors():
                    j = nbr.GetIdx()
                    pj = conf.GetAtomPosition(j)
                    if not (abs(pj.x) < 1e-6 and abs(pj.y) < 1e-6
                            and abs(pj.z) < 1e-6):
                        # Place along bond direction from known neighbour
                        blen = 1.0 if atom.GetAtomicNum() == 1 else 1.5
                        # sum vectors of known neighbours of j to estimate direction
                        nbr_vecs = []
                        for nn in nbr.GetNeighbors():
                            if nn.GetIdx() == i:
                                continue
                            pnn = conf.GetAtomPosition(nn.GetIdx())
                            v = np.array([pj.x - pnn.x, pj.y - pnn.y,
                                          pj.z - pnn.z])
                            nv = np.linalg.norm(v)
                            if nv > 1e-6:
                                nbr_vecs.append(v / nv)
                        if nbr_vecs:
                            out = np.array([pj.x, pj.y, pj.z])
                            for bv in nbr_vecs:
                                out = out + blen * bv
                            out = (np.array([pj.x, pj.y, pj.z])
                                   + blen * (np.mean(nbr_vecs, axis=0)
                                             / max(np.linalg.norm(
                                                 np.mean(nbr_vecs, axis=0)),
                                                 1e-8)))
                        else:
                            out = np.array([pj.x + blen, pj.y, pj.z])
                        conf.SetAtomPosition(
                            i, Chem.rdGeometry.Point3D(*out.tolist()))
                        placed.add(i)
                        break
        return m3

    # ── Standard ETKDG path (no metals) ─────────────────────────────────
    m3 = Chem.AddHs(mol, addCoords=True)
    p = AllChem.ETKDGv3()
    p.randomSeed = seed
    p.useBasicKnowledge = True
    p.useSmallRingTorsions = True
    try:
        status = AllChem.EmbedMolecule(m3, p, coordMap) if coordMap else AllChem.EmbedMolecule(m3, p)
    except (RuntimeError, TypeError):
        # Some RDKit versions pass coordMap differently
        try:
            if coordMap:
                p.coordMap = coordMap
            status = AllChem.EmbedMolecule(m3, p)
        except Exception:
            status = -1
    if status != 0:
        p2 = AllChem.ETKDGv3()
        p2.randomSeed = seed
        p2.useRandomCoords = True
        p2.useBasicKnowledge = False
        p2.useSmallRingTorsions = False
        try:
            status2 = AllChem.EmbedMolecule(m3, p2, coordMap) if coordMap else AllChem.EmbedMolecule(m3, p2)
        except (RuntimeError, TypeError):
            try:
                if coordMap:
                    p2.coordMap = coordMap
                AllChem.EmbedMolecule(m3, p2)
            except Exception:
                AllChem.Compute2DCoords(m3)
    return m3


def write_xyz(m: Chem.Mol, path: str):
    conf = m.GetConformer()
    with open(path, "w") as f:
        f.write(f"{m.GetNumAtoms()}\n\n")
        for i in range(m.GetNumAtoms()):
            a = m.GetAtomWithIdx(i)
            p = conf.GetAtomPosition(i)
            f.write(f"{a.GetSymbol():2s} {p.x:.6f} {p.y:.6f} {p.z:.6f}\n")


def fix_cooh_internal(m, confId=0):
    """Repair COOH group geometry after plane-snap.

    After _project_substituents_to_plane, two oxygen atoms of the same
    carboxyl group may collapse onto the same XY point if they were placed
    at the same in-plane direction.  This function restores a physically
    valid O-C-O geometry:
      - If O-O distance < 1.2 Å: separate them to 1.25 Å (C=O) + 1.35 Å (C-O)
      - Also fixes C-O distances that are too short (< 0.8 Å, i.e. collapsed)
    """
    if m is None or m.GetNumAtoms() == 0 or m.GetNumConformers() == 0:
        return m
    patt = Chem.MolFromSmarts("C(=O)O")
    hits = m.GetSubstructMatches(patt)
    if not hits:
        return m
    conf = m.GetConformer(confId)

    def _get_pos(i):
        p = conf.GetAtomPosition(i)
        return np.array([p.x, p.y, p.z])

    def _set_pos(i, v):
        conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(v[0]), float(v[1]), float(v[2])))

    for hit in hits:
        c_idx = hit[0]
        c = m.GetAtomWithIdx(c_idx)
        o_idxs = [nb.GetIdx() for nb in c.GetNeighbors() if nb.GetAtomicNum() == 8]
        if len(o_idxs) != 2:
            continue
        o1, o2 = o_idxs
        pc = _get_pos(c_idx)
        p1 = _get_pos(o1)
        p2 = _get_pos(o2)

        # Fix C-O distances that are too short (< 0.8 Å = collapsed)
        for oi, pi, target in [(o1, p1, 1.25), (o2, p2, 1.35)]:
            d = np.linalg.norm(pi - pc)
            if d < 0.8:
                # Compute outward direction from C
                # Use the ring C-C bond direction for reference
                ring_nbrs = [nb.GetIdx() for nb in c.GetNeighbors()
                              if nb.GetAtomicNum() == 6 and nb.GetIdx() != c_idx]
                if ring_nbrs:
                    pr = _get_pos(ring_nbrs[0])
                    out_dir = pc - pr
                else:
                    out_dir = np.array([1.0, 0.0, 0.0])
                out_dir = out_dir / max(np.linalg.norm(out_dir), 1e-9)
                perp = np.array([-out_dir[1], out_dir[0], 0.0])
                perp = perp / max(np.linalg.norm(perp), 1e-9)
                sign = 1.0 if oi == o1 else -1.0
                new_dir = out_dir * math.cos(math.radians(60)) + perp * (sign * math.sin(math.radians(60)))
                new_dir /= max(np.linalg.norm(new_dir), 1e-9)
                _set_pos(oi, pc + new_dir * target)
                p1 = _get_pos(o1); p2 = _get_pos(o2)

        # Now fix O-O distance if still too small
        d12 = np.linalg.norm(p2 - p1)
        if d12 < 1.2:
            if d12 < 1e-9:
                # Completely coincident: separate along perpendicular
                out = pc - np.mean([_get_pos(nb.GetIdx()) for nb in c.GetNeighbors()
                                     if nb.GetIdx() != o1 and nb.GetIdx() != o2], axis=0)
                out = out / max(np.linalg.norm(out), 1e-9)
                perp = np.array([-out[1], out[0], 0.0])
                perp /= max(np.linalg.norm(perp), 1e-9)
                _set_pos(o1, pc + out * math.cos(math.radians(60)) * 1.25 + perp * math.sin(math.radians(60)) * 1.25)
                _set_pos(o2, pc + out * math.cos(math.radians(60)) * 1.35 - perp * math.sin(math.radians(60)) * 1.35)
            else:
                mid  = (p1 + p2) / 2
                axis = (p2 - p1) / d12
                _set_pos(o1, mid - axis * 0.62)
                _set_pos(o2, mid + axis * 0.62)

    return m




def fix_nh2_geometry(m, confId=0):
    """Repair NH2 group geometry: ensure two H atoms are not coincident.

    After plane-snap, both H atoms may collapse to the same (x,y) point.
    Restores them to correct aniline-like geometry: H-N-H angle ~120°
    with both H atoms in the molecular plane (z=0), symmetric about the
    N→backbone direction.
    """
    if m is None or m.GetNumAtoms() == 0 or m.GetNumConformers() == 0:
        return m
    conf = m.GetConformer(confId)

    def _pos(i): p = conf.GetAtomPosition(i); return np.array([p.x, p.y, p.z])
    def _set(i, v): conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(v[0]),float(v[1]),float(v[2])))
    def _dist(a,b): return float(np.linalg.norm(a-b))

    for atom in m.GetAtoms():
        if atom.GetSymbol() != "N":
            continue
        nidx = atom.GetIdx()
        h_nbrs = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 1]
        c_nbrs = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(h_nbrs) != 2:
            continue
        h1, h2 = h_nbrs[0].GetIdx(), h_nbrs[1].GetIdx()
        p_n  = _pos(nidx)
        p_h1 = _pos(h1)
        p_h2 = _pos(h2)
        if _dist(p_h1, p_h2) > 1.2:
            continue   # already OK

        # Find outward direction from N (away from backbone C neighbor)
        if c_nbrs:
            pc = _pos(c_nbrs[0].GetIdx())
            out = p_n - pc
        else:
            out = np.array([1.0, 0.0, 0.0])
        out = out / max(np.linalg.norm(out), 1e-9)
        perp = np.array([-out[1], out[0], 0.0])
        perp /= max(np.linalg.norm(perp), 1e-9)

        # Place H at ±60° from the out direction (H-N-H = 120°)
        nh = 1.01
        _set(h1, p_n + (out * math.cos(math.radians(60)) + perp * math.sin(math.radians(60))) * nh)
        _set(h2, p_n + (out * math.cos(math.radians(60)) - perp * math.sin(math.radians(60))) * nh)

    return m



def _check_backbone_integrity(mol, ref_pose, backbone_in_product, ref_heavy, tol=0.1):
    """Verify that backbone atom positions match the reference pose within tol Å.

    Returns True if all backbone atoms are within tol of their reference positions.
    Prints a warning for any atom that moved more than tol.
    """
    if not backbone_in_product or mol.GetNumConformers() == 0:
        return False
    conf_prod = mol.GetConformer()
    conf_ref  = ref_pose.GetConformer()
    ok = True
    for i, (ri, pi) in enumerate(zip(ref_heavy, backbone_in_product)):
        rp = conf_ref.GetAtomPosition(ri)
        pp = conf_prod.GetAtomPosition(pi)
        d = math.sqrt((rp.x-pp.x)**2 + (rp.y-pp.y)**2 + (rp.z-pp.z)**2)
        if d > tol:
            ok = False
    return ok



def fix_short_bonds(mol, confId=0):
    """Repair any bond that is unphysically short after MM relaxation.

    Applies to:
    - X-H bonds shorter than 0.8 Å: extend to ideal X-H length
    - C-C bonds shorter than 0.9 Å: push C atoms apart to ideal 1.47 Å (sp3)
    - C-F bonds shorter than 0.7 Å: push F to 1.35 Å from C
    - Any fragment atom within 0.7 Å of a backbone heavy atom: push outward

    This is a last-resort geometric fix applied after fix_cooh_internal and
    fix_nh2_geometry.
    """
    if mol is None or mol.GetNumConformers() == 0:
        return mol
    conf = mol.GetConformer(confId)

    def _pos(i): p = conf.GetAtomPosition(i); return np.array([p.x, p.y, p.z])
    def _set(i, v): conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(v[0]),float(v[1]),float(v[2])))
    def _norm(v): n=np.linalg.norm(v); return v/n if n>1e-9 else np.array([1.,0.,0.])

    IDEAL = {
        ('C','C'): 1.47, ('C','N'): 1.47, ('C','O'): 1.35, ('C','F'): 1.35,
        ('C','Cl'): 1.77, ('C','Br'): 1.94, ('C','I'): 2.14,
        ('N','H'): 1.01, ('O','H'): 0.97, ('C','H'): 1.09, ('N','N'): 1.47,
    }
    MIN_OK = {
        ('C','C'): 0.9, ('C','N'): 0.9, ('C','O'): 0.9, ('C','F'): 0.7,
        ('N','H'): 0.8, ('O','H'): 0.8, ('C','H'): 0.8,
    }

    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        si, sj = mol.GetAtomWithIdx(i).GetSymbol(), mol.GetAtomWithIdx(j).GetSymbol()
        pi, pj = _pos(i), _pos(j)
        d = np.linalg.norm(pj - pi)
        if d < 1e-9:
            continue
        key = tuple(sorted([si, sj]))
        min_ok = MIN_OK.get(key, 0.7)
        ideal  = IDEAL.get(key, 1.47)
        if d < min_ok:
            # Move the lighter atom (H, then other fragment atoms) along the bond vector
            # to reach ideal distance from the heavier/backbone atom
            # Prefer moving H > fragment heavy atom > backbone heavy atom
            move_j = True  # default: move atom j
            if si == 'H':
                move_j = False   # move i (the H)
            elif sj != 'H' and mol.GetAtomWithIdx(i).GetAtomicNum() > mol.GetAtomWithIdx(j).GetAtomicNum():
                move_j = True    # move the lighter atom j
            direc = _norm(pj - pi)
            if move_j:
                _set(j, pi + direc * ideal)
            else:
                _set(i, pj - direc * ideal)
    return mol

def fix_xh_bond_lengths(mol, confId=0):
    """Snap H atoms that ended up at anomalous distances back to ideal X–H lengths.

    This corrects the rare case (seen with metal-containing backbones when the
    scaffold match fails and MM is not run) where a H atom gets displaced by
    the ETKDG embedder or the clash resolver to a distance that is too long
    for a normal covalent X–H bond.

    The fix is purely geometric: each H atom is moved along the H→X vector
    to place it at the reference X–H distance.  No bond topology changes are
    made.  Only H atoms that are already connected to exactly one heavy atom
    (via the molecule's bond graph) and whose current distance to that heavy
    atom exceeds 1.20 Å are adjusted.
    """
    # Ideal X–H bond lengths (Å)
    XH_IDEAL = {"C": 1.09, "N": 1.01, "O": 0.97, "S": 1.34}
    XH_DEFAULT = 1.09
    XH_MAX_OK = 1.20   # distances below this are fine

    if mol is None or mol.GetNumConformers() == 0:
        return mol
    conf = mol.GetConformer(confId)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        heavy_nbrs = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        if len(heavy_nbrs) != 1:
            continue
        h_idx = atom.GetIdx()
        x_idx = heavy_nbrs[0].GetIdx()
        ph = conf.GetAtomPosition(h_idx)
        px = conf.GetAtomPosition(x_idx)
        dx, dy, dz = ph.x - px.x, ph.y - px.y, ph.z - px.z
        d = math.sqrt(dx*dx + dy*dy + dz*dz)
        if d < 1e-6 or d <= XH_MAX_OK:
            continue
        x_sym = heavy_nbrs[0].GetSymbol()
        ideal = XH_IDEAL.get(x_sym, XH_DEFAULT)
        # Place H at ideal distance along the X→H unit vector
        ux, uy, uz = dx/d, dy/d, dz/d
        conf.SetAtomPosition(h_idx, Chem.rdGeometry.Point3D(
            px.x + ideal*ux, px.y + ideal*uy, px.z + ideal*uz))
    return mol


def heavy_idx(m):
    return [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]


def _coord_map_from_ref(ref_mol, ref_indices, product_indices):
    """Build ETKDGv3 coordMap that pins product_indices to ref_mol coords.

    Unlike the old ``_coord_map_from_template`` this correctly handles the
    fact that atom indices in the substituted *product* molecule differ from
    the indices in the reference pose (because H atoms are removed from the
    backbone when substituents are attached).

    Args:
        ref_mol: the reference pose molecule (backbone only, from make_reference_pose)
        ref_indices: list of atom indices *in ref_mol* to use as constraints
        product_indices: corresponding atom indices *in the product molecule*
    """
    conf = ref_mol.GetConformer()
    cmap = {}
    for ri, pi in zip(ref_indices, product_indices):
        p = conf.GetAtomPosition(int(ri))
        cmap[int(pi)] = Chem.rdGeometry.Point3D(float(p.x), float(p.y), float(p.z))
    return cmap


def make_reference_pose(m, preserve_planarity=False):
    # Use coordinates already present in the input structure whenever available.
    if m.GetNumConformers() > 0:
        ref = Chem.Mol(m)
    else:
        ref = embed_xyz(m)

    hs = heavy_idx(ref)
    if preserve_planarity and hs:
        conf = ref.GetConformer()
        pts = np.array([[conf.GetAtomPosition(i).x,
                         conf.GetAtomPosition(i).y,
                         conf.GetAtomPosition(i).z] for i in hs])
        proj = _best_fit_plane_project(pts)
        for i, (x, y, z) in zip(hs, proj):
            conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(
                float(x), float(y), float(z)))

    conf = ref.GetConformer()
    H = np.array([[conf.GetAtomPosition(i).x,
                   conf.GetAtomPosition(i).y,
                   conf.GetAtomPosition(i).z] for i in hs])
    c = H.mean(axis=0)
    for a in range(ref.GetNumAtoms()):
        p = conf.GetAtomPosition(a)
        conf.SetAtomPosition(a, Chem.rdGeometry.Point3D(
            p.x - c[0], p.y - c[1], p.z - c[2]))
    Hc = H - c
    _U, _S, Vt = np.linalg.svd(Hc, full_matrices=False)
    R = Vt.T
    for a in range(ref.GetNumAtoms()):
        p = conf.GetAtomPosition(a)
        v = np.array([p.x, p.y, p.z]).dot(R)
        conf.SetAtomPosition(a, Chem.rdGeometry.Point3D(*v))
    return ref


def get_partial_charges(mol):
    try:
        AllChem.ComputeGasteigerCharges(mol)
        charges = [float(mol.GetAtomWithIdx(i).GetPropsAsDict().get(
            "Gasteiger_Charge", mol.GetAtomWithIdx(i).GetPropsAsDict().get(
                "_GasteigerCharge", 0.0)))
                   for i in range(mol.GetNumAtoms())]
    except Exception:
        charges = [0.0] * mol.GetNumAtoms()
    return charges


def compute_dipole_from_charges(mol, charges):
    if mol.GetNumConformers() == 0:
        return 0.0, (0.0, 0.0, 0.0)
    conf = mol.GetConformer()
    mu = np.zeros(3)
    for i, q in enumerate(charges):
        if not math.isfinite(q):
            continue
        p = conf.GetAtomPosition(i)
        mu += q * np.array([p.x, p.y, p.z])
    mu_debye = mu * _DEBYE_PER_E_ANG
    return float(np.linalg.norm(mu_debye)), tuple(mu_debye.tolist())


def resolve_global_overlaps(mol, max_iter=60):
    """VdW-aware clash resolver (no frozen atoms).

    Uses the same VdW-radius table and 1-2/1-3 exclusion as the frozen
    variant.  Replaces the old version that used a fixed 0.8 Å threshold.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return mol
    excl = _build_excluded_pairs(mol)
    conf = mol.GetConformer()
    syms = [mol.GetAtomWithIdx(i).GetSymbol()
            for i in range(mol.GetNumAtoms())]
    for _ in range(max_iter):
        moved = 0
        for i in range(mol.GetNumAtoms()):
            pi = conf.GetAtomPosition(i)
            for j in range(i + 1, mol.GetNumAtoms()):
                if frozenset((i, j)) in excl:
                    continue
                pj = conf.GetAtomPosition(j)
                dx = pj.x - pi.x
                dy = pj.y - pi.y
                dz = pj.z - pi.z
                d2 = dx*dx + dy*dy + dz*dz
                if d2 < 1e-8:
                    conf.SetAtomPosition(
                        j, Chem.rdGeometry.Point3D(pj.x + 0.1, pj.y, pj.z))
                    moved += 1
                    continue
                d = math.sqrt(d2)
                min_d = _vdw_min_dist(syms[i], syms[j])
                if d < min_d:
                    ux, uy, uz = dx/d, dy/d, dz/d
                    push = 0.5 * (min_d - d)
                    conf.SetAtomPosition(
                        i, Chem.rdGeometry.Point3D(
                            pi.x - push*ux, pi.y - push*uy,
                            pi.z - push*uz))
                    conf.SetAtomPosition(
                        j, Chem.rdGeometry.Point3D(
                            pj.x + push*ux, pj.y + push*uy,
                            pj.z + push*uz))
                    moved += 1
        if moved == 0:
            break
    return mol


# keep your NH2 fixer (as in your file) — but here's a lightweight no-op fallback:
def fix_intrafragment_nh2_overlaps(mol, **kwargs):
    return mol


# -------------------- Output --------------------

def export_dipoles_and_maybe_prune(args):
    """Write dipoles.csv, print top-N summary, and optionally prune XYZ files.

    min_dipole_D:  applied first, independently of top_n. Structures with
                   |mu0| below this threshold are deleted and excluded from
                   dipoles.csv / ranking.txt entirely.
    top_n > 0:  always prune — keep only the top-N (of the surviving,
                threshold-passing) structures by |mu0|, regardless of
                save_only_top. This is the intuitive behaviour: top_n: 10
                means "keep only the 10 highest-dipole structures".
    top_n == 0: keep all (threshold-passing) structures; still write
                dipoles.csv and ranking.txt.
    """
    if not DIP_ROWS:
        return
    out_csv = os.path.join(args.outdir, "dipoles.csv")
    rows_all = sorted(DIP_ROWS, key=lambda r: float(r[1]), reverse=True)

    min_dip = getattr(args, "min_dipole_D", None)
    if min_dip is not None:
        keep_rows, below_rows = [], []
        for row in rows_all:
            (below_rows if float(row[1]) < min_dip else keep_rows).append(row)
        rows_all = keep_rows
        removed = 0
        for p, *_ in below_rows:
            try:
                os.remove(p)
                removed += 1
            except Exception:
                pass
        if removed:
            print(f"[dipole] removed {removed} structures with |mu| < {min_dip} D")

    with open(out_csv, "w") as f:
        f.write("rank,path,mu_D,mu_x_D,mu_y_D,mu_z_D\n")
        for rank, row in enumerate(rows_all, 1):
            f.write(",".join([str(rank), str(row[0]),
                              f"{row[1]:.6f}", f"{row[2]:.6f}",
                              f"{row[3]:.6f}", f"{row[4]:.6f}"]) + "\n")
    print(f"[dipole] wrote {len(rows_all)} entries to: {out_csv}")

    top_n = int(getattr(args, "top_n", 0) or 0)
    n = min(top_n, len(rows_all)) if top_n > 0 else len(rows_all)
    display_n = min(n, 10)
    print(f"[dipole] top-{display_n} (mu_D):")
    for i in range(display_n):
        p, mu, mx, my, mz = rows_all[i]
        print(f"  {p}  mu={mu:.4f}  ({mx:.4f},{my:.4f},{mz:.4f})")

    # Prune XYZ files: if top_n > 0, delete all but the top-N structures
    prune = (top_n > 0 and args.save_only_top) or             (top_n > 0 and len(rows_all) > top_n)
    if prune and top_n > 0:
        keep = {rows_all[i][0] for i in range(n)}
        removed = 0
        for p, *_ in rows_all[n:]:
            try:
                os.remove(p)
                removed += 1
            except Exception:
                pass
        if removed:
            print(f"[dipole] pruned {removed} low-dipole structures (kept top-{n})")

    ranking = os.path.join(args.outdir, "ranking.txt")
    with open(ranking, "w") as f:
        for i in range(n):
            p, mu, mx, my, mz = rows_all[i]
            f.write(f"{i+1:4d}  mu_D={mu:.6f}  {p}\n")
    print(f"[OK] Top-{n} ranking written to: {ranking}")


# -------------------- Main --------------------

def main():
    import argparse, time
    ap = argparse.ArgumentParser(
        description="Enumerate substituted structures and rank by dipole moment (RDKit).")
    ap.add_argument("input",
        help="Input structure (SDF/MOL/MOL2 recommended; XYZ supported with caching).")
    ap.add_argument("--outdir", default="out",
        help="Output directory (default: out)")
    ap.add_argument("--basename", default=None,
        help="Optional basename for output files")
    ap.add_argument("--species", nargs="+", required=True,
        help="Substituents, e.g. --species F NH2")
    ap.add_argument("--k-range", nargs=2, type=int,
        metavar=("KMIN", "KMAX"), default=[1, 1],
        help="Substitution count range, inclusive (default: 1 1)")
    ap.add_argument("--top-n", type=int, default=10,
        help="Top-N structures to report/keep when using --save-only-top")
    ap.add_argument("--save-only-top", action="store_true",
        help="Only keep XYZ files for the top-N by |mu| (uses --top-n).")
    ap.add_argument("--preserve-planarity", action="store_true",
        help="Preserve the parent backbone geometry exactly and relax only substituents.")
    ap.add_argument("--planarity-mode",
        choices=["core_only", "strict"], default="core_only",
        help="Backbone preservation mode. strict currently aliases core_only.")
    ap.add_argument("--outver", type=int, default=1, choices=[1,2],
        help="Output verbosity: 1=compact, 2=detailed (default: 1).")
    ap.add_argument("--max-structures", type=int, default=None,
        help="Hard cap on total generated structures (safety limit).")
    ap.add_argument("--min-dipole-D", type=float, default=None,
        help="Discard structures with |mu| below this value (Debye).")
    ap.add_argument("--sites", nargs="+", default=None,
        help="Restrict substitution to specific 1-based site indices "
             "(as ordered by site detection), e.g. --sites 3 7 11. "
             "Default: all detected aromatic C-H sites.")
    ap.add_argument("--symmetry-filter", action="store_true",
        help="Discard structures whose final 3D geometry has an inversion "
             "center (point groups Ci, C2h, S2n, D_nd, D_nh, ...): such "
             "structures have a vanishing first hyperpolarizability by "
             "symmetry and are not useful SHG screening candidates.")
    ap.add_argument("--symmetry-tol", type=float, default=0.2,
        help="Tolerance (Angstrom) for the inversion-center test used by "
             "--symmetry-filter (default: 0.2).")
    ap.add_argument("--n-jobs", type=int, default=None,
        help="Parallel workers for embedding (default: all CPU cores).")
    ap.add_argument("--mm-max-iters", type=int, default=400,
        help="Maximum MM iterations for substituent-only relaxation with the scaffold frozen.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    global _VERBOSE
    _VERBOSE = getattr(args, "outver", 1)
    verb = _VERBOSE
    base = load_mol(args.input)

    ref_pose = make_reference_pose(base, preserve_planarity=args.preserve_planarity)
    ref_heavy = heavy_idx(ref_pose)
    base_noH  = Chem.RemoveHs(base, sanitize=False)

    sites = find_aromatic_CH_sites(base)
    if not sites:
        sys.exit("No aromatic C–H sites found.")

    if getattr(args, "sites", None):
        n_detected = len(sites)
        try:
            requested = [int(s) for s in args.sites]
        except ValueError:
            sys.exit(f"--sites must be 1-based integer indices, got: {args.sites}")
        bad = [s for s in requested if s < 1 or s > n_detected]
        if bad:
            sys.exit(f"--sites index out of range (1..{n_detected} detected): {bad}")
        sites = [sites[s - 1] for s in requested]
        if verb >= 1:
            print(f"[sites] restricted to {len(sites)}/{n_detected} detected sites: {requested}")

    stem = args.basename or os.path.splitext(os.path.basename(args.input))[0]
    uniques = {}  # key -> (mol, k, sites, labels)
    total_tried = 0

    verb = getattr(args, "outver", 1)
    if verb >= 2:
        print(f"[sites] detected {len(sites)} candidate substitution sites")
    sys.stdout.flush()

    # -------- Enumeration --------
    # Note: For large k-ranges or many substituents this loop can take 10-60s
    # because each combination requires an RDKit graph edit (attach_fragment_graph)
    # and a canonical-SMILES key computation.  This is unavoidable but parallelism
    # is applied at the subsequent embedding stage (ProcessPoolExecutor).
    # Tip: use --k-range 1 2 instead of 1 12 and --max-structures to cap output.
    _report_every = 5000
    _t0_enum = time.time()
    for k in range(args.k_range[0], args.k_range[1] + 1):
        n_site_combos  = sum(1 for _ in itertools.combinations(sites, k))
        n_label_combos = sum(1 for _ in itertools.combinations_with_replacement(sorted(args.species), k))
        if verb >= 2:
            print(f"[enum] k={k}  ({n_site_combos} site combos × {n_label_combos} label combos = {n_site_combos*n_label_combos} to try)")
            sys.stdout.flush()

        for site_combo in itertools.combinations(sites, k):
            for labels in itertools.combinations_with_replacement(
                    sorted(args.species), k):
                total_tried += 1
                if total_tried % _report_every == 0:
                    elapsed = time.time() - _t0_enum
                    rate = total_tried / elapsed if elapsed > 0 else 0
                    print(f"  [enum] {total_tried} tried, {len(uniques)} unique  ({rate:.0f}/s)", end="\r")
                    sys.stdout.flush()
                # Early cap: stop once we have enough unique structures
                if getattr(args, "max_structures", None) and len(uniques) >= args.max_structures * 3:
                    break
                try:
                    m = Chem.Mol(base)
                    for s, lab in sorted(zip(site_combo, labels),
                                         key=lambda x: x[0], reverse=True):
                        m = attach_fragment_graph(m, s, lab)

                    key = mol_key_fast(m)
                    if key not in uniques:
                        uniques[key] = (Chem.Mol(m), k, site_combo, labels)

                except Exception:
                    continue
            else:
                continue
            break   # break outer loop when max_structures cap hit

    elapsed_enum = time.time() - _t0_enum
    if verb >= 2:
        print(f"[enum] tried={total_tried}  unique={len(uniques)}  ({elapsed_enum:.1f}s) -> embedding")
        sys.stdout.flush()

    # -------- Build/Embed stage (parallel) --------
    import pickle
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import os as _os

    n_jobs = getattr(args, "n_jobs", None) or _os.cpu_count() or 1
    iterable = list(uniques.values())
    if verb >= 1:
        print(f"[build] embedding {len(iterable)} structures on {n_jobs} workers ...")
        sys.stdout.flush()

    # Pickle shared objects once (sent to each worker)
    ref_pose_pkl = pickle.dumps(ref_pose)
    base_noH_pkl = pickle.dumps(base_noH)

    tasks = [
        (pickle.dumps(m), k, site_combo, labels,
         stem, args.outdir,
         ref_pose_pkl, base_noH_pkl, ref_heavy,
         args.preserve_planarity, args.mm_max_iters,
         args.symmetry_filter, args.symmetry_tol)
        for (m, k, site_combo, labels) in iterable
    ]

    kept = 0
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futs = {pool.submit(_embed_worker, t): i for i, t in enumerate(tasks)}
        pbar = tqdm(as_completed(futs), total=len(futs),
                    desc="[build]", unit="struct", ncols=100)
        for fut in pbar:
            res = fut.result()
            if res is None:
                continue
            DIP_ROWS.append((str(res["path"]), res["mu_mag"],
                             res["mu_x"], res["mu_y"], res["mu_z"]))
            write_xyz(res["mol"], res["path"])
            kept += 1

    print(f"[summary] tried={total_tried}  unique={len(uniques)}  kept={kept}  -> {args.outdir}")
    export_dipoles_and_maybe_prune(args)




def _place_backbone_h_atoms(mol, ref_pose, backbone_in_product, ref_heavy):
    """Place backbone H atoms at their reference positions, correctly mapped.

    After pinning backbone heavy atoms via _copy_atom_coords, the backbone H atoms
    (those still bonded to backbone C/N atoms that were NOT substituted) have
    ETKDGv3 positions which may be incorrect.  This function places them correctly
    by computing the outward direction from each backbone atom and placing each
    H at the standard X-H bond length in that direction.

    Unlike the failed 'find closest ref-H' approach, this is purely geometric:
    for each backbone heavy atom, find its H neighbor(s) in the product mol
    and place them at X-H_ideal distance along the outward radial direction.
    """
    if mol.GetNumConformers() == 0:
        return
    conf = mol.GetConformer()
    backbone_set = set(backbone_in_product)
    com = np.mean([_arr(conf.GetAtomPosition(pi)) for pi in backbone_in_product], axis=0)

    XH_LEN = {'C': 1.09, 'N': 1.01, 'O': 0.97}

    for bi in backbone_in_product:
        xsym = mol.GetAtomWithIdx(bi).GetSymbol()
        h_nbrs = [nb.GetIdx() for nb in mol.GetAtomWithIdx(bi).GetNeighbors()
                  if nb.GetAtomicNum() == 1]
        if not h_nbrs:
            continue

        pa = _arr(conf.GetAtomPosition(bi))
        # Outward direction: away from centroid of backbone neighbors
        bb_nbr_pos = [_arr(conf.GetAtomPosition(nb.GetIdx()))
                      for nb in mol.GetAtomWithIdx(bi).GetNeighbors()
                      if nb.GetIdx() in backbone_set]
        if bb_nbr_pos:
            centroid = np.mean(bb_nbr_pos, axis=0)
            outward = pa - centroid
        else:
            outward = pa - com
        norm = np.linalg.norm(outward)
        if norm < 1e-9:
            outward = np.array([1.0, 0.0, 0.0])
        else:
            outward /= norm

        bl = XH_LEN.get(xsym, 1.09)
        perp = np.array([-outward[1], outward[0], 0.0])
        perp_n = np.linalg.norm(perp)
        if perp_n > 1e-9:
            perp /= perp_n
        else:
            perp = np.array([0.0, 1.0, 0.0])

        if len(h_nbrs) == 1:
            pos = pa + outward * bl
            conf.SetAtomPosition(h_nbrs[0], Chem.rdGeometry.Point3D(*pos))
        elif len(h_nbrs) == 2:
            # Two H atoms (NH2-like): place at ±30° from outward
            import math as _m
            a = _m.radians(30)
            for k, hi in enumerate(h_nbrs):
                sign = 1.0 if k == 0 else -1.0
                d = outward * _m.cos(a) + perp * (sign * _m.sin(a))
                d /= max(np.linalg.norm(d), 1e-9)
                conf.SetAtomPosition(hi, Chem.rdGeometry.Point3D(*(pa + d * bl)))


def _arr(p):
    return np.array([p.x, p.y, p.z])


def _repair_bond_lengths(mol, backbone_set, max_bond_tol=2.5):
    """Walk all bonds and re-place any non-frozen atom that is too far from
    its bonded neighbor.  Repeats until no more repairs are needed.

    This catches residual floating atoms that _init_substituent_positions
    placed correctly but MM or other operations scrambled.
    Called after MM and geometry-fix passes.
    """
    if mol.GetNumConformers() == 0:
        return mol
    conf = mol.GetConformer()
    IDEAL = {
        frozenset(['C','C']): 1.47, frozenset(['C','N']): 1.47,
        frozenset(['C','O']): 1.35, frozenset(['C','F']): 1.35,
        frozenset(['N','H']): 1.01, frozenset(['O','H']): 0.97,
        frozenset(['C','H']): 1.09,
    }

    def _pos(i): p = conf.GetAtomPosition(i); return np.array([p.x,p.y,p.z])
    def _set(i,v): conf.SetAtomPosition(i, Chem.rdGeometry.Point3D(float(v[0]),float(v[1]),float(v[2])))
    def _sym(i): return mol.GetAtomWithIdx(i).GetSymbol()

    for _ in range(6):  # up to 6 repair passes
        fixed = 0
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            d = np.linalg.norm(_pos(j) - _pos(i))
            if d < 0.01: continue
            key = frozenset([_sym(i), _sym(j)])
            ideal = IDEAL.get(key, 1.47)
            too_long = d > min(ideal * max_bond_tol, 2.0)
            # Only fix too-short bonds when one end is a backbone atom
            # (avoids scrambling intra-fragment geometry like COOH O-O positions)
            too_short = d < ideal * 0.6 and (i in backbone_set or j in backbone_set)
            if not too_long and not too_short:
                continue
            # Move the non-frozen atom (prefer moving H, then fragment atoms)
            i_frozen, j_frozen = i in backbone_set, j in backbone_set
            si, sj = mol.GetAtomWithIdx(i).GetSymbol(), mol.GetAtomWithIdx(j).GetSymbol()
            if i_frozen and not j_frozen:
                pivot, mover = i, j
            elif j_frozen and not i_frozen:
                pivot, mover = j, i
            elif not i_frozen and not j_frozen:
                # Both free: move lighter atom (H first, then by atomic number)
                ai, aj = mol.GetAtomWithIdx(i).GetAtomicNum(), mol.GetAtomWithIdx(j).GetAtomicNum()
                pivot, mover = (i, j) if ai <= aj else (j, i)
            else:
                continue  # both frozen, skip
            pivot_pos = _pos(pivot)
            mover_pos = _pos(mover)
            direc = mover_pos - pivot_pos
            n = np.linalg.norm(direc)
            if n < 1e-9:
                direc = np.array([1., 0., 0.])
            else:
                direc /= n
            _set(mover, pivot_pos + direc * ideal)
            fixed += 1
        if fixed == 0:
            break
    return mol

# ──────────────────────────────────────────────────────────────────────
# Parallel embed worker (called by ProcessPoolExecutor in main)
# ──────────────────────────────────────────────────────────────────────
def _embed_worker(args_tuple):
    """Process one (mol, k, site_combo, labels) item. Returns result dict or None."""
    import os
    (m_pkl, k, site_combo, labels, stem, outdir,
     ref_pose_pkl, base_noH_pkl, ref_heavy,
     preserve_planarity, mm_max_iters,
     symmetry_filter, symmetry_tol) = args_tuple

    try:
        from rdkit.Chem import RWMol
        import pickle
        m         = pickle.loads(m_pkl)
        ref_pose  = pickle.loads(ref_pose_pkl)
        base_noH  = pickle.loads(base_noH_pkl)

        try:
            Chem.SanitizeMol(
                m, sanitizeOps=(Chem.SanitizeFlags.SANITIZE_ALL
                                ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE))
        except Exception:
            return None

        # ── Step 1: Scaffold match BEFORE embedding (2D mol, no conformer) ────
        # This works for all molecules including metal-containing ones like MgPc
        # because it operates on 2D topology before 3D positions scramble things.
        prod_noH_2d = Chem.RemoveHs(m, sanitize=False)
        hit = _get_scaffold_match(prod_noH_2d, base_noH)
        if hit and len(hit) == len(ref_heavy):
            backbone_in_product_noh = list(hit)
            # Map noH indices → full-mol (with Hs) indices
            noH_to_full = {}
            noH_idx = 0
            for fi in range(m.GetNumAtoms()):
                if m.GetAtomWithIdx(fi).GetAtomicNum() > 1:
                    noH_to_full[noH_idx] = fi
                    noH_idx += 1
            backbone_in_product = [noH_to_full.get(i, i)
                                    for i in backbone_in_product_noh]
        else:
            backbone_in_product = []

        # ── Step 2: Fix implicit Hs on backbone before embedding ─────────────
        # Prevents AddHs() inside embed_xyz from adding duplicate H atoms on
        # backbone C atoms that already carry explicit H from the input XYZ.
        if backbone_in_product:
            m = _fix_backbone_implicit_hs(m, backbone_in_product)

        # ── Step 3: Embed (ETKDGv3 gives arbitrary 3D positions) ─────────────
        m3 = embed_xyz(m, coordMap=None)  # backbone will be pinned below

        # ── Step 4: Pin backbone heavy atoms by directly copying from ref_pose ─
        if backbone_in_product:
            _copy_atom_coords(ref_pose, m3, ref_heavy, backbone_in_product)

        if preserve_planarity and backbone_in_product:
            frozen_set = set(backbone_in_product)
            _copy_atom_coords(ref_pose, m3, ref_heavy, backbone_in_product)
            # Place backbone H atoms at correct outward positions before init
            _place_backbone_h_atoms(m3, ref_pose, backbone_in_product, ref_heavy)
            _init_substituent_positions(m3, frozen_set)
            _project_substituents_to_plane(m3, frozen_set)
            # Save pre-MM fragment positions — crowded k≥4 structures cause
            # UFF to diverge, catapulting atoms 10-20 Å from the molecule.
            _pre_mm = {}
            _conf_pre = m3.GetConformer()
            for _i in range(m3.GetNumAtoms()):
                if _i not in frozen_set:
                    _p = _conf_pre.GetAtomPosition(_i)
                    _pre_mm[_i] = (_p.x, _p.y, _p.z)

            m3 = _optimize_with_frozen_atoms(m3, backbone_in_product, maxIters=mm_max_iters)

            # Rescue atoms that MM launched to unphysical positions (> 5 Å displacement)
            _conf_post = m3.GetConformer()
            for _i, (_x0, _y0, _z0) in _pre_mm.items():
                _p = _conf_post.GetAtomPosition(_i)
                if ((_p.x-_x0)**2+(_p.y-_y0)**2+(_p.z-_z0)**2)**0.5 > 5.0:
                    _conf_post.SetAtomPosition(_i,
                        Chem.rdGeometry.Point3D(_x0, _y0, _z0))

            _copy_atom_coords(ref_pose, m3, ref_heavy, backbone_in_product)
            m3 = _resolve_global_overlaps_frozen(m3, frozen_atom_indices=backbone_in_product)
            _copy_atom_coords(ref_pose, m3, ref_heavy, backbone_in_product)
            # Re-place backbone H atoms after MM (MM can push them into backbone C)
            _place_backbone_h_atoms(m3, ref_pose, backbone_in_product, ref_heavy)
        else:
            m3 = resolve_global_overlaps(m3)

        m3 = _repair_bond_lengths(m3, frozen_set)  # rescue any MM-exploded atoms
        m3 = fix_cooh_internal(m3)     # repair COOH geometry after plane-snap + MM
        m3 = _repair_bond_lengths(m3, frozen_set)  # second pass after COOH repair
        m3 = fix_nh2_geometry(m3)        # repair NH2 coincident H atoms
        m3 = fix_intrafragment_nh2_overlaps(m3)
        m3 = fix_xh_bond_lengths(m3)
        m3 = fix_short_bonds(m3)

        if symmetry_filter:
            _conf = m3.GetConformer()
            _coords = np.array([[_conf.GetAtomPosition(i).x,
                                  _conf.GetAtomPosition(i).y,
                                  _conf.GetAtomPosition(i).z]
                                 for i in range(m3.GetNumAtoms())])
            _elems = np.array([a.GetSymbol() for a in m3.GetAtoms()])
            if has_inversion_center(_coords, _elems, tol=symmetry_tol):
                # Centrosymmetric geometry: the first hyperpolarizability
                # vanishes identically by symmetry (Ci, C2h, S2n, D_nd, D_nh,
                # ...), so this candidate is not a useful SHG screening
                # target and is discarded rather than embedded/kept.
                return None

        fn = (f"{stem}_k{k}_sites-{'-'.join(map(str, site_combo))}"
              f"_labels-{'-'.join(labels)}.xyz")
        full_path = os.path.join(outdir, fn)
        charges = get_partial_charges(m3)
        mu_mag, (mu_x, mu_y, mu_z) = compute_dipole_from_charges(m3, charges)
        return dict(path=full_path, mol=m3, mu_mag=mu_mag,
                    mu_x=mu_x, mu_y=mu_y, mu_z=mu_z)
    except Exception:
        return None

if __name__ == "__main__":
    main()
