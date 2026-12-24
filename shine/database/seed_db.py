"""shine.database.seed_db
==============================
Minimal seed database for WP1 (A8|Cocchi) screening results.

Stores per-molecule/per-configuration computed descriptors and chi2 results
as line-delimited JSON (ndjson), one record per line.  Simple, human-readable,
directly loadable into pandas or ML tools.

Schema (one JSON object per entry):
  - molecule:   str  (filename or SMILES)
  - config:     str  (tilt angle, substituents, substrate)
  - descriptors: dict  (all entries of Table 1 in the manual)
  - beta_mol:   list[27]  (flattened (3,3,3) real β tensor, (e·Å)³/eV²)
  - chi2_eff:   dict  {channel: float} e.g. {'pp': 1.2, 'sp': 0.8, ...}
  - eta:        dict  {channel: float}  SHG enhancement factors
  - substrate:  str   (preset name or 'external_data')
  - omega_eV:   float
  - timestamp:  str   (ISO 8601)

Usage::

    from shine.database.seed_db import SeedDatabase

    db = SeedDatabase("screening.ndjson")
    db.add(molecule="perylene-F.xyz",
           config={"theta": 30, "substituents": ["F"]},
           descriptors=row.to_dict(),
           beta_mol=beta_mol_array,
           chi2_channels={"pp": 1.3, "sp": 0.9},
           eta_channels={"pp": 2.1, "sp": 1.1},
           substrate="MoS2", omega_eV=0.0)
    db.save()

    # Load back
    import pandas as pd
    df = db.to_dataframe()
    print(df[["molecule", "theta", "beta_xxx", "eta_pp"]])
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class SeedDatabase:
    """Simple JSON-lines seed database for WP1 screening results.

    Parameters
    ----------
    path : str or Path
        File path for the ndjson database.  Created on first save if absent.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._records: List[Dict] = []
        if self.path.exists():
            self._load()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def add(
        self,
        molecule:      str,
        config:        Dict[str, Any],
        descriptors:   Dict[str, Any],
        beta_mol:      Optional["np.ndarray"] = None,
        chi2_channels: Optional[Dict[str, float]] = None,
        eta_channels:  Optional[Dict[str, float]] = None,
        substrate:     str = "",
        omega_eV:      float = 0.0,
    ) -> None:
        """Add one entry to the in-memory database.

        Parameters
        ----------
        molecule      : identifying string (filename, SMILES, or label)
        config        : dict of configuration metadata (theta, substituents, …)
        descriptors   : dict of physical descriptors (𝒟 from Table 1 in manual)
        beta_mol      : (3,3,3) real β tensor in the molecular frame, or None
        chi2_channels : dict mapping SHG channel name → intensity (relative)
        eta_channels  : dict mapping SHG channel name → enhancement factor η
        substrate     : substrate name ('MoS2', 'WSe2', 'hBN', or 'external_data')
        omega_eV      : fundamental photon energy in eV (0 = static)
        """
        record: Dict[str, Any] = {
            "molecule":    molecule,
            "substrate":   substrate,
            "omega_eV":    float(omega_eV),
            "config":      _json_safe(config),
            "descriptors": _json_safe(descriptors),
            "timestamp":   datetime.now(timezone.utc).isoformat(),
        }
        if beta_mol is not None:
            full = np.asarray(beta_mol)
            if np.iscomplexobj(full) and np.any(np.imag(full)):
                record["beta_mol_imag"] = np.imag(full).flatten().tolist()
            arr = np.real(full).astype(float)
            record["beta_mol"] = arr.flatten().tolist()   # 27 components (real part)
            # Also store dominant diagonal components for quick ML features
            record["beta_xxx"] = float(arr[0, 0, 0])
            record["beta_yyy"] = float(arr[1, 1, 1])
            record["beta_zzz"] = float(arr[2, 2, 2])
            record["beta_frob"] = float(np.linalg.norm(arr))

        if chi2_channels is not None:
            record["chi2_channels"] = {k: float(v) for k, v in chi2_channels.items()}
        if eta_channels is not None:
            record["eta"] = {k: float(v) for k, v in eta_channels.items()}

        self._records.append(record)

    @staticmethod
    def record_key(rec: Dict[str, Any]) -> tuple:
        cfg = rec.get("config", {}) or {}
        return (rec.get("molecule"), rec.get("substrate"), rec.get("omega_eV"),
                rec.get("run_id", ""),
                json.dumps(_json_safe(cfg), sort_keys=True))

    def upsert(self, *, run_id: str = "", extra: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """Add a record, replacing any record with the same key (v3.6, C8).

        Key: (molecule, substrate, omega_eV, run_id, config).
        """
        self.add(**kwargs)
        rec = self._records.pop()
        rec["run_id"] = str(run_id)
        if extra:
            rec.update(_json_safe(extra))
        key = self.record_key(rec)
        self._records = [r for r in self._records if self.record_key(r) != key]
        self._records.append(rec)

    def save(self) -> Path:
        """Write all records to the ndjson file (overwrites)."""
        with self.path.open("w") as fh:
            for rec in self._records:
                fh.write(json.dumps(rec) + "\n")
        return self.path

    def __len__(self) -> int:
        return len(self._records)

    def __repr__(self) -> str:
        return f"SeedDatabase('{self.path}', {len(self._records)} records)"

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def to_dataframe(self) -> "pd.DataFrame":
        """Return a flat pandas DataFrame (one row per record)."""
        import pandas as pd
        rows = []
        for rec in self._records:
            flat: Dict[str, Any] = {
                "molecule":  rec.get("molecule", ""),
                "substrate": rec.get("substrate", ""),
                "omega_eV":  rec.get("omega_eV", 0.0),
                "timestamp": rec.get("timestamp", ""),
                "run_id":    rec.get("run_id", ""),
            }
            flat.update(rec.get("config", {}))
            flat.update(rec.get("descriptors", {}))
            for k in ["beta_xxx", "beta_yyy", "beta_zzz", "beta_frob"]:
                if k in rec:
                    flat[k] = rec[k]
            for k, v in rec.get("eta", {}).items():
                flat[f"eta_{k}"] = v
            for k, v in rec.get("chi2_channels", {}).items():
                flat[f"chi2_{k}"] = v
            rows.append(flat)
        return pd.DataFrame(rows)

    def filter(self, **kwargs) -> "SeedDatabase":
        """Return a new SeedDatabase with records matching all key=value constraints."""
        filtered = SeedDatabase.__new__(SeedDatabase)
        filtered.path = self.path
        filtered._records = []
        for rec in self._records:
            match = all(
                rec.get(k) == v or
                rec.get("config", {}).get(k) == v or
                rec.get("descriptors", {}).get(k) == v
                for k, v in kwargs.items()
            )
            if match:
                filtered._records.append(rec)
        return filtered

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load(self) -> None:
        with self.path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        self._records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy types and NaN to JSON-serialisable forms."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    return obj
