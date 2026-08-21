"""chi2 — SHG χ⁽²⁾ model for hybrid substrate + molecule systems."""

from .chi2_model import run, CHI2_YAML_SECTION
from .descriptors import (load_gaussian_csv, load_octopus_csv,
                           load_tddft_csv, merge_descriptors,
                           from_config as descriptors_from_config,
                           describe_descriptors)
from .substrate import (MonolayerChi2, BilayerChi2, MultilayerChi2,
                        ExternalSubstrateData, SubstrateFromDFT, get_substrate,
                        from_config as substrate_from_config)
from .tensor import (chi2_effective, compute_all, shg_amplitude,
                     shg_intensity, enhancement, compute_channels,
                     azimuthal_scan, beta_sos_casida, compare_sos_vs_twolevel)
from .shg_pattern import (plot_polar, plot_violins, plot_twist_scan, plot_all)

__all__ = [
    "run", "CHI2_YAML_SECTION",
    "load_gaussian_csv", "load_octopus_csv", "load_tddft_csv",
    "merge_descriptors", "descriptors_from_config", "describe_descriptors",
    "MonolayerChi2", "BilayerChi2", "MultilayerChi2",
    "ExternalSubstrateData", "SubstrateFromDFT",
    "get_substrate", "substrate_from_config",
    "chi2_effective", "compute_all", "shg_amplitude", "shg_intensity",
    "enhancement", "compute_channels", "azimuthal_scan",
    "beta_sos_casida", "compare_sos_vs_twolevel",
    "plot_polar", "plot_violins", "plot_twist_scan", "plot_all",
]
