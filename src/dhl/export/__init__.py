"""ONNX export, golden stress-path fixtures, and C++ parity verification."""

from dhl.export.fixtures import (
    build_multi_asset_stress_fixtures,
    build_scalar_stress_fixtures,
    load_fixtures_json,
    write_fixtures_csv,
    write_fixtures_json,
)
from dhl.export.onnx_export import (
    ExportArtifact,
    extract_weights_manifest,
    export_policy_bundle,
    export_policy_onnx,
    load_manifest,
    wrap_policy_for_export,
)
from dhl.export.parity import (
    ParityReport,
    build_cpp_runner,
    run_cpp_parity,
)

__all__ = [
    "ExportArtifact",
    "ParityReport",
    "build_cpp_runner",
    "build_multi_asset_stress_fixtures",
    "build_scalar_stress_fixtures",
    "export_policy_bundle",
    "export_policy_onnx",
    "extract_weights_manifest",
    "load_fixtures_json",
    "load_manifest",
    "run_cpp_parity",
    "wrap_policy_for_export",
    "write_fixtures_csv",
    "write_fixtures_json",
]
