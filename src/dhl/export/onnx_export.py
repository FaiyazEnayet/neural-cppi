"""Export neural-cppi policy modules to ONNX and compact JSON manifests.

Supports the repository's live feedforward policy families:
- ``CPPIPolicy``: Linear/Tanh MLP with scaled sigmoid head in ``[0, cap]``
- ``BudgetFractionNet``: Linear/Tanh MLP with clipped sigmoid head (direct or residual)
- ``MultiAssetPolicy``: Linear/Tanh MLP with softmax head over ``n_assets + 1``
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from dhl.experiments.cppi_learned import CPPIPolicy
from dhl.experiments.cppi_multi import MultiAssetPolicy
from dhl.policies.budget_allocator import BudgetFractionNet

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_OPSET_VERSION = 17


@dataclass(frozen=True)
class ExportArtifact:
    """Paths and integrity metadata for an exported policy bundle."""

    policy_name: str
    policy_kind: str
    input_dim: int
    output_dim: int
    onnx_path: Path
    manifest_path: Path
    manifest_sha256: str
    opset_version: int


class _FlatMLPAdapter(nn.Module):
    """Wrap a policy network so ONNX sees a single ``(batch, input_dim)`` input."""

    def __init__(self, policy: nn.Module, policy_kind: str) -> None:
        super().__init__()
        self.policy = policy
        self.policy_kind = policy_kind
        self.net = policy.net
        if policy_kind == "cppi_policy":
            self.cap = float(policy.cap)
            self.logit_clip = None
            self.residual = False
        elif policy_kind == "budget_fraction_net":
            self.cap = 1.0
            self.logit_clip = float(policy.logit_clip)
            self.residual = policy.form == "residual"
        elif policy_kind == "multi_asset_policy":
            self.cap = 1.0
            self.logit_clip = None
            self.residual = False
        else:
            raise ValueError(f"unsupported policy_kind: {policy_kind!r}")

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        logits = self.net(state)
        if self.policy_kind == "cppi_policy":
            return self.cap * torch.sigmoid(logits)
        if self.policy_kind == "budget_fraction_net":
            clipped = torch.clamp(logits, min=-self.logit_clip, max=self.logit_clip)
            sig = torch.sigmoid(clipped)
            return (1.0 - sig) if self.residual else sig
        return torch.softmax(logits, dim=1)


def _infer_policy_spec(policy: nn.Module) -> dict[str, Any]:
    """Extract architecture, I/O signatures, and head config from a policy."""
    if isinstance(policy, CPPIPolicy):
        feature_names = ("tau_frac", "cushion_ratio", *policy.feature_names)
        return {
            "policy_kind": "cppi_policy",
            "policy_name": policy.__class__.__name__,
            "input_names": list(feature_names),
            "output_names": ["risky_weight"],
            "input_dim": len(feature_names),
            "output_dim": 1,
            "head": {
                "type": "scaled_sigmoid",
                "cap": float(policy.cap),
            },
        }
    if isinstance(policy, BudgetFractionNet):
        feature_names = ("tau_frac", "cushion_ratio", *policy.feature_names)
        head_type = (
            "residual_clipped_sigmoid"
            if policy.form == "residual"
            else "clipped_sigmoid"
        )
        return {
            "policy_kind": "budget_fraction_net",
            "policy_name": policy.__class__.__name__,
            "input_names": list(feature_names),
            "output_names": ["budget_fraction"],
            "input_dim": len(feature_names),
            "output_dim": 1,
            "head": {
                "type": head_type,
                "logit_clip": float(policy.logit_clip),
            },
        }
    if isinstance(policy, MultiAssetPolicy):
        n = int(policy.n_assets)
        input_names = (
            ["tau_frac", "cushion_ratio"]
            + [f"vol_{i}" for i in range(n)]
            + [f"trail_{i}" for i in range(n)]
        )
        output_names = [f"weight_{i}" for i in range(n)] + ["weight_cash"]
        return {
            "policy_kind": "multi_asset_policy",
            "policy_name": policy.__class__.__name__,
            "input_names": input_names,
            "output_names": output_names,
            "input_dim": 2 + 2 * n,
            "output_dim": n + 1,
            "head": {
                "type": "softmax",
            },
        }
    raise TypeError(
        "Unsupported policy type "
        f"{type(policy).__name__}; expected CPPIPolicy, BudgetFractionNet, "
        "or MultiAssetPolicy."
    )


def wrap_policy_for_export(policy: nn.Module) -> tuple[nn.Module, dict[str, Any]]:
    """Return an eval-mode flat-tensor wrapper and its metadata specification."""
    spec = _infer_policy_spec(policy)
    policy.eval()
    wrapper = _FlatMLPAdapter(policy, spec["policy_kind"])
    wrapper.eval()
    return wrapper, spec


def _extract_layers(sequential: nn.Sequential) -> list[dict[str, Any]]:
    """Serialize an ``nn.Sequential`` MLP of Linear and Tanh layers."""
    layers: list[dict[str, Any]] = []
    modules = list(sequential.children())
    idx = 0
    while idx < len(modules):
        mod = modules[idx]
        if not isinstance(mod, nn.Linear):
            raise ValueError(
                f"Expected nn.Linear at index {idx}, got {type(mod).__name__}"
            )
        activation = "identity"
        if idx + 1 < len(modules):
            next_mod = modules[idx + 1]
            if isinstance(next_mod, nn.Tanh):
                activation = "tanh"
                idx += 1
            elif isinstance(next_mod, nn.Linear):
                activation = "identity"
            else:
                raise ValueError(
                    f"Unsupported activation module {type(next_mod).__name__} "
                    f"at index {idx + 1}"
                )
        weight = mod.weight.detach().to(dtype=torch.float32).cpu().tolist()
        bias = (
            mod.bias.detach().to(dtype=torch.float32).cpu().tolist()
            if mod.bias is not None
            else [0.0] * mod.out_features
        )
        layers.append(
            {
                "type": "linear",
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "activation": activation,
                "weight": weight,
                "bias": bias,
            }
        )
        idx += 1
    if not layers:
        raise ValueError("Policy network has no layers to export")
    return layers


def extract_weights_manifest(policy: nn.Module) -> dict[str, Any]:
    """Build a JSON-serializable weights manifest matching the C++ runner schema."""
    _, spec = wrap_policy_for_export(policy)
    layers = _extract_layers(policy.net)
    if layers[0]["in_features"] != spec["input_dim"]:
        raise ValueError(
            f"Input dim mismatch: first layer expects {layers[0]['in_features']}, "
            f"spec says {spec['input_dim']}"
        )
    if layers[-1]["out_features"] != spec["output_dim"]:
        raise ValueError(
            f"Output dim mismatch: final layer outputs {layers[-1]['out_features']}, "
            f"spec says {spec['output_dim']}"
        )
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "policy_name": spec["policy_name"],
        "policy_kind": spec["policy_kind"],
        "input_dim": spec["input_dim"],
        "output_dim": spec["output_dim"],
        "input_names": spec["input_names"],
        "output_names": spec["output_names"],
        "head": spec["head"],
        "layers": layers,
    }


def _canonical_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_policy_onnx(
    policy: nn.Module,
    onnx_path: str | Path,
    opset_version: int = DEFAULT_OPSET_VERSION,
    validate: bool = True,
) -> Path:
    """Export a policy module to ONNX with explicit ``state``/``action`` signatures."""
    target = Path(onnx_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    wrapper, spec = wrap_policy_for_export(policy)
    dummy_input = torch.zeros(1, spec["input_dim"], dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "input_names": ["state"],
        "output_names": ["action"],
        "dynamic_axes": {
            "state": {0: "batch"},
            "action": {0: "batch"},
        },
        "opset_version": opset_version,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(wrapper, (dummy_input,), str(target), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_input,), str(target), **export_kwargs)

    if validate:
        import onnx

        model = onnx.load(str(target))
        onnx.checker.check_model(model)
    return target


def export_policy_bundle(
    policy: nn.Module,
    output_dir: str | Path,
    stem: str | None = None,
    opset_version: int = DEFAULT_OPSET_VERSION,
    validate: bool = True,
) -> ExportArtifact:
    """Export both ONNX model and zero-dependency JSON weights manifest."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = extract_weights_manifest(policy)
    base_name = stem or manifest["policy_kind"]

    onnx_path = out_dir / f"{base_name}.onnx"
    manifest_path = out_dir / f"{base_name}.weights.json"

    export_policy_onnx(
        policy,
        onnx_path,
        opset_version=opset_version,
        validate=validate,
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return ExportArtifact(
        policy_name=manifest["policy_name"],
        policy_kind=manifest["policy_kind"],
        input_dim=int(manifest["input_dim"]),
        output_dim=int(manifest["output_dim"]),
        onnx_path=onnx_path,
        manifest_path=manifest_path,
        manifest_sha256=_canonical_sha256(manifest_path),
        opset_version=opset_version,
    )


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and lightly validate an exported JSON weights manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema_version: {data.get('schema_version')!r}"
        )
    for key in ("policy_kind", "input_dim", "output_dim", "head", "layers"):
        if key not in data:
            raise ValueError(f"Manifest missing required key: {key!r}")
    return data
