"""Clean-Room Commercial License & SBOM Gate for RadiologyAI v3.0 (Gate G1+/G5).

Blocks transitive non-commercial licenses (CC-BY-NC, CC-BY-NC-SA, CC-BY-NC-ND,
MSRLA, Academic) from entering commercial SaMD release tracks while allowing
verified permissive licenses (Apache-2.0, MIT, ECL-2.0) and proprietary clean-room weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

PERMISSIVE_COMMERCIAL_LICENSES = frozenset(
    {
        "APACHE-2.0",
        "MIT",
        "BSD-3-CLAUSE",
        "BSD-2-CLAUSE",
        "ECL-2.0",
        "PROPRIETARY-CLEAN-ROOM",
        "COMMERCIAL-LICENSED",
    }
)

CONDITIONAL_LEGAL_AUDIT_LICENSES = frozenset(
    {
        "HAI-DEF-TERMS",
        "MIT-WITH-RESEARCH-DISCLAIMER",
    }
)

BLOCKED_NON_COMMERCIAL_TOKENS = (
    "CC-BY-NC",
    "MSRLA",
    "NON-COMMERCIAL",
    "NONCOMMERCIAL",
    "ACADEMIC",
    "RESEARCH-ONLY",
    "ASU-PATENT-PENDING",
    "UNSPECIFIED",
)

DEFAULT_KNOWN_MODEL_LICENSES: dict[str, str] = {
    "pillar-0": "ECL-2.0",
    "merlin": "MIT",
    "ct-fm": "MIT",
    "totalsegmentator-total": "Apache-2.0",
    "totalsegmentator-extended": "Non-Commercial",
    "nnunet-v2": "Apache-2.0",
    "mri-core": "Apache-2.0",
    "mirai": "MIT",
    "rad-dino": "MIT-WITH-RESEARCH-DISCLAIMER",
    "medsiglip": "HAI-DEF-TERMS",
    "medgemma-2": "HAI-DEF-TERMS",
    "panecho": "CC-BY-NC-SA-4.0",
    "echoprime": "Academic",
    "echofm": "CC-BY-NC-ND",
    "usfm": "CC-BY-NC-4.0",
    "maira-2": "MSRLA",
    "rad-dino-maira-2": "MSRLA",
    "ct-clip": "Non-Commercial",
    "chexagent-2-3b": "CC-BY-NC-4.0",
    "ark-plus": "ASU-PATENT-PENDING",
}


@dataclass(frozen=True)
class ModelAsset:
    name: str
    modality: str
    license_id: str
    track: str = "commercial_samd"
    upstream_parents: Sequence[str] = field(default_factory=tuple)
    notes: str = ""


@dataclass(frozen=True)
class LicenseAuditResult:
    passed: bool
    blocked_assets: list[dict[str, str]]
    legal_review_assets: list[dict[str, str]]
    approved_assets: list[str]


def _normalize_license(lic: str) -> str:
    return lic.strip().upper().replace(" ", "-")


def _is_blocked_license(lic: str) -> bool:
    norm = _normalize_license(lic)
    if norm in PERMISSIVE_COMMERCIAL_LICENSES or norm in CONDITIONAL_LEGAL_AUDIT_LICENSES:
        return False
    return any(tok in norm for tok in BLOCKED_NON_COMMERCIAL_TOKENS)


def audit_clean_room_manifest(
    assets: Sequence[ModelAsset],
    known_registry: dict[str, str] | None = None,
) -> LicenseAuditResult:
    registry = {
        k.lower(): v for k, v in (known_registry or DEFAULT_KNOWN_MODEL_LICENSES).items()
    }
    blocked: list[dict[str, str]] = []
    legal_review: list[dict[str, str]] = []
    approved: list[str] = []

    local = {a.name.strip().casefold(): a for a in assets}
    if len(local) != len(assets) or "" in local:
        raise ValueError("Unique nonempty asset names required")

    def trusted(name: str, path: frozenset[str]) -> bool:
        key = name.strip().casefold()
        if key in path:
            return False
        item = local.get(key)
        license_id = _normalize_license(registry.get(key, ""))
        if key in registry and license_id not in PERMISSIVE_COMMERCIAL_LICENSES:
            return False
        if item is None:
            return key in registry
        return (
            item.track == "commercial_samd"
            and _normalize_license(item.license_id) in PERMISSIVE_COMMERCIAL_LICENSES
            and all(trusted(p, path | {key}) for p in item.upstream_parents)
        )

    for asset in assets:
        if asset.track not in {"commercial_samd", "research_only"}:
            raise ValueError("Unknown track")
        if asset.track == "research_only":
            continue

        norm_lic = _normalize_license(asset.license_id)
        asset_blocked_reason: str | None = None

        if _is_blocked_license(norm_lic):
            asset_blocked_reason = f"Direct non-commercial/restricted license: {asset.license_id}"
        elif (
            norm_lic not in PERMISSIVE_COMMERCIAL_LICENSES
            and norm_lic not in CONDITIONAL_LEGAL_AUDIT_LICENSES
        ):
            asset_blocked_reason = (
                f"Unverified license not on commercial allowlist: {asset.license_id}"
            )

        if (
            asset_blocked_reason is None
            and norm_lic not in CONDITIONAL_LEGAL_AUDIT_LICENSES
            and not trusted(asset.name, frozenset())
        ):
            asset_blocked_reason = "Restricted, unknown or cyclic provenance"
        if asset_blocked_reason is None:
            for parent in asset.upstream_parents:
                parent_lic = registry.get(parent.lower(), "UNSPECIFIED")
                if not trusted(parent, frozenset()):
                    asset_blocked_reason = (
                        f"Transitive license contamination from upstream parent "
                        f"'{parent}' ({parent_lic})"
                    )
                    break

        if asset_blocked_reason is not None:
            blocked.append(
                {
                    "asset": asset.name,
                    "modality": asset.modality,
                    "license": asset.license_id,
                    "reason": asset_blocked_reason,
                }
            )
        elif norm_lic in CONDITIONAL_LEGAL_AUDIT_LICENSES:
            legal_review.append(
                {
                    "asset": asset.name,
                    "modality": asset.modality,
                    "license": asset.license_id,
                    "reason": (
                        "Requires formal legal sign-off on model card / HAI-DEF terms before G5"
                    ),
                }
            )
        else:
            approved.append(asset.name)

    return LicenseAuditResult(
        passed=bool(approved) and not blocked and not legal_review,
        blocked_assets=blocked,
        legal_review_assets=legal_review,
        approved_assets=approved,
    )
