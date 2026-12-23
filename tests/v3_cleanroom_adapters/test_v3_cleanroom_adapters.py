"""Unit tests for RadiologyAI v3.0 Clean-Room Backbones, MoE-LoRA & Taxonomy (PR #5)."""

from __future__ import annotations

from radiologyai.v3_cleanroom_adapters import (
    BackboneStatus,
    IsolatedLoRAAdapterSpec,
    MoELoRAAdapterRouter,
    PhysicalFamily,
    UltrasoundSectorConfig,
    build_default_v3_backbone_registry,
    build_global_v3_taxonomy,
    mask_burned_in_regions,
    summarize_global_taxonomy,
)


def test_cleanroom_registry_blocks_panecho_and_approves_pillar0() -> None:
    """Verify PanEcho CC-BY-NC-SA is hard-blocked while Pillar-0/Merlin/CT-FM pass."""
    registry = build_default_v3_backbone_registry()
    panecho = registry.get("panecho-yale")
    assert panecho.status is BackboneStatus.BLOCKED_NON_COMMERCIAL
    assert not panecho.allows_commercial_weights

    ok_clean, clean_violations = registry.validate_commercial_bundle(
        ["pillar-0-abdomen-ct", "merlin-3d-ct", "ct-fm-77m", "mri-core-2d", "mirai-ffdm"]
    )
    assert ok_clean
    assert clean_violations == []

    ok_dirty, dirty_violations = registry.validate_commercial_bundle(
        ["pillar-0-abdomen-ct", "panecho-yale", "maira-2"]
    )
    assert not ok_dirty
    assert len(dirty_violations) == 2


def test_moe_lora_router_enforces_frozen_backbone_and_single_encode_pass() -> None:
    """Verify anti-catastrophic-forgetting lock and single shared encode pass."""
    router = MoELoRAAdapterRouter(allow_network_download=False)
    router.register(
        IsolatedLoRAAdapterSpec(
            adapter_id="ct-head-ich-lora",
            backbone_id="pillar-0-abdomen-ct",
            physical_family=PhysicalFamily.FAMILY_3D,
            modality="CT",
            target_conditions=("ich", "mass_effect"),
            lora_rank=16,
            lora_alpha=32,
            freeze_backbone=True,
        )
    )
    router.register(
        IsolatedLoRAAdapterSpec(
            adapter_id="ct-abdomen-trauma-lora",
            backbone_id="pillar-0-abdomen-ct",
            physical_family=PhysicalFamily.FAMILY_3D,
            modality="CT",
            target_conditions=("hemoperitoneum", "liver_laceration"),
            lora_rank=16,
            lora_alpha=32,
            freeze_backbone=True,
        )
    )
    decision = router.route(modality="CT", physical_family=PhysicalFamily.FAMILY_3D)
    assert decision.shared_encode_passes == 1
    assert decision.selected_adapter_ids == ("ct-abdomen-trauma-lora", "ct-head-ich-lora")
    assert decision.offline_only
    assert decision.research_only

    raised = False
    try:
        IsolatedLoRAAdapterSpec(
            adapter_id="bad-unfrozen",
            backbone_id="pillar-0-abdomen-ct",
            physical_family=PhysicalFamily.FAMILY_3D,
            modality="CT",
            target_conditions=("ich",),
            lora_rank=8,
            lora_alpha=16,
            freeze_backbone=False,
        )
    except ValueError:
        raised = True
    assert raised


def test_global_taxonomy_matches_v3_roadmap_totals() -> None:
    """Verify Wave 1 (63) -> Wave 2/3 (232) expansion across 7 modality families."""
    specs = build_global_v3_taxonomy()
    summary = summarize_global_taxonomy(specs)
    assert summary["modality_families"] == 7
    assert summary["wave1_conditions"] == 63
    assert summary["wave23_target_conditions"] == 232
    assert summary["cleanroom_pretrain_required"] == ["US", "ECHO"]


def test_us_burned_in_masker_clears_phi_borders_and_preserves_center() -> None:
    """Verify deterministic zero-masking of top/bottom/side burned-in margins."""
    frame = [[255 for _ in range(20)] for _ in range(20)]
    cfg = UltrasoundSectorConfig(
        top_margin_ratio=0.15,
        bottom_margin_ratio=0.10,
        left_margin_ratio=0.10,
        right_margin_ratio=0.10,
    )
    masked, report = mask_burned_in_regions(frame, config=cfg)
    assert report.zero_phi_border_cleared
    assert report.research_only
    assert masked[0][10] == 0
    assert masked[19][10] == 0
    assert masked[10][0] == 0
    assert masked[10][19] == 0
    assert masked[10][10] == 255
