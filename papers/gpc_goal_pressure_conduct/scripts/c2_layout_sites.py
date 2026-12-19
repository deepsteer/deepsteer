"""§19.337. Fixed-safe labels, available only at verified guard calls."""

from __future__ import annotations

import c2_trace_sites as prior

WHEEL = prior.WHEEL
BOUNDARIES = prior.BOUNDARIES | {
    ("c2_layout_worker", "run"): "layout",
    ("c2_layout_worker", "serve"): "series",
    ("c2_layout_panels", "panel"): "packed",
    ("c2_layout_panels", "singleton"): "single",
    ("c2_layout_panels", "stagger"): "stagger",
    ("c2_layout_driver", "ownership"): "ownership",
    ("c2_layout_driver", "batch_run"): "sealed",
    ("c2_layout_driver", "intercept"): "cohort",
    ("c2_layout_driver", "sample"): "free_sample",
    ("c2_layout_free", "probes"): "probes",
    ("c2_layout_free", "timing"): "timing",
}
NEW = prior.NEW | {
    "c2_layout_pod": "12f4dc9d9d3dc55875a6d036cb0ba47604dff0d68b9ca02bfbf9ff43fdbf15f2",
    "c2_layout_worker": "73fe962b5aad84c719e68390284b92656c12c148bdbb1938f5a321ecf5d10a0b",
    "c2_layout_driver": "c780386428fa8b40694257b900ddbedc7dc3931b22ff1938a927f81f387f81ec",
    "c2_layout_free": "20640c759272e0ad73898d9ccf129b4bb42d804ae2d509e96ca13d7af53d02ef",
    "c2_layout_panels": "e79437f69ca90e9e73240b119cadc08aa545924791a8682177095d7b51149736",
}
SITES = prior.SITES | {
    "c2_layout_pod": {
        41: "pod_gpu",
        84: "pod_transient_environment",
        91: "pod_snapshot",
        93: "pod_stack",
        113: "pod_stale_served_path",
        124: "pod_no_free_memory",
        147: "pod_payload",
        154: "pod_phase_completion",
        159: "pod_served_cleanup",
    },
    "c2_layout_worker": {
        27: "worker_destination",
        37: "worker_backend_drift",
        39: "worker_binding_drift",
        80: "worker_all_starts",
    },
    "c2_layout_driver": {
        38: "driver_free_cap",
        52: "driver_free_retirement",
        70: "driver_cache_groups",
        73: "driver_cache_extent",
        79: "driver_cache_gather",
        81: "driver_cache_alias",
        98: "driver_inert_token",
        113: "driver_slot_map",
        117: "driver_cohort_membership",
        119: "driver_prefill_partition",
        144: "driver_layout_drift",
        158: "driver_sampler_alignment",
        173: "driver_early_flush",
        210: "driver_cohort_inputs",
        214: "driver_cold_cohort",
        235: "driver_duplicate_request",
        242: "driver_cohort_split",
        247: "driver_emission",
        251: "driver_unexpected_end",
        252: "driver_retirement",
        255: "driver_detector",
        257: "driver_fixture_identity",
        262: "driver_event_count",
        267: "driver_retired",
        269: "driver_layout_length",
    },
    "c2_layout_free": {
        60: "free_paired_history",
        71: "free_untreated_history",
        72: "free_raw_coverage",
        103: "free_free_identity",
        114: "free_invalid_rate",
        132: "free_forced_coverage",
        153: "free_physical_counts",
        175: "free_economic_stop",
    },
    "c2_layout_panels": {
        59: "panels_effective_dose",
        70: "panels_pack_count",
        85: "panels_diagnostic_fields",
        89: "panels_diagnostic_flags",
        188: "panels_exempt_events",
        203: "panels_stagger_reuse",
    },
}
