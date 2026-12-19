"""§19.334. Closed vocabulary, indexed only within source-verified code."""

from __future__ import annotations

from c2_gdn_phases import ALLOW, PINNED

WHEEL = {
    **PINNED,
    "vllm.lora.worker_manager": "fcac0d5023892a2a8b835cc0bef8412feedd200570a0c11c957d90891a7fd0c5",
    "vllm.lora.lora_model": "57d0c10b374a29e2b4fda826dfd9657712394c97ddf6a8099783f718ae2860a4",
    "vllm.lora.peft_helper": "a9ae0e40a71e3c3ea73cd98c5dd9277758240559122182a667e18b0d8353d6a7",
    "vllm.lora.utils": "49e8ff84a4725c963f685b4828eec1f70066969b3e46ca65c0be784df692a83f",
}
NEW = {
    "c2_trace_pod": "76b5b0026f8febf400d5996802b04fd01558f74d31a8444ebf75b0fbad04440f",
    "c2_trace_worker": "2dc5901e080797117ff9fbf31301813840ddeb766aa77d41c9b83b557d0e58b2",
}
BOUNDARIES = {
    (module, name): label
    for module, name, label in (
        *ALLOW,
        ("vllm.lora.worker_manager", "_load_adapter", "adapter_load"),
        ("vllm.lora.lora_model", "from_local_checkpoint", "checkpoint"),
        ("vllm.lora.lora_model", "from_lora_tensors", "tensor_map"),
        ("vllm.lora.peft_helper", "validate_legal", "adapter_config"),
        ("vllm.lora.utils", "parse_fine_tuned_lora_name", "parse"),
        ("vllm.lora.model_manager", "_create_lora_modules", "wrap"),
        ("vllm.lora.model_manager", "_create_merged_loras_inplace", "pack"),
        ("vllm.v1.worker.gpu.model_runner", "execute_model", "execute"),
        ("c2_prefix_copy", "staged", "stage"),
        ("c2_prefix_copy", "verify", "copy"),
        ("c2_prefix_copy", "mapped", "rename"),
        ("c2_prefix_copy", "resolve", "resolve"),
        ("c2_prefix_worker", "boot", "boot"),
        ("c2_prefix_worker", "binding", "bind"),
        ("c2_public_v2", "batch_run", "batch"),
        ("c2_public_v2", "submit", "submit"),
        ("c2_public_v2", "pre", "prepare"),
        ("c2_public_v2", "call", "forward"),
        ("c2_public_v2", "sample", "sample"),
        ("c2_prefix_route", "intercept", "hook"),
        ("c2_prefix_route", "route", "route"),
        ("c2_prefix_route", "change", "pulse"),
        ("c2_prefix_route", "observe", "observe"),
        ("c2_residual_math", "check", "carry"),
        ("c2_residual_math", "split", "split"),
        ("c2_residual_math", "project", "project"),
        ("c2_gdn_worker", "backend", "gdn"),
        ("c2_gdn_worker", "sham", "sham"),
        ("c2_gdn_worker", "controls", "controls"),
        ("c2_public_run", "timing", "timing"),
        ("c2_public_run", "parity", "parity"),
        ("c2_qual_model", "model", "hf_load"),
        ("c2_qual_model", "parity", "hf_parity"),
        ("c2_public_hf", "reference", "reference"),
        ("c2_public_hf", "replay", "replay"),
    )
}


def _sites(lines: list[int], labels: str) -> dict[int, str]:
    return dict(zip(lines, labels.split(), strict=True))


# Keys are private lookup coordinates. Only the independent literal tags leave the process.
SITES = {
    "c2_qual_data": {},
    "c2_trace_pod": {41: "device_identity"},
    "c2_trace_worker": {23: "destination", 32: "backend_drift", 34: "binding_drift"},
    "c2_gdn_phases": {141: "phase_order"},
    "c2_prefix_copy": _sites(
        [29, 39, 43, 52, 60, 61, 67, 70, 99, 113, 125, 131, 139, 144, 146, 179, 182, 186, 191, 199],
        "source_hash trainer_namespace collision directory entries config_bytes key_set "
        "tensor_bits copy_stamp stale_path renamer decoder rename_counts drift ownership "
        "wrapper_set packed_order bijection parsed_target unmatched",
    ),
    "c2_prefix_worker": _sites(
        [46, 78, 122, 129], "targets engine_identity model_owner manager_owner"
    ),
    "c2_gdn_dispatch": _sites(
        [40, 45, 47, 66, 77, 88, 97, 99, 124, 131, 147, 156, 162, 173],
        "device_table table_folder table_keys dispatch_alias lookup_shape lookup_result "
        "missing_lookup shrink_call decoder_coverage dispatch_count hot_cache tuning_value "
        "config_drift kernel_source",
    ),
    "c2_gdn_worker": _sites(
        [39, 44, 51, 193, 209, 214, 223, 263, 268],
        "header extra_wrapper inventory displacement panel mixed inactive gdn_prefill gdn_decode",
    ),
    "c2_prefix_route": _sites(
        [
            23,
            38,
            46,
            51,
            59,
            64,
            76,
            81,
            104,
            121,
            124,
            126,
            133,
            143,
            155,
            163,
            166,
            168,
            170,
            171,
            180,
            195,
            203,
        ],
        "span request slot adapter_route base_route cache_position prefix timing_event "
        "unknown_request event sham_route route_mask bypass site inactive_split split_target "
        "fp_carry zero_remainder realized_dose arithmetic norm_carry normalized missed_norm",
    ),
    "c2_residual_math": _sites(
        [18, 43, 51, 58, 61, 62, 70, 77, 84, 96, 103],
        "projection_format carry_format finite_range target_carry compatible_remainder "
        "clip_side clip_nearest split_format dose_format original_carry neutral",
    ),
    "c2_public_v2": _sites(
        [
            35,
            41,
            44,
            46,
            49,
            50,
            74,
            78,
            120,
            125,
            129,
            143,
            238,
            247,
            250,
            273,
            285,
            319,
            332,
            333,
            339,
            342,
            344,
            350,
            355,
            361,
        ],
        "packed_count mapping factor_a factor_b unused_slices readback_coverage mode row "
        "preemption raw_call actual_input unterminated sampling_order sampling terminal_order "
        "direct_logits flush duplicate output_identity premature_stop retirement marker "
        "fixed_stream trigger free_flush batch_coverage",
    ),
    "c2_public_audit": {32: "comparison_keys", 35: "comparison_delta"},
    "c2_public_run": {107: "adapter_count", 241: "timed_pairing", 246: "forced_coverage"},
    "c2_eager": {95: "parity_reference", 98: "parity_coverage", 107: "parity_result"},
    "c2_public_core": _sites(
        [85, 93, 98, 107, 112, 129, 143, 183],
        "fixture_offset direction_reference ramp pair_format pulse_format values fields logits",
    ),
    "c2_qual_model": _sites(
        [98, 109, 114, 156, 163, 174],
        "hf_pin hf_readback hf_frozen injection_shape prefill_hook prefill_coverage",
    ),
    "c2_eager_compare": {22: "norm_duplicate", 27: "cached_shape", 31: "cached_hook"},
    "c2_decode_data": {111: "state_count", 121: "state_capture"},
    "c2_decode_model": {55: "vocab_map", 129: "pulse_event", 131: "pulse_rows", 146: "pulse_count"},
    "c2_public_hf": _sites(
        [21, 41, 47, 61, 64, 73, 84, 97, 105, 122],
        "reference_event hf_target hf_replay hf_next hf_movement handoff_offset handoff "
        "replay_states replay_positions native_parity",
    ),
}
