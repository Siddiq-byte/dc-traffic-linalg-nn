"""
Policy Adapter: Translates `src.routing.generate_openflow_wcmp_rules` JSON exports
into validated OpenFlow 1.3 GroupMod + FlowMod specifications for the representative
Mininet Clos topology (`configs/topology_mapping.json`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "topology_mapping.json"


class PolicyValidationError(ValueError):
    """Raised when an exported WCMP policy fails structural or topology validation."""


@dataclass
class TranslatedBucket:
    bucket_id: int
    weight: int
    watch_port: int
    out_port: int
    target_spine: str


@dataclass
class TranslatedSwitchPolicy:
    mininet_switch: str
    dpid_int: int
    dpid_hex: str
    sim_switch: str
    group_id: int
    group_type: str
    buckets: list[TranslatedBucket] = field(default_factory=list)
    active_policy: str = ""


def load_mapping(mapping_path: Path | None = None) -> dict:
    path = mapping_path or CONFIG_PATH
    return json.loads(path.read_text(encoding="utf-8"))


def translate_wcmp_policy(
    policy_json: dict,
    down_ports: dict[str, set[int]] | None = None,
    mapping_path: Path | None = None,
) -> dict:
    """
    Validate and translate `generate_openflow_wcmp_rules` JSON output into
    OpenFlow 1.3 GroupMod/FlowMod specifications keyed by Mininet switch name.
    """
    if not isinstance(policy_json, dict):
        raise PolicyValidationError("Policy JSON must be a dictionary.")
    if str(policy_json.get("openflow_version")) != "1.3":
        raise PolicyValidationError(f"Unsupported OpenFlow version: {policy_json.get('openflow_version')!r}")

    wcmp_groups = policy_json.get("wcmp_groups")
    if not isinstance(wcmp_groups, list) or not wcmp_groups:
        raise PolicyValidationError("Policy JSON must contain a non-empty 'wcmp_groups' list.")

    mapping = load_mapping(mapping_path)
    sim_to_mn = mapping["sim_to_mininet_switch"]
    switches_cfg = mapping["switches"]
    uplink_ports = mapping["leaf_uplink_ports"]
    down_ports = down_ports or {}

    translated_switches: dict[str, TranslatedSwitchPolicy] = {}
    seen_group_ids: dict[str, set[int]] = {}

    for entry in wcmp_groups:
        if not isinstance(entry, dict):
            raise PolicyValidationError("Each wcmp_groups entry must be a dict.")

        sim_sw = entry.get("switch")
        if sim_sw not in sim_to_mn:
            # Simulation may have >2 leaves (e.g. TOR-2, TOR-3); only translate leaves mapped to this 2-leaf testbed
            continue

        mn_sw = sim_to_mn[sim_sw]
        if mn_sw not in switches_cfg or switches_cfg[mn_sw]["role"] != "leaf":
            raise PolicyValidationError(f"Target switch {mn_sw!r} is not a supported leaf switch in mapping.")

        group_id = entry.get("group_id")
        if not isinstance(group_id, int) or group_id <= 0:
            raise PolicyValidationError(f"Invalid group_id {group_id!r} for switch {mn_sw}.")
        if entry.get("type") != "OFPGT_SELECT":
            raise PolicyValidationError(f"Unsupported group type {entry.get('type')!r}; expected 'OFPGT_SELECT'.")

        seen_group_ids.setdefault(mn_sw, set())
        if group_id in seen_group_ids[mn_sw]:
            raise PolicyValidationError(f"Duplicate group_id {group_id} on switch {mn_sw}.")
        seen_group_ids[mn_sw].add(group_id)

        raw_buckets = entry.get("buckets")
        if not isinstance(raw_buckets, list) or not raw_buckets:
            raise PolicyValidationError(f"Switch {mn_sw} group {group_id} must define non-empty buckets.")

        valid_ports = uplink_ports.get(mn_sw, {})
        sw_down = down_ports.get(mn_sw, set())
        t_buckets: list[TranslatedBucket] = []

        for b in raw_buckets:
            if not isinstance(b, dict):
                raise PolicyValidationError("Bucket entry must be a dict.")
            target_spine = b.get("target_spine")
            weight = b.get("weight")
            actions = b.get("actions", [])
            if not isinstance(weight, int) or weight < 0:
                raise PolicyValidationError(f"Invalid bucket weight {weight!r} on {mn_sw}.")
            if not actions or actions[0].get("type") != "OUTPUT":
                raise PolicyValidationError(f"Bucket on {mn_sw} missing OUTPUT action.")

            port = actions[0].get("port")
            if not isinstance(port, int) or port <= 0:
                raise PolicyValidationError(f"Invalid output port {port!r} on {mn_sw}.")

            # Validate explicit mapping from target_spine -> Mininet uplink port
            if target_spine not in valid_ports:
                raise PolicyValidationError(f"Unknown target_spine {target_spine!r} for leaf {mn_sw}.")
            expected_port = valid_ports[target_spine]
            if port != expected_port:
                raise PolicyValidationError(
                    f"Port mismatch on {mn_sw} for {target_spine}: policy port {port} != mapped port {expected_port}."
                )

            # Exclude physically down ports from active group weights
            effective_weight = 0 if port in sw_down else weight
            t_buckets.append(
                TranslatedBucket(
                    bucket_id=int(b.get("bucket_id", len(t_buckets))),
                    weight=effective_weight,
                    watch_port=port,
                    out_port=port,
                    target_spine=str(target_spine),
                )
            )

        if all(tb.weight == 0 for tb in t_buckets):
            # If all uplinks are down or zeroed, keep structure but mark unreachable
            pass

        sw_meta = switches_cfg[mn_sw]
        translated_switches[mn_sw] = TranslatedSwitchPolicy(
            mininet_switch=mn_sw,
            dpid_int=int(sw_meta["dpid_int"]),
            dpid_hex=str(sw_meta["dpid"]),
            sim_switch=str(sim_sw),
            group_id=group_id,
            group_type="OFPGT_SELECT",
            buckets=t_buckets,
            active_policy=str(policy_json.get("active_policy", "unknown")),
        )

    if not translated_switches:
        raise PolicyValidationError("No wcmp_groups matched the mapped leaf switches (TOR-0->s3, TOR-1->s4).")

    return {
        "openflow_version": "1.3",
        "source_controller": policy_json.get("controller", "unknown"),
        "active_policy": policy_json.get("active_policy", "unknown"),
        "switches": translated_switches,
    }
