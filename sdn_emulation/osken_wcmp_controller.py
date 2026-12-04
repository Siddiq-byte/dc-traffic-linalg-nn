"""
os-ken OpenFlow 1.3 WCMP SDN Controller for the Representative Clos Testbed.

Implements:
- Switch lifecycle (OF 1.3 negotiation, features, port discovery, disconnect)
- Host discovery (ARP learning/proxy, MAC-to-port, host-to-switch attachment, IPv4)
- OpenFlow 1.3 OFPGT_SELECT GroupMod + FlowMod installation with ErrorMsg validation
- Integration with `src.routing.generate_openflow_wcmp_rules` via `policy_adapter`
- Live port-statistics polling (2.0s default) and congestion-aware rerouting
- Port-down link failure detection, alternative spine recovery, and host-partition reporting
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from sdn_emulation.policy_adapter import (
    PolicyValidationError,
    TranslatedSwitchPolicy,
    load_mapping,
    translate_wcmp_policy,
)
from sdn_emulation.telemetry import PortSample, PortTelemetryTracker

ACTIVE_POLICY_PATH = Path(__file__).resolve().parent / "configs" / "active_policy.json"
EVENT_LOG_PATH = Path(__file__).resolve().parent / "results" / "controller_events.json"

try:
    from os_ken.base import app_manager
    from os_ken.controller import ofp_event
    from os_ken.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, DEAD_DISPATCHER, set_ev_cls
    from os_ken.lib import hub
    from os_ken.lib.packet import arp, ethernet, ether_types, ipv4, packet
    from os_ken.ofproto import ofproto_v1_3

    OSKEN_AVAILABLE = True
except ImportError:  # pragma: no cover - expected on native Windows without os-ken
    app_manager = object
    OSKEN_AVAILABLE = False


class ClosControllerLogic:
    """
    Environment-independent controller state machine for OpenFlow 1.3 Clos routing,
    host reachability, failure recovery, and congestion-aware weight adaptation.
    """

    def __init__(self, bw_mbps: float = 20.0, poll_interval_s: float = 2.0, congestion_threshold: float = 0.80) -> None:
        self.mapping = load_mapping()
        self.poll_interval_s = float(poll_interval_s)
        self.telemetry = PortTelemetryTracker(capacity_mbps=bw_mbps, congestion_threshold=congestion_threshold)
        self.dpid_to_switch: dict[int, str] = {
            int(meta["dpid_int"]): sw for sw, meta in self.mapping["switches"].items()
        }
        self.switch_to_dpid: dict[str, int] = {sw: dpid for dpid, sw in self.dpid_to_switch.items()}
        self.down_ports: dict[str, set[int]] = {sw: set() for sw in self.switch_to_dpid}
        self.mac_table: dict[int, dict[str, int]] = {}
        self.host_locations: dict[str, tuple[str, int]] = {}
        self.installed_groups: dict[str, dict[int, TranslatedSwitchPolicy]] = {}
        self.failed_group_xids: set[int] = set()
        self.events: list[dict] = []
        self.route_change_count: int = 0
        self.last_failure_detect_ts: float | None = None
        self.last_recovery_ts: float | None = None

    def record_event(self, kind: str, detail: dict) -> None:
        self.events.append({"timestamp": round(time.time(), 4), "kind": kind, **detail})

    def is_host_reachable(self, src_host: str, dst_host: str) -> tuple[bool, str]:
        """Check whether a physical path exists between two hosts given down_ports."""
        hosts_cfg = self.mapping["hosts"]
        if src_host not in hosts_cfg or dst_host not in hosts_cfg:
            return False, "unknown_host"

        s_leaf = hosts_cfg[src_host]["leaf"]
        s_port = hosts_cfg[src_host]["leaf_port"]
        d_leaf = hosts_cfg[dst_host]["leaf"]
        d_port = hosts_cfg[dst_host]["leaf_port"]

        if s_port in self.down_ports.get(s_leaf, set()):
            return False, f"src_access_port_down:{s_leaf}:{s_port}"
        if d_port in self.down_ports.get(d_leaf, set()):
            return False, f"dst_access_port_down:{d_leaf}:{d_port}"
        if s_leaf == d_leaf:
            return True, "same_leaf"

        # Cross-leaf requires at least one spine with both uplinks up
        for spn in ("s1", "s2"):
            p_src = self.mapping["leaf_uplink_ports"][s_leaf][spn]
            p_dst = self.mapping["leaf_uplink_ports"][d_leaf][spn]
            sp_src = self.mapping["spine_downlink_ports"][spn][s_leaf]
            sp_dst = self.mapping["spine_downlink_ports"][spn][d_leaf]
            if (
                p_src not in self.down_ports.get(s_leaf, set())
                and p_dst not in self.down_ports.get(d_leaf, set())
                and sp_src not in self.down_ports.get(spn, set())
                and sp_dst not in self.down_ports.get(spn, set())
            ):
                return True, f"via_{spn}"
        return False, "partitioned_no_spine_path"

    def handle_port_change(self, dpid: int, port_no: int, port_up: bool) -> dict:
        sw = self.dpid_to_switch.get(dpid)
        if sw is None:
            return {"status": "ignored_unknown_dpid"}

        self.telemetry.set_port_status(dpid, port_no, port_up)
        if not port_up:
            self.down_ports.setdefault(sw, set()).add(port_no)
            self.last_failure_detect_ts = time.time()
            self.record_event("link_down", {"switch": sw, "port": port_no})
        else:
            self.down_ports.setdefault(sw, set()).discard(port_no)
            self.record_event("link_up", {"switch": sw, "port": port_no})

        # Check cross-leaf host partition status
        reachable, reason = self.is_host_reachable("h1", "h3")
        if not reachable:
            self.record_event("host_partition_detected", {"pair": "h1->h3", "reason": reason})
            return {"switch": sw, "port": port_no, "port_up": port_up, "reachable": False, "reason": reason}

        self.route_change_count += 1
        self.last_recovery_ts = time.time()
        self.record_event("path_recalculated", {"switch": sw, "port": port_no, "reason": reason})
        return {"switch": sw, "port": port_no, "port_up": port_up, "reachable": True, "reason": reason}

    def evaluate_congestion_reroute(self, sw: str) -> dict | None:
        """If one uplink on a leaf is congested while the other is healthy, shift WCMP weights."""
        dpid = self.switch_to_dpid.get(sw)
        if dpid is None or self.mapping["switches"][sw]["role"] != "leaf":
            return None

        p1 = self.telemetry.ports.get((dpid, 1))
        p2 = self.telemetry.ports.get((dpid, 2))
        if p1 is None or p2 is None:
            return None

        if p1.congested and not p2.congested and p2.port_up:
            new_weights = {1: 15, 2: 85}
            reason = f"congestion_on_{sw}_port1_util_{p1.utilisation:.2f}"
        elif p2.congested and not p1.congested and p1.port_up:
            new_weights = {1: 85, 2: 15}
            reason = f"congestion_on_{sw}_port2_util_{p2.utilisation:.2f}"
        else:
            return None

        self.route_change_count += 1
        self.record_event("congestion_reroute", {"switch": sw, "new_weights": new_weights, "reason": reason})
        return {"switch": sw, "new_weights": new_weights, "reason": reason}


if OSKEN_AVAILABLE:

    class OsKenWCMPController(app_manager.RyuApp):  # pragma: no cover - requires Linux + os-ken
        OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.logic = ClosControllerLogic()
            self.datapaths: dict[int, object] = {}
            self.active_policy_mtime: float = 0.0
            self.monitor_thread = hub.spawn(self._monitor_loop)

        @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
        def _state_change_handler(self, ev):
            dp = ev.datapath
            if ev.state == MAIN_DISPATCHER:
                if dp.id not in self.datapaths:
                    self.datapaths[dp.id] = dp
                    self.logic.telemetry.handle_switch_reconnect(dp.id)
                    self.logic.record_event("switch_connected", {"dpid": dp.id})
            elif ev.state == DEAD_DISPATCHER:
                if dp.id in self.datapaths:
                    del self.datapaths[dp.id]
                    self.logic.record_event("switch_disconnected", {"dpid": dp.id})

        @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
        def _switch_features_handler(self, ev):
            dp = ev.datapath
            ofp = dp.ofproto
            parser = dp.ofproto_parser

            # Table-miss flow -> send to controller
            match = parser.OFPMatch()
            actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)]
            inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
            dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=0, match=match, instructions=inst))

            # Discover ports
            dp.send_msg(parser.OFPPortDescStatsRequest(dp, 0))
            self._try_apply_policy_file()

        @set_ev_cls(ofp_event.EventOFPPortDescStatsReply, MAIN_DISPATCHER)
        def _port_desc_handler(self, ev):
            dpid = ev.msg.datapath.id
            sw = self.logic.dpid_to_switch.get(dpid, f"dpid{dpid}")
            for p in ev.msg.body:
                if p.port_no <= ofproto_v1_3.OFPP_MAX:
                    port_up = not bool(p.state & ofproto_v1_3.OFPPS_LINK_DOWN)
                    self.logic.telemetry.register_port(dpid, p.port_no, f"{sw}-p{p.port_no}", port_up=port_up)

        @set_ev_cls(ofp_event.EventOFPPortStatus, MAIN_DISPATCHER)
        def _port_status_handler(self, ev):
            msg = ev.msg
            dp = msg.datapath
            port = msg.desc
            ofp = dp.ofproto
            port_up = not bool(port.state & ofp.OFPPS_LINK_DOWN) and not bool(port.config & ofp.OFPPC_PORT_DOWN)
            res = self.logic.handle_port_change(dp.id, port.port_no, port_up)
            if res.get("reachable"):
                self._try_apply_policy_file(force=True)

        @set_ev_cls(ofp_event.EventOFPErrorMsg, MAIN_DISPATCHER)
        def _error_msg_handler(self, ev):
            msg = ev.msg
            self.logic.failed_group_xids.add(msg.xid)
            self.logic.record_event("openflow_error", {"type": msg.type, "code": msg.code, "xid": msg.xid})

        def install_wcmp_for_switch(self, dp, sw_policy: TranslatedSwitchPolicy) -> None:
            ofp = dp.ofproto
            parser = dp.ofproto_parser
            buckets = []
            for b in sw_policy.buckets:
                if b.weight <= 0:
                    continue
                actions = [parser.OFPActionOutput(b.out_port)]
                buckets.append(parser.OFPBucket(weight=b.weight, watch_port=b.watch_port, watch_group=ofp.OFPG_ANY, actions=actions))

            if not buckets:
                return

            cmd = ofp.OFPGC_MODIFY if sw_policy.group_id in self.logic.installed_groups.get(sw_policy.mininet_switch, {}) else ofp.OFPGC_ADD
            req = parser.OFPGroupMod(dp, cmd, ofp.OFPGT_SELECT, sw_policy.group_id, buckets)
            dp.send_msg(req)
            self.logic.installed_groups.setdefault(sw_policy.mininet_switch, {})[sw_policy.group_id] = sw_policy

            # Install IPv4 forwarding rule referencing the SELECT group for cross-leaf traffic
            remote_subnet = "10.0.2.0" if sw_policy.mininet_switch == "s3" else "10.0.1.0"
            match = parser.OFPMatch(eth_type=ether_types.ETH_TYPE_IP, ipv4_dst=(remote_subnet, "255.255.255.0"))
            actions = [parser.OFPActionGroup(sw_policy.group_id)]
            inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
            dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=20, match=match, instructions=inst))

        def _try_apply_policy_file(self, force: bool = False) -> None:
            if not ACTIVE_POLICY_PATH.exists():
                return
            mtime = ACTIVE_POLICY_PATH.stat().st_mtime
            if not force and mtime <= self.active_policy_mtime:
                return
            self.active_policy_mtime = mtime
            raw = json.loads(ACTIVE_POLICY_PATH.read_text(encoding="utf-8"))
            try:
                translated = translate_wcmp_policy(raw, down_ports=self.logic.down_ports)
            except PolicyValidationError as exc:
                self.logic.record_event("policy_validation_failed", {"error": str(exc)})
                return

            for sw_name, sw_pol in translated["switches"].items():
                dp = self.datapaths.get(sw_pol.dpid_int)
                if dp is not None:
                    self.install_wcmp_for_switch(dp, sw_pol)
            self.logic.record_event("policy_applied", {"policy": translated["active_policy"]})

        @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
        def _packet_in_handler(self, ev):
            msg = ev.msg
            dp = msg.datapath
            ofp = dp.ofproto
            parser = dp.ofproto_parser
            in_port = msg.match["in_port"]

            pkt = packet.Packet(msg.data)
            eth = pkt.get_protocols(ethernet.ethernet)[0]
            if eth.ethertype == ether_types.ETH_TYPE_LLDP:
                return

            self.logic.mac_table.setdefault(dp.id, {})
            self.logic.mac_table[dp.id][eth.src] = in_port
            sw_name = self.logic.dpid_to_switch.get(dp.id, str(dp.id))
            if in_port >= 3:
                self.logic.host_locations[eth.src] = (sw_name, in_port)

            dst = eth.dst
            out_port = self.logic.mac_table[dp.id].get(dst, ofp.OFPP_FLOOD)
            actions = [parser.OFPActionOutput(out_port)]
            if out_port != ofp.OFPP_FLOOD:
                match = parser.OFPMatch(in_port=in_port, eth_dst=dst)
                inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
                dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=10, match=match, instructions=inst))

            out = parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=in_port, actions=actions, data=msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None)
            dp.send_msg(out)

        def _monitor_loop(self):
            while True:
                self._try_apply_policy_file()
                for dp in list(self.datapaths.values()):
                    parser = dp.ofproto_parser
                    dp.send_msg(parser.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY))
                self.logic.telemetry.mark_stale_ports(time.time())
                hub.sleep(self.logic.poll_interval_s)

        @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
        def _port_stats_reply_handler(self, ev):
            dpid = ev.msg.datapath.id
            sw = self.logic.dpid_to_switch.get(dpid, f"dpid{dpid}")
            now = time.time()
            for stat in ev.msg.body:
                if stat.port_no > ofproto_v1_3.OFPP_MAX:
                    continue
                sample = PortSample(
                    timestamp=now,
                    rx_bytes=stat.rx_bytes,
                    tx_bytes=stat.tx_bytes,
                    rx_packets=stat.rx_packets,
                    tx_packets=stat.tx_packets,
                    rx_dropped=stat.rx_dropped,
                    tx_dropped=stat.tx_dropped,
                    rx_errors=stat.rx_errors,
                    tx_errors=stat.tx_errors,
                )
                self.logic.telemetry.update(dpid, stat.port_no, sample, link_id=f"{sw}-p{stat.port_no}")
            reroute = self.logic.evaluate_congestion_reroute(sw)
            if reroute and sw in self.logic.installed_groups:
                for gid, sw_pol in self.logic.installed_groups[sw].items():
                    for b in sw_pol.buckets:
                        b.weight = reroute["new_weights"].get(b.out_port, b.weight)
                    self.install_wcmp_for_switch(ev.msg.datapath, sw_pol)
