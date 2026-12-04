"""
Representative 2-Spine, 2-Leaf, 4-Host Clos Topology for Mininet + Open vSwitch.

Note: This is a small representative Clos testbed (default 20 Mbps links) for
OpenFlow 1.3 forwarding, WCMP, link failure, and congestion validation — not an
emulation of the full Alibaba GPU v2026 production cluster.

Deterministic Switch & Port Mapping:
  Spines:
    s1 (dpid 0000000000000001): port 1 -> s3, port 2 -> s4
    s2 (dpid 0000000000000002): port 1 -> s3, port 2 -> s4
  Leaves:
    s3 (dpid 0000000000000003): port 1 -> s1, port 2 -> s2, port 3 -> h1, port 4 -> h2
    s4 (dpid 0000000000000004): port 1 -> s1, port 2 -> s2, port 3 -> h3, port 4 -> h4
"""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "topology_mapping.json"


def load_topology_spec() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


try:
    from mininet.link import TCLink
    from mininet.net import Mininet
    from mininet.node import OVSKernelSwitch, RemoteController
    from mininet.topo import Topo

    MININET_AVAILABLE = True
except ImportError:  # pragma: no cover - expected on native Windows
    TCLink = None
    Mininet = None
    OVSKernelSwitch = None
    RemoteController = None
    Topo = object
    MININET_AVAILABLE = False


class RepresentativeClosTopo(Topo):
    """2-spine (s1, s2), 2-leaf (s3, s4), 4-host (h1..h4) Clos topology."""

    def build(
        self,
        bw_mbps: float = 20.0,
        delay_ms: str = "1ms",
        max_queue_size: int = 100,
    ) -> None:
        if not MININET_AVAILABLE:
            raise RuntimeError("Mininet is not installed in this Python environment.")

        # Spine switches (s1, s2)
        s1 = self.addSwitch("s1", dpid="0000000000000001", protocols="OpenFlow13")
        s2 = self.addSwitch("s2", dpid="0000000000000002", protocols="OpenFlow13")

        # Leaf switches (s3, s4)
        s3 = self.addSwitch("s3", dpid="0000000000000003", protocols="OpenFlow13")
        s4 = self.addSwitch("s4", dpid="0000000000000004", protocols="OpenFlow13")

        # Hosts (h1, h2 under s3; h3, h4 under s4)
        h1 = self.addHost("h1", ip="10.0.1.1/24", mac="00:00:00:00:01:01", defaultRoute="via 10.0.1.254")
        h2 = self.addHost("h2", ip="10.0.1.2/24", mac="00:00:00:00:01:02", defaultRoute="via 10.0.1.254")
        h3 = self.addHost("h3", ip="10.0.2.1/24", mac="00:00:00:00:02:01", defaultRoute="via 10.0.2.254")
        h4 = self.addHost("h4", ip="10.0.2.2/24", mac="00:00:00:00:02:02", defaultRoute="via 10.0.2.254")

        link_opts = {"bw": float(bw_mbps), "delay": delay_ms, "max_queue_size": int(max_queue_size), "use_htb": True}

        # Leaf-to-Spine uplinks (deterministic ports: leaf port 1->s1, port 2->s2; spine port 1->s3, port 2->s4)
        self.addLink(s3, s1, port1=1, port2=1, cls=TCLink, **link_opts)  # s3-s1
        self.addLink(s3, s2, port1=2, port2=1, cls=TCLink, **link_opts)  # s3-s2
        self.addLink(s4, s1, port1=1, port2=2, cls=TCLink, **link_opts)  # s4-s1
        self.addLink(s4, s2, port1=2, port2=2, cls=TCLink, **link_opts)  # s4-s2

        # Host-to-Leaf access links (leaf port 3->first host, port 4->second host)
        self.addLink(h1, s3, port1=0, port2=3, cls=TCLink, **link_opts)  # h1-s3
        self.addLink(h2, s3, port1=0, port2=4, cls=TCLink, **link_opts)  # h2-s3
        self.addLink(h3, s4, port1=0, port2=3, cls=TCLink, **link_opts)  # h3-s4
        self.addLink(h4, s4, port1=0, port2=4, cls=TCLink, **link_opts)  # h4-s4


def create_clos_network(
    bw_mbps: float = 20.0,
    delay_ms: str = "1ms",
    max_queue_size: int = 100,
    controller_ip: str = "127.0.0.1",
    controller_port: int = 6653,
):
    """Instantiate a Mininet Clos network connected to an external OpenFlow 1.3 controller."""
    if not MININET_AVAILABLE:
        raise RuntimeError("Mininet is not installed; run inside Ubuntu/WSL2.")

    topo = RepresentativeClosTopo(bw_mbps=bw_mbps, delay_ms=delay_ms, max_queue_size=max_queue_size)
    net = Mininet(
        topo=topo,
        switch=OVSKernelSwitch,
        link=TCLink,
        controller=lambda name: RemoteController(name, ip=controller_ip, port=controller_port),
        autoSetMacs=False,
    )
    return net
