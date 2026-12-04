# SDN Emulation Environment Setup (Ubuntu 22.04 / 24.04 & WSL2)

> **Scope Note:** This `sdn_emulation/` testbed is a **representative 2-spine, 2-leaf, 4-host Clos testbed** (`20 Mbps` configurable links) used to validate actual packet forwarding, OpenFlow 1.3 `OFPGT_SELECT` WCMP groups, port-statistics telemetry, link failures, and congestion response. It is **not** an emulation of the complete Alibaba GPU v2026 production cluster.

---

## 1. Environment Check on This Host

On Windows, native Mininet/Open vSwitch execution is not supported. Checking `wsl --status` on this host reported that WSL2 is not currently installed (`wsl.exe --install` has not been run). Therefore, live Mininet/OVS/os-ken execution is **pending** until a Linux/WSL2 environment is provisioned.

---

## 2. WSL2 Prerequisites & Ubuntu Setup

Run the following in an **elevated PowerShell** (requires explicit user action):

```powershell
wsl --install -d Ubuntu-22.04
```

Reboot if prompted, launch **Ubuntu 22.04** (or **24.04**), and update packages:

```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y python3 python3-pip python3-venv git iproute2 iputils-ping net-tools
```

### WSL2 Limitations & Linux VM Fallback

- **Systemd / OVS Kernel Module:** Standard WSL2 kernels may lack `openvswitch` kernel modules or `systemd` service management depending on Windows build.
  - Enable systemd in `/etc/wsl.conf` (`[boot]\nsystemd=true`) and run `wsl --shutdown` from PowerShell, **or** start `ovsdb-server` and `ovs-vswitchd` manually (see Section 4).
  - If `modprobe openvswitch` fails (`Module openvswitch not found`), use a **Linux VM fallback** (VirtualBox / VMware / multipass / Hyper-V running Ubuntu 22.04/24.04 Server/Desktop with the standard Linux `linux-image-generic` kernel).

---

## 3. Install Mininet, Open vSwitch, iperf3, and os-ken

Keep SDN dependencies **separate** from the main Windows Python environment (use a dedicated venv inside Ubuntu/WSL2):

```bash
# System packages
sudo apt-get install -y mininet openvswitch-switch openvswitch-common iperf3

# Dedicated Python venv for os-ken (OpenFlow 1.3 controller)
python3 -m venv ~/sdn-venv
source ~/sdn-venv/bin/activate
pip install --upgrade pip
pip install os-ken
```

---

## 4. Start & Verify Open vSwitch and Mininet

```bash
# Start OVS (via systemd or service)
sudo service openvswitch-switch start
sudo ovs-vsctl show

# Verify Mininet basic pingall
sudo mn --test pingall
```

If `service openvswitch-switch start` fails in WSL2 without systemd:

```bash
sudo mkdir -p /var/run/openvswitch /etc/openvswitch
sudo ovsdb-tool create /etc/openvswitch/conf.db /usr/share/openvswitch/vswitch.ovsschema 2>/dev/null || true
sudo ovsdb-server --remote=punix:/var/run/openvswitch/db.sock --pidfile --detach
sudo ovs-vsctl --no-wait init
sudo ovs-vswitchd --pidfile --detach
```

---

## 5. Running the Controller & Experiments

From the repository root inside WSL2/Ubuntu (e.g. `/mnt/d/V/dc-traffic-linalg-nn`):

1. **Terminal 1 — Start the os-ken OpenFlow 1.3 WCMP Controller:**
   ```bash
   source ~/sdn-venv/bin/activate
   osken-manager sdn_emulation/osken_wcmp_controller.py --ofp-tcp-listen-port 6653
   ```

2. **Terminal 2 — Run the Automated Experiment Suite:**
   ```bash
   sudo python3 -m sdn_emulation.run_experiment --scenario all --bw-mbps 20 --duration 12
   ```

3. **Run Unit Tests (Environment-Independent):**
   ```bash
   python3 -m unittest discover -s sdn_emulation/tests -v
   ```

---

## 6. Cleanup & Troubleshooting

- **Clean stale Mininet/OVS state:**
  ```bash
  sudo mn -c
  sudo pkill -f iperf3 || true
  sudo pkill -f osken-manager || true
  ```
- **Verify OpenFlow 1.3 tables & groups on leaf `s3`:**
  ```bash
  sudo ovs-ofctl -O OpenFlow13 dump-groups s3
  sudo ovs-ofctl -O OpenFlow13 dump-flows s3
  sudo ovs-ofctl -O OpenFlow13 dump-ports s3
  ```
- **Controller connection refused on port 6653:** Ensure `osken-manager` is running before `run_experiment.py`, or pass `--autostart-controller` to `run_experiment.py`.
