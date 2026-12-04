# Node Quickstart

Get a Tensorlink node running as quickly as possible: a master node on your own computer, a worker for your own cluster, or a worker for the public network to earn rewards.

For what each setup means and how they fit together, see [Nodes](nodes.md). For every setting, see [Configuration](configuration.md).

---

## Pick your path

| I want to... | Node type | Go to |
|---|---|---|
| Run models on my own computer and reach them from my apps (start here) | Master node | [Master node (one computer)](#master-node-one-computer) |
| Pool another computer into my setup | Worker | [Worker for your own cluster](#worker-for-your-own-cluster) |
| Earn rewards with my GPU on the public network | Public worker | [Public worker (earn rewards)](#public-worker-earn-rewards) |

Every path is the same: install, download the node package, edit `config.json`, start the node. Only the config differs. Hybrid setups (a private cluster that overflows to public workers) are still in development and aren't covered here. See [Nodes](nodes.md#setup-3-hybrid-private-cluster-with-public-overflow).

---

## Requirements

- **OS:** Linux (Ubuntu 20.04+ recommended) or macOS. Windows users can use WSL.
- **GPU:** A modern NVIDIA GPU with CUDA support (RTX 30xx or newer), or Apple Silicon (M3 or newer).
- **RAM:** 16 GB minimum, 32 GB+ recommended.
- **Python:** 3.10 or higher.
- **Network:** A stable wired connection.
  - Public worker: outbound traffic on port `38752` must not be blocked.
  - Private setups: the computers must be able to reach each other on your network, and your firewall must allow the node and API ports.
- **Wallet (public worker only):** An Ethereum/Base wallet address to receive rewards.

---

## Step 1: Install dependencies

If Python or the CUDA drivers aren't installed:

```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv

# Verify CUDA is available (NVIDIA GPUs)
nvidia-smi
```

If `nvidia-smi` fails, install the drivers from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads) before continuing. On a Mac, nothing extra is needed beyond Python 3.10+.

## Step 2: Download the node package

Download the latest `tensorlink-node` archive from the [GitHub releases page](https://github.com/tensorlink-lab/tensorlink/releases). The same archive works on Linux and macOS. Once downloaded, extract the file. 
If you're using the command line (replace `0.X.X` with the version you downloaded):

```bash
tar -xzf tensorlink-node-v0.X.X.tar.gz && cd tensorlink-node
```

## Step 3: Configure your node

Open `config.json` and replace its contents with the config for your path.

### Master node (one computer)

A private master node coordinates jobs and runs the model on this computer's own memory by default. You don't need any workers.

```json
{
  "node": {
    "type": "validator",
    "mode": "private",
    "endpoint": true
  },
  "ml": {
    "trusted": false,
    "hosted_modules": true
  }
}
```

| Field | What to set |
|---|---|
| `node.type` | `"validator"`. This is the master node role. The default is `"worker"`, so don't skip it |
| `node.mode` | `"private"` keeps the node on your own network |
| `node.endpoint` | `true` serves the HTTP API on this computer |
| `ml.hosted_modules` | `true` lets the node run the model itself. This is the default |

**Reaching it from other devices.** The config above binds the API to `127.0.0.1`, so only this computer can use it. To reach it from your laptop or phone, add `"endpoint_url": "0.0.0.0"` to the `node` section and cap the memory it may use with `"max_memory_gb": 24` in `ml` (`0` means the whole device). Firewall the port first. See [Security](nodes.md#security-best-practices).

**Coordinator only.** If this machine should only coordinate and your GPU workers do all the compute, set `"hosted_modules": false`.

### Worker for your own cluster

Run this on each extra computer. It joins your master node and contributes its memory.

```json
{
  "node": { "type": "worker", "mode": "private" },
  "ml": { "trusted": false, "max_memory_gb": 24 }
}
```

Then, on the master node, list your workers in `node.priority_nodes` as `[IP, port]` pairs and restart it:

```json
"priority_nodes": [
  ["192.168.1.101", 38752],
  ["192.168.1.102", 38753]
]
```

| Field | What to set |
|---|---|
| `ml.max_memory_gb` | Cap on the memory the worker may use. Match your GPU's memory, or leave a little headroom for other programs. `0` means no cap. On Apple Silicon memory is shared with the rest of your system, so set a cap below your total |
| `ml.trusted` | Keep `false` unless every machine is yours and you need custom models. See [Private clusters](private-clusters.md) |

### Public worker (earn rewards)

Set your wallet address. The rest can stay as is for a standard public worker:

```json
{
  "node": {
    "type": "worker",
    "mode": "public",
    "endpoint": false,
    "priority_nodes": [],
    "logging": "INFO"
  },
  "chain": {
    "address": "0xYourWalletAddress",
    "mining": false,
    "mining_script": "path/to/mining.executable",
    "seed_validators": [
      ["tensorlink.ddns.net", 38752, "58ef79797cd451e19df4a73fbd9871797f9c6a2995783c7f6fd2406978a2ba2e"]
    ]
  },
  "ml": {
    "trusted": false,
    "max_memory_gb": 24
  }
}
```

| Field | What to set |
|---|---|
| `chain.address` | Your public wallet address, where rewards are sent. Never put a private key in this file |
| `chain.seed_validators` | How your node finds the public network. Keep the default entry |
| `ml.max_memory_gb` | Cap on the memory the worker may use, as above |
| `ml.trusted` | Keep `false` on public nodes so only verified Hugging Face models run |
| `chain.mining` | Set `true` to run a mining script during idle periods (optional) |

Every field is described in the [Configuration reference](configuration.md).

## Step 4: Start the node

```bash
./run-node.sh
```

The script creates a virtual environment, installs or upgrades `tensorlink`, reads the node type from `config.json` and starts your node. It checks for a newer release every time it starts, so the first run can take a few minutes. Stop it any time with `Ctrl+C`.

Already manage your own Python environment? From the same folder you can run `pip install tensorlink` and then `python run_node.py` instead.

## Step 5: Use it

- **Master node:** ask it to load a model and chat with it. Replace `localhost` with the computer's address if you opened it to your network:

  ```bash
  curl -X POST http://localhost:64747/v1/models/request \
    -H "Content-Type: application/json" \
    -d '{"hf_name": "Qwen/Qwen3-0.6B", "model_type": "causal", "time": 300}'
  ```

  Then check status and chat as shown in [Connecting over the HTTP API](nodes.md#connecting-over-the-http-api), or connect from Python with [Connecting from Python](nodes.md#connecting-from-python).
- **Private worker:** nothing to do. It receives work from your master node.
- **Public worker:** nothing to do. Once running, your node connects to the public network, receives job assignments and accrues rewards.

---

## Rewards

Public workers earn rewards to the wallet address in their config. Enter it in the [Smartnodes dashboard](https://smartnodes.ca/app) to view and claim them.

---

## Troubleshooting

If you hit a problem, open a [GitHub issue](https://github.com/tensorlink-lab/tensorlink/issues) with steps to reproduce, relevant node logs and any error messages.

| Problem | Fix |
|---|---|
| `nvidia-smi` not found | The CUDA drivers aren't installed. Follow the [NVIDIA CUDA installation guide](https://developer.nvidia.com/cuda-downloads) |
| Node fails to connect (public worker) | Check your internet connection and make sure no firewall blocks outbound traffic on port `38752` |
| Master node starts as a worker, or `run-node.sh` runs the wrong role | Check that `node.type` in `config.json` is `"validator"` |
| A client can't reach the master node | Confirm `endpoint_url` is `0.0.0.0` (not `127.0.0.1`) and that the firewall allows the API port (default `64747`) |
| The model never becomes `active` | Check the node logs. The usual cause is not enough memory. See [Nodes troubleshooting](nodes.md#troubleshooting) |
| Out-of-memory errors | Lower `max_memory_gb` to leave headroom for system processes |
| A setting seems ignored | Unknown keys in `config.json` are ignored with a warning in the log. Older guides used `max_vram_gb` and `crypto`; the current names are `max_memory_gb` and `chain` |
| Anything else | Join the [Discord](https://discord.gg) or open a GitHub issue |
