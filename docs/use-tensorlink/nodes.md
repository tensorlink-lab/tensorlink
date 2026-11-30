# Nodes: Setup and Network Configurations

*Set up your master node, add workers if you want them, and connect from the API or from Python.*

Tensorlink's node system lets you run models on your own computers, or on the public network over the internet. This page explains the node types and the setups you can build, and how to reach each one. To get a node running step by step, use the [Node Quickstart](node-quickstart.md). For every `config.json` setting, see [Configuration](configuration.md). For how the pieces fit together, see [Architecture](../architecture.md).

> **Just want to get a node running?** Go to the [Node Quickstart](node-quickstart.md). To donate your GPU to the public network you don't need a master node: see [Public worker](node-quickstart.md#public-worker-earn-rewards).

Currently, nodes use UPnP to tunnel across networks, while hole punching and perhaps Tailscale are being considered for a future release. Public nodes communicate through a peer-to-peer network secured by smart contracts, enabling a reliable rewards and payments system for node operators.

---

## Node types and roles

### Master node (validator)

Every setup you run yourself starts with one **master node**. In the config it is a node with `"type": "validator"`. It is the one node every other node and client talks to, whether you have one computer or twenty.

A master node:

- Decides how a model is split, and which worker gets which part
- Routes inference and training requests
- Can expose an HTTP API (`endpoint`)
- Can **run model compute itself**, using its own GPU or unified memory, with or without workers
- Validates job authenticity and manages network security

Because it can also run compute, one computer is a complete setup. See [Setup 1](#setup-1-master-node-validator).

### Workers

Workers run the model on GPU hardware. They hold model weights, compute forward and backward passes and gradients, and process the requests the master node assigns them. Add them when one computer isn't enough memory (see [Setup 2](#setup-2-add-workers)), or run one on its own to earn rewards on the public network (see [Setup 4](#setup-4-public-worker-earn-rewards)).

### Users

User nodes request jobs and talk to workers through `DistributedModel`. A user node is started automatically inside `DistributedModel.__init__`, so you don't need to set one up for normal client use. It follows the same `config.json` as your other nodes (see [Connecting from Python](#connecting-from-python)).

---

## Choose a setup

| I want to... | Setup |
|---|---|
| Run models on my own computer, and reach them from my other devices or apps (start here) | [Setup 1: Master node](#setup-1-master-node-validator) |
| Pool more computers into the same setup | [Setup 2: Add workers](#setup-2-add-workers) |
| Use my own cluster, and overflow to public workers when it fills up | [Setup 3: Hybrid](#setup-3-hybrid-private-cluster-with-public-overflow) |
| Earn rewards with my GPU | [Setup 4: Public worker](#setup-4-public-worker-earn-rewards) |

Every setup is the same three steps: edit `config.json`, start the node, then connect to it from the [API](#connecting-over-the-http-api) or from [Python](#connecting-from-python). Setups 2 and 3 build on the master node from Setup 1.

---

## Installing the node software

Download the latest `tensorlink-node` package from the [GitHub releases page](https://github.com/tensorlink-lab/tensorlink/releases), edit `config.json` and run `./run-node.sh`. The [Node Quickstart](node-quickstart.md) walks through requirements, installation and startup for each setup.

`run-node.sh` reads the node type from `config.json`, so the same package runs a master node or a worker. If you manage your own Python environment, `pip install tensorlink` and `python run_node.py` from the folder that holds `config.json` do the same thing. To use a config file somewhere else, set `TENSORLINK_CONFIG=/path/to/config.json` first.

---

## Setup 1: Master node (validator)

Start here for any private setup. If you have one computer, this is the only node you run: **a private master node runs model compute on its own hardware by default.** If you have more computers, you run this node and then [add workers](#setup-2-add-workers).

### What should your master node do?

Three settings under `ml` decide how much compute the master node runs itself:

| You want | Settings | Result |
|---|---|---|
| **Run models on this computer** (the default, and the right choice for a single computer) | `hosted_modules: true` | The master node coordinates and runs the model on its own memory |
| **Coordinate only**, with workers doing all the compute | `hosted_modules: false` | The master node never loads model weights. Jobs need workers |
| **Coordinate and run the start and end of each model**, with workers handling the middle | `hosted_modules: true`, `host_fill: true`, plus workers | Fewer hops between machines. At least one piece always stays on a worker |

With `hosted_modules: true` and `host_fill: false` (the defaults), the master node hosts the pieces a job asks it to host. With no workers connected, that is the whole model, so a lone master node serves models by itself.

### The default config

If you only change what's needed, these are the defaults that apply:

| Setting | Default | What it means for a single computer |
|---|---|---|
| `node.type` | `"worker"` | **Set this to `"validator"`.** The default is a worker, not a master node |
| `node.mode` | `"private"` | Stays on your own network |
| `ml.hosted_modules` | `true` | The master node runs compute |
| `ml.max_memory_gb` | `0` | No cap: it may use the whole device. Set a number if you use the computer for other things |
| `ml.max_module_gb` | `0.5` | Cap on the size of each piece the master node hosts. It applies to the legacy splitter used as a fallback. If a model is rejected, raise it |
| `node.endpoint` | `false` | **Turn this on** if you want the HTTP API |

### A single computer

Use this when you have one capable computer, such as a desktop, a GPU server or a Mac with a lot of unified memory.

**Config for the same machine only.** Python scripts and the API on the same computer can use it. The API is bound to `127.0.0.1`, so nothing else on the network can reach it:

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

**Config for reaching it from other devices.** Bind the API to all interfaces and cap the memory it may use:

```json
{
  "node": {
    "type": "validator",
    "mode": "private",
    "endpoint": true,
    "endpoint_url": "0.0.0.0",
    "endpoint_port": 64747
  },
  "ml": {
    "trusted": false,
    "hosted_modules": true,
    "max_memory_gb": 24
  }
}
```

- `endpoint: true` serves the HTTP API. `0.0.0.0` makes it reachable from other machines (see [Security](#security-best-practices)).
- `hosted_modules: true` lets the master node load model pieces itself. This is what makes a one-computer setup work, and it is already the default.
- `max_memory_gb` caps the memory the master node may spend on models. `0` means the whole device.
- `max_module_gb` caps the size of each piece the master node hosts when the legacy splitter is used. Raise it if a large model is rejected.

Step-by-step instructions are in the [Node Quickstart](node-quickstart.md#master-node-one-computer). Start it with `./run-node.sh`, then connect over the [HTTP API](#connecting-over-the-http-api) or from [Python](#connecting-from-python).

### A coordinator only

If the master node should only coordinate, for example a small always-on machine in front of GPU workers, turn hosting off:

```json
{
  "node": {
    "type": "validator",
    "mode": "private",
    "endpoint": true,
    "endpoint_url": "0.0.0.0"
  },
  "ml": {
    "trusted": false,
    "hosted_modules": false
  }
}
```

With hosting off, `max_memory_gb`, `max_module_gb` and `host_fill` have no effect, and every model needs workers (see [Setup 2](#setup-2-add-workers)).

---

## Setup 2: Add workers

When one computer isn't enough memory, add workers. Each extra computer, or each extra GPU, runs a worker. The master node splits models across the workers by memory, so machines of different sizes can be mixed freely. Nothing changes for the people or programs that use it.

**Master node** (`config.json`). The same as Setup 1, plus your workers in `priority_nodes`:

```json
{
  "node": {
    "type": "validator",
    "mode": "private",
    "endpoint": true,
    "endpoint_url": "0.0.0.0",
    "endpoint_port": 64747,
    "priority_nodes": [
      ["192.168.1.101", 38752],
      ["192.168.1.102", 38753]
    ]
  },
  "ml": {
    "trusted": false,
    "hosted_modules": true,
    "max_memory_gb": 0,
    "host_fill": false
  }
}
```

**Each worker** (`config.json`; see the [Node Quickstart](node-quickstart.md#worker-for-your-own-cluster) for the full steps):

```json
{
  "node": { "type": "worker", "mode": "private" },
  "ml": { "trusted": false, "max_memory_gb": 24 }
}
```

- List your workers in the master node's `priority_nodes` as `[IP, port]` pairs. Workers on a private network also discover the master node automatically.
- Set `max_memory_gb` on each worker to cap its memory. Leave headroom for the rest of your system, especially on Apple Silicon where memory is shared.
- **Should the master node host part of the model too?** It can, if it has spare memory.
  - With `host_fill: false` (the default), the master node hosts pieces only when a job asks it to. Models that don't fit on the workers are rejected.
  - With `host_fill: true`, the master node keeps as many layers as fit within `max_memory_gb` at the start and end of the model, which means fewer hops between machines. At least one piece always stays on a worker.
  - With `hosted_modules: false`, it only coordinates.

### Layouts

**One device running both roles**

```
Device (192.168.1.100)
  ├── Master node  (API endpoint)
  └── Worker node  (24 GB VRAM)
```

Run each role from its own copy of the node folder, each with its own `config.json`. You rarely need this: a master node with hosting on already uses the computer's own memory.

**A private LAN cluster**

```
Master node (192.168.1.100)
    ├── Worker 1 (192.168.1.101)  24 GB VRAM
    ├── Worker 2 (192.168.1.102)  12 GB VRAM
    └── Worker 3 (192.168.1.103)  24 GB VRAM
```

A dedicated master node coordinates multiple workers, and models are sharded across their combined memory.

---

## Setup 3: Hybrid (private cluster with public overflow)

> **In development.** Hybrid mode is not yet supported end to end. The pieces described here (a master node in `public` mode, your own workers, and keeping the start and end of the model local) exist separately, but the combined setup is still being built and may change. Setups 1, 2 and 4 are the ones to rely on today.

```
Private Cluster
  └── Master node (192.168.1.100) → Public Network
        ├── Local Worker 1 (192.168.1.101)
        ├── Local Worker 2 (192.168.1.102)
        └── Public Workers (global network)
```

Run your master node in `public` mode and your own workers alongside it. A public master node needs the same `chain` section as a public worker (see [Setup 4](#setup-4-public-worker-earn-rewards)). Planned behavior: workloads overflow to community workers when local capacity runs out. Keep the first and last parts of the model on your own machine so public workers never see raw inputs or outputs, using `host_pre_units` and `host_post_units` from the client (see [PyTorch Integration](torch-integration.md#keep-the-start-and-end-on-your-machine)).

---

## Setup 4: Public worker (earn rewards)

Contribute your GPU to the public network and earn token rewards for inference and training jobs. This is the one setup with no master node of your own, because public jobs are coordinated by the network's validators. The full walkthrough, including wallet setup, is in the [Node Quickstart](node-quickstart.md#public-worker-earn-rewards). The config looks like this:

```json
{
  "node": { "type": "worker", "mode": "public" },
  "chain": {
    "address": "0xYourWalletAddress",
    "seed_validators": [
      ["tensorlink.ddns.net", 38752, "58ef79797cd451e19df4a73fbd9871797f9c6a2995783c7f6fd2406978a2ba2e"]
    ]
  },
  "ml": { "trusted": false, "max_memory_gb": 24 }
}
```

- `seed_validators` is how a public node finds the network. Keep the entry above.
- `trusted: false` accepts only verified Hugging Face models. Never enable `trusted` on a public node.
- `max_memory_gb` caps how much memory the worker may use. `0` means no cap.

---

## Connecting over the HTTP API

Point any OpenAI-compatible client at the master node's `endpoint_url` and `endpoint_port`. Request a model once, then use it:

```bash
# 1. Ask the master node to load a model
curl -X POST http://MASTER_IP:64747/v1/models/request \
  -H "Content-Type: application/json" \
  -d '{"hf_name": "Qwen/Qwen3-0.6B", "model_type": "causal", "time": 300}'

# 2. Check that it is ready (the status should become "active")
curl "http://MASTER_IP:64747/v1/models/status?model=Qwen/Qwen3-0.6B"

# 3. Chat with it
curl http://MASTER_IP:64747/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Hello"}]}'
```

Every field is described in the [API reference](api.md).

---

## Connecting from Python

`DistributedModel` starts a user node for you. By default it connects to the public network. To point it at your own master node, choose whichever of these suits you.

**Option A: a `config.json` next to your script (no extra code).** The implicit user node reads it:

```json
{
  "node": {
    "mode": "private",
    "priority_nodes": [["192.168.1.100", 38752]]
  }
}
```

```python
from tensorlink.ml import DistributedModel

model = DistributedModel(model="Qwen/Qwen3-0.6B", training=False)
```

**Option B: build the user node yourself.** Explicit `User` settings always win over `config.json`:

```python
from tensorlink.ml import DistributedModel
from tensorlink.nodes import User, UserConfig

node = User(UserConfig(priority_nodes=[["192.168.1.100", 38752]]))
model = DistributedModel(model="Qwen/Qwen3-0.6B", training=False, node=node)
```

**Option C: point at a specific config file:**

```python
model = DistributedModel(model="Qwen/Qwen3-0.6B", training=False, config_path="/path/to/config.json")
```

**Local testing (everything on one machine):**

```python
node = User(UserConfig(upnp=False, local_test=True, priority_nodes=[["127.0.0.1", 38752]]))
model = DistributedModel(model="gpt2", training=False, node=node)
```

| `UserConfig` parameter | Description |
|---|---|
| `priority_nodes` | List of `[IP, port]` pairs for explicit master node connections |
| `upnp` | Enable UPnP for automatic port forwarding (disable for local/private) |
| `local_test` | Force localhost-only connections for testing |

A `DistributedModel` can also lend **your own machine's memory** to the model, in addition to the workers'. This is off by default. See [PyTorch Integration](torch-integration.md#use-your-own-memory-too). For custom models, see [Private clusters](private-clusters.md).

---

## Running nodes from Python

You can also start nodes from your own code instead of `config.json`, which is useful in tests and notebooks:

```python
from tensorlink.nodes import Validator, ValidatorConfig, Worker, WorkerConfig

validator = Validator(
    config=ValidatorConfig(
        upnp=False, local_test=True, on_chain=False,
        endpoint=True, endpoint_url="127.0.0.1",
        max_memory_gb=1.8,
    ),
    enable_hosting=True,
    max_module_gb=1.6,
)

worker = Worker(
    config=WorkerConfig(upnp=False, local_test=True, on_chain=False, max_memory_gb=1.1),
)
```

Settings that aren't constructor arguments, such as `host_fill`, are still read from the shared config. A master node started from Python reads the `config.json` in its working directory, or the file named by `TENSORLINK_CONFIG`. You can also override any single setting with an environment variable, e.g. `TENSORLINK_ML_HOST_FILL=1` (see [Configuration](configuration.md#environment-variables)).

---

## Security best practices

**Never enable `trusted: true` on public nodes.** This allows arbitrary code execution. Enable it only on infrastructure you fully control. Public workers must always use `trusted: false`.

**Firewall private endpoints.** Binding to `0.0.0.0` exposes the API on all network interfaces. Use firewall rules to restrict access to trusted IP ranges, and put a reverse proxy with authentication in front of it if it leaves a trusted network.

**Cap what your nodes may use.** `max_memory_gb: 0` means "the whole device". On a public master node or a shared machine, set a real number.

**Protect your wallet keys.** `config.json` only needs your public wallet address for reward distribution. Never put a private key in it.

---

## Troubleshooting

| Problem | What to check |
|---|---|
| The model never becomes `active`, or the request is rejected | Check the node logs. The usual cause is not enough memory: add a worker, raise a worker's `max_memory_gb`, set `ml.host_fill: true` on a master node with spare memory, or raise `ml.max_module_gb` if the legacy splitter rejects the model |
| A client can't reach the master node | Confirm `endpoint_url` is `0.0.0.0` (not `127.0.0.1`), and that the firewall allows the API port (default `64747`) and the node port |
| Python connects to the public network instead of my cluster | The implicit node defaults to the public network. Set `"mode": "private"` and `priority_nodes` in a `config.json` beside your script, or pass `node=User(...)` |
| A setting in `config.json` has no effect | Unknown keys are ignored with a warning in the log. Check the spelling against [Configuration](configuration.md) |

---

## Next steps

- [Node Quickstart](node-quickstart.md): set up a master node or worker step by step
- [Configuration](configuration.md): every `config.json` setting
- [PyTorch Integration](torch-integration.md) and [Private clusters](private-clusters.md)
- Download the latest node software from the [GitHub releases page](https://github.com/tensorlink-lab/tensorlink/releases)
- Join the Discord community for help with node setup and configuration
