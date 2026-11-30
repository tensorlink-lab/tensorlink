# Architecture

**This page covers how all Tensorlink components fit together.**

---

## Node types

### Workers

Workers run the model on GPU hardware. They hold model weights, compute forward and backward passes, calculate gradients during training and process inference requests assigned by validators.

To run one, see the [Node Quickstart](use-tensorlink/node-quickstart.md#worker-for-your-own-cluster) (private) or [Public worker](use-tensorlink/node-quickstart.md#public-worker-earn-rewards).

### Validators

Validators coordinate jobs. They decide how to shard a model and which workers get which modules, route requests to workers, validate job authenticity and manage network topology. A validator can also host some modules itself and can optionally expose the HTTP API. In private setups we call yours the **master node**: it is the one node every worker and client connects to, and by default it also runs model compute itself.

To run one, see the [Node Quickstart](use-tensorlink/node-quickstart.md#master-node-one-computer).

### Users

User nodes request jobs and talk to workers through `DistributedModel`. They start automatically inside `DistributedModel`, so Python clients need no manual setup, and they follow the same `config.json` as other nodes. To control which validator a client uses, see [Connecting from Python](use-tensorlink/nodes.md#connecting-from-python).

A single device can run more than one role. For example, one machine can be both validator and worker.

---

## How a request flows

1. A client sends a request to a validator's HTTP API (or a Python client submits a job through a user node).
2. If no job for that model exists, the validator creates one. It decides how to shard the model and assigns modules to workers. Modules it doesn't offload are hosted on the validator.
3. Workers load their assigned modules and report back. The model becomes `active` once everything is loaded. While that's happening the API returns `503`, and [`/v1/models/status`](use-tensorlink/api.md#check-model-status) shows per-module progress.
4. Generation requests are routed through the validator to the workers holding the model's layers. Activations pass between workers in a pipeline.
5. The result returns to the client, as a single response or a token stream.

---

## Deployment modes

| Mode | Use it for | How |
|---|---|---|
| **Public** | Shared compute from the global network. Workers earn rewards through the Smartnodes blockchain layer | Default for `DistributedModel`. Nodes use `"mode": "public"` |
| **Private** | Sensitive workloads, custom models and full control over which machines do the work | `"mode": "private"` on nodes, with `priority_nodes` set on clients |
| **Local** | Offline development and testing on one machine | `"mode": "local"` in `config.json`, or `UserConfig(local_test=True)`. See [Private clusters](use-tensorlink/private-clusters.md#local-testing) |

Public nodes communicate over a peer-to-peer network secured by smart contracts.

---

## Common topologies

### Single validator

```
Validator (192.168.1.100)
  └── hosts the model on its own memory, with the API endpoint
```

One machine serves models by itself. The validator hosts the modules it doesn't hand to workers, so with no workers it hosts all of them.

### Single device (validator + worker)

```
Device (192.168.1.100)
  ├── Validator node  (API endpoint)
  └── Worker node     (24 GB VRAM)
```

One machine exposes the API and runs models locally, with the worker holding the weights.

### Private LAN cluster

```
Validator (192.168.1.100)
    ├── Worker 1 (192.168.1.101)  24 GB VRAM
    ├── Worker 2 (192.168.1.102)  12 GB VRAM
    └── Worker 3 (192.168.1.103)  24 GB VRAM
```

A dedicated validator coordinates several workers, and models are sharded across their combined VRAM. This is the best setup for training.

### Hybrid public and private

```
Private cluster
  └── Validator (192.168.1.100) → Public network
        ├── Local worker 1 (192.168.1.101)
        ├── Local worker 2 (192.168.1.102)
        └── Public workers (global network)
```

The validator uses your local workers first and can overflow to community resources when local capacity runs out.

For a worked configuration of each role, see [Configuration](use-tensorlink/configuration.md).
