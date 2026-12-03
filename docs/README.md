# Overview

**Tensorlink: Distributed model and networking infrastructure for PyTorch and Hugging Face**

Tensorlink is a Python library and computational platform for remote access to PyTorch models, allowing you to connect
to models hosted on machines through native PyTorch integrations or an OpenAI-compatible API. It also enables seamless
distributed execution of models across pooled computers. Nodes can combine their memory to host models larger than
any single computer can hold across any platform (CUDA, Apple Silicon, AMD, etc.), and Tensorlink handles partitioning,
routing, and execution behind the scenes.

Tensorlink supports three main deployment modes:
- **Private:** your own machines, isolated from the public network. This can be a single remote machine or a cluster.
- **Public:** shared community GPUs, with rewards for the people who contribute them.
- **Hybrid:** a private cluster that can overflow to public workers when it needs more capacity. Input pre-processing and output post-processing stay on your private nodes, so public workers only handle intermediate computation and never see the raw inputs or outputs.
  - Combine with custom adapters on your private nodes for stronger privacy in hybrid public/private setups.

---

## Quickstart

Pick the path that matches what you want to do.

| Goal                                                        | Start here                                                                        |
|-------------------------------------------------------------|-----------------------------------------------------------------------------------|
| Access Hugging Face models through an OpenAI-compatible API | [API reference](use-tensorlink/api.md)                                            |
| Run PyTorch models directly in Python                       | [PyTorch Integration](use-tensorlink/torch-integration.md)                        |
| Run my own compute: one computer, or several pooled together (set up your master node first) | [Node Quickstart](use-tensorlink/node-quickstart.md)                              |
| Earn rewards by contributing my GPU to the public network   | [Worker quickstart](use-tensorlink/node-quickstart.md#public-worker-earn-rewards) |
| Node `config.json` settings                                 | [Configuration](use-tensorlink/configuration.md)                                  |

---

## What you can do with Tensorlink

- **Host a private API on your own hardware.** Serve models from one or more personal computers to your own apps through an OpenAI-compatible endpoint, with your data staying on your infrastructure. One validator is enough to get started.
- **Run models beyond your local VRAM.** Distribute larger models across several GPUs on a network, and optionally lend your own machine's memory to the job too.
- **Build apps without per-token cloud bills.** Use the public API or low-cost private infrastructure for chatbots, services, and agent workflows.
- **Fine-tune across machines.** Train with gradient synchronization across workers (see [PyTorch Integration](use-tensorlink/torch-integration.md#training-with-distributedoptimizer)).
- **Earn rewards for idle compute.** Contribute a gaming rig or workstation to the public network and earn rewards through a blockchain-based rewards and payments system (see [Smartnodes](https://github.com/tensorlink-lab/smartnodes-core)).

### Main Components

| Component | What it is | Docs |
|---|---|---|
| **HTTP API** | OpenAI-compatible chat completions and embeddings, plus model management and network endpoints | [API reference](use-tensorlink/api.md), [Network endpoints](use-tensorlink/network-api.md) |
| **`DistributedModel`** | A wrapper that makes a remote, sharded model look like a normal `torch.nn.Module` | [PyTorch Integration](use-tensorlink/torch-integration.md) |
| **`DistributedOptimizer`** | Gradient aggregation and synchronized parameter updates across workers | [Training](use-tensorlink/torch-integration.md#training-with-distributedoptimizer) |
| **Nodes** | Workers run the model on GPUs, validators coordinate jobs and serve the API, and user nodes request jobs | [Nodes](use-tensorlink/nodes.md), [Architecture](architecture.md) |
| **`config.json`** | One file that configures worker and validator nodes, and the node that `DistributedModel` starts for you | [Configuration](use-tensorlink/configuration.md) |

### Current limitations

> **Early release.** Tensorlink is in active development. Expect bugs, performance variation, and limited public capacity until the 1.0 release.

- **Models:** The public network supports open-source Hugging Face models that don't require API keys or gated access.
- **Custom models:** Custom PyTorch architectures run only in trusted mode on private networks. Public support depends on a secure serialization mechanism that isn't built yet. See [Private clusters](use-tensorlink/private-clusters.md).
- **Capacity:** With few public workers, models can fail to find enough compute. Running a private worker or [contributing your GPU](use-tensorlink/node-quickstart.md#public-worker-earn-rewards) helps.
- **Latency:** Internet latency and connection quality matter a lot for distributed execution over P2P. Ethernet and a fiber optic service (when running over WAN) are optimal for running a node.
- **Platforms:** Linux and macOS, with Windows through WSL. Python 3.10+ and PyTorch 2.3+.
