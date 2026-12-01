<p align="center">
  <img src="https://raw.githubusercontent.com/mattjhawken/tensorlink/main/docs/images/logo.png" alt="Logo" width="400" style="max-width:100%; border-radius:12px;">
</p>

<h3 align="center">Distributed PyTorch inference and training over pooled hardware</h3>

<p align="center">
  <img src="https://img.shields.io/github/v/release/mattjhawken/tensorlink?label=Latest%20Release&color=ff69b4" alt="Latest Release Version" />
  <img src="https://img.shields.io/github/downloads/mattjhawken/tensorlink/total?label=Node%20Downloads&color=e5e52e" alt="Node Downloads"/>
  <img src="https://img.shields.io/github/stars/mattjhawken/tensorlink?style=social" alt="GitHub Repo stars"/>
  <a href="https://discord.gg/aCW2kTNzJ2">
    <img src="https://img.shields.io/badge/Join%20Discord-5865F2?logo=discord&logoColor=white" alt="Join us on Discord"/>
  </a>
  <a href="https://smartnodes.ca/tensorlink/docs" target="_blank">
    <img src="https://img.shields.io/badge/Documentation-1d72b8?logo=readthedocs&logoColor=white" alt="Documentation"/>
  </a>
</p>

## Table of Contents

- [What is Tensorlink?](#what-is-tensorlink)
- [Quick Start](#quick-start)
- [Learn More](#learn-more)
- [Contributing](#contributing)

---

## What is Tensorlink?

Tensorlink is a Python library and node network for running PyTorch and Hugging Face models on hardware you choose.
It allows you to access open-source peer-to-peer AI services, or turn your home computer(s) into your own private AI 
service that your laptop, phone and apps can use remotely, with your data staying on your machines.

Models too large for a single computer are automatically split into segments and run across several, so you can pool 
the memory of machines you own, or tap into community GPUs, to run models none of them could hold alone. In Python, 
`DistributedModel` wraps a PyTorch or Hugging Face model and behaves like a normal `torch.nn.Module`, for inference 
and for training. An OpenAI-compatible HTTP API serves the same models to any app or device, with no GPU or Python needed on the client.

Choose where your data goes:

- **Private:** your own machines, isolated from the public network. This can be a single computer you reach remotely,
  or a cluster of several.
- **Public:** shared community GPUs, with rewards for the people who contribute them.
- **Hybrid** *(in development)*: a private cluster that overflows to public workers, with the start and end of the model
  kept on your own machine.

### Key Features

- **Run Large Models** - Automatic model splitting across the memory of every machine you pool, mixing GPU sizes and platforms (CUDA, Apple Silicon)
- **Native PyTorch & REST API** - Use models directly in Python or through OpenAI-compatible HTTP endpoints
- **One Computer Is Enough** - A private master node runs models on its own hardware, and workers are optional
- **Streaming Generation** - Token-by-token streaming for real-time responses
- **Privacy Controls** - Route queries exclusively to your own hardware, and keep parts of a model on your own machine
- **Distributed Training** - Fine-tune across machines with `DistributedOptimizer`
- **Earn Rewards** - Contribute GPU resources to the public network and get compensated

> **Early Access:** Tensorlink is under active development. APIs and internals may evolve.
> [Join our Discord](https://discord.gg/aCW2kTNzJ2) for updates, support, and roadmap discussions.

---

## Quick Start

There are three ways to use Tensorlink. Choose the one that fits:

- **[Distributed Models in Python](#distributed-models-in-python)** - run PyTorch/Hugging Face models directly from Python
- **[HTTP API](#http-api)** - OpenAI-compatible endpoints for distributed inference
- **[Run a Node](#run-a-node)** - host your own compute, or contribute your GPU and earn rewards

### Distributed Models in Python

**Installation**

```bash
pip install tensorlink
```

**Requirements:** Python 3.10+, PyTorch 2.7+, UNIX/macOS (Windows: use WSL). No GPU is required to use the public network.

**Inference**

```python
from tensorlink.ml import DistributedModel
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-14B"

model = DistributedModel(model=MODEL_NAME, training=False)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
inputs = tokenizer("Explain the theory of relativity.", return_tensors="pt")

outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

`DistributedModel` starts a user node for you and connects to the public network by default. Pass `training=False`
for inference, since the default is training mode.

**Use your own hardware instead.** Point it at your own node (see [Run a Node](#run-a-node)) with a `config.json`
next to your script:

```json
{
  "node": {
    "mode": "private",
    "priority_nodes": [["192.168.1.100", 38752]]
  }
}
```

The same file configures your nodes and the node `DistributedModel` starts, so there is one place to set things up.
You can also lend your own machine's memory to the model with `DistributedModel(..., host_memory_gb=8)`.

**Distributed Training**

```python
from tensorlink.ml import DistributedModel

model = DistributedModel(model="Qwen/Qwen3-14B", training=True)
optimizer = model.create_optimizer(optimizer_type="adamw", lr=1e-4, weight_decay=0.01)

# Training loop works like standard PyTorch
outputs = model(**inputs, labels=inputs["input_ids"])
outputs.loss.backward()
optimizer.step()
optimizer.zero_grad()
```

Training suits private clusters best, since it moves more data and depends on stable, low-latency links.

> For private clusters, keeping the start and end of a model on your machine, saving models, and the full parameter reference, see [**PyTorch Integration**](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/torch-integration.md).

---

### HTTP API

Access models over HTTP, through the public network or your own node. The API is OpenAI-compatible and needs no GPU or Python on the client side.

**Request a model, then chat** (public network, through a seed node)

```python
import requests

BASE = "https://tensorlink.ddns.net/tensorlink"

# Ask the network to load the model, then wait until its status is "active"
requests.post(f"{BASE}/v1/models/request", json={
    "hf_name": "Qwen/Qwen2.5-7B-Instruct",
    "model_type": "causal",
    "time": 300,
})
print(requests.get(f"{BASE}/v1/models/status", params={"model": "Qwen/Qwen2.5-7B-Instruct"}).json())

response = requests.post(
    f"{BASE}/v1/chat/completions",
    json={
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What are the benefits of distributed computing?"}
        ],
        "max_tokens": 150,
        "stream": False,
    }
)
print(response.json()["choices"][0]["message"]["content"])
```

**Your own node.** Run a master node with `endpoint` enabled and swap the base URL for its address, for example
`http://localhost:64747` or `http://192.168.1.100:64747`. The requests are identical.

> For all endpoints, streaming, the responses API, and model preloading, see [**API reference**](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/api.md).

---

### Run a Node

There are two kinds of node, and which one you run depends on your goal:

- **Master node** (`"type": "validator"`): coordinates jobs, serves the HTTP API, and by default **runs models on its
  own hardware**. If you have one computer, this is the only node you need. Add workers later for more memory.
- **Worker** (`"type": "worker"`): lends its GPU to a master node, either your own or the public network's. A public
  worker earns rewards.

1. Download the latest `tensorlink-node` from [Releases](https://github.com/mattjhawken/tensorlink/releases)
2. Edit `config.json` for your setup
3. Run `./run-node.sh`

The default config runs a public worker, where your GPU processes network jobs and earns rewards on the public network
via [Smartnodes](https://smartnodes.ca). For a private master node on one computer, change the node section to:

```json
{
  "node": { "type": "validator", "mode": "private", "endpoint": true }
}
```

> Step-by-step setup for every case is in the [**Node Quickstart**](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/node-quickstart.md). For how the setups fit together, see [**Nodes**](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/nodes.md).

---

## Learn More

| Resource                                                                                                          | Description                                                          |
|-------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------|
| [Documentation Overview](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/README.md)                   | What Tensorlink is, main components, and current limitations         |
| [PyTorch Integration](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/torch-integration.md) | `DistributedModel`, `DistributedOptimizer`, private clusters, training |
| [API Reference](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/api.md)                | HTTP endpoints, parameters, and examples                             |
| [Node Quickstart](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/node-quickstart.md)  | Run a master node, a private worker, or a public worker              |
| [Nodes](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/nodes.md)                      | How master nodes and workers fit together, and the four setups       |
| [Configuration](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/use-tensorlink/configuration.md)      | Every `config.json` setting                                          |
| [Architecture](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/architecture.md)                       | Node roles, request flow, and deployment topologies                  |
| [Whitepaper](https://github.com/tensorlink-lab/tensorlink/tree/main/docs/LITEPAPER.md)                            | Technical design, security model, and the Smartnodes economy         |
| [Discord Community](https://discord.gg/aCW2kTNzJ2)                                                                | Get help and connect with developers                                 |
| [Live Demo](https://tensorlink.io)                                                                                | Try a chatbot powered by Tensorlink                                  |

---

## Contributing

Read our [contribution guide](https://github.com/mattjhawken/tensorlink/blob/main/.github/CONTRIBUTING.md).

Tensorlink is released under the [MIT License](LICENSE).