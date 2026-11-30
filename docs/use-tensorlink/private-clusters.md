# Private Clusters and Custom Models

Use a private cluster when you need to run custom PyTorch architectures, keep data on infrastructure you control, or pick exactly which machines do the work. A private cluster can be as small as one remote machine.

This page covers connecting to a cluster from Python. To set up the cluster itself, see the [Node Quickstart](node-quickstart.md) and [Nodes](nodes.md) (a single master node, or a master node plus workers), and [Configuration](configuration.md). To run a worker for the public network, see [Public worker](node-quickstart.md#public-worker-earn-rewards).

---

## Connect to a private cluster

You need the validator's IP address and node port, for example `192.168.1.100` and `38752`. Pick whichever method suits you.

### Option A: a `config.json` next to your script

The user node that `DistributedModel` starts reads it, so there is no node code to write:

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

model = DistributedModel(
    model="Qwen/Qwen2.5-7B-Instruct",
    training=False,
)
```

### Option B: create the user node yourself

```python
from tensorlink.ml import DistributedModel
from tensorlink.nodes import User, UserConfig

node = User(
    UserConfig(
        priority_nodes=[["192.168.1.100", 38752]]  # your validator's IP and port
    )
)

model = DistributedModel(
    model="Qwen/Qwen2.5-7B-Instruct",
    training=False,
    node=node,
)
```

Settings you pass to `User` directly take priority over `config.json`.

If you do neither, `DistributedModel` starts its own user node and connects to the public network.

### `UserConfig` parameters

| Parameter | Description |
|---|---|
| `priority_nodes` | List of `[IP, port]` pairs for explicit validator connections |
| `upnp` | Enable UPnP automatic port forwarding. Turn it off for local and private setups |
| `local_test` | Restrict connections to localhost, for testing |

Other `DistributedModel` options, such as lending your own machine's memory to the job, are covered in [PyTorch Integration](torch-integration.md).

---

## Local testing

Run everything on one machine without touching the network:

```python
from tensorlink.ml import DistributedModel
from tensorlink.nodes import User, UserConfig

node = User(
    UserConfig(
        upnp=False,
        local_test=True,
        priority_nodes=[["127.0.0.1", 38752]],
    )
)

model = DistributedModel(model="gpt2", training=False, node=node)
```

Or set `"mode": "local"` under `node` in `config.json` instead of building the node.

---

## Custom models

Custom PyTorch architectures run only on private clusters, in trusted mode:

```python
import torch
from tensorlink.ml import DistributedModel
from tensorlink.nodes import User, UserConfig
from custom_model import CustomModel

node = User(UserConfig(priority_nodes=[["192.168.2.42", 38752]]))

model = DistributedModel(
    model=CustomModel(),   # or a path to model weights
    training=False,
    trusted=True,          # required for custom architectures
    node=node,
)

outputs = model(torch.randint(0, 50000, (1, 128)))
```

**Requirements**

- Every worker in the cluster must set `"trusted": true` in its `config.json`.
- The model must be serializable, with no complex external dependencies.
- The model's `forward()` method defines the distributed compute graph.

> **Why not on the public network?** Trusted mode allows arbitrary code execution on workers, so custom models can't run on the public network. Secure public support is planned. **Never enable `trusted: true` on public nodes.** See [Configuration → Security](configuration.md#security).

---

## Using the HTTP API with a private cluster

A private validator can also expose the [Inference API](api.md) to your own apps, with `endpoint: true` in its `config.json`. See [Nodes](nodes.md#connecting-over-the-http-api) for an example.
