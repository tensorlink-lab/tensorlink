# PyTorch Integration

*Run and train Hugging Face or PyTorch models across Tensorlink workers from Python.*

`DistributedModel` and `DistributedOptimizer` behave like native PyTorch components while the work runs on remote GPU workers. Worker discovery, sharding, forward and backward propagation, and tensor routing happen behind the scenes, so your code works with what looks like a standard `torch.nn.Module`.

This page covers running models and training them. For your own machines, see [Nodes](nodes.md). For custom architectures, see [Private clusters](private-clusters.md).

---

## Requirements

- Linux or macOS (Windows through WSL)
- Python 3.10+ and PyTorch 2.3+
- No local GPU is needed to run as a client. A modern NVIDIA GPU or Apple Silicon is needed only to [run your own node](node-quickstart.md). AMD, Intel and multi-GPU setups haven't been thoroughly tested.

## Install

Use a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install tensorlink
```

If PyTorch isn't already installed, pip may install a CPU-only build. For GPU workers, install PyTorch first with the right CUDA version:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

See the [PyTorch install guide](https://pytorch.org/get-started/locally/) for other configurations. If installation fails, upgrade pip and retry.

---

## Running models with `DistributedModel`

`DistributedModel` is the main interface for running models on Tensorlink. It accepts a Hugging Face model name, a custom PyTorch module, or a path to weights that exceed your local VRAM.

### Basic usage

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

By default, creating a `DistributedModel` starts a node in the background and connects to the public Tensorlink network. To use your own validator or cluster instead, see [Connect to your own cluster](#connect-to-your-own-cluster).

### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `str` \| `nn.Module` | required | Hugging Face model name, a PyTorch module, or a path to model weights |
| `training` | `bool` | `True` | Enables gradient synchronization and distributed optimizer creation. Pass `training=False` for inference. See [Training](#training-with-distributedoptimizer) |
| `device` | `str` | auto | Device for the part of the model on your machine. Auto-detects CUDA, otherwise CPU. Workers without compatible hardware are filtered out automatically |
| `trusted` | `bool` | `False` | Required for custom user-supplied architectures. Workers must also set `trusted: true` |
| `node` | `User` \| `None` | `None` | The user node to connect through. `None` starts one that follows your `config.json`, joining the public network unless the config says otherwise |
| `host_memory_gb` | `float` \| `"auto"` | `0` (off) | Memory your own machine lends to hosting part of the model. See [Use your own memory too](#use-your-own-memory-too) |
| `host_fill` | `bool` | `True` | Use that memory to host as many extra layers as fit |
| `host_pre_units`, `host_post_units` | `int` | `0` | Keep the first and last units of the model on your machine, for privacy. See [Keep the start and end on your machine](#keep-the-start-and-end-on-your-machine) |
| `config_path` | `str` \| `False` | `None` | A specific `config.json` to use. `False` ignores all config files |

Arguments you leave out are read from the `user` section of `config.json`, then from built-in defaults. See [Configuration](configuration.md#user).

### Generation

`model.generate()` accepts the standard Hugging Face generation parameters:

```python
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.95,
    top_k=50,
    do_sample=True,
    num_return_sequences=1,
)
```

### Connect to your own cluster

To use your own validator instead of the public network, point the implicit user node at it with a `config.json` beside your script, with no extra code:

```json
{
  "node": {
    "mode": "private",
    "priority_nodes": [["192.168.1.100", 38752]]
  }
}
```

You can also build the node yourself (`node=User(UserConfig(...))`). Both work for a single remote validator and for a validator with several workers. See [Nodes](nodes.md#connecting-from-python) and [Private clusters](private-clusters.md).

### Use your own memory too

A model is normally split across workers only. If your own machine has spare memory, such as a large GPU or unified memory, it can host some of the layers too. That means fewer hops between machines. This is off by default.

```python
model = DistributedModel(
    model=MODEL_NAME,
    training=False,
    host_memory_gb=8,        # lend up to 8 GB, or "auto" for half of the device's memory
)
```

- Layers are kept at the start and end of the model on your machine, as many as fit in `host_memory_gb`.
- At least one piece always stays on a worker.
- With `host_memory_gb="auto"`, `host_memory_fraction` (default `0.5`) sets the share of the device's memory to use. On CUDA it never exceeds 90% of the free memory.
- Set `host_fill=False` to turn the extra layers off while keeping the memory setting.

To turn it on for every script on the machine, put it in `config.json` instead:

```json
{
  "user": { "host_memory_gb": "auto", "host_memory_fraction": 0.5 }
}
```

### Keep the start and end on your machine

For privacy, `host_pre_units` and `host_post_units` keep the first and last units of the model (the embedding and the layers next to it, and the output layers) on your own device. Workers then never see the raw inputs or the final outputs.

```python
model = DistributedModel(
    model=MODEL_NAME,
    training=False,
    host_pre_units=2,
    host_post_units=2,
)
```

If the network can't honour this, the job fails instead of silently running without the guarantee. These act as the minimum that stays on your machine, and `host_memory_gb` can add more on top. This is the setup used for the hybrid mode described in [Nodes](nodes.md#setup-3-hybrid-private-cluster-with-public-overflow).

### How models are sharded

When a model exceeds one GPU's VRAM, its layers are distributed across several workers with pipeline parallelism. Tensorlink picks the sharding strategy from the model architecture and the resources workers have available. Manual sharding control and data parallelism are planned.

For how requests reach workers, see [Architecture](../architecture.md).

---

## Training with `DistributedOptimizer`

Pass `training=True`. This turns on gradient synchronization and makes `model.create_optimizer()` available.

```python
from tensorlink.ml import DistributedModel

MODEL_NAME = "Qwen/Qwen3-14B"

model = DistributedModel(model=MODEL_NAME, training=True)
```

`create_optimizer()` returns a `DistributedOptimizer` that coordinates parameter updates across all participating workers. It works like a standard PyTorch optimizer.

```python
optimizer = model.create_optimizer(
    optimizer_type="adamw",
    lr=1e-4,
    weight_decay=0.01,
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `optimizer_type` | `str` | `"adamw"` | `"adam"`, `"adamw"` or `"sgd"`. AdamW is recommended for most LLM fine-tuning |
| `lr` | `float` | none | Learning rate |
| `weight_decay` | `float` | none | Weight decay (L2 regularization) |
| `**kwargs` | | | Passed through to the underlying PyTorch optimizer |

### Training loop

```python
from tensorlink.ml import DistributedModel
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

MODEL_NAME = "Qwen/Qwen3-14B"

model = DistributedModel(model=MODEL_NAME, training=True)
optimizer = model.create_optimizer(optimizer_type="adamw", lr=1e-4, weight_decay=0.01)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
train_loader = DataLoader(your_dataset, batch_size=8)  # your_dataset: yields dicts with a "text" field

for epoch in range(3):
    for batch in train_loader:
        inputs = tokenizer(batch["text"], return_tensors="pt", padding=True)

        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        print(f"Epoch {epoch}, loss: {loss.item():.4f}")

model.save_pretrained("./fine-tuned-model")
```

> **Performance tip:** Low-shot fine-tuning (few epochs, small datasets) is much more practical than large-scale pre-training over internet connections. For the best throughput, use a local or LAN cluster. Connection quality has a large effect on distributed performance.

### Notes

- Training is supported on public-network Hugging Face models. Custom architectures require a [private cluster](private-clusters.md) in trusted mode.
- Data parallelism is planned. Today, layers are split across workers with pipeline parallelism.

---

## Saving models

Use the standard Hugging Face methods, for both inference and fine-tuned models:

```python
model.save_pretrained("./my-model")
model.push_to_hub("username/model-name")
```

---

## Prefer HTTP?

If you only need text generation or embeddings and don't need PyTorch objects, the [Inference API](api.md) is simpler and needs no local install.
