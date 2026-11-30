# Configuration

Reference for `config.json`, the one file that controls a node's role, networking, rewards, memory limits and security. The same file also configures the node that `DistributedModel` starts for you in Python. For step-by-step setup, see the [Node Quickstart](node-quickstart.md) and [Nodes](nodes.md).

---

## How configuration is found

Tensorlink looks for a config file in this order and uses the first one it finds:

1. A path you pass in code, e.g. `DistributedModel(..., config_path="my.json")`
2. The `TENSORLINK_CONFIG` environment variable
3. The folder of the node software (`run_node.py`)
4. The current working directory (`./config.json`)
5. `~/.config/tensorlink/config.json`

If no file is found, built-in defaults are used. If the file isn't valid JSON, Tensorlink stops with an error instead of starting with defaults.

Files are never merged, so there is only one place a value can come from. For any single setting the order of precedence is:

**explicit argument in code > environment variable > `config.json` > built-in default**

Unknown keys are ignored and logged as a warning, so a typo shows up in the log instead of failing silently.

### Environment variables

Any setting can be overridden with `TENSORLINK_<SECTION>_<KEY>`, in capitals. Lists take JSON.

```bash
TENSORLINK_ML_MAX_MEMORY_GB=12 ./run-node.sh
TENSORLINK_NODE_PRIORITY_NODES='[["192.168.1.101", 38752]]' python run_node.py
TENSORLINK_USER_HOST_MEMORY_GB=auto python my_script.py
```

### Reading a value from a script

```bash
python -m tensorlink.config node.type      # prints: worker
python -m tensorlink.config ml.max_memory_gb
```

---

## Field reference

Fields marked **W** apply to workers, **V** to validators and **U** to the user node that `DistributedModel` starts.

### `node`

| Field | Default | Applies to | Description |
|---|---|---|---|
| `type` | `"worker"` | W V | The node's role: `"worker"` or `"validator"`. See [Nodes](nodes.md) |
| `mode` | `"private"` | W V U | `"public"`: join the public network. `"private"`: an isolated cluster. `"local"`: localhost only, for testing. A user node with no `mode` set joins the public network |
| `endpoint` | `false` | V | Serve the HTTP API |
| `endpoint_url` | `"127.0.0.1"` | V | Bind address for the API. `0.0.0.0` serves all interfaces |
| `endpoint_port` | `64747` | V | API port |
| `priority_nodes` | `[]` | W V U | Nodes to connect to explicitly, as `[IP, port]`. Validators list their workers here; user nodes list their validator |
| `logging` | `"INFO"` | W V U | Log level: `CRITICAL`, `ERROR`, `WARNING`, `INFO`, `DEBUG`, or `VERBOSE` |

### `chain`

| Field | Default | Description |
|---|---|---|
| `address` | `""` | Your public wallet address (Ethereum/Base) for rewards. Never put a private key here |
| `mining` | `false` | Run `mining_script` while the worker is idle |
| `mining_script` | `""` | Path to the executable to run when `mining` is on |
| `seed_validators` | `[]` | Bootstrap validators for the public network, as `[host, port, node_id]`. Public nodes use these to find the network, so keep the default entry from [Node Quickstart](node-quickstart.md#public-worker-earn-rewards) |

### `ml`

| Field | Default | Applies to | Description |
|---|---|---|---|
| `trusted` | `false` | W V | `false` accepts only verified Hugging Face models. `true` allows custom models and arbitrary code execution. **Never on public nodes** |
| `hosted_modules` | `true` | V | Let the validator host model pieces on its own memory. Turn off for a validator that only coordinates |
| `max_memory_gb` | `0` | W V | Cap on memory the node may use for models. `0` means no cap (the whole device) |
| `max_module_gb` | `0.5` | V | Cap on the size of each piece the validator hosts. Raise it if large models are rejected |
| `host_fill` | `false` | V | Let the validator fill the start and end of a model with as many layers as fit in its memory budget. See [below](#validator-memory-and-hosting) |
| `benchmark` | `false` | W V | Run a startup benchmark to measure compute and memory bandwidth |

### `user`

Settings for `DistributedModel` on a user node. Worker and validator nodes ignore this section. Each one can be overridden by the matching argument to `DistributedModel`.

| Field | Default | Description |
|---|---|---|
| `host_memory_gb` | `0` | Memory (GB) this machine may spend hosting part of the model itself. `0` is off. `"auto"` uses `host_memory_fraction` of the device's memory |
| `host_memory_fraction` | `0.5` | Share of device memory used when `host_memory_gb` is `"auto"` |
| `host_fill` | `true` | Use `host_memory_gb` to host as many extra layers as fit. Does nothing while `host_memory_gb` is `0` |
| `host_pre_units` | `0` | Keep this many units at the start of the model on this machine, for privacy |
| `host_post_units` | `0` | Keep this many units at the end of the model on this machine, for privacy |
| `strategy` | `"auto"` | How the model is split. `"auto"` prefers the pipeline strategy and falls back to the legacy splitter |
| `dtype` | `null` | Model precision, e.g. `"float16"`. `null` picks one automatically |
| `device` | `null` | Device for the local part of the model, e.g. `"cuda"` or `"cpu"`. `null` auto-detects |

> **Older guides.** Earlier versions of these docs used `crypto` for the wallet section and `max_vram_gb` for the memory cap. The correct names are `chain` and `max_memory_gb`. Old names are ignored with a warning.

---

## Validator memory and hosting

A validator can spend its own memory on models, not just coordinate. Three settings control this, all under `ml`:

- `hosted_modules` decides whether the validator may host anything at all. With it off, the memory settings below have no effect.
- `max_memory_gb` and `max_module_gb` set the limits. `max_memory_gb: 0` means the entire device.
- `host_fill` decides whether the validator volunteers memory to shorten the path through the workers.
  - **Off (default):** the validator hosts only what a job explicitly asks it to. A model that doesn't fit on the workers is rejected.
  - **On:** the validator keeps as many layers as fit within `max_memory_gb` at the start and end of the model, which means fewer hops. At least one piece always stays on a worker.

**Defaults on the public network.** A public validator runs with hosting on, no memory cap and `host_fill` off. Because "no cap" means the whole device, set `max_memory_gb` to a number you are comfortable lending out. A job submitted from a user's own machine never uses the validator's memory for host pieces. It uses what that user's `DistributedModel` offers through `host_memory_gb`, which is off by default.

---

## Examples

### Public worker

Earns rewards on the public network. This is the config used in the [Node Quickstart](node-quickstart.md#public-worker-earn-rewards).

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

### Public validator

Serves the API and coordinates public workers. Cap the memory it lends out.

```json
{
  "node": {
    "type": "validator",
    "mode": "public",
    "endpoint": true,
    "endpoint_url": "0.0.0.0",
    "endpoint_port": 64747,
    "logging": "WARNING"
  },
  "chain": {
    "address": "0xYourWalletAddress",
    "seed_validators": [
      ["tensorlink.ddns.net", 38752, "58ef79797cd451e19df4a73fbd9871797f9c6a2995783c7f6fd2406978a2ba2e"]
    ]
  },
  "ml": {
    "trusted": false,
    "hosted_modules": true,
    "max_memory_gb": 16,
    "max_module_gb": 0.5,
    "host_fill": false
  }
}
```

### Single private master node (one computer)

A private validator (the master node) serves models from its own memory with no workers, because `hosted_modules` is on by default. Remember to set `type` to `validator` and raise `max_module_gb`. See [Nodes, Setup 1](nodes.md#setup-1-master-node-validator).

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
    "max_memory_gb": 0,
    "max_module_gb": 4
  }
}
```

### Private validator with workers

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
    "host_fill": true,
    "max_memory_gb": 16
  }
}
```

### Private worker

A minimal worker for a private cluster. Workers discover validators on private networks automatically.

```json
{
  "node": {
    "type": "worker",
    "mode": "private"
  },
  "ml": {
    "trusted": false,
    "max_memory_gb": 24
  }
}
```

Set `trusted` to `true` on every node in a private cluster only if you want to run [custom models](private-clusters.md#custom-models).

### Python client (`DistributedModel`)

Placed next to your script, this points the implicit user node at your validator and lends part of your machine's memory to the model:

```json
{
  "node": {
    "mode": "private",
    "priority_nodes": [["192.168.1.100", 38752]]
  },
  "user": {
    "host_memory_gb": "auto",
    "host_memory_fraction": 0.5
  }
}
```

---

## Security

**Never enable `trusted: true` on public nodes.** It allows arbitrary code execution. Enable it only on infrastructure you fully control. Public workers must use `trusted: false`.

**Firewall private endpoints.** Binding to `0.0.0.0` exposes the API on every network interface. Use firewall rules to restrict access to trusted IP ranges.

**Add authentication yourself.** The API doesn't check API keys. If you expose it beyond a trusted network, put it behind a reverse proxy that handles authentication.

**Protect your wallet keys.** `config.json` needs only your public wallet address. Never share or store private keys in it.

**Browser access is limited by CORS.** Only `https://tensorlink.io` and `localhost` / `127.0.0.1` origins can call the API from a browser.
