# Tensorlink Whitepaper

**Version 0.3 · November 2026**
*Distributed PyTorch inference and training over pooled hardware, private or public*

> Tensorlink is in active development and pre-1.0. This paper separates what is **implemented today** from what is **planned**. Sections marked *(planned)* describe design intent, not shipped functionality.

---

## Abstract

Tensorlink is a Python library and node network for running PyTorch and Hugging Face models that are too large, or too expensive, for one machine. A model is split into segments that run on different computers, and the developer keeps writing ordinary PyTorch: `DistributedModel` wraps a `torch.nn.Module`, `DistributedOptimizer` handles synchronized training updates, and an OpenAI-compatible HTTP API exposes hosted models to any client.

The same software runs in three deployment modes: **private** (your own machines), **public** (a shared community network where contributors earn rewards), and **hybrid** (a private cluster that overflows to public workers while the first and last parts of the model stay on trusted machines). Public coordination, payments and rewards are handled by the Smartnodes smart-contract layer and its SNO token.

---

## 1. Introduction

### 1.1 The scale problem

Frontier language models have hundreds of billions of parameters. At half precision, storing weights alone takes hundreds of gigabytes, before activations, optimizer state or KV cache. Datacenter accelerators with 80 GB or more of memory cost tens of thousands of dollars each, and a single large model needs several of them. Researchers, small teams and individuals are priced out, and renting capacity from a few cloud providers brings its own costs and dependencies.

Splitting a model across machines is the standard answer, but doing it by hand is hard. It means partitioning layers, moving activations, handling shared state such as tied embeddings and attention caches, and keeping training synchronized. Most tooling assumes a homogeneous datacenter cluster with fast interconnects.

### 1.2 The centralization problem

- **Privacy.** Hosted AI services see the prompts and data users send them. Many free services log and analyze inputs.
- **Access.** Capacity concentrates in a few organizations. Individual developers and researchers can't deploy large open models at reasonable cost.
- **Lock-in.** Dependence on one provider's APIs and pricing limits flexibility.
- **Energy.** Compute concentrated in a few facilities strains regional power grids, while a great deal of consumer GPU capacity sits idle.

### 1.3 Pooling consumer hardware

Hundreds of millions of people own capable GPUs or Apple Silicon machines that are idle most of the day. One such machine is slow and unreliable, but pooled machines can hold models no single one can, and many users can share the same weights. Pipeline-style execution is a natural fit, because it moves modest activations between machines instead of synchronizing full model state.

The tradeoff is latency. Consumer links are slower than datacenter fabrics, so Tensorlink is designed to keep communication to a minimum: few, coarse segment boundaries, resident state on workers, and direct links between them (Section 3).

### 1.4 The Tensorlink approach

Tensorlink combines four ideas:

1. **Native PyTorch surface.** Remote, sharded models behave like local `nn.Module`s.
2. **Automatic partitioning.** A planner splits any supported model according to the memory each node offers.
3. **Configurable trust.** The same software runs private, public or hybrid, with the first and last model segments optionally kept on machines you control.
4. **Incentives for contributors.** On the public network, workers and validators earn rewards for useful compute through Smartnodes.

### 1.5 Use cases

- **Private model hosting.** Serve open models from one machine or a few, behind your own OpenAI-compatible endpoint. One validator is enough to start; add workers as needed.
- **Models beyond local VRAM.** Run a model larger than any one of your GPUs by pooling several machines, optionally contributing your own memory to the job.
- **Applications and agents without a per-token cloud bill.** Use the public API or low-cost private infrastructure.
- **Research and fine-tuning.** Pool resources for experiments on models that exceed single-device capacity, with synchronized training through `DistributedOptimizer`.
- **Hybrid privacy.** Keep tokenization-side and output-side computation on trusted machines while using public workers for the bulk of the model.
- **Monetizing idle hardware.** Run a worker and earn rewards for the capacity you contribute.

---

## 2. System overview

### 2.1 Developer interfaces

| Interface | Purpose |
|---|---|
| **`DistributedModel`** | Wraps a PyTorch or Hugging Face model, requests a job, and exposes the distributed model through the standard module interface (`forward`, `generate`, `backward`, `parameters`). It starts a user node automatically, so Python clients need no manual setup. |
| **`DistributedOptimizer`** | Aggregates gradients and applies synchronized parameter updates across workers during training. |
| **HTTP API** | OpenAI-compatible chat completions and embeddings, plus model-request and status endpoints, served by validators. |
| **`config.json`** | One configuration file shared by worker nodes, validator nodes, and the node `DistributedModel` starts. Precedence is explicit arguments, then environment variables, then the file, then defaults. |

### 2.2 Node roles

**Workers** hold model segments on GPU (CUDA, Apple Silicon, AMD) and run forward and backward passes. They advertise how much memory they will contribute.

**Validators** coordinate jobs. They plan how a model is split, assign segments to workers, route requests, verify job authenticity, and optionally serve the HTTP API. A validator can also host segments itself, up to a memory limit the operator sets. On the public network, validators are collateralized through Smartnodes.

**Users** request jobs and exchange data with workers. A user node can also host segments locally, which is how the privacy floor in Section 3.3 is kept on your own machine.

One machine can fill several roles; for example, a single computer can be both validator and worker, or a validator that hosts a model alone.

### 2.3 Deployment modes

| Mode | Description |
|---|---|
| **Private** | Your own machines, isolated from the public network. This can be one remote machine or a cluster. Full trust is possible, so custom PyTorch architectures can run. |
| **Public** | Shared community GPUs coordinated by the Smartnodes network. Workers earn rewards. Public jobs currently support open-source Hugging Face models. |
| **Hybrid** | A private cluster that overflows to public workers when it needs more capacity. Pre- and post-processing stay on private nodes. |
| **Local** | Single-machine development and testing without networking. |

### 2.4 Request flow

1. A client sends an API request to a validator, or a Python client submits a job through its user node.
2. If no job for that model exists, the validator plans the split and assigns segments to workers. Anything it doesn't offload is hosted on the validator.
3. Workers load their segments and report back. The model becomes `active` when everything is loaded; until then the API reports it as loading.
4. Requests run through the pipeline, with activations passed from one worker to the next.
5. The result returns to the client as a single response or a token stream.

---

## 3. Technical design

### 3.1 Parallelism strategies

Tensorlink draws on three standard techniques.

- **Data parallelism** replicates the model and splits data across replicas, synchronizing gradients. It needs the full model on each device, which defeats the purpose for very large models.
- **Model parallelism** places different parts of the model on different devices, so each holds only a portion of the weights.
- **Pipeline parallelism** builds on model parallelism by splitting the model into stages and overlapping the processing of multiple micro-batches, so stages stay busy.

Tensorlink's primary strategy is a **pipeline** of contiguous model segments, which suits slow links well: each stage boundary transfers only an activation tensor, not weights or optimizer state.

<p align="center">
  <img src="images/pipeline.png" alt="Pipeline parallelism micro-batching." width="520"/>
</p>
<p align="center"><strong>Figure 1:</strong> <em>Pipeline parallelism micro-batching to mitigate latency in distributed learning environments.</em></p>

### 3.2 Model planning and distribution

Distribution happens in three steps.

**Analysis.** The planner inspects the model's structure statically: its module hierarchy, parameter sizes, buffers (such as rotary embedding tables), and tied parameter groups such as shared input and output embeddings. It divides the model into *units*, the smallest pieces it will separate, and keeps tied groups together so shared weights are never split across machines.

**Planning.** Units are assigned in order to workers with a next-fit strategy, filling each worker up to the memory it offers before moving to the next. This keeps segment count and boundary crossings low. Planning does not fail merely because capacity is tight; it leaves at least one unit for workers so a job always has something to distribute.

**Execution.** Each segment is built as a standalone module with the state it needs, shipped to its worker, and wired into the pipeline. During inference and training, activations (and in training, gradients) flow between segments.

A legacy parser based on module-by-module partitioning remains available as a fallback for architectures the pipeline planner does not yet handle.

**Direct worker-to-worker links.** Rather than routing every activation back through a coordinator, consecutive workers establish direct connections authenticated with RSA keys. Validators help set up the connection but are not on the data path for every step.

**Resident state for generation.** For autoregressive inference, each worker keeps the KV cache for its own layers resident in memory across steps. A decoding step therefore sends only the new token's activations through the pipeline, not the full context, which is what makes multi-token generation practical over ordinary internet links.

**Streaming.** Token streaming lets clients receive output as it is generated, which hides much of the pipeline's per-step latency.

### 3.3 Privacy-oriented distribution

Public workers can see what is sent to them. Tensorlink gives users a way to bound that exposure by keeping the model's ends on trusted hardware.

- **Host pre-segment.** A user can keep the first units of the model (for example, the embedding layer and early blocks) on their own node, so raw inputs such as text tokens never leave their machine. Workers receive hidden-state activations instead.
- **Host post-segment.** The final units (for example, the output head) stay local too, so workers never see final outputs or logits.
- **Host fill.** When the user offers extra memory, the planner extends the local pre- and post-segments inward, alternating front and back, so more of the model runs on trusted hardware. These local units are a privacy floor: the planner never moves them to workers, and always leaves at least one unit for workers.
- **Validator hosting.** A validator can host part of a model within a memory budget its operator sets, or host a model entirely by itself for single-machine private serving.

<p align="center">
  <img src="images/ML Flow Chart.png" alt="Distributed model architecture." width="520"/>
</p>
<p align="center"><strong>Figure 2:</strong> <em>A model split across workers, with the first and last segments computed by the user.</em></p>

**What this does and does not protect.** Keeping the model's ends local means a public worker never sees raw inputs, final outputs, or the full set of weights. It does not make intermediate activations meaningless: determined adversaries may be able to recover partial information from hidden states, and the risk falls as more layers are kept on the trusted side. For sensitive workloads, run a private cluster, or use hybrid mode with a generous host budget. Stronger cryptographic protections are discussed under the security roadmap below.

### 3.4 Training

`DistributedOptimizer` coordinates training across workers. Gradients flow back through the pipeline, and parameter updates are applied on the workers that hold each segment, with synchronization where replicas exist. Training suits private or trusted setups best today, since it moves more data and depends on stable, low-latency links. Fine-tuning large models across a LAN cluster is the recommended path.

### 3.5 Verification: Proof of Learning *(planned)*

Public networks need a way to detect workers that return wrong results. Tensorlink's planned approach, Proof of Learning, relies on workers retaining the data needed to audit their work: model updates, input and output tensors, and gradients. Validators request this data periodically and check it with three mechanisms:

- **Gradient validation:** comparing stored gradients across workers for consistency.
- **Forward-pass validation:** recomputing selected outputs from stored inputs.
- **Cross-validation:** feeding one worker's stored data into another to confirm agreement.

Cheap checks among replica workers provide fast detection; deeper checks by collateralized validators provide stronger guarantees. This system is under development and is not enforced on the network today.

### 3.6 Security and trust model

**Trusted mode (implemented).** In private networks with known workers, full model definitions and weights can be shared directly. This mode is required for custom PyTorch architectures, because running arbitrary user-supplied model code on a machine you don't control is unsafe.

**Untrusted mode (public network).** Today, public jobs are limited to open-source Hugging Face models that don't require gated access, and nodes authenticate to each other through keys registered with the Smartnodes contracts. Custom architectures on public workers wait on a safe serialization mechanism that is not built yet.

**Security roadmap *(planned, research-stage)*.** Options we are evaluating for stronger public-network guarantees include trusted execution environments, zero-knowledge proofs of computation, and differential-privacy techniques for training data. None of these is part of the current release, and their feasibility at LLM scale is an open research question.

---

## 4. The Smartnodes layer

Tensorlink's public network runs on **Smartnodes**, a separate, modular framework for smart-contract-secured peer-to-peer resource sharing. Tensorlink is its first application. The full design is in the Smartnodes whitepaper; the parts Tensorlink depends on are summarized here.

- **Contracts on Base.** Smartnodes contracts are deployed on Base, an Ethereum layer 2. They handle node credentials and reputation (`SmartnodesCore`), validator coordination and reward proposals (`SmartnodesCoordinator`), the token and Merkle-proof reward claims (`SmartnodesERC20`), and governance (`SmartnodesDAO`).
- **Identity.** Every participant holds a key pair linking its off-chain identity to on-chain registration, which is how nodes authenticate each other.
- **Off-chain work, on-chain settlement.** Validators track jobs and worker contributions off-chain over fixed periods. A randomly selected validator proposes the aggregated results on-chain, the validator set votes, and a proposal that reaches 66% of active validator votes triggers reward distribution.
- **Validator collateral.** Running a validator requires staking SNO. At testnet launch the requirement is 1,000,000 SNO, subject to governance.

---

## 5. Economic model

### 5.1 The SNO token

SNO is the native token of Smartnodes. In Tensorlink it serves three roles:

- **Payment** for jobs that require guaranteed resources, larger models or custom deployments.
- **Rewards** to workers and validators for the work they contribute.
- **Collateral** staked by validators, which gives them something to lose if they misbehave.

SNO also carries governance weight in the Smartnodes DAO.

### 5.2 Rewards

Rewards are emitted on a schedule rather than only paid by users, which allows the network to pay contributors even while jobs are free.

- **Cadence.** State updates occur every 8 hours, and each distributes that period's rewards.
- **Emission.** Rewards begin at 45,000 SNO per state update and fall by 40% roughly every 12 months until they reach a tail emission of 3,360 SNO per update, which corresponds to an annual inflation that starts around 2% and keeps declining.
- **Genesis.** The initial distribution allocates 1,000,000 SNO to each of three genesis validators.
- **Claiming.** Rewards are claimed through Merkle proofs submitted with Coordinator state updates. Rewards emitted during testnet are claimable on mainnet after production launch.

**Workers** are rewarded according to the work they contribute: compute and memory provided, job duration and completion, and service quality such as uptime and latency, weighted by reputation. **Validators** are rewarded for coordination, routing, verification and maintaining the network.

*Reward weighting is tuned during testnet and will change as measurement and verification mature.*

### 5.3 Pricing and network maturity

To build usage, public jobs start free, with rate limits and a rotating set of popular models. As the network matures, paid tiers are planned to cover guaranteed capacity, larger models, custom deployments and priority scheduling, with pricing tied to model size, latency requirements, utilization and worker availability. Because emissions continue independently of job volume, contributors are paid through the transition. The Smartnodes design directs rewards toward networks that generate real demand.

---

## 6. Limitations and risks

- **Latency and bandwidth.** Internet links dominate execution time for distributed models. Wired connections and low-latency networks matter; training over WAN is slow. Private LAN clusters perform best.
- **Capacity.** The public network has limited capacity today. Large models can fail to find enough workers.
- **Model support.** The pipeline planner covers a growing set of Hugging Face architectures, with a legacy fallback for others. Public custom architectures are not supported.
- **Activation privacy.** Host pre/post segments bound exposure but do not make hidden states unreadable (Section 3.3).
- **Verification.** Proof of Learning is not yet enforced, so public results currently rely on reputation and sampling rather than complete verification.
- **Economic parameters.** Collateral, emissions and reward weighting are testnet values that may change through governance.
- **Maturity.** This is pre-1.0 software; expect bugs and performance variation.

---

## 7. Roadmap

| Area | Direction |
|---|---|
| **Pipeline** | Broader architecture coverage, better handling of sliding-window and other cache-dependent models, throughput tuning for heterogeneous workers |
| **Training** | More robust fault tolerance and recovery for long jobs |
| **Verification** | Proof of Learning checks enforced by validators |
| **Public security** | Safe serialization for custom models; evaluation of trusted execution and cryptographic approaches |
| **Network** | Mainnet launch for Smartnodes, expanded validator set, richer reputation signals |
| **Usability** | Continued consolidation around one `config.json` and the three paths: API, `DistributedModel`, and running your own nodes |

---

## 8. Conclusion

Tensorlink aims to make large models usable on hardware people already own, behind interfaces developers already know. It combines a PyTorch-native wrapper, an automatic pipeline planner, configurable trust from fully private to public, and a token-backed network for contributors. The core inference path, private clusters and hybrid hosting exist today; verification and stronger public-network security are the main work ahead.

---

## Further reading

- Documentation and quickstarts: see the Tensorlink docs (API, PyTorch Integration, Nodes, Configuration).
- Smartnodes whitepaper: contract design, validator voting and tokenomics.