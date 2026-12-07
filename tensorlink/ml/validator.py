from tensorlink.ml.partition.plan import ModelParser
from tensorlink.ml.partition.partitioner import ModelPartitioner
from tensorlink.ml.worker import DistributedWorker
from tensorlink.ml.module import DistributedModel, DistributedEmbedding, OffloadedModule
from tensorlink.ml.embedding import EmbeddingManager, EmbeddingUnavailable
from tensorlink.ml.utils.formatter import (
    ResponseFormatter,
    normalize_generate_args,
)
from tensorlink.ml.utils.model_info import generation_defaults
from tensorlink.ml.utils.limits import (
    ContextLengthError,
    InvalidGenerationParameter,
    config_context_limit,
    operator_cap_from_env,
    request_error_fields,
    resolve_context_window,
)
from tensorlink.ml.utils.reasoning import (
    ThinkStreamSplitter,
    build_chat_prompt,
    get_decode_policy,
    get_reasoning_control,
    infer_finish_reason,
    split_reasoning,
    think_tags_visible,
)
from tensorlink.ml.utils.utils import (
    load_models_cache,
    save_models_cache,
    attach_tensor,
)
from tensorlink.ml.utils.gpu_benchmark import get_gpu_memory
from tensorlink.api.models import GenerationRequest
from tensorlink.nodes.job_monitor import JobStatus
from tensorlink.config import load as _load_config

from transformers import AutoTokenizer, TextIteratorStreamer
from collections import defaultdict
from threading import Thread, Lock
import traceback
from typing import Optional
import torch
import logging
import hashlib
import json
import time
import gc
import os


# Path to package root
base_dir = os.path.dirname(os.path.abspath(__file__))

# Path to config/models.json relative to this script
SUPPORTED_MODELS_PATH = os.path.join(base_dir, "..", "config", "models.json")


with open(SUPPORTED_MODELS_PATH, "rb") as f:
    MODELS = json.load(f)
    DEFAULT_MODELS = MODELS["DEFAULT_MODELS"]


class RemoteStreamer:
    def __init__(self, poll_fn, sleep=0.01):
        self.poll_fn = poll_fn
        self.sleep = sleep
        self.done = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.done:
            raise StopIteration

        while True:
            try:
                token = self.poll_fn()
            except Exception as e:
                self.done = True
                raise StopIteration from e

            if token is None:
                time.sleep(self.sleep)
                continue

            if token == "__END__":
                self.done = True
                raise StopIteration

            return token


class _CountingStreamer(TextIteratorStreamer):
    """TextIteratorStreamer that also counts generated tokens (not the prompt)
    and remembers the last one, so finish_reason/usage are exact when streaming."""

    def __init__(self, *args, stats: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self._stats = stats

    def put(self, value):
        if not self.next_tokens_are_prompt:  # skip_prompt: first put() is the prompt
            flat = torch.as_tensor(value).reshape(-1)
            if flat.numel():
                self._stats["n"] += int(flat.numel())
                self._stats["last"] = int(flat[-1])
        super().put(value)


def _finish_reason(num_new_tokens, args, tokenizer, last_token=None) -> str:
    return infer_finish_reason(
        num_new_tokens,
        args.get("max_new_tokens"),
        last_token,
        (args.get("eos_token_id"), getattr(tokenizer, "eos_token_id", None)),
    )


class DistributedValidator(DistributedWorker):
    """
    Backend logic for handling Distributed Models, assigning workers, and
    handling job requests from users. To be run alongside the background
    ValidatorThread that manages its networking, event loops, connections, etc.
    Validators do not perform heavy computation by default but can be configured
    to also host modules via enable_hosting.
    """

    def __init__(
        self,
        node,
        trusted: bool = False,
        endpoint: bool = True,
        enable_hosting: bool = False,
        max_memory_gb: float = 0,
        max_module_gb: float = 0,
        host_fill: Optional[bool] = None,
    ):
        """
        Args:
            host_fill: fill hosted jobs' host segments (front/back of the model) up to
                this validator's memory budget. None reads ml.host_fill from the shared
                Tensorlink config.
        """
        super().__init__(node, trusted)
        self.endpoint = endpoint
        self._hosting_enabled = enable_hosting

        if host_fill is None:
            host_fill = _load_config().ml.host_fill
        self._host_fill = bool(host_fill)

        self._max_memory_bytes = int(max_memory_gb * 1e9)  # Convert to bytes
        self._max_module_bytes = int(max_module_gb * 1e9)

        if not self._hosting_enabled:
            self._max_module_bytes = 0
            self._max_memory_bytes = 0

        self.model_cache = load_models_cache()
        self.models = {}  # job_id -> model instance
        self.model_state = (
            {}
        )  # job_id -> state ("initializing" | "distributing" | "ready")
        self.public_models = defaultdict(list)  # Model name -> list(job_id)

        self.tokenizers = {}

        # Hosted embedding models: loaded on first request, unloaded when idle.
        _device = getattr(self, "device", None)
        self.embeddings = EmbeddingManager(device=str(_device) if _device else None)
        self.embedding_jobs = {}  # job_id -> model_name (loaded on this validator)
        # Embedding models offloaded whole to a single worker
        self.embedding_models = {}  # job_id -> DistributedEmbedding
        self.embedding_last_used = {}  # job_id -> time.monotonic()

        # Track models that are in the process of being initialized
        self.models_initializing = set()  # job_id

        # Configuration
        self.TRACKING_DAYS = 7  # Track requests for past 1 day
        self.MIN_REQUESTS_THRESHOLD = 10  # Minimum requests to consider auto-loading
        self.MAX_AUTO_MODELS = 10  # Maximum models to auto-load

        # Track reserved host memory during initialization
        self.host_memory_reserved = 0
        self.initializing_reservations = {}  # job_id -> reserved_memory

        # Lock for thread-safe memory operations
        self.memory_lock = Lock()

    def _ensure_model_entry(self, model_name: str):
        """Ensure a model has an entry in the cache with proper structure"""
        if model_name not in self.model_cache:
            self.model_cache[model_name] = {
                "distribution": None,
                "demand_metrics": {
                    "request_timestamps": [],
                    "total_requests": 0,
                    "last_accessed": None,
                },
            }

    def _record_request(self, model_name: str):
        """Record a request timestamp for a model in the JSON cache"""
        self._ensure_model_entry(model_name)

        current_time = time.time()

        # Add timestamp to the list
        self.model_cache[model_name]["demand_metrics"]["request_timestamps"].append(
            current_time
        )
        self.model_cache[model_name]["demand_metrics"]["total_requests"] += 1
        self.model_cache[model_name]["demand_metrics"]["last_accessed"] = current_time

        # Keep only recent timestamps to prevent unlimited growth
        cutoff_time = current_time - (self.TRACKING_DAYS * 24 * 3600)
        timestamps = self.model_cache[model_name]["demand_metrics"][
            "request_timestamps"
        ]
        self.model_cache[model_name]["demand_metrics"]["request_timestamps"] = [
            ts for ts in timestamps if ts >= cutoff_time
        ]

        # Save updated metrics
        save_models_cache(self.model_cache)

    def _get_recent_request_count(self, model_name: str, days: int = None) -> int:
        """Get number of requests for a model in the past X days from JSON cache"""
        if days is None:
            days = self.TRACKING_DAYS

        if model_name not in self.model_cache:
            return 0

        cutoff_time = time.time() - (days * 24 * 3600)
        timestamps = (
            self.model_cache[model_name]
            .get("demand_metrics", {})
            .get("request_timestamps", [])
        )

        return sum(1 for timestamp in timestamps if timestamp >= cutoff_time)

    def _cleanup_old_requests(self):
        """Remove request timestamps older than tracking period from all models in cache"""
        cutoff_time = time.time() - (self.TRACKING_DAYS * 24 * 3600)
        updated = False

        for model_name in list(self.model_cache.keys()):
            if "demand_metrics" in self.model_cache[model_name]:
                old_count = len(
                    self.model_cache[model_name]["demand_metrics"]["request_timestamps"]
                )

                # Filter out old timestamps
                self.model_cache[model_name]["demand_metrics"]["request_timestamps"] = [
                    ts
                    for ts in self.model_cache[model_name]["demand_metrics"][
                        "request_timestamps"
                    ]
                    if ts >= cutoff_time
                ]

                new_count = len(
                    self.model_cache[model_name]["demand_metrics"]["request_timestamps"]
                )

                if old_count != new_count:
                    updated = True

                # Remove entries with no recent activity
                if (
                    new_count == 0
                    and self.model_cache[model_name].get("distribution") is None
                ):
                    del self.model_cache[model_name]
                    updated = True

        if updated:
            save_models_cache(self.model_cache)

    def _get_popular_models(self) -> list:
        """Get list of models sorted by popularity from JSON cache"""
        model_popularity = []

        for model_name, model_data in self.model_cache.items():
            request_count = self._get_recent_request_count(model_name)
            if request_count >= self.MIN_REQUESTS_THRESHOLD:
                model_popularity.append((model_name, request_count))

        # Sort by request count (descending)
        model_popularity.sort(key=lambda x: x[1], reverse=True)
        return [model_name for model_name, _ in model_popularity]

    def _is_model_ready(self, job_id: str) -> bool:
        """Check if a model is ready for inference"""
        return self.model_state.get(job_id) == "ready"

    def _manage_auto_loaded_models(self):
        """Manage auto-loaded models based on popularity from JSON cache, falling back to DEFAULT_MODELS"""
        # If the API endpoint is not active, skip auto loading models
        if not self.endpoint:
            return

        # Get popular models based on their request counts
        model_demands = {}
        for model_name in self.model_cache.keys():
            model_demands[model_name] = self._get_recent_request_count(model_name)

        # Add DEFAULT_MODELS with minimum demand to keep them warm
        for m in DEFAULT_MODELS:
            model_demands[m] = max(model_demands.get(m, 0), self.MIN_REQUESTS_THRESHOLD)

        if not model_demands:
            return

        total_requests = sum(max(v, 0) for v in model_demands.values())
        if total_requests == 0:
            return

        # Get number of desired model instances based on demand
        desired_instances = {}
        for model_name, count in model_demands.items():
            share = count / total_requests
            desired_instances[model_name] = round(share * self.MAX_AUTO_MODELS)

        can_allocate = True

        # Ensure each model has at least one instance
        for model_name, desired in desired_instances.items():
            if not can_allocate:
                break

            current_total = len(self.public_models.get(model_name, []))
            current_total += sum(
                1 if job_id in self.models_initializing else 0
                for job_id in self.public_models[model_name]
            )

            if current_total == 0 and desired > 0:
                self.send_request(
                    "debug_print",
                    (
                        f"Initializing first instance of {model_name}",
                        "cyan",
                        logging.INFO,
                    ),
                )
                can_allocate = self._initialize_hosted_job(model_name)
                if not can_allocate:
                    break

        # Finalize any first-load initializations
        if self.models_initializing:
            self._try_finalize_initializing_models()

        # Allocate duplicates based on proportional demand
        for model_name, target_count in desired_instances.items():
            current_total = len(self.public_models.get(model_name, []))
            current_total += sum(
                1 if job_id in self.models_initializing else 0
                for job_id in self.public_models[model_name]
            )

            if current_total < target_count:
                to_launch = target_count - current_total
                for _ in range(to_launch):
                    self.send_request(
                        "debug_print",
                        (
                            f"Scaling UP (duplicate) {model_name}: +1 instance",
                            "green",
                            logging.INFO,
                        ),
                    )
                    can_allocate = self._initialize_hosted_job(model_name)

                    if not can_allocate:
                        break

            if not can_allocate:
                break

        # Finalize any duplicate initializations
        if self.models_initializing:
            self._try_finalize_initializing_models()

    def inspect_model(
        self, model_name: str, job_data: dict, hosted: bool = False
    ) -> dict:
        """Inspect a model to determine network requirements and store distribution in JSON cache"""
        parser = ModelParser()
        model_name: str = job_data.get("model_name", model_name)

        # Get network worker information to assign modules
        workers = self.send_request("get_workers", None)
        if not workers:
            self.send_request(
                "debug_print",
                (
                    f"inspect_model({model_name}, hosted={hosted}) -> "
                    f"get_workers returned {workers!r}; no workers available "
                    "to assign modules to.",
                    "bright_red",
                    logging.WARNING,
                ),
            )
        else:
            self.send_request(
                "debug_print",
                (
                    f"inspect_model({model_name}, hosted={hosted}) -> "
                    f"{len(workers)} worker(s) available: "
                    + ", ".join(
                        f"{wid}={w.get('gpu_memory', '?')}"
                        for wid, w in workers.items()
                    ),
                    "cyan",
                    logging.DEBUG,
                ),
            )

        batch_size = job_data.get("batch_size", None)

        if batch_size is None:
            if job_data.get("training", False):
                batch_size = 256
            else:
                batch_size = 1

        if job_data.get("optimizer") is None:
            optimizer_type = "adam"
            optimizer_spec = {}
        else:
            optimizer_type = job_data["optimizer"]["type"]
            optimizer_spec = job_data.get("optimizer")

        # Get available host memory accounting for concurrent initializations
        if hosted:
            available_host_memory = self._get_available_host_memory()
            host_memory_budget = available_host_memory
        else:
            host_memory_budget = 0
            # host_memory_budget = job_data.get("available_memory", 0)

        # Memory the host may spend on its own chunks of a pipeline plan.
        try:
            user_host_bytes = max(int(job_data.get("host_memory_bytes", 0) or 0), 0)
        except (TypeError, ValueError):
            user_host_bytes = 0

        pipeline_host_budget = host_memory_budget if hosted else user_host_bytes
        if hosted:
            # Operator's choice only, a requester cannot switch fill on for a validator
            host_fill = self._host_fill
        else:
            # User nodes spend their own memory; honour what they asked for
            host_fill = bool(job_data.get("host_fill", True)) and bool(user_host_bytes)

        kwargs = {
            "workers": workers,
            "training": job_data.get("training", False),
            "trusted": False,
            "input_obfuscation": False,
            "optimizer_type": optimizer_type,
            "optimizer_spec": optimizer_spec,
            "host_max_memory_bytes": host_memory_budget,
            "host_max_module_bytes": self._max_module_bytes,
            "host_max_depth": 1,
            "max_offload_depth": 3,
            "batch_size": job_data.get("batch_size", batch_size),
            "max_seq_len": job_data.get("max_seq_len", 4096),
            "model_type": job_data.get("model_type", "chat"),
            "force_tied_to_host": host_memory_budget > 0,
        }

        try:
            self.send_request(
                "debug_print",
                (
                    f"Creating distributed config for model '{model_name}' "
                    f"with requirements: {kwargs}",
                    "green",
                    logging.INFO,
                ),
            )

            # Load HF model, create and save distribution
            if job_data.get("model_type") == "embedding":
                # Never sharded: the whole model goes on one worker
                distribution = self._embedding_worker_distribution(model_name, workers)
            else:
                distribution = None
                strategy = job_data.get("strategy", "auto")
                pre_n = int(job_data.get("host_pre_units", 0) or 0)
                post_n = int(job_data.get("host_post_units", 0) or 0)
                privacy = bool(pre_n or post_n)

                # Host the whole model here if it fits. A public validator only does this
                # when the model takes at most 10% of its memory, so it can keep serving
                # other models.
                if hosted and not privacy and host_memory_budget > 0:
                    total_memory = get_gpu_memory()
                    if self._max_memory_bytes > 0:
                        total_memory = min(total_memory, self._max_memory_bytes)

                    is_public = bool(
                        getattr(getattr(self.node, "config", None), "on_chain", False)
                    )
                    limit = (
                        min(host_memory_budget, int(total_memory * 0.10))
                        if is_public
                        else host_memory_budget
                    )

                    if limit > 0:
                        whole = parser.create_distributed_config(
                            model_name,
                            **{
                                **kwargs,
                                "workers": {},
                                "host_max_memory_bytes": limit,
                                "host_max_module_bytes": limit,
                            },
                        )
                        if (
                            whole.get("success")
                            and whole.get("config")
                            and not any(
                                "offloaded" in v.get("type", "")
                                for v in whole["config"].values()
                            )
                        ):
                            distribution = whole

                # Preferred: chained pipeline segments (inference only)
                if (
                    distribution is None
                    and strategy in ("auto", "pipeline")
                    and not kwargs["training"]
                ):
                    distribution = ModelPartitioner().create_pipeline_config_for_name(
                        model_name,
                        workers,
                        model_type=kwargs["model_type"],
                        batch_size=kwargs["batch_size"],
                        max_seq_len=kwargs["max_seq_len"],
                        host_pre_units=pre_n,
                        host_post_units=post_n,
                        host_max_memory_bytes=pipeline_host_budget,
                        host_fill=host_fill,
                    )
                    if not distribution.get("success"):
                        self.send_request(
                            "debug_print",
                            (
                                f"Pipeline plan unavailable for {model_name}: "
                                f"{distribution.get('error')}",
                                "yellow",
                                logging.WARNING,
                            ),
                        )
                        if privacy or strategy == "pipeline":
                            # Do not fall back: the requested guarantee would be lost
                            return {}
                        distribution = None
                elif distribution is None and privacy:
                    return {}

                if distribution is None:
                    distribution = parser.create_distributed_config(
                        model_name,
                        **kwargs,
                    )

        except Exception as e:
            logging.exception(
                f"inspect_model({model_name}, hosted={hosted}) -> "
                f"create_distributed_config raised {type(e).__name__}: {e}"
            )
            self.send_request(
                "debug_print",
                (
                    f"Failed to build distribution for {model_name} "
                    f"(hosted={hosted}): {type(e).__name__}: {e}",
                    "bright_red",
                    logging.ERROR,
                ),
            )
            return {}

        job_data["distribution"] = distribution

        offloaded_count = sum(
            1
            for v in distribution["config"].values()
            if "offloaded" in v.get("type", "")
        )

        if (
            len(distribution["config"]) == 0
            or offloaded_count
            > 5  # TODO This limit on number of distributions is not ideal
            or not distribution["success"]
        ):
            worker_memory = {
                wid: w.get("gpu_memory") for wid, w in (workers or {}).items()
            }
            self.send_request(
                "debug_print",
                (
                    f"Rejecting distribution for {model_name} (hosted={hosted}): "
                    f"success={distribution['success']}, "
                    f"error={distribution.get('error')!r}, "
                    f"offloaded_count={offloaded_count}, "
                    f"config_entries={len(distribution['config'])}, "
                    f"model_memory={distribution.get('model_memory', 0) / 1e6:.2f}MB, "
                    f"host_budget={host_memory_budget / 1e6:.2f}MB, "
                    f"workers={worker_memory}",
                    "bright_red",
                    logging.ERROR,
                ),
            )
            return {}

        if job_data.get("id") is None:
            job_data["time"] = time.time()
            job_id = hashlib.sha256(json.dumps(job_data).encode()).hexdigest()
            job_data["id"] = job_id

        # Reserve the host memory this model will use
        host_memory_used = distribution.get("host_memory_used", 0)
        if host_memory_used > 0:
            self._reserve_host_memory(job_data["id"], host_memory_used)

        # Store distribution in JSON cache
        self._ensure_model_entry(model_name)
        self.model_cache[model_name]["distribution"] = distribution
        save_models_cache(self.model_cache)

        self.send_request(
            "debug_print",
            (
                f"DistributedValidator -> Retrieved HF model: {job_data}, Reserved: {host_memory_used / 1e9:.2f}GB",
                "bright_blue",
                logging.DEBUG,
            ),
        )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Send out job request
        try:
            new_job_data = self.send_request("send_job_request", job_data)
            return new_job_data

        except Exception as e:
            self._release_host_memory(job_data["id"])
            raise e

    def check_node(self):
        """Check for node requests/updates"""
        try:
            # When running on the public network, manage models automatically
            if self.node.config.endpoint and self.node.config.on_chain:
                # Periodic cleanup and model management
                if self.CHECK_COUNTER % self.GC_CHECK_INTERVAL == 0:
                    # Clean up old request data
                    self._cleanup_old_requests()

                    # Manage any ghost memory caches
                    self._audit_memory_reservations()

                    # Check if jobs are still active
                    for job_id, model in list(self.models.items()):
                        model_name = model.model_name
                        if self._is_model_ready(job_id):
                            is_active = self.send_request(
                                "check_job_status", (model_name, job_id)
                            )
                            if not is_active:
                                self._remove_hosted_job(job_id)

                    for job_id, model_name in list(self.embedding_jobs.items()):
                        if not self.send_request(
                            "check_job_status", (model_name, job_id)
                        ):
                            self._remove_embedding_job(job_id)

                    for job_id, emb in list(self.embedding_models.items()):
                        if job_id in self.models_initializing:
                            continue
                        if not self.send_request(
                            "check_job_status", (emb.model_name, job_id)
                        ):
                            self._remove_embedding_worker_job(job_id)

                if (
                    self.CHECK_COUNTER % (self.GC_CHECK_INTERVAL * 20) == 0
                ):  # less frequent than garbage collection
                    # Manage autoloaded models based on popularity (or DEFAULT_MODELS fallback)
                    # self._manage_auto_loaded_models()
                    self.CHECK_COUNTER = 1

                # Only call model management if we have models actively initializing
                self._try_finalize_initializing_models()

            if self.CHECK_COUNTER % self.GC_CHECK_INTERVAL // 5 == 0:
                # Get job data for inspection to see if we can accommodate the model
                job_data = self.send_request("get_jobs", None)
                if isinstance(job_data, dict):
                    model_name: str = job_data.get("model_name", "")

                    if job_data.get("api"):
                        payment = job_data.get("payment", 0)
                        time_limit = job_data.get("time", 1800)
                        job_id = job_data.get("id")

                        # Check if this is a public job and there are already models of this type
                        can_allocate = self._initialize_hosted_job(
                            model_name,
                            job_data=job_data,
                            payment=payment,
                            time_limit=time_limit,
                        )

                        # Try to finalize if already initializing
                        if can_allocate:
                            self._finalize_hosted_job(job_id)

                    else:
                        # If request via user node, begin the model reqs inspection for the job request
                        self.inspect_model(model_name, job_data, hosted=False)

            # Check for inference generate calls
            for job_id, model in list(self.models.items()):
                if self._is_model_ready(job_id):
                    model_name = model.model_name
                    # TODO Distinguish private generate requests from public ones so we dont use the same model

                    generate_request = self.send_request(
                        "update_api_request", (model_name, job_id)
                    )
                    if generate_request:
                        self._handle_generate_request(generate_request, job_id)

            # Check for embedding requests, then retire idle embedding models
            for job_id, model_name in list(self.embedding_jobs.items()):
                embedding_request = self.send_request(
                    "update_api_request", (model_name, job_id)
                )
                if embedding_request:
                    self._handle_embedding_request(embedding_request, job_id)

            for job_id, _name in self.embeddings.reap():
                self._remove_embedding_job(job_id)

            # Embedding models offloaded to a worker: serve requests, retire idle ones
            for job_id, emb in list(self.embedding_models.items()):
                if job_id in self.models_initializing:
                    continue
                embedding_request = self.send_request(
                    "update_api_request", (emb.model_name, job_id)
                )
                if embedding_request:
                    self._handle_embedding_request(embedding_request, job_id)

            now = time.monotonic()
            for job_id in list(self.embedding_models):
                if (
                    job_id not in self.models_initializing
                    and now - self.embedding_last_used.get(job_id, now)
                    > self.embeddings.idle_ttl
                ):
                    self._remove_embedding_worker_job(job_id)

        except Exception as e:
            self.send_request(
                "debug_print",
                (
                    f"DistributedValidator -> Error checking for jobs: {e}",
                    "bright_red",
                    logging.ERROR,
                ),
            )

        self.CHECK_COUNTER += 1

    def _initialize_embedding_job(self, model_name: str, job_data: dict) -> bool:
        """
        Embedding models are never sharded: host them on this validator if they
        fit, otherwise offload the whole model to a single worker.
        """
        if self._try_host_embedding_job(model_name, job_data):
            return True
        return self._initialize_worker_embedding_job(model_name, job_data)

    def _try_host_embedding_job(self, model_name: str, job_data: dict) -> bool:
        """
        Load a small embedding model on this validator (never sharded) and
        register its job. Blocks while the model loads; the API side waits.
        """
        job_id = job_data.get("id")
        loaded = False
        try:
            if not self._hosting_enabled or job_id is None:
                logging.warning(
                    f"Cannot host embedding model {model_name} "
                    f"(hosting enabled={self._hosting_enabled}, job_id={job_id})"
                )
                return False

            available = self._get_available_host_memory()
            memory = self.embeddings.load(job_id, model_name)
            loaded = True

            if memory > available:
                self.send_request(
                    "debug_print",
                    (
                        f"Not enough host memory for embedding model {model_name}: "
                        f"needs {memory / 1e6:.0f}MB, {available / 1e6:.0f}MB free",
                        "bright_red",
                        logging.ERROR,
                    ),
                )
                self.embeddings.unload(job_id)
                return False

            # Held for the job's lifetime; released in _remove_embedding_job.
            self._reserve_host_memory(job_id, memory)

            # Same single "loaded on host" distribution a hosted chat model gets
            # when it fits on the validator, so the existing job path accepts it.
            job_data["distribution"] = {
                "success": True,
                "config": {
                    "model": {
                        "type": "loaded",
                        "device": "host",
                        "name": model_name,
                        "memory": memory,
                        "module": "EmbeddingModel",
                        "module_path": "model",
                        "training": False,
                        "optimizer_spec": {},
                        "batch_size": 1,
                        "model_type": "embedding",
                        "input_boundary": False,
                    }
                },
                "model_memory": memory,
                "host_memory_used": memory,
                "error": None,
            }
            job_data["n_workers"] = 0

            if not self.send_request("send_job_request", job_data):
                raise RuntimeError("job request was declined")

            self.embedding_jobs[job_id] = model_name
            self.send_request("update_job_status", (job_id, "active"))
            self.send_request(
                "debug_print",
                (
                    f"Embedding model {model_name} ready (job {job_id}, "
                    f"{memory / 1e6:.0f}MB)",
                    "green",
                    logging.INFO,
                ),
            )
            return True

        except Exception as e:
            logging.exception(
                f"Error initializing embedding job for {model_name} "
                f"(job_id={job_id}): {type(e).__name__}: {e}"
            )
            if loaded:
                self.embeddings.unload(job_id)
            if job_id is not None:
                self._release_host_memory(job_id)
                self.embedding_jobs.pop(job_id, None)
            return False

    # Reserve this much per byte of weights on disk (ST loads fp32 by default),
    # plus a fixed allowance for activations / CUDA context.
    EMBEDDING_MEMORY_FACTOR = 2.0
    EMBEDDING_MEMORY_FLOOR = 256 * 1024 * 1024

    def _estimate_embedding_bytes(self, model_name: str) -> int:
        """Rough GPU footprint from the repo's root-level weight files."""
        weight_bytes = 0
        try:
            from huggingface_hub import model_info

            info = model_info(model_name, files_metadata=True)
            root = [s for s in info.siblings if "/" not in s.rfilename and s.size]
            for suffix in (".safetensors", ".bin"):
                weight_bytes = sum(s.size for s in root if s.rfilename.endswith(suffix))
                if weight_bytes:
                    break
        except Exception as e:
            logging.warning(f"Could not estimate size of {model_name}: {e}")
        return int(weight_bytes * self.EMBEDDING_MEMORY_FACTOR) + (
            self.EMBEDDING_MEMORY_FLOOR
        )

    def _embedding_worker_distribution(self, model_name: str, workers: dict) -> dict:
        """
        Single-entry distribution that puts the whole embedding model on the
        worker with the most free GPU memory. Same shape ModelParser returns, so
        inspect_model / send_job_request / recruit_worker handle it unchanged.
        """
        required = self._estimate_embedding_bytes(model_name)
        candidates = {
            wid: w
            for wid, w in (workers or {}).items()
            if (w.get("gpu_memory") or 0) >= required
        }
        if not candidates:
            return {
                "success": False,
                "config": {},
                "model_memory": required,
                "host_memory_used": 0,
                "error": (
                    f"No single worker has {required / 1e6:.0f}MB free for "
                    f"embedding model {model_name}."
                ),
            }

        worker_id = max(candidates, key=lambda wid: candidates[wid]["gpu_memory"])
        return {
            "success": True,
            "config": {
                "model": {
                    "type": "offloaded",
                    "name": model_name,
                    "assigned_workers": [worker_id],
                    "memory": required,
                    "module": "EmbeddingModel",
                    "module_path": "model",
                    "training": False,
                    "optimizer_spec": {},
                    "batch_size": 1,
                    "model_type": "embedding",
                }
            },
            "model_memory": required,
            "host_memory_used": 0,
            "error": None,
        }

    def _initialize_worker_embedding_job(self, model_name: str, job_data: dict) -> bool:
        """Recruit one worker for the whole embedding model (normal job path)."""
        job_id = job_data.get("id")
        try:
            job_data = self.inspect_model(model_name, job_data, hosted=True)
            if not job_data:
                return False

            job_id = job_data.get("id")
            self.embedding_models[job_id] = DistributedEmbedding(
                model_name,
                node=self.node,
                config=job_data.get("distribution"),
            )
            self.models_initializing.add(job_id)
            self.send_request("update_job_status", (job_id, "initializing"))
            return True

        except Exception as e:
            logging.exception(
                f"Error initializing worker embedding job for {model_name} "
                f"(job_id={job_id}): {type(e).__name__}: {e}"
            )
            if job_id is not None:
                self.models_initializing.discard(job_id)
                self.embedding_models.pop(job_id, None)
            return False

    def _finalize_embedding_worker_job(self, job_id: str) -> bool:
        """Send the model to its worker, wait for it to load, then mark it active."""
        emb = self.embedding_models.get(job_id)
        if emb is None:
            return False
        try:
            args = self.send_request("check_module", job_id)
            if not args or not isinstance(args, dict):
                return False

            distribution = args["distribution"] or emb.config
            for module_id, module_info in distribution.items():
                if "offloaded" in module_info.get("type", ""):
                    module_info["job_id"] = job_id
                    self.modules[module_id] = module_info

            emb.distribute_model(distribution)
            emb.job_id = job_id

            self.embedding_last_used[job_id] = time.monotonic()
            self.models_initializing.discard(job_id)
            self.send_request("update_job", (job_id, {"status": "active"}))
            self.send_request(
                "debug_print",
                (
                    f"Embedding model {emb.model_name} ready on worker (job {job_id})",
                    "green",
                    logging.INFO,
                ),
            )
            return True

        except Exception as e:
            logging.exception(
                f"Error finalizing worker embedding job {job_id}: "
                f"{type(e).__name__}: {e}"
            )
            self._remove_embedding_worker_job(job_id)
            return False

    def _remove_embedding_worker_job(self, job_id: str):
        """Drop a worker-hosted embedding model and retire its job."""
        emb = self.embedding_models.pop(job_id, None)
        self.embedding_last_used.pop(job_id, None)
        self.models_initializing.discard(job_id)

        for module_id in [
            mid for mid, m in self.modules.items() if m.get("job_id") == job_id
        ]:
            del self.modules[module_id]

        if emb is not None:
            self.send_request("remove_job", {"model_name": emb.model_name})
            self.send_request(
                "debug_print",
                (
                    f"Removed worker-hosted embedding model {emb.model_name}",
                    "yellow",
                    logging.INFO,
                ),
            )
        gc.collect()

    def _remove_embedding_job(self, job_id: str):
        """Unload an embedding model, free its memory, and retire its job."""
        model_name = self.embedding_jobs.pop(job_id, None)
        unloaded = self.embeddings.unload(job_id)
        model_name = model_name or unloaded
        self._release_host_memory(job_id)

        if model_name:
            self.send_request("remove_job", {"model_name": model_name})
            self.send_request(
                "debug_print",
                (f"Removed embedding model {model_name}", "yellow", logging.INFO),
            )
        gc.collect()

    def _handle_embedding_request(self, request, job_id: str):
        """Run one queued EmbeddingRequest and hand it back with output or error."""
        try:
            if job_id in self.embedding_models:
                result = self.embedding_models[job_id].encode(
                    request.input, request.dimensions
                )
                self.embedding_last_used[job_id] = time.monotonic()
            else:
                result = self.embeddings.embed(
                    job_id, request.input, request.dimensions
                )
            request.output = {
                "buffer": result.buffer,
                "count": result.count,
                "dim": result.dim,
                "prompt_tokens": result.prompt_tokens,
            }
        except ValueError as e:  # bad input / dimensions
            request.error, request.error_status = str(e), 400
        except (EmbeddingUnavailable, TimeoutError) as e:
            request.error, request.error_status = str(e) or type(e).__name__, 503
        except Exception as e:
            logging.exception(f"Embedding request failed: {type(e).__name__}: {e}")
            request.error = f"Embedding failed: {type(e).__name__}: {e}"
            request.error_status = 500

        self.send_request("update_api_request", (request,))

    def _job_metadata(self, model_name: str, supports_reasoning: bool) -> dict:
        """
        Everything published on a chat job when it goes active. ``context_length``
        is the window this validator enforces (the same cached value that
        _prepare_generation uses), so clients are never told a limit the server
        does not apply. The optional fields are best effort: if they cannot be
        resolved the job still goes active with status and reasoning support.
        """
        metadata = {"status": "active", "supports_reasoning": supports_reasoning}
        try:
            window = self._context_window(model_name, self.tokenizers[model_name])
            metadata["context_length"] = window.tokens
            defaults = generation_defaults(model_name)
            if defaults:
                metadata["generation_defaults"] = defaults
        except Exception as e:  # noqa: BLE001
            logging.warning(
                f"Could not resolve metadata for {model_name}: "
                f"{type(e).__name__}: {e}"
            )
        return metadata

    def _context_window(self, model_name: str, tokenizer):
        """
        Context window for a model, resolved once per model and cached.
        """
        cache = self.__dict__.setdefault("_context_windows", {})
        window = cache.get(model_name)
        if window is None:
            window = resolve_context_window(
                tokenizer,
                config_limit=config_context_limit(model_name),
                operator_cap=operator_cap_from_env(),
            )
            cache[model_name] = window
            self.send_request(
                "debug_print",
                (
                    f"DistributedValidator -> Context window for {model_name}: "
                    f"{window.describe()}",
                    "cyan",
                    logging.INFO,
                ),
            )
        return window

    def _prepare_generation(self, request, job_id):
        distributed_model = self.models[job_id]
        tokenizer = self.tokenizers[request.hf_name]

        window = self._context_window(request.hf_name, tokenizer)

        starts_in_reasoning = False
        reasoning_supported = False

        if request.input_format == "chat":
            messages = list(request.history or [])
            messages.append({"role": "user", "content": request.message})

            # Probes the template (cached), toggles thinking if possible and falls
            # back to ChatML if the template is missing/broken. The whole
            # conversation is rendered: history is never trimmed. If it does not
            # fit the context window, normalize_generate_args rejects the request.
            build = build_chat_prompt(
                tokenizer,
                messages,
                reasoning=bool(request.reasoning),
            )
            formatted_prompt = build.prompt
            starts_in_reasoning = build.starts_in_reasoning
            reasoning_supported = build.control.supported

            if request.reasoning and not reasoning_supported:
                logging.info(
                    f"Reasoning requested for {request.hf_name} but its chat "
                    f"template has no thinking mode; returning answer only."
                )

            # The template already contains BOS etc.
            inputs = tokenizer(
                formatted_prompt, return_tensors="pt", add_special_tokens=False
            )
        else:
            # Raw prompts are not truncated either (cutting the end off a prompt
            # silently changes what the model is asked); too long is an error.
            formatted_prompt = request.message
            inputs = tokenizer(formatted_prompt, return_tensors="pt")

        request._reasoning_supported = reasoning_supported

        input_ids = inputs.input_ids.to(self.device)
        prompt_tokens = input_ids.shape[1]

        # Normalize args
        args = normalize_generate_args(
            request,
            tokenizer,
            prompt_tokens=prompt_tokens,
            model_max_length=window.tokens,
        )

        return {
            "distributed_model": distributed_model,
            "tokenizer": tokenizer,
            "formatted_prompt": formatted_prompt,
            "input_ids": input_ids,
            "prompt_tokens": prompt_tokens,
            "reasoning_supported": reasoning_supported,
            "starts_in_reasoning": starts_in_reasoning,
            "decode": get_decode_policy(tokenizer, chat=request.input_format == "chat"),
            "args": args,
        }

    def _handle_generate_request(self, request: GenerationRequest, job_id: str):
        """Main entry point for generate requests"""
        self._record_request(request.hf_name)

        if not self._is_model_ready(job_id):
            error_response = ResponseFormatter.format_error_response(
                error_message="Model is currently not available through the Tensorlink API.",
                error_type="model_unavailable",
                status_code=503,
                request_id=str(request.id),
            )
            request.output = error_response["error"]["message"]
            request.formatted_response = error_response
            self.send_request("update_api_request", (request,))
            return

        request.start_time = getattr(request, "start_time", time.time())

        if hasattr(request, "stream") and request.stream:
            # Streaming generation
            self._generate_streaming(request, job_id)
        else:
            # Generate
            self._generate(request, job_id)

        self.send_request("update_api_request", (request,))

    def _generate(self, request, job_id):
        """
        Fetches tokenizer, ensures generate arguments are not problematic with
        normalize_generate_args, and calls DistributedModel.generate.
        """
        try:
            ctx = self._prepare_generation(request, job_id)
        except ValueError as e:
            error_type, status_code = request_error_fields(e)
            request.output = f"Error: {str(e)}"
            request.formatted_response = ResponseFormatter.format_error_response(
                error_message=str(e),
                error_type=error_type,
                status_code=status_code,
                request_id=str(request.id),
            )
            self.send_request(
                "debug_print",
                (
                    f"DistributedValidator -> {request.output}",
                    "bright_red",
                    logging.ERROR,
                ),
            )
            return

        distributed_model = ctx["distributed_model"]
        tokenizer = ctx["tokenizer"]
        formatted_prompt = ctx["formatted_prompt"]
        input_ids = attach_tensor(ctx["input_ids"], self.device)
        prompt_tokens = ctx["prompt_tokens"]
        args = ctx["args"]

        try:
            with torch.no_grad():
                outputs = distributed_model.generate(input_ids, **args)

            new_token_ids = outputs[0][prompt_tokens:].tolist()
            decode = ctx["decode"]
            raw_text = decode.clean(
                tokenizer.decode(
                    new_token_ids, skip_special_tokens=decode.skip_special_tokens
                )
            )
            finish_reason = _finish_reason(
                len(new_token_ids),
                args,
                tokenizer,
                new_token_ids[-1] if new_token_ids else None,
            )

            reasoning_text, reasoning_tokens = None, 0
            if request.input_format == "chat":
                reasoning_text, text = split_reasoning(
                    raw_text, start_in_reasoning=ctx["starts_in_reasoning"]
                )
                if reasoning_text and request.reasoning:
                    reasoning_tokens = len(
                        tokenizer.encode(reasoning_text, add_special_tokens=False)
                    )
                else:
                    reasoning_text = None  # stripped from content either way
            else:
                text = raw_text.strip()

            request.output = text
            completion_tokens = len(new_token_ids)

            request.formatted_response = (
                ResponseFormatter.format_non_streaming_response(
                    request=request,
                    output_text=text,
                    reasoning_text=reasoning_text,
                    reasoning_tokens=reasoning_tokens,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    start_time=request.start_time,
                )
            )

        except Exception as e:
            error_msg = "Generation failed: %s\n%s", e, traceback.format_exc()
            request.output = error_msg
            request.formatted_response = ResponseFormatter.format_error_response(
                error_message=error_msg,
                error_type="generation_error",
                status_code=500,
                request_id=str(request.id),
            )
            logging.exception(
                f"DistributedValidator._generate(job_id={job_id}) -> "
                f"{type(e).__name__}: {e}"
            )
            self.send_request(
                "debug_print",
                (
                    f"DistributedValidator -> {error_msg}",
                    "bright_red",
                    logging.ERROR,
                ),
            )
            return

    def _generate_streaming(self, request: GenerationRequest, job_id: str):
        """
        Fetches tokenizer, ensures generate arguments are not problematic with
        normalize_generate_args, and calls DistributedModel.generate with stream.
        """
        try:
            start_time = getattr(request, "start_time", time.time())

            ctx = self._prepare_generation(request, job_id)
            distributed_model = ctx["distributed_model"]
            tokenizer = ctx["tokenizer"]
            formatted_prompt = ctx["formatted_prompt"]
            input_ids = ctx["input_ids"]
            prompt_tokens = ctx["prompt_tokens"]
            args = ctx["args"]

            # Build kwargs
            generation_kwargs = {
                "input_ids": input_ids,
                **args,
            }

            gen_errors: list = []
            gen_stats = {"n": 0, "last": None}  # exact generated-token count

            def _run_generate(**gen_kwargs):
                try:
                    distributed_model.generate(**gen_kwargs)
                except Exception as exc:
                    gen_errors.append(exc)

            # Setup streamer + thread
            if isinstance(distributed_model.model, OffloadedModule):
                generation_kwargs["stream"] = True

                module_id = distributed_model.model.module_id
                streamer = RemoteStreamer(
                    poll_fn=lambda: self._poll_remote_token(
                        module_id, tokenizer, ctx["decode"], gen_stats
                    )
                )

                generation_thread = Thread(
                    target=_run_generate,
                    kwargs=generation_kwargs,
                    daemon=True,
                )
                generation_thread.start()

            else:
                streamer = _CountingStreamer(
                    tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=ctx["decode"].skip_special_tokens,
                    stats=gen_stats,
                )

                generation_kwargs["streamer"] = streamer

                generation_thread = Thread(
                    target=_run_generate,
                    kwargs=generation_kwargs,
                    daemon=True,
                )
                generation_thread.start()

            # Stream tokens. The splitter handles tags split across tokens,
            # answer text arriving in the same token as </think>, and prompts
            # that already opened <think>. Chat requests only.
            use_splitter = request.input_format == "chat"
            want_reasoning = bool(request.reasoning)
            splitter = ThinkStreamSplitter(ctx["starts_in_reasoning"])
            content_parts: list = []
            reasoning_parts: list = []
            chunk_index = 0

            def _emit(segments):
                nonlocal chunk_index
                for kind, text in segments:
                    if kind == "reasoning":
                        reasoning_parts.append(text)
                        if not want_reasoning:
                            continue  # thinking is dropped unless requested
                    else:
                        content_parts.append(text)
                    chunk_index += 1
                    self.send_request(
                        "update_stream",
                        (
                            request.id,
                            {
                                "chunk": ResponseFormatter.format_stream_chunk(
                                    request=request,
                                    token_text=text,
                                    index=chunk_index,
                                    start_time=start_time,
                                    kind=kind,
                                ),
                                "done": False,
                            },
                        ),
                    )

            for token_text in streamer:
                token_text = ctx["decode"].clean(token_text)
                if not token_text:
                    continue
                _emit(
                    splitter.feed(token_text)
                    if use_splitter
                    else [("content", token_text)]
                )
            if use_splitter:
                _emit(splitter.flush())

            if generation_thread.is_alive():
                generation_thread.join(timeout=1)
                if generation_thread.is_alive():
                    self.send_request(
                        "debug_print",
                        (
                            "Generation thread did not finish within timeout",
                            "yellow",
                            logging.WARNING,
                        ),
                    )

            if gen_errors:
                exc = gen_errors[0]
                logging.error(
                    "DistributedValidator._generate_streaming(job_id=%s) -> "
                    "background generate() failed with %s: %s",
                    job_id,
                    type(exc).__name__,
                    exc,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                raise exc

            # Finalize output
            cleaned_text = "".join(content_parts).strip()
            reasoning_text = "".join(reasoning_parts).strip()
            reasoning_tokens = (
                len(tokenizer.encode(reasoning_text, add_special_tokens=False))
                if reasoning_text and want_reasoning
                else 0
            )
            completion_tokens = gen_stats["n"] or len(
                tokenizer.encode(
                    "".join(content_parts) + "".join(reasoning_parts),
                    add_special_tokens=False,
                )
            )

            request.output = cleaned_text
            final_chunk = ResponseFormatter.format_stream_final(
                request=request,
                start_time=start_time,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                full_text=cleaned_text,
                reasoning_text=reasoning_text if want_reasoning else None,
                reasoning_tokens=reasoning_tokens,
                finish_reason=_finish_reason(
                    completion_tokens, args, tokenizer, gen_stats["last"]
                ),
            )

            self.send_request(
                "update_stream",
                (request.id, {"done": True, "final_chunk": final_chunk}),
            )

        except (ContextLengthError, InvalidGenerationParameter) as e:
            # The request itself was rejected: say so plainly, no traceback.
            error_type, _status = request_error_fields(e)
            self.send_request(
                "debug_print",
                (f"DistributedValidator -> {e}", "bright_red", logging.ERROR),
            )
            self.send_request(
                "update_stream",
                (
                    request.id,
                    {
                        "done": True,
                        "final_chunk": ResponseFormatter.format_stream_error(
                            error_message=str(e), error_type=error_type
                        ),
                    },
                ),
            )
            request.output = f"Error: {str(e)}"

        except Exception as e:
            # distributed_model.generate() itself also runs inside a background
            # Thread further up (for the streaming case) whose exceptions
            # are NOT propagated here. If streaming just silently produces
            # no tokens, check for that separately; this handler only covers
            # errors raised directly in this method's own body.
            logging.exception(
                f"DistributedValidator._generate_streaming(job_id={job_id}) -> "
                f"{type(e).__name__}: {e}"
            )
            error_chunk = ResponseFormatter.format_stream_error(
                error_message=str(e),
                error_type="generation_error",
            )

            self.send_request(
                "update_stream",
                (request.id, {"done": True, "final_chunk": error_chunk}),
            )

            request.output = f"Error during generation: {str(e)}"

    def _poll_remote_token(self, module_id: str, tokenizer, decode=None, stats=None):
        item = self.send_request("check_token", (module_id,))

        if item is None:
            return None

        if item["type"] == "end":
            return "__END__"

        if item["type"] == "token":
            token_id = item["token"]
            if stats is not None:
                stats["n"] += 1
                stats["last"] = token_id

            # Decode exactly one token
            text = tokenizer.decode(
                [token_id],
                skip_special_tokens=decode.skip_special_tokens if decode else True,
                clean_up_tokenization_spaces=False,
            )

            return decode.clean(text) if decode else text

        return None

    def _try_finalize_initializing_models(self):
        """Attempt to finalize all models that are currently initializing."""
        for job_id in list(self.models_initializing):
            if self._finalize_hosted_job(job_id):
                self.send_request(
                    "debug_print",
                    (
                        f"Successfully finalized model: {job_id}",
                        "green",
                        logging.INFO,
                    ),
                )

    def _initialize_hosted_job(
        self,
        model_name: str,
        payment: int = 0,
        time_limit: int = None,
        job_data: dict = None,
    ):
        """Initialize a hosted job by creating the distributed model and submitting inspection request."""
        if not job_data:
            job_data = {}

        try:
            # Prepare job data for inspection
            defaults = {
                "author": None,
                "status": JobStatus.INITIALIZING,
                "hosted": True,
                "api": True,
                "training": False,
                "payment": payment,
                "time": time_limit,
                "capacity": 0,
                "n_pipelines": 1,
                "dp_factor": 1,
                "distribution": {"model_name": model_name},
                "model_type": "chat",
                "n_workers": 0,
                "model_name": model_name,
                "seed_validators": [],
            }

            for k, v in defaults.items():
                job_data.setdefault(k, v)

            if job_data.get("model_type") == "embedding":
                return self._initialize_embedding_job(model_name, job_data)

            # Inspect model to determine network requirements
            job_data = self.inspect_model(model_name, job_data, hosted=True)

            if not job_data:
                return False

            job_id = job_data.get("id")

            # Create distributed model instance
            distributed_model = DistributedModel(
                model_name,
                node=self.node,
                training=False,
                config=job_data.get("distribution"),
            )

            self.models[job_id] = distributed_model

            if job_data.get("public"):
                self.public_models[model_name].append(job_id)

            self.send_request("update_job_status", (job_id, "initializing"))
            self.model_state[job_id] = "initializing"
            self.models_initializing.add(job_id)
            return True

        except Exception as e:
            job_id = job_data.get("id") if job_data else None

            logging.exception(
                f"Error initializing hosted job for {model_name} "
                f"(job_id={job_id}): {type(e).__name__}: {e}"
            )

            if job_id is not None:
                self.models_initializing.discard(job_id)
                self._release_host_memory(job_id)
                self.models.pop(job_id, None)
                self.model_state.pop(job_id, None)

            return False

    def _finalize_hosted_job(self, job_id: str):
        """Finalize a hosted job by setting up the distributed model with workers."""
        if job_id in self.embedding_jobs:
            return True  # embedding jobs are ready as soon as they are loaded
        if job_id in self.embedding_models:
            return self._finalize_embedding_worker_job(job_id)

        model_name = job_id  # fallback value in case of failure
        try:
            # Check if we have module info ready
            args = self.send_request("check_module", job_id)

            if not args or not isinstance(args, dict):
                # Module not ready yet
                return False

            distribution = args["distribution"]
            optimizer_name = args["optimizer"]
            training = args["training"]

            # Check if model is in initialization state
            if job_id not in self.models:
                return False

            # Get the DistributedModel instance
            distributed_model = self.models[job_id]

            if not distribution:
                distribution = distributed_model.config

            # Update state
            self.model_state[job_id] = "distributing"

            # Register the distributed model's modules
            for module_id, module_info in distribution.items():
                if "offloaded" in module_info.get("type", ""):
                    module_info["job_id"] = job_id
                    self.modules[module_id] = module_info

            # Distribute the model across workers
            distributed_model.distribute_model(distribution)
            distributed_model.job_id = job_id
            model_name = distributed_model.model_name

            # Update available GPU memory
            self._release_host_memory(job_id)

            # Load tokenizer
            if model_name not in self.tokenizers:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                ctl = get_reasoning_control(
                    tokenizer
                )  # probes + caches on the tokenizer
                setattr(tokenizer, "supports_reasoning", ctl.supported)
                if ctl.supported and not think_tags_visible(tokenizer):
                    logging.info(
                        f"{model_name}: think tags are special tokens; using raw "
                        f"decode with manual special-token stripping."
                    )
                self.tokenizers[model_name] = tokenizer

            # One atomic update: the job becomes active together with its
            # reasoning capability and model metadata, so readers never see one
            # without the other.
            ctl = get_reasoning_control(self.tokenizers[model_name])  # cached
            self.send_request(
                "update_job",
                (job_id, self._job_metadata(model_name, ctl.supported)),
            )

            setattr(distributed_model, 'tokenizer', self.tokenizers[model_name])

            # Mark as ready
            self.model_state[job_id] = "ready"
            self.models_initializing.discard(job_id)

            self.send_request(
                "debug_print",
                (
                    f"Finalized hosted job for {model_name} with job_id {job_id}",
                    "green",
                    logging.INFO,
                ),
            )

            return True

        except Exception as e:
            logging.error(
                f"Error finalizing hosted job for {model_name} "
                f"(job_id={job_id}: {type(e).__name__}: {e}"
            )
            self.models_initializing.discard(job_id)
            self._release_host_memory(job_id)
            if job_id in self.models:
                del self.models[job_id]
            return False

    def _remove_hosted_job(self, job_id: str):
        """Remove a hosted job and clean up all associated resources"""
        model_name = job_id  # fallback value in case of failure
        try:
            self._release_host_memory(job_id)

            # Remove from initializing set if present
            self.models_initializing.discard(job_id)

            distributed_model = self.models.get(job_id)
            if distributed_model is None:
                self.model_state.pop(job_id, None)
                logging.info(f"_remove_hosted_job: {job_id} is not hosted, skipping")
                return

            model_name = distributed_model.model_name
            # Clean up tokenizer if no other models require it
            if (
                model_name in self.tokenizers
                and len(self.public_models.get(model_name, [])) <= 1
            ):
                self.tokenizers.pop(model_name, None)
                self.send_request(
                    "debug_print",
                    (f"Removed tokenizer for {model_name}", "yellow", logging.INFO),
                )

            if job_id in self.public_models.get(model_name, []):
                self.public_models[model_name].remove(job_id)

            # Clean up state tracking
            self.model_state.pop(job_id, None)

            # Clean up model reference
            self.models.pop(job_id, None)

            # Find and remove any module entries that reference this model
            modules_to_remove = [
                module_id
                for module_id, module_data in list(self.modules.items())
                if module_data.get("name") == model_name
                and module_data.get("job_id") == job_id
            ]

            for module_id in modules_to_remove:
                self.modules.pop(module_id, None)
                self.send_request(
                    "debug_print",
                    (
                        f"Removed module reference {module_id} for {model_name}",
                        "yellow",
                        logging.INFO,
                    ),
                )

            # Only remove model cache if it has no distribution data and no recent requests
            if (
                model_name in self.model_cache
                and self.model_cache[model_name].get("distribution") is not None
                and self._get_recent_request_count(model_name, days=1) == 0
            ):
                # Keep demand metrics but clear distribution if no recent activity
                self.model_cache[model_name]["distribution"] = None
                save_models_cache(self.model_cache)

                self.send_request(
                    "debug_print",
                    (
                        f"Cleared distribution cache for {model_name}",
                        "yellow",
                        logging.INFO,
                    ),
                )

            # Send cleanup request to node
            try:
                self.send_request("remove_job", {"model_name": model_name})
            except Exception as e:
                logging.warning(
                    f"Error sending job removal request for {model_name}: {str(e)}"
                )

            # Force garbage collection to free memory
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self.send_request(
                "debug_print",
                (
                    f"Successfully removed hosted job: {model_name}",
                    "green",
                    logging.INFO,
                ),
            )

        except Exception as e:
            logging.exception(
                f"Error removing hosted job {model_name} "
                f"(job_id={job_id}): {type(e).__name__}: {e}"
            )
            self.send_request(
                "debug_print",
                (
                    f"Failed to remove hosted job {model_name}: {str(e)}",
                    "red",
                    logging.ERROR,
                ),
            )

    def _reserve_host_memory(self, job_id: str, amount: int):
        """Reserve host memory for a model being initialized"""
        with self.memory_lock:
            self.host_memory_reserved += amount
            self.initializing_reservations[job_id] = amount

    def _release_host_memory(self, job_id: str):
        """Release reserved host memory when initialization completes or fails"""
        with self.memory_lock:
            if job_id in self.initializing_reservations:
                reserved = self.initializing_reservations[job_id]
                self.host_memory_reserved -= reserved
                del self.initializing_reservations[job_id]

    def _get_available_host_memory(self) -> int:
        """Get currently available host memory accounting for reservations"""
        available_memory = 0
        max_memory_bytes = self._max_memory_bytes
        if max_memory_bytes <= 0:
            max_memory_bytes = (
                1e15  # Set to massive number (1PB) when max vram was not specified
            )

        if self._hosting_enabled:
            with self.memory_lock:
                total_memory = min(get_gpu_memory(), max_memory_bytes)
                available_memory += total_memory - self.host_memory_reserved

        return available_memory

    def _audit_memory_reservations(self):
        """
        Audit memory reservations and clean up any orphaned reservations.
        Called periodically to prevent memory leaks from edge cases.
        """
        with self.memory_lock:
            # Find job_ids that have reservations but aren't in models or models_initializing
            orphaned_reservations = []

            for job_id in list(self.initializing_reservations.keys()):
                if (
                    job_id not in self.models
                    and job_id not in self.models_initializing
                    and job_id not in self.embedding_jobs
                ):
                    orphaned_reservations.append(job_id)

            # Release orphaned reservations
            for job_id in orphaned_reservations:
                reserved = self.initializing_reservations[job_id]
                self.host_memory_reserved -= reserved
                del self.initializing_reservations[job_id]

                self.send_request(
                    "debug_print",
                    (
                        f"Released orphaned reservation: {job_id} ({reserved / 1e9:.2f}GB)",
                        "yellow",
                        logging.WARNING,
                    ),
                )

            if orphaned_reservations:
                self.send_request(
                    "debug_print",
                    (
                        f"Memory audit: Released {len(orphaned_reservations)} orphaned reservations. "
                        f"Total reserved: {self.host_memory_reserved / 1e9:.2f}GB",
                        "cyan",
                        logging.INFO,
                    ),
                )

    def main_loop(self):
        self.check_node()
