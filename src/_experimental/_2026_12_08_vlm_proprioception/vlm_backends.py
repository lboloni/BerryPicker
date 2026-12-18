"""
vlm_backends.py

The backends of the VLM proprioception (DESIGN-VLMProprioception.md). Each
answers one query, the fixed context and one image, with the text of the
answer, and accumulates its usage:
- ClaudeAPIBackend (backend: claude_api): the Claude Messages API;
- LocalBackend (backend: local): a VLM behind an OpenAI-compatible chat
  endpoint, e.g. llama.cpp's llama-server with Qwen3-VL on szenes;
- MeanBackend (backend: fake_mean): answers the mean of the examples, with
  their standard deviation as sigma; it must reproduce the mean predictor;
- NullBackend (backend: fake_null): answers null in every field; with P2 it must
  reproduce the fallback.

The B2 backend (an unattended `claude -p` session on a task folder) is not
a query backend; it is not implemented yet.
"""
import base64
import json
import os
import pathlib
import queue
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from _experimental._2026_12_08_vlm_proprioception.vlm_context import ParseFailure, parse_answer, user_parts

def b64(data):
    return base64.standard_b64encode(data).decode()


class ClaudeAPIBackend:
    """One Messages API call per query. The examples are a cached prefix."""

    def __init__(self, exp):
        import anthropic
        self.client = anthropic.Anthropic()
        self.exp = exp
        self.usage = {"input_tokens": 0, "output_tokens": 0,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    def content(self, context, png):
        blocks = []
        for i, (example_png, pose) in enumerate(context["examples"]):
            blocks.append({"type": "text", "text": f"Example {i + 1}:"})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                       "data": b64(example_png)}})
            blocks.append({"type": "text", "text": f"pose: {pose}"})
        if blocks:
            # everything up to here is identical for every query of the run
            blocks[-1]["cache_control"] = {"type": "ephemeral"}
        blocks.append({"type": "text", "text": context["query_text"]})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(png)}})
        blocks.append({"type": "text", "text": context["final_text"]})
        return blocks

    def ask(self, context, png):
        response = self.client.beta.messages.create(
            model=self.exp["model"], max_tokens=self.exp["max_tokens"],
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            thinking={"type": "adaptive"}, output_config={"effort": self.exp["effort"]},
            system=context["system"],
            messages=[{"role": "user", "content": self.content(context, png)}])
        for key in self.usage:
            self.usage[key] += getattr(response.usage, key) or 0
        if response.stop_reason == "refusal":
            raise ParseFailure(f"refusal: {response.stop_details}")
        return "".join(block.text for block in response.content if block.type == "text")


class LocalBackend:
    """A VLM behind an OpenAI-compatible /chat/completions endpoint"""

    def __init__(self, exp, base_url=None):
        self.exp = exp
        self.base_url = base_url or exp["base_url"]
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def ask(self, context, png):
        return self.chat(context["system"], [("user", user_parts(context, png))])

    def chat(self, system, turns):
        """A conversation: turns is a list of (role, parts), parts a list of ("text", str) and
        ("image", PNG bytes) (user_parts in vlm_context.py). Returns the next answer."""
        def block(kind, value):
            if kind == "text":
                return {"type": "text", "text": value}
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(value)}}

        messages = [{"role": "system", "content": system}]
        for role, parts in turns:
            # an earlier answer goes back as plain text
            content = [block(*part) for part in parts] if role == "user" else "".join(value for _, value in parts)
            messages.append({"role": role, "content": content})
        response = requests.post(self.base_url + "/chat/completions", timeout=self.exp["timeout"], json={
            "model": self.exp["model"], "max_tokens": self.exp["max_tokens"],
            "temperature": 0, "seed": self.exp["seed"], "messages": messages})
        response.raise_for_status()
        answer = response.json()
        self.usage["input_tokens"] += answer["usage"]["prompt_tokens"]
        self.usage["output_tokens"] += answer["usage"]["completion_tokens"]
        return answer["choices"][0]["message"]["content"]


class MeanBackend:
    """The fake backend: the mean of the examples, sigma their standard deviation"""

    def __init__(self, exp):
        self.usage = {}

    def ask(self, context, png):
        answer = {}
        for field in context["fields"]:
            values = [example[field] for example in context["example_values"]]
            answer[field] = {"value": float(np.mean(values)), "sigma": float(np.std(values))}
        return "Fake answer: " + json.dumps(answer)


class NullBackend:
    """The fake backend that reads nothing: null in every field"""

    def __init__(self, exp):
        self.usage = {}

    def ask(self, context, png):
        return "Fake answer: " + json.dumps({field: {"value": None, "sigma": None} for field in context["fields"]})


BACKENDS = {"claude_api": ClaudeAPIBackend, "local": LocalBackend, "fake_mean": MeanBackend,
            "fake_null": NullBackend}


PAID_BACKENDS = {"claude_api"}


class CostNotConfirmed(Exception):
    pass


def check_cost(exp, n_queries):
    """A paid backend asks at most max_paid_queries queries unless confirm_cost is set.
    Start a paid backend on a few frames, look at the cost in usage.json, and only
    then set confirm_cost for the whole test set (DESIGN-VLMProprioception.md)."""
    if exp["backend"] not in PAID_BACKENDS or exp.get("confirm_cost"):
        return
    if n_queries > exp["max_paid_queries"]:
        raise CostNotConfirmed(
            f"{exp['backend']} is billed per query: this stage would send {n_queries} queries "
            f"(max_paid_queries = {exp['max_paid_queries']}). Run it first with "
            f"max_test_frames <= {exp['max_paid_queries']}, check usage.json, and set "
            f"confirm_cost: true only when the user has agreed to the cost of the full run.")


def create_backend(exp, base_url=None):
    """The backend of the exp/run; a local backend talks to base_url (default: exp base_url)"""
    if exp["backend"] == "local":
        return LocalBackend(exp, base_url)
    return BACKENDS[exp["backend"]](exp)


def estimate(backend, context, png):
    """Asks the backend, and once more if the answer does not parse.
    Returns (values, sigmas, texts); values is None after two failures."""
    texts = []
    for _ in range(2):
        try:
            text = backend.ask(context, png)
        except ParseFailure as error:     # a refusal
            texts.append(f"FAILED: {error}")
            continue
        texts.append(text)
        try:
            values, sigmas = parse_answer(text, context["fields"], context["allow_null"])
            return values, sigmas, texts
        except ParseFailure:
            continue
    return None, None, texts


def run_on_backends(function, items, backends):
    """Yields function(backend, item) for every item, in order; with several backends (one per
    server), the items run in parallel, each on an idle backend"""
    idle = queue.Queue()
    for backend in backends:
        idle.put(backend)

    def run(item):
        backend = idle.get()
        try:
            return function(backend, item)
        finally:
            idle.put(backend)

    with ThreadPoolExecutor(len(backends)) as executor:
        yield from executor.map(run, items)


class LocalServer:
    """llama-server started for one stage, stopped by its own PID at the end.
    exp["local_server"]: command, model, mmproj, port, ctx_size, and optionally
    - extra_args: further llama-server arguments, e.g. ["--reasoning", "off"];
    - gpus: a list of GPU groups, one server per group (see start_local_servers).
    Server `index` listens on port + index; with a GPU group, it sees only those GPUs
    (CUDA_VISIBLE_DEVICES). Its log and PID are llama_server[_<index>].log/.pid."""

    def __init__(self, exp, log_dir, index=0, gpus=None):
        spec = exp["local_server"]
        port = spec["port"] + index
        self.base_url = f"http://127.0.0.1:{port}/v1"
        command = [spec["command"], "-m", spec["model"], "--mmproj", spec["mmproj"],
                   "--port", str(port), "-c", str(spec["ctx_size"])] + list(spec.get("extra_args", []))
        self.command = command
        env = None
        if gpus is not None:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(gpu) for gpu in gpus))
        suffix = "" if index == 0 else f"_{index}"
        self.log = open(pathlib.Path(log_dir, f"llama_server{suffix}.log"), "w")
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        pathlib.Path(log_dir, f"llama_server{suffix}.pid").write_text(str(self.process.pid))
        print(f"llama-server {index} started, PID {self.process.pid}, port {port}, GPUs {gpus}")
        deadline = time.time() + spec["startup_timeout"]
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.process.returncode}, see llama_server{suffix}.log")
            try:
                if requests.get(self.base_url + "/models", timeout=5).ok:
                    return
            except (requests.ConnectionError, requests.Timeout):   # a loading server may not answer in time
                pass
            if time.time() > deadline:
                self.stop()
                raise RuntimeError("llama-server did not come up in time")
            time.sleep(2)

    def stop(self):
        self.process.terminate()
        self.process.wait(timeout=60)
        self.log.close()
        print(f"llama-server PID {self.process.pid} stopped")


def start_local_servers(exp, log_dir):
    """The servers of a local stage: one per GPU group of local_server.gpus (e.g. [[0], [1]]:
    two servers, one per GPU; [[0, 1]]: one server over two GPUs), or a single server that
    sees every GPU when gpus is not given. If a server fails to start, the ones already
    started are stopped."""
    groups = exp["local_server"].get("gpus") or [None]
    servers = []
    try:
        for index, gpus in enumerate(groups):
            servers.append(LocalServer(exp, log_dir, index, gpus))
    except Exception:
        for server in servers:
            server.stop()
        raise
    return servers
