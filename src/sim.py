"""Toy simulator of agent programs sharing one GPU KV cache.

This is a toy illustration on synthetic data that the code generates.
Inspired by Namboori et al., "Tandem: Keeping Every Agent Program Fast with
Program-Aware KV Reuse" (arXiv:2612.14344). The memory model, the two
admission policies and every number below are this toy's own choices. It is
not a model of the paper's system or of any real serving engine.

Pure Python standard library, so the simulation runs without numpy.

Model (one GPU instance, 1 tick = 1 toy second):
  * C program slots run in a closed loop. When a program finishes, a new
    synthetic program starts in its slot.
  * A program is a sequence of steps. Each step is one LLM request, followed
    by a tool call (except after the last request). The tool output is
    appended to the context, so each prompt is longer than the last.
  * The GPU holds at most MEM_TOKENS tokens of KV. A running request pins
    its prompt plus output tokens. When it finishes, the program's KV stays
    on the GPU but becomes evictable (least recently used first).
  * A request reuses its program's resident KV as a cached prefix. Only the
    uncached part of the prompt needs prefill compute.
  * Two generic admission policies, both scanning waiting requests oldest first:
      "skip": admit every request that fits now, skip the ones that do not.
      "fcfs": stop at the first request that does not fit.
"""
import math
import random

MEM_TOKENS = 120_000      # toy GPU KV capacity, in tokens
PREFILL_PER_TICK = 8_000  # toy prefill compute per tick, shared by running requests
DECODE_PER_TICK = 25      # toy output tokens per tick for each running request


def make_program(seed, idx):
    """Return a synthetic program as (first prompt, outputs, tool times, tool outputs).

    Deterministic in (seed, idx): random.Random seeded with a string uses a
    fixed hash (not PYTHONHASHSEED), so both policies and repeated runs see
    the same sequence of programs. Synthetic data only.
    """
    rng = random.Random(f"tandem-toy:{seed}:{idx}")
    k = rng.randint(5, 25)                                   # number of LLM requests
    init = rng.randint(1000, 4000)                           # first prompt length
    gens = [rng.randint(100, 400) for _ in range(k)]         # output tokens per request
    tools = [rng.randint(2, 30) for _ in range(k)]           # tool call time in ticks
    outs = [int(min(rng.lognormvariate(math.log(800.0), 0.8), 3000.0))
            for _ in range(k)]                               # tool output tokens
    return init, gens, tools, outs


class Program:
    """State of one toy agent program."""

    def __init__(self, slot, idx, start, seed):
        self.slot = slot
        self.idx = idx
        self.start = start
        self.init, self.gens, self.tools, self.outs = make_program(seed, idx)
        self.step = 0              # index of the current request
        self.ctx = self.init       # prompt length of the current request
        self.kv = 0                # KV tokens of this program resident on the GPU
        self.state = "ready"       # "ready" (waiting), "running" or "tool"
        self.ready_since = start
        self.tool_end = 0
        self.last_use = start
        self.prefill_left = 0
        self.gen_left = 0


def simulate(C, policy, horizon=3600, seed=0):
    """Run one toy simulation and return summary metrics.

    Returns a dict with the KV reuse fraction (cached prompt tokens over all
    admitted prompt tokens), completed programs, mean program time, worst
    program time (longest finished program or oldest unfinished one, in
    ticks), and a list of (prompt tokens, wait ticks, censored) tuples.
    Censored rows are requests still waiting when the run ends.
    """
    assert policy in ("skip", "fcfs")
    progs = [Program(s, s, 0, seed) for s in range(C)]
    next_idx = C
    running = []          # running requests, in admission order
    used = 0              # KV tokens on the GPU (pinned plus evictable)
    evictable = 0         # KV tokens held by programs that are not running
    prompt_total = 0
    prompt_cached = 0
    completion_times = []
    waits = []

    for t in range(horizon):
        # 1. Tool calls that end now make the next request ready.
        for p in progs:
            if p.state == "tool" and p.tool_end <= t:
                p.state = "ready"
                p.ready_since = t

        # 2. Admission, oldest waiting request first.
        ready = sorted((p for p in progs if p.state == "ready"),
                       key=lambda p: (p.ready_since, p.idx))
        for p in ready:
            need = p.ctx + p.gens[p.step]   # prompt plus output must fit on the GPU
            add = need - p.kv               # extra tokens beyond the cached prefix
            free = MEM_TOKENS - used
            if add > free + (evictable - p.kv):
                if policy == "fcfs":
                    break                   # head of line blocks everyone behind it
                continue                    # skip it and try a younger request
            if add > free:
                # Evict other idle programs' KV, least recently used first.
                victims = sorted((q for q in progs if q is not p
                                  and q.state != "running" and q.kv > 0),
                                 key=lambda q: (q.last_use, q.idx))
                for q in victims:
                    if add <= MEM_TOKENS - used:
                        break
                    used -= q.kv
                    evictable -= q.kv
                    q.kv = 0
            prompt_total += p.ctx
            prompt_cached += p.kv
            waits.append((p.ctx, t - p.ready_since, 0))
            evictable -= p.kv               # its own KV is now pinned
            used += add
            p.prefill_left = p.ctx - p.kv
            p.gen_left = p.gens[p.step]
            p.kv = need
            p.state = "running"
            p.last_use = t
            running.append(p)

        # 3. Prefill from a shared budget in admission order, then decode.
        budget = PREFILL_PER_TICK
        still = []
        for p in running:
            if p.prefill_left > 0:
                use = min(budget, p.prefill_left)
                p.prefill_left -= use
                budget -= use
                still.append(p)
                continue
            p.gen_left -= DECODE_PER_TICK
            if p.gen_left > 0:
                still.append(p)
                continue
            p.last_use = t
            if p.step == len(p.gens) - 1:          # last request, program done
                completion_times.append(t + 1 - p.start)
                used -= p.kv
                p.kv = 0
                progs[p.slot] = Program(p.slot, next_idx, t + 1, seed)
                next_idx += 1
            else:                                  # tool call, context grows
                p.ctx += p.gens[p.step] + p.outs[p.step]
                p.tool_end = t + 1 + p.tools[p.step]
                p.step += 1
                p.state = "tool"
                evictable += p.kv                  # KV stays but is now evictable
        running = still

    # Sanity check on the memory bookkeeping.
    assert used == sum(p.kv for p in progs) and 0 <= used <= MEM_TOKENS
    assert evictable == sum(p.kv for p in progs if p.state != "running")

    for p in progs:
        if p.state == "ready":
            waits.append((p.ctx, horizon - p.ready_since, 1))
    oldest = max(horizon - p.start for p in progs)
    worst = max(max(completion_times, default=0), oldest)
    mean = (sum(completion_times) / len(completion_times)
            if completion_times else float("nan"))
    return {
        "reuse": prompt_cached / max(prompt_total, 1),
        "done": len(completion_times),
        "mean": float(mean),
        "worst": worst,
        "oldest": oldest,
        "waits": waits,
    }
