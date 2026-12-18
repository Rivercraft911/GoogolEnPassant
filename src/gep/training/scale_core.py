"""Compiled MLX updates for the 10M comparison.

Hybrid optimizer and master weights follow d3xvn/pawn/train.py (licenses/Pawn.txt).
Only the transformer's block matrices get Muon. Every head stays in float32.
"""
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_map_with_path
import numpy as np

from ..models.baseline import PawnBaseline
from ..models.compact_reply import CompactReply, CompactReplyControl
from ..models.deliberate import CompactModel, DeliberateModel
from ..models.echo import EchoModel, EchoSingle
from ..models.echo_workspace import EchoWorkspace
from ..models.echo_recall import EchoRecall
from ..models.backbone import ReplyModel, count_params
from ..models.shared_read import SharedRead

ARCH = {"pawn": PawnBaseline, "workspace": DeliberateModel,
        "reply": ReplyModel, "pawn-full": PawnBaseline, "compact": CompactModel,
        "compact-reply": CompactReply, "compact-reply-control": CompactReplyControl,
        "echo": EchoModel, "echo-single": EchoSingle, "echo-workspace": EchoWorkspace,
        "echo-recall": EchoRecall, "shared-read": SharedRead}


def policy_loss(model, pieces, aux, moves, legal, targets, v, *, full):
    if full:
        logits, value = model.full_logits(pieces, aux)
        idx = moves[:, :, 0] * 64 + moves[:, :, 1]
        chosen = mx.take_along_axis(logits, idx, axis=1)
    else:
        logits, value, _ = model(pieces, aux, moves, legal)
        chosen = logits
    return policy_terms(logits, chosen, value, targets, v)


def policy_terms(logits, chosen, value, targets, v):
    # Full Pawn normalization includes the unplayed and illegal squares too.
    policy = (mx.logsumexp(logits, axis=-1) - (targets * chosen).sum(-1)).mean()
    val = nn.losses.binary_cross_entropy(value, v, with_logits=True, reduction="mean")
    return policy + 0.5 * val, mx.stack([policy, val])


def make_optimizer(kind, steps, warmup=500):
    if steps < 4:
        raise ValueError("At least four updates required")
    end = int(steps * .75)
    warm = min(warmup, max(1, end // 2))

    def schedule(rate):
        return optim.join_schedules(
            [optim.linear_schedule(0., rate, warm),
             optim.linear_schedule(rate, rate, end - warm),
             optim.linear_schedule(rate, 0., steps - end)],
            [warm, end],
        )
    if kind == "adamw":
        return optim.AdamW(schedule(.0006), weight_decay=.01)
    if kind != "muon":
        raise ValueError(f"Unknown optimizer {kind}")
    return optim.MultiOptimizer(
        [optim.Muon(schedule(.02), weight_decay=0.),
         optim.AdamW(schedule(.003), weight_decay=0.)],
        [lambda path, w: path.startswith("blocks.") and w.ndim == 2],
    )


def compute_weights(master, precision):
    if precision == "fp32":
        return master
    if precision != "bf16":
        raise ValueError(f"Unknown precision {precision}")

    def cast(path, x):
        return x.astype(mx.bfloat16) if path.startswith(("blocks.", "templates.")) else x
    return tree_map_with_path(cast, master)


class Trainer:
    def __init__(self, name, seed, steps, kind="muon", precision="bf16",
                 warmup=500, resume=None, *, model_factory=None, loss_fn=None):
        mx.random.seed(seed)
        factory = ARCH[name] if model_factory is None else model_factory
        self.model = model = factory()
        self.size = count_params(model)
        self.opt = opt = make_optimizer(kind, steps, warmup)
        self.params = params = {"weights": model.parameters()}
        opt.init(params["weights"])
        if resume:
            tensors = mx.load(str(resume))
            # Safetensors does not promise key order. Rebuild the original tree
            # before compiling the update, including the two optimizer states.
            def restore_leaf(path, template):
                value = tensors.pop(path, None)
                if value is None or value.shape != template.shape or value.dtype != template.dtype:
                    raise ValueError(f"Missing or incompatible checkpoint tensor {path}")
                return value

            expected = dict(weights=params["weights"], optimizer=opt.state)
            tree = tree_map_with_path(restore_leaf, expected)
            if tensors:
                raise ValueError("Unrecognized checkpoint tensors")
            params["weights"] = tree["weights"]
            opt.state = tree["optimizer"]
            opt.init(params["weights"])
        model.train()
        model.update(compute_weights(params["weights"], precision))
        self.state = state = [model.state, opt.state, params]
        mx.eval(state)
        grad = nn.value_and_grad(model, loss_fn or partial(policy_loss, full=name == "pawn-full"))

        @partial(mx.compile, inputs=state, outputs=state)
        def step(*batch):
            (_, losses), g = grad(model, *batch)
            g = tree_map(lambda x: x.astype(mx.float32), g)
            if kind == "adamw":
                g, _ = optim.clip_grad_norm(g, 1.)
            # MultiOptimizer merges dictionaries via a set union. A compiled
            # state needs stable traversal order across calls and retraces.
            updated = opt.apply_gradients(g, params["weights"])
            params["weights"] = tree_map(lambda _, w: w, params["weights"], updated)
            model.update(compute_weights(params["weights"], precision))
            return losses

        self.step = step

    @property
    def step_number(self):
        opts = getattr(self.opt, "optimizers", [self.opt])
        counter = {int(o.state["step"].item()) for o in opts}
        if len(counter) != 1:
            raise RuntimeError("Divergent optimizer counters")
        return counter.pop()

    def save(self, path, *, weights_only=False):
        tree = self.params["weights"] if weights_only else dict(**self.params, optimizer=self.opt.state)
        save_tensors(path, tree)


def save_tensors(path, tree):
    """Atomically save a complete optimizer state or an inference-only parameter tree."""
    path = Path(path)
    flat = dict(tree_flatten(tree))
    if not mx.stack([mx.isfinite(t).all() for t in flat.values()]).all().item():
        raise FloatingPointError("Non-finite model or optimizer state")
    tmp = path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(str(tmp), flat)
    tmp.replace(path)


def run_steps(trainer, data, order, batch, callback=None, sync_every=8, *, preorder=False):
    """A final short batch consumes every position once. Only small loss vectors synchronize."""
    if type(sync_every) is not int or sync_every < 1:
        raise ValueError("Expected a positive synchronization interval")
    if preorder:
        # One gather per tensor per shard. Include the gather in the timed region.
        data = [x[order] for x in data]
        mx.eval(data)
    metrics = []
    pending = []
    for step, start in enumerate(range(0, len(order), batch), 1):
        end = min(start + batch, len(order))
        ids = slice(start, end) if preorder else order[start:end]
        losses = trainer.step(*(x[ids] for x in data))
        mx.async_eval(losses, trainer.state)
        pending.append(losses)
        if step % sync_every == 0 or end == len(order):
            block = np.asarray(mx.stack(pending))
            pending.clear()
            if not np.isfinite(block).all():
                raise FloatingPointError(f"Non-finite loss at step {step}")
            metrics.append(block)
            if callback:
                callback(step, end, block)
    mx.eval(trainer.state)
    return np.concatenate(metrics)
