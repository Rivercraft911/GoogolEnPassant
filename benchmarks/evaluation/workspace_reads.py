"""Compare frozen EchoWorkspace read paths on a common set of positions."""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from .duel_eval import CachedWorkspace, grade, pack, paired
from gep.models.echo_workspace import EchoWorkspace
from gep.models.backbone import count_params
from gep.evaluation.puzzles import read_puzzles
from gep.evaluation.scale_eval import _measure, _paired
from gep.training.core import digest, labeled, save_json

# (workspace rounds, use corrections, use the per-move read)
PATHS = {
    "full": (2, True, True),
    "once": (1, True, True),
    "no_slots": (0, True, True),
    "no_move_read": (2, True, False),
    "direct": (0, False, False),
}


def predictor(weights):
    """Share the board encoder across paths, changing only how the policy reads it."""
    heads = {}
    for name, (rounds, _, _) in PATHS.items():
        head = CachedWorkspace(rounds=rounds)
        head.load_weights(str(weights), strict=True)
        head.eval()
        heads[name] = head

    @mx.compile
    def forward(x, aux, moves, legal):
        features = EchoWorkspace.features(heads["full"], x, aux)
        return mx.stack([heads[k](features, aux, moves, legal, refine=use, move_read=move)[0]
                         for k, (_, use, move) in PATHS.items()])

    def predict(inputs):
        chunks = [np.asarray(forward(*(c[i:i + 128] for c in inputs)))
                  for i in range(0, len(inputs[0]), 128)]
        outputs = dict(zip(PATHS, np.concatenate(chunks, axis=1), strict=True))
        legal = np.asarray(inputs[-1])
        for scores in outputs.values():
            if not np.isfinite(scores).all() or not legal[np.arange(len(legal)), scores.argmax(1)].all():
                raise ValueError("Non-finite scores or illegal prediction")
        return outputs

    return predict, count_params(heads["full"])


def evaluate(weights, dev, puzzles):
    predict, params = predictor(weights)
    report = dict(checkpoint=digest(weights), dev=digest(dev), puzzles=digest(puzzles),
                  params=params, heads={})
    boards = labeled(dev)
    with np.load(dev, allow_pickle=False) as data:
        scores = data["score"]
    decisions = {}
    for k, z in predict(boards[:4]).items():
        dev_score, decisions[k] = _measure(mx.array(z), boards[4], scores, np.asarray(boards[3]))
        report["heads"][k] = dict(dev=dev_score, vs_full_dev=_paired(decisions["full"], decisions[k]))

    lines = read_puzzles(puzzles)
    hard = np.array([int(row["Rating"]) >= 1600 for row in lines])
    inputs, records, choices = pack(lines)
    predictions = {k: z.argmax(1) for k, z in predict(inputs).items()}
    flags, _ = grade(records, choices, predictions, len(lines))
    report.update(total=len(lines), hard_total=int(hard.sum()), solver_turns=len(records))
    for key, values in flags.items():
        solved = values["solved"]
        report["heads"][key].update(
            solved=int(solved.sum()), hard=int(solved[hard].sum()),
            all_vs_full=paired(flags["full"], values, np.ones_like(hard)),
            hard_vs_full=paired(flags["full"], values, hard))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "dev", "puzzles", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new JSON output file")
    save_json(args.out, evaluate(args.weights, args.dev, args.puzzles))
