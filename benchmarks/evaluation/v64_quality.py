"""Score each distinct V59 player choice once per board and node budget."""

from functools import partial

import chess
import numpy as np

from benchmarks.data.rev2_cache import PROTECTED, check
from benchmarks.evaluation import v64_correct as judge, v64_endpoints as dev
from benchmarks.evaluation.rev2_matches import digest, read, save
from benchmarks.reporting.rev2_endpoints import DEV
from benchmarks.reporting.rev2_scale_labels import rebuild
from benchmarks.reporting.v64_recovery import SEED, SCHEDULES, cohort


def players(work, root, through, stop):
    """Use exactly the inputs, parameters and decisions from the policy error comparison."""
    fits = cohort(work, through)
    slots = {}
    panel, measured = dev.losses(work, root, fits, stop, choices=slots)
    early = read(root/f"book-{SEED}-early.json")
    main = read(root/f"book-{SEED}-{through}m.json")
    if (panel != early["panel"] or panel != main["panel"] or panel["boards"] != 8192
            or main["millions"] != through or main["role"] != early["role"]
            or main["role"] != "development" or main["selection"] != dev.SELECTION):
        raise ValueError("Mismatched development inputs")
    records = {}
    for m, fit in fits.items():
        row = main["fits"][str(m)] if m in SCHEDULES else early["observed"][str(m)]
        records[str(m)] = dict(**fit.identity(), **measured[m])
        if not records[str(m)].items() <= row.items():
            raise ValueError("Different finished player or V59 decisions")
    return panel, boards(work), slots, records


def boards(work):
    with np.load(check(work/DEV, PROTECTED[DEV]), allow_pickle=False) as source:
        data = {k: source[k] for k in ("x", "aux", "m", "source_row")}
        data["legal"] = np.arange(data["m"].shape[1]) < source["count"][:, None]
    return data


def half_permille(grade, board, uci):
    """Work in units of 1/2000 to preserve exact boundaries for changes of 0.10."""
    if "reason" in grade:
        child = board.copy()
        child.push_uci(uci)
        end = child.outcome(claim_draw=True)
        if end is None or grade["reason"] != end.termination.name or grade["nodes"] != 0:
            raise ValueError("Inconsistent terminal grade")
        value = 1000 if end.winner is None else 2000*int(end.winner == board.turn)
    else:
        w, d, l = (grade[k] for k in ("wins", "draws", "losses"))
        if (not all(type(x) is int and x >= 0 for x in (w, d, l))
                or w+d+l != 1000 or grade["nodes"] <= 0 or grade["depth"] <= 0):
            raise ValueError("Invalid judge response")
        value = 2*w+d
    if value/2000 != grade["points"]:
        raise ValueError("Wrong mover score")
    return value


def collect(rows, data, slots, bank):
    """Reconstruct the legal moves and check both grades before joining different budgets."""
    for row in rows:
        i = row["index"]
        board = rebuild(data["x"][i], data["aux"][i])
        moves = {int(col[i]): judge.from_slot(data, i, int(col[i]), board).uci()
                 for col in slots.values()}
        if (row["row"] != int(data["source_row"][i])
                or row["choices"] != {k: moves[int(col[i])] for k, col in slots.items()}
                or set(row["grades"]) != set(moves.values()) or len(moves) != len(row["grades"])):
            raise ValueError("Choices do not match the original board and slots")
        for slot, uci in moves.items():
            grades = row["grades"][uci]
            if slot in bank[i] or len(grades) != len(judge.BUDGETS):
                raise ValueError("Duplicate or incomplete child")
            bank[i][slot] = tuple(half_permille(g, board, uci) for g in grades)


def additional(slots, bank):
    """At 30M and 60M only the new fit can require additional Stockfish calls."""
    return [i for i, scored in enumerate(bank) if any(int(col[i]) not in scored for col in slots.values())]


def extend(work, folder, data, bank, plan, fresh, receipts, stop, *, execute):
    """Add a group of policies on all boards, or one additional policy on the missing boards."""
    stop()
    if any(k not in plan["slots"] or v.tolist() != plan["slots"][k] for k, v in fresh.items()):
        raise ValueError("Player slots do not match plan")
    ids = additional(fresh, bank)
    if len(fresh) != 1 and any(bank):
        raise ValueError("Add one new player at a time to an existing panel")
    if execute:
        folder.mkdir(parents=True, exist_ok=True)
        save(folder/"players.json", plan)
    if read(folder/"players.json") != plan:
        raise ValueError("Changed player or prediction")
    source = dict(players=digest(folder/"players.json"), previous=dict(receipts))
    if ids:
        if execute and not (folder/"verified.json").exists():
            judge.run_grades(work, folder, source, data, fresh, ids, workers=1, stop=stop)
        spec, rows = judge.verified(folder)
        if spec != dict(**source, ids=ids, judge=judge.STOCKFISH, options=judge.OPTIONS,
                        budgets=list(judge.BUDGETS), block=judge.BLOCK, proposal=False,
                        python_chess=chess.__version__, slots=list(fresh)):
            raise ValueError("Inconsistent panel, engine or selection")
        collect(rows, data, fresh, bank)
    return dict(new_boards=len(ids), distinct_children=sum(map(len, bank)),
                players=source["players"], grades=digest(folder/"verified.json") if ids else None)


def join(bank, slots):
    return {k: np.asarray([r[int(s)] for r, s in zip(bank, col, strict=True)], dtype=np.int32)
            for k, col in slots.items()}


def measure(work, through, execute):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(550*2**20)
    stop = partial(dev.guard, work)
    root = work/"v64/scale-eval"
    stop()
    panel, data, slots, records = players(work, root, through, stop)
    bank = [{} for _ in data["x"]]
    receipts = {}
    for m in SCHEDULES:
        if m > through:
            break
        stop()
        folder = root/"quality"/f"{SEED}-{m}m"
        current = {k: v for k, v in slots.items() if (k not in records or int(k) <= m)}
        fresh = current if m == 10 else {str(m): current[str(m)]}
        plan = dict(panel=panel, through=m, selection=dev.SELECTION,
                    fits={k: records[k] for k in current if k in records},
                    slots={k: v.tolist() for k, v in current.items()})
        receipts[str(m)] = extend(work, folder, data, bank, plan, fresh, receipts, stop, execute=execute)
    stop()
    grades = join(bank, slots)
    meta = dict(role="development", seed=SEED, through=through, params=982214, fits=records,
                panel=panel, grader=judge.STOCKFISH, options=judge.OPTIONS,
                budgets=list(judge.BUDGETS), receipts=receipts)
    return meta, slots, grades, np.count_nonzero(data["x"], axis=1)
