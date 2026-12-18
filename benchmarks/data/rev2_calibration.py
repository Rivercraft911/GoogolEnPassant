"""Build local references for a BT4, Blunder and Book GPU calibration."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.data import rev2_labels as labels
from benchmarks.data.rev2_bt4 import Teacher, EXPORTS
from benchmarks.data.rev2_bundle import prepare, reference, inventory
from benchmarks.data.rev2_cache import check
from benchmarks.evaluation.rev2_matches import digest, read
from benchmarks.evaluation.rev2_teacher_audit import validate


BOOK = "c6f2511e1e8b0c2a0b5957910d1007267db784fe65aa00534f59460efce30a0b"


def sample(shard):
    """Keep 64 ordinary, 32 castling and 32 en passant rows from the same prefix."""
    with np.load(shard, allow_pickle=False) as data:
        n = 65_536
        x, aux, moves = [data[k][:n] for k in ("x", "aux", "m")]
        src, dst = moves.transpose(2, 0, 1)
        castle = ((x[:, 4] == 6) & ((src == 4) & ((dst == 2) | (dst == 6))).any(1))
        ep = aux[:, 1] != 0
        ids = np.concatenate([np.flatnonzero(~(castle | ep))[:64],
                              np.flatnonzero(castle & ~ep)[:32], np.flatnonzero(ep)[:32]])
        if len(ids) != 128:
            raise ValueError("Incomplete teacher reference panel")
        return ids, {k: data[k][ids] for k in data.files}


def round_trip(folder, batch, net, ref):
    """Check a real label file through the training reader without a training step."""
    import mlx.core as mx
    from benchmarks.training.rev2 import load_inputs
    from gep.training.core import labeled
    mx.set_default_device(mx.cpu)
    path = folder / "sample.npz"
    np.savez(path, **batch)
    shard = dict(file=path.name, rows=len(batch["x"]), sha256=digest(path))
    item = labels.label(net, path, shard, folder / "bt4-00.npz", batch=128, check=lambda: None)
    manifest = folder / "bt4.json"
    info = labels.publish(manifest, net.sha, [item], [shard])
    _, keys = labels.bind(manifest, [shard], info["labels_sha256"])
    original = labeled(path)
    legal = np.asarray(original[3])
    probs = labels.unpack(keys[0], legal)
    result = labels.parity(probs, ref, legal)
    mixed = load_inputs(path, shard["rows"], .8, label_key=keys[0])
    np.testing.assert_allclose(np.asarray(mixed[4]), .8 * probs + .2 * np.asarray(original[4]), atol=1e-7)
    for i in (0, 1, 2, 3, 5):
        np.testing.assert_array_equal(np.asarray(mixed[i]), np.asarray(original[i]))
    return result


def prepare_hybrid(work):
    """Qualify the teacher before packaging the approved files. Keep the gate games local."""
    root = work / "v63"
    validate(root)
    files, _ = prepare(work, 2)
    folder = root / "transfer"
    folder.mkdir(exist_ok=True)
    weights = check(work.parent / "releases/v1.0.0/book.safetensors", BOOK)
    files["book-reference.safetensors"] = weights
    files["book-reference.npz"] = folder / "book-reference.npz"
    reference(weights, files["dev.npz"], files["book-reference.npz"], size="book")
    first = read(files["manifest.json"])["shards"][0]
    ids, batch = sample(check(work / "v61/data" / first["file"], first["sha256"]))
    full = Teacher(root / "bt4/bt4-f32.onnx")
    if EXPORTS[full.sha] != "f32":
        raise ValueError("Expected FP32 reference")
    probs, legal = labels.generate(full, batch, batch=128, check=lambda: None)
    files["bt4-reference.npz"] = folder / "bt4-reference.npz"
    np.savez(files["bt4-reference.npz"], ids=ids, probs=probs, legal=legal,
             source=first["sha256"], export=full.sha)
    del full
    files["bt4.onnx"] = root / "bt4/bt4-f16.onnx"
    half = Teacher(files["bt4.onnx"])
    if EXPORTS[half.sha] != "f16":
        raise ValueError("Expected FP16 teacher")
    with TemporaryDirectory(dir=folder) as tmp:
        result = round_trip(Path(tmp), batch, half, probs)
    print("CPU BT4 round trip", result, flush=True)
    return files, inventory(files)
