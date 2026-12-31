"""A run's state in one file of about 1.1 GB: both tables with their moments, the small layers with their optimizer's state, and the step. That of a finishing run has 0.2 GB, for
its tables stand still and are saved in the engine's whole numbers.

    kept = state(step, about, more)          off the card, between two steps. A copy, so training may go on at once
    save(path, kept)                         the file, with a sum over all of it at its end. Any thread may do that
    more = load_state(step, path, about)     into a Step that has its schedule already. It goes on with the very numbers that were saved
    head, arrays = read(path)
    net = held(arrays, net)                  the network in it, in the form that net.write() and Step take. The given one lends it its vocabularies

about says which run it is (names and numbers that JSON can hold), more is anything to go with it. load_state() refuses a file that is not whole, the state of another run and
arrays of another shape, and it changes nothing in the Step before all that is settled.

The file: eight letters, the length of a text, the text (JSON, filled up with blanks to a multiple of 64 bytes), then the arrays one after the other, then 32 bytes of BLAKE2b."""
import copy
import hashlib
import json
import math
import os
import struct
import types

import numpy as np
import torch

from net import table_rows
from board import Board
from pairs import Pairs
from step import both_tables, kin_rows
from tail import QUICK

MAGIC, KINDS = b"T4STATE1", {"int32": np.int32, "float32": np.float32, "int16": np.int16, "int8": np.int8}


def network(net, board, rel, tail):
    """A network in the form that net.write() and Step take: tables in one of the forms that net.py knows, the small layers by the names that tail.py gives them, vocabularies from net"""
    out = copy.copy(net)
    out.board, out.rel, out.kept = board, rel, {}
    for name in ("W2", "b2", "W3", "b3", "Wo", "bo", "bias"):
        setattr(out, name, tail[name])
    out.Wd, out.bd, out.pd = tail["draw"], tail["draw_b"], tail["draw_p"]
    return out


def held(arrays, net):
    """The network that a state's arrays make"""
    tables = [arrays["board"], arrays["rel"]] if "board" in arrays else both_tables(*(arrays[k] for k in ("board.hi", "board.lo", "relation.hi", "relation.lo")), table_rows(net))
    if "common.w" in arrays:
        tables = Board.folded(tables[0], arrays["common.w"]), tables[1]
    if "kin.w" in arrays:
        parts = next(p for p, many in (kin_rows(len(tables[1]), x) for x in (None, net)) if many == len(arrays["kin.w"]))
        tables = tables[0], Pairs.folded(tables[1], arrays["kin.w"], parts)
    out = network(net, *tables, {k[5:]: v.clone() for k, v in arrays.items() if k.startswith("tail.")})   # copies, so that the file's memory can go
    out.quick = {k[6:]: v.clone() for k, v in arrays.items() if k.startswith("quick.")}
    return out


def places(step):
    """The Step's tensors that are saved as they stand"""
    out = {} if step.engine else {f"board.{k}": getattr(step.board, k) for k in ("hi", "lo", "mo", "ve", "mx")}
    out.update({f"common.{k}": v for k, v in (step.board.common or {}).items()})
    out.update({f"kin.{k}": v for k, v in step.relation.kin.items()} if step.relation is not None else {})
    out.update({f"fold.{k}": v for k, v in step.fold.arrays.items()} if step.fold else {})
    out.update({f"tail.{k}": v for k, v in step.tail.state().items()})
    out.update({f"quick.{k}": getattr(step.quick, k) for k in QUICK} if step.quick else {})
    return out


def still(step):
    """The tables of a finishing run in the engine's steps, 1/2048 and 1/128. Their finer digits are all zero. With lanes in bytes the steps are others, and the tables stay in the trainer's own"""
    board, rel = step.tables()
    if step.bytes:
        return dict(board=board, rel=rel)
    return dict(board=(board >> 16).to(torch.int16), rel=(rel >> 20).to(torch.int8))


def moving(step):
    """What the small layers' optimizer moves, in its order"""
    return [p for g in step.opt.param_groups for p in g["params"]]


def state(step, about, more=None):
    step.settle()
    arrays, rest = {k: v.detach().cpu() for k, v in places(step).items()}, None
    if step.engine:
        arrays.update({k: v.cpu() for k, v in still(step).items()})
    elif step.relation is not None:
        kept = step.relation.state()
        arrays.update({f"relation.{k}": v.cpu() for k, v in kept.items() if torch.is_tensor(v)})
        rest = {k: v for k, v in kept.items() if not torch.is_tensor(v)}
    for i, s in step.opt.state_dict()["state"].items():
        arrays.update({f"optimizer.{i}.{k}": v.detach().cpu() for k, v in s.items()})
    head = dict(about=about, done=step.done, relation=rest, more=more or {}, arrays=[[k, str(v.dtype).split(".")[1], list(v.shape)] for k, v in arrays.items()])
    return head, arrays


def save(path, kept):
    head, arrays = kept
    text = json.dumps(head).encode()
    text += b" " * (-(len(MAGIC) + 4 + len(text)) % 64)
    total = hashlib.blake2b(digest_size=32)
    with open(path + ".part", "wb") as f:
        for part in [MAGIC + struct.pack("<I", len(text)) + text] + [v.contiguous().reshape(-1).view(torch.uint8).numpy() for v in arrays.values()]:
            total.update(part)
            f.write(part)
        f.write(total.digest())
    os.replace(path + ".part", path)
    return path


def read(path):
    """The text and the arrays of a file whose sum is right"""
    raw = np.fromfile(path, np.uint8)
    if len(raw) < 64 or raw[:8].tobytes() != MAGIC or hashlib.blake2b(raw[:-32], digest_size=32).digest() != raw[-32:].tobytes():
        raise ValueError(f"{path} is not a whole state, {len(raw):,} bytes")
    n = struct.unpack("<I", raw[8:12].tobytes())[0]
    head, at, arrays = json.loads(raw[12:12 + n].tobytes()), 12 + n, {}
    for name, kind, shape in head["arrays"]:
        size = KINDS[kind]().itemsize * math.prod(shape)
        arrays[name] = torch.from_numpy(raw[at:at + size].view(KINDS[kind]).reshape(shape))
        at += size
    if at != len(raw) - 32:
        raise ValueError(f"{path}: its arrays end at byte {at:,} of {len(raw):,}")
    return head, arrays


def load_state(step, path, about):
    head, arrays = read(path)
    mine = json.loads(json.dumps(about))
    if head["about"] != mine:
        other = [f"{k}: {head['about'].get(k)} there, {mine.get(k)} here" for k in {**mine, **head["about"]} if head["about"].get(k) != mine.get(k)]
        raise ValueError(f"{path} is the state of another run. {', '.join(other)}")
    want = {k: v.shape for k, v in places(step).items()}
    if step.engine:
        want.update({k: v.shape for k, v in still(step).items()})
    elif step.relation is not None:
        rows = {f"relation.{k}": v.shape for k, v in step.relation.state().items() if torch.is_tensor(v)}
        want.update(rows)
        arrays.update({k: arrays[k][:shape[0]] for k, shape in rows.items() if k in arrays})   # some kernels keep a row of zeros behind the last one, others do not
    params = moving(step)
    optimizer = {k: v for k, v in arrays.items() if k.startswith("optimizer.")}
    want.update({k: () if k.endswith(".step") else params[int(k.split(".")[1])].shape for k in optimizer})
    wrong = [k for k in {**want, **arrays} if k not in want or k not in arrays or tuple(arrays[k].shape) != tuple(want[k])]
    if wrong or (head["done"] > 0) != (len(optimizer) == 4 * len(params)):
        raise ValueError(f"{path} does not fit this trainer: {', '.join(wrong) or 'the optimizer has no state'}")
    if step.engine:
        step.load_net(held(arrays, types.SimpleNamespace()))
    with torch.no_grad():
        for k, v in places(step).items():
            v.copy_(arrays[k])
    if step.relation is not None and not step.engine:
        step.relation.load_state({**{k[9:]: v for k, v in arrays.items() if k.startswith("relation.")}, **head["relation"]})
    d = step.opt.state_dict()
    d["state"] = {}
    for k, v in optimizer.items():
        _, i, name = k.split(".")
        d["state"].setdefault(int(i), {})[name] = v
    step.opt.load_state_dict(d)
    step.done, step.behind, step.quick_new = head["done"], False, False
    step.board.last.fill_(step.done)   # every row stands where that step left it
    if step.board.common:
        step.board.renew_common()
    step.refresh()
    return head["more"]
