"""Lanes that sleep. Positions with 26 men and more, with 13 to 25 and with fewer have a board table each, so each of these numbers of men makes its own use of the 1,024 lanes. A lane that is off in all
positions of one of them, or at its limit in all of them, says nothing there and hears nothing on the way back, so its rows in that table learn no more.

    told = wake(S, net, rec, 0.01)

gives each lane that moves in fewer than this share of the views the rows that it has in a neighbouring table, if it is awake there, and a new beginning in the readouts that this number of men has for itself:
what it has said all the time goes into their biases, and its weights there are nought, from where they learn. The readout of 25 to 28 men knows the lane from positions with 25 and keeps its weights.
The other numbers of men keep all their values. The moments of all weights are at zero afterwards, so this is for a run's beginning. It gives a pair for each number of men, how many lanes slept and how many of
them are awake now. Known: units that have died and are drawn anew while a network learns, Sokar and others 2023 (ReDo)."""
import math

import torch

from board import BLOCKS, LANES, ROWS
from state import network

MEN, OWN, NEXT = ((26, 32), (13, 25), (0, 12)), ([7], [3, 4, 5], [0, 1, 2]), ((1, 2), (0, 2), (1, 0))


def said(S, rec):
    """The shares of these positions' views in which each lane is between its limits and at the upper one, [1024] each"""
    kept, moves, top = (S.at_last, S.board.margin), 0, 0
    if S.bytes:   # without the marks of sums near a window's end, see BYTES in board.h
        S.at_last, S.board.margin = True, -math.inf
    o = S.forward(rec, torch.ones(len(rec), device=S.dev))[1]
    S.at_last, S.board.margin = kept if S.bytes else (S.at_last, S.board.margin)
    for c in S.board.roots()[o.view_slot.long()].split(16384):
        moves, top = moves + ((c > 0) & (c < 255)).sum(0), top + (c == 255).sum(0)
    return moves / (2 * len(rec)), top / (2 * len(rec))


def wake(S, net, rec, share):
    men, told = rec[:, 27], []
    each = [said(S, rec[(men >= low) & (men <= high)][:S.N]) for low, high in MEN]
    w, rel = S.tables()
    w, t = w.view(len(MEN), BLOCKS // len(MEN) * ROWS, LANES), {k: v.clone() for k, v in S.tail.state().items()}
    old = w.clone()
    for k in range(len(MEN)):
        asleep, woken = each[k][0] < share, torch.zeros(LANES, dtype=torch.bool, device=S.dev)
        if not S.school or tuple(S.school) == MEN[k]:
            for other in NEXT[k]:
                now = asleep & ~woken & (each[other][0] >= share)
                w[k][:, now] = old[other][:, now]
                woken |= now
            on = (woken & (each[k][1] > 0.5)).repeat(2)
            for b in OWN[k]:
                for weights, bias in (("W2", "b2"), ("draw", "draw_b")):
                    t[bias][b] += t[weights][b][..., on].sum(-1)
                    t[weights][b][..., woken.repeat(2)] = 0
        told.append((int(asleep.sum()), int(woken.sum())))
    S.load_net(network(net, w.view(BLOCKS * ROWS, LANES), rel, t))
    return told
