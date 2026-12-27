"""Records on the card for a run's batches: a ring for each source, filled by a thread of its own, and the draws from it.

    rings = Rings(feed.fill, {"games": (101581, 100_000_000, 1), "sfm": (8349, 20_000_000, 4)}, seed)     records in a batch, places, draws
    rings.fill_up(0.25)                 waits until a quarter of every ring is full
    rings.take_in()                     between two steps: what has come goes into free places. It never waits
    rec = rings.batch()                 uint8 [n, 32], the sources one after the other
    print(rings.news())                 how full the rings are, and how many new records came for each one drawn since the last call

A ring has rows of k records, k being what a batch takes of its source. Batch number i takes its record j out of row (i + shift[j]) modulo the rows, with one random shift for every j.
So a batch holds records of all ages, and in as many batches as there are rows, a round, every record is drawn once. That is how the former trainer drew the games out of its
reservoir (BinpackFeeder in trainer/resident_train.py). Draws with replacement would write over every third new record before anybody had seen it.

A new row takes the place of the oldest one once that one's records have been drawn `draws` times each. If the feeder is slower, records are drawn more often. If it is faster, it has to
wait, and it is never asked for more than is used. The other sources keep the four draws a record that they had in the former trainer. The feeder brings its records in random order out of many files at
once, so neighbours in a row are strangers.

    python t4/rings.py                  checks all that with records that carry numbers"""
import ctypes
import queue
import sys
import threading
import time

import numpy as np
import torch

PIECE, PIECES = 1 << 20, 3   # records that come to the card at a time, and such pieces under way for a ring


class Dry(RuntimeError):
    """The feeder brings nothing more"""


class Ring:
    def __init__(self, kind, k, records, draws, fill, seed, dev="cuda", piece=PIECE):
        self.kind, self.k, self.rows, self.draws, self.fill, self.dev = kind, k, max(4, records // k), draws, fill, dev
        self.data = torch.empty((self.rows * k, 4), dtype=torch.int64, device=dev)
        self.shift = torch.randint(1 << 40, (k,), device=dev, generator=torch.Generator(device=dev).manual_seed(seed))
        self.col = torch.arange(k, device=dev)
        self.full = self.next = 0                  # rows that hold records, the row that is written next
        self.round = self.at = self.drawn = 0      # rows that this round draws from, its batches so far, all batches
        self.since = [0] * self.rows               # the number of the batch from which on a row's present records are drawn
        self.came, self.told = 0, (0, 0)           # rows that came
        self.piece = max(1, min(piece // k, self.rows // 4))   # rows that come at a time
        self.free, self.ready, self.open, self.taken, self.closing = queue.Queue(), queue.Queue(), None, 0, False
        for _ in range(PIECES):
            self.free.put((torch.empty((self.piece * k, 4), dtype=torch.int64, pin_memory=True), torch.empty((self.piece * k, 4), dtype=torch.int64, device=dev), None))
        self.thread = threading.Thread(target=self._run, name=f"ring {kind}", daemon=True)
        self.thread.start()

    def _run(self):
        """The thread: records from the feeder into pinned memory, from there on a stream of its own to a place on the card where take_in() finds them"""
        try:
            side = torch.cuda.Stream()
            while True:
                host, card, used = self.free.get()
                if used is not None:
                    used.synchronize()   # the training's stream has taken these places' last records away
                if self.closing:
                    return
                self.fill(self.kind, host.data_ptr(), len(host))
                with torch.cuda.stream(side):
                    card.copy_(host, non_blocking=True)
                    there = torch.cuda.Event()
                    there.record()
                self.ready.put((host, card, there))
        except Exception as e:   # take_in() raises it where somebody listens
            self.ready.put(e)

    def is_free(self):
        """Whether the next row may be written: it is empty, or every record in it has been drawn often enough"""
        return self.full < self.rows or self.drawn - self.since[self.next] >= self.draws * self.rows

    def take_in(self):
        while True:
            if self.open is None:
                try:
                    got = self.ready.get_nowait()
                except queue.Empty:
                    return
                if isinstance(got, Exception):
                    raise Dry(f"no more records of the {self.kind}: {got}") from got
                torch.cuda.current_stream().wait_event(got[2])
                self.open, self.taken = got, 0
            host, card, _ = self.open
            while self.taken < self.piece and self.is_free():
                row, k = self.next, self.k
                self.data[row * k:(row + 1) * k].copy_(card[self.taken * k:(self.taken + 1) * k])
                # while the ring grows, a row's records are first drawn from the next round on, for then the rounds change their length
                self.since[row] = self.drawn + (self.round - self.at if self.round < self.rows else 0)
                self.full, self.next = max(self.full, row + 1), (row + 1) % self.rows
                self.taken, self.came = self.taken + 1, self.came + 1
            if self.taken < self.piece:
                return
            used = torch.cuda.Event()
            used.record()
            self.free.put((host, card, used))
            self.open = None

    def draw(self, out):
        """A batch's records of this source into out int64 [k, 4]"""
        if self.at == self.round:   # a new round, over all rows that are there by now
            self.at, self.round = 0, self.full
        torch.index_select(self.data, 0, (self.shift + self.at) % self.round * self.k + self.col, out=out)
        self.at, self.drawn = self.at + 1, self.drawn + 1

    def news(self):
        """How full, and the new records for each one drawn since the last call (none before the first draw)"""
        came, drawn = self.came - self.told[0], self.drawn - self.told[1]
        self.told = self.came, self.drawn
        return self.full / self.rows, came / drawn if drawn else None

    def close(self):
        self.closing = True
        self.free.put((None, None, None))


class Rings:
    def __init__(self, fill, sources, seed, dev="cuda", piece=PIECE):
        """fill(kind, address, records) puts fresh records into memory and returns when they are there, without holding Python up. sources: kind to (k, records, draws)"""
        self.dev, self.n = dev, sum(k for k, _, _ in sources.values())
        self.rings = [Ring(kind, *s, fill, seed + i, dev, piece) for i, (kind, s) in enumerate(sources.items())]

    def take_in(self):
        for r in self.rings:
            r.take_in()

    def fill_up(self, part, patience=900.0, say=None):
        t = told = time.time()
        while min(r.full / r.rows for r in self.rings) < part:
            self.take_in()
            time.sleep(0.005)
            if time.time() - t > patience:
                raise Dry(f"the rings are not full to {part:.0%} after {patience:.0f} s: {self.news()}")
            if say and time.time() - told > 15:
                told = time.time()
                say(f"filling the rings: {self.news()}")

    def batch(self):
        rec, at = torch.empty((self.n, 4), dtype=torch.int64, device=self.dev), 0
        for r in self.rings:
            r.draw(rec[at:at + r.k])
            at += r.k
        return rec.view(torch.uint8)

    def weight(self):
        """The mean of the weights that the first source's records carry"""
        r = self.rings[0]
        return float(r.data[:r.full * r.k].view(torch.float32)[:, 7].mean(dtype=torch.float64))

    def news(self):
        said = [(r.kind, *r.news()) for r in self.rings]
        text = "rings full" if all(full == 1 for _, full, _ in said) else "rings " + ", ".join(f"{kind} {full:.0%}" for kind, full, _ in said)
        return text + "".join(f"{', new for one drawn: ' if i == 0 else ', '}{kind} {new:.2f}" for i, (kind, _, new) in enumerate(said) if new is not None)

    def close(self):
        """Ends the threads, as soon as the feeder has given them what they wait for. True when they are gone"""
        for r in self.rings:
            r.close()
        for r in self.rings:
            r.thread.join(timeout=20)
        return not any(r.thread.is_alive() for r in self.rings)


def check():
    """Two rings of numbered records, one whose feeder is quick and one whose feeder is slow: how often is each record drawn before another takes its place"""
    given, slow = {"quick": 0, "slow": 0}, {"quick": 0.0, "slow": 0.1}

    def fill(kind, address, n):
        rec = np.ctypeslib.as_array((ctypes.c_int64 * (4 * n)).from_address(address)).reshape(n, 4)
        rec[:, 0], rec[:, 1:] = np.arange(given[kind], given[kind] + n), 7
        given[kind] += n
        time.sleep(slow[kind])

    batches, sources, bad = 3000, {"quick": (1000, 40_000, 1), "slow": (500, 30_000, 4)}, []
    rings = Rings(fill, sources, 1, piece=4000)
    rings.fill_up(0.25)
    seen = {k: torch.zeros(4_000_000, dtype=torch.int32, device="cuda") for k in sources}
    ages = []
    for i in range(batches):
        rings.take_in()
        rec, at = rings.batch().view(torch.int64), 0
        for r in rings.rings:
            some = rec[at:at + r.k, 0]
            seen[r.kind].index_add_(0, some, torch.ones_like(some, dtype=torch.int32))
            at += r.k
            if i % 500 == 499 and i > 1000:
                ages.append(float(some.double().std()) / (r.rows * r.k / 12 ** 0.5))
        time.sleep(0.001)   # a step takes its time, and the threads have theirs
    for r in rings.rings:
        many, rows = seen[r.kind], r.came
        gone = many[:(rows - r.rows) * r.k].float()   # those that others have replaced
        first = many[r.rows * r.k:(rows - r.rows) * r.k].float()   # without the first filling, whose rounds were short
        good = len(first) > 20 * r.k and int(gone.min()) >= r.draws and int(many.sum()) == batches * r.k
        if r.kind == "quick":
            good = good and float(first.mean()) < 1.5
        print(f"{'ok  ' if good else 'FAIL'}  {r.kind}: {rows:,} rows of {r.k} came for {batches:,} batches, a record was drawn {float(first.mean()):.2f} times before another took its place, "
              f"{int(gone.min())} times at the least and {int(gone.max())} at the most ({r.draws} asked for)", flush=True)
        if not good:
            bad.append(r.kind)
    good = min(ages) > 0.7
    print(f"{'ok  ' if good else 'FAIL'}  a batch's records are spread over the ring's ages, {min(ages):.2f} to {max(ages):.2f} of an even spread", flush=True)
    if not good:
        bad.append("ages")
    print(f"{rings.news()}, threads ended: {rings.close()}", flush=True)
    return not bad


if __name__ == "__main__":
    ok = check()
    print("ALL CHECKS PASS" if ok else "FAILED", flush=True)
    sys.exit(not ok)
