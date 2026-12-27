"""Reads a luxpack file with nothing but python-chess and zstandard, step by step as README.md describes it.

    python plain.py FILE [N]      its first rows, as `luxpack rows FILE N` prints them

It is slow and shares no line with luxpack.h. So it checks both the header and the description, and it shows how a reader in another language can look."""
import math
import struct
import sys
import zlib

import chess
import zstandard

HOMES = {chess.KING: (0,), chess.QUEEN: (4, 20), chess.ROOK: (8, 10), chess.BISHOP: (12, 14), chess.KNIGHT: (16, 17), chess.PAWN: tuple(range(24, 32))}
STEPS = ((0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1))        # north, east, north east, north west, south, west, south west, south east
LEAPS = ((1, 2), (-1, 2), (2, 1), (-2, 1), (1, -2), (-1, -2), (2, -1), (-2, -1))
MEN = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
WRITTEN, PASSED = 16, 17


def chunks(data):
    """The parts of a file: their names and what is in them. Each holds its own sum"""
    at = 0
    while at < len(data):
        name, size, total = struct.unpack_from("<4sII", data, at)
        body = data[at + 12:at + 8 + size]
        if zlib.crc32(body) != total:
            raise ValueError(f"a wrong byte in the part {name} at {at}")
        yield name.decode(), body, at
        at += 8 + size


def columns(body):
    version, rows, families, nodes, many = struct.unpack_from("<5I", body)
    if version != 2:
        raise ValueError(f"version {version}")
    at, out, how = 20 + 16 * many, {}, {}
    for i in range(many):
        name, packed, kind, _, size, whole = struct.unpack_from("<4sBBHII", body, 20 + 16 * i)
        part = body[at:at + size]
        out[name.decode()] = zstandard.ZstdDecompressor().decompress(part, max_output_size=whole) if packed else part
        assert len(out[name.decode()]) == whole
        how[name.decode()] = kind
        at += size
    return rows, families, nodes, out, how


class Numbers:
    """Numbers of any size: seven bits a byte, the lowest first, the sign in the lowest bit"""

    def __init__(self, data):
        self.data, self.at = data, 0

    def byte(self):
        self.at += 1
        return self.data[self.at - 1]

    def number(self):
        z = shift = 0
        while True:
            b = self.byte()
            z |= (b & 127) << shift
            shift += 7
            if b < 128:
                return -(z + 1 >> 1) if z & 1 else z >> 1


class Line:
    """A position, and for each side and place the square on which its man arrived last"""

    def __init__(self, board):
        self.board, self.square = board, {}
        for side in chess.COLORS:
            for kind in MEN:
                for home, s in zip(HOMES[kind], sorted(board.pieces(kind, side))):
                    self.square[side, home] = s

    def copy(self):
        new = Line.__new__(Line)
        new.board, new.square = self.board.copy(stack=False), dict(self.square)
        return new

    def read(self, byte, beside):
        """The move that a byte means, as python-chess writes it. A move beside the line names its man by the order of squares"""
        if byte == PASSED:
            return chess.Move.null()
        side, place, step = self.board.turn, byte >> 3, byte & 7
        north = 1 if side else -1
        base, part = next((h, place - h) for kind, homes in HOMES.items() for h in homes if h <= place < h + {chess.KING: 2, chess.QUEEN: 4, chess.ROOK: 2, chess.BISHOP: 2}.get(kind, 1))
        kind = next(k for k, homes in HOMES.items() if base in homes)
        s = sorted(self.board.pieces(kind, side))[HOMES[kind].index(base)] if beside else self.square[side, base]
        x, y = chess.square_file(s), chess.square_rank(s) if side else 7 - chess.square_rank(s)   # the rank as the side sees it
        promotion = None
        if kind == chess.KING:
            if part:
                return chess.Move(s, s + (2 if step else -2))
            u, v = x + STEPS[step][0], y + STEPS[step][1]
        elif kind == chess.KNIGHT:
            u, v = x + LEAPS[step][0], y + LEAPS[step][1]
        elif kind == chess.PAWN:
            way = step if step < 4 else (0, 2, 3)[step - 4]
            u, v = x + {2: -1, 3: 1}.get(way, 0), y + 1 + (way == 1)
            if v == 7:
                promotion = chess.QUEEN if step < 4 else chess.KNIGHT
        else:
            line = part + 2 if kind == chess.BISHOP else part   # along the file, along the rank, along the diagonal that climbs to the h-file, along the other one
            u = x if line == 0 else (x + step) % 8
            v = ((y + step) % 8, y, y + u - x, y - u + x)[line]
        assert 0 <= u < 8 and 0 <= v < 8 and north
        return chess.Move(s, chess.square(u, v if side else 7 - v), promotion)

    def place(self, kind, square):
        """The first place that holds the square of a man of the side to move"""
        return next((h for h in HOMES[kind] if self.square.get((self.board.turn, h)) == square), None)

    def make(self, move):
        b, side, places = self.board, self.board.turn, []   # places: which ones hold another square now
        if move:
            to = move.to_square
            if b.is_castling(move):
                east = to > move.from_square
                places.append((self.place(chess.ROOK, move.from_square + (3 if east else -4)), move.from_square + (1 if east else -1)))
            places.append((self.place(b.piece_type_at(move.from_square), move.from_square), to))
        b.push(move)
        b.clear_stack()
        if move and move.promotion:   # the first place that is free: nobody has been there, or nobody of this kind and side stands where its man arrived last
            man = chess.Piece(move.promotion, side)
            places = [(next((h for h in HOMES[move.promotion] if self.square.get((side, h), to) == to or b.piece_at(self.square[side, h]) != man), None), to)]
        for home, square in places:
            if home is not None:
                self.square[side, home] = square


def order(board):
    """The legal moves as the shares count them"""
    side = board.turn

    def key(m):
        a, b = (m.from_square, m.to_square) if side else (m.from_square ^ 56, m.to_square ^ 56)
        dx, dy, kind = (b & 7) - (a & 7), (b >> 3) - (a >> 3), board.piece_type_at(m.from_square)
        if board.is_castling(m):
            return 27, dx > 0, 0
        if m.promotion:
            return 24 + (0 if not dx else 1 if dx < 0 else 2), b, m.promotion
        if board.is_en_passant(m):
            return 21, dx < 0, 0
        if kind == chess.PAWN:
            return (1 if dy == 2 else 0 if not dx else 2 if dx < 0 else 3), b, 0
        if kind == chess.KNIGHT:
            return 4 + LEAPS.index((dx, dy)), b, 0
        if kind == chess.KING:
            return 20, b, 0
        return 12 + STEPS.index(((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))), b, 0

    return sorted(board.legal_moves, key=key)


def root(c, f, families, at):
    """The f-th family's first position. at: where its men begin in the column"""
    squares = [8 * i + k for i in range(8) for k in range(8) if c["ROOT"][i * families + f] >> k & 1]
    board = chess.Board(None)
    for i, s in enumerate(squares):
        code = c["MEN "][at + i // 2] >> 4 * (i & 1) & 15
        board.set_piece_at(s, chess.Piece(MEN[code & 7], code < 8))
    state, file, clock = c["STAT"][3 * f:3 * f + 3]
    board.turn, board.halfmove_clock = not state & 1, clock
    board.castling_rights = sum(chess.BB_SQUARES[s] for k, s in enumerate((chess.H1, chess.A1, chess.H8, chess.A8)) if state >> k + 1 & 1)
    board.ep_square = chess.square(file - 1, 2 if state & 1 else 5) if file else None
    return board, at + (len(squares) + 1) // 2


def value(a):
    return -math.cos(math.pi * a / 1023)


def drawn(e, a):
    m = min(a, 1023 - a) >> 3
    return (1 - abs(value(a))) * math.sin(math.pi / 2 * e / m) ** 2 if m else 0.0


def shares(levels):
    n, one, two = len(levels), sum(levels) / 15, sum(x * x for x in levels) / 225
    least = max(0.0, (math.sqrt(max(0.0, one * one - n * (two - 1))) - one) / n)
    p = [(least + x / 15) ** 2 for x in levels]
    return [x / sum(p) for x in p]


def families(body):
    """The families of a block: what is said of each, and its rows"""
    rows, many, moves, c, how = columns(body)
    head, more, ties = Numbers(c["HEAD"]), Numbers(c.get("MORE", b"")), iter(c.get("TIES", b""))
    written = {name: iter(struct.iter_unpack("<H", c.get(name, b""))) for name in ("LINW", "SIDW")}
    run, beside = iter(c.get("RUNS", b"")), iter(c.get("SIDE", b""))
    level, at = [], 0   # for each part of the levels the place of the next one, counted in halves of a byte
    for size, in struct.iter_unpack("<I", c.get("PART", b"")):
        level.append(2 * at)
        at += size
    assert at == len(c.get("LIKE", b""))
    kept, at = [], 0   # the moves of the lines, a band for sixteen plies, the last one for all later ones
    for size, in struct.iter_unpack("<I", c.get("BAND", b"")):
        kept.append(iter(c["LINE"][at:at + size]))
        at += size
    assert at == len(c.get("LINE", b""))
    row = source = number = men = 0

    def said(line):
        nonlocal row, last, seen, share
        board = line.board
        a = c["WONH"][row] << 2 | c["WONL"][row // 4] >> 2 * (row % 4) & 3
        if how["WONH"]:   # the difference to what was foretold: the last row's value, seen from this side
            a = a + (last if board.turn == seen else 1023 - last) & 1023
        last, seen = a, board.turn
        e, room = 0, min(a, 1023 - a) >> 3
        if "DRAW" in c:   # the difference to the last row's share of the room
            e = (share[0] * room + share[1] // 2) // share[1] + c["DRAW"][row] & 63
            share = (e, room) if room else (3, 4)
        r = {"board": board.copy(stack=False), "a": a, "e": e, "value": value(a), "drawn": drawn(e, a)}
        if "FLAG" in c:
            r["flags"] = c["FLAG"][row // 4] >> 2 * (row % 4) & 3
        if "LIKE" in c:
            legal = order(board)
            n = len(legal)
            levels, lifted = [], board.copy(stack=False)
            lifted.remove_piece_at(board.king(board.turn))
            for m in legal:
                to = m.to_square if not board.is_castling(m) else m.to_square + (1 if m.to_square > m.from_square else -2)
                by = lifted.attackers(not board.turn, to)
                what = 1 if board.color_at(to) == (not board.turn) else 2 if by & board.pieces(chess.PAWN, not board.turn) else 3 if by else 0
                best = max(levels, default=0)
                part = 8 * what + next(i for i, top in enumerate((0, 1, 2, 3, 5, 7, 10, 15)) if best <= top)
                levels.append(c["LIKE"][level[part] // 2] >> 4 * (level[part] % 2) & 15)
                level[part] += 1
            most = [i for i in range(n) if levels[i] == max(levels)]
            r.update(moves=legal, levels=levels, shares=shares(levels), best=legal[most[next(ties) if len(most) > 1 else 0]])
        if x := c["SEEK"][row] if "SEEK" in c else 0:   # the best move that a search has found, 1 for the teacher's own
            r["found"] = r["best"] if x == 1 else order(board)[x - 2]
        row += 1
        return r

    for f in range(many):
        count, kinds = head.number(), head.byte()
        on, n = head.number(), head.number()
        source, number = source + on, n if on else number + n
        about = {"source": source, "number": number, "ply": head.number(), "result": head.byte(), "kept": kinds & 7, "beside": kinds >> 3 & 7, "rows": []}
        board, men = root(c, f, many, men)
        line = [Line(board)]
        last, seen, share = 512, board.turn, (3, 4)
        if kinds >> 7:
            about["rows"].append({"kind": about["kept"], "depth": 0, **said(line[0])})
        for _ in range(count):
            x = next(run)
            if x & 2:
                del line[len(line) - more.number():]
            way = x >> 2
            if way == 63:
                way += more.number()
            for left in range(way, -1, -1):   # the moves on the way, and the row's own at the end
                aside = not left and x & 1
                byte = next(beside if aside else kept[min((about["ply"] + len(line) - 1) // 16, 63)])
                if byte == WRITTEN:
                    w = next(written["SIDW" if aside else "LINW"])[0]
                    s, to, k = w & 63, w >> 6 & 63, w >> 12
                    move = chess.Move.null() if k == 8 else chess.Move(s, s + (2 if to > s else -2)) if k == 2 else chess.Move(s, to, k - 2 if k > 3 else None)
                else:
                    move = line[-1].read(byte, aside)
                new = line[-1].copy()
                new.make(move)
                if not left:
                    about["rows"].append({"kind": about["beside" if aside else "kept"], "depth": len(line), "move": move, **said(new)})
                if not aside:
                    line.append(new)
        yield about
    assert row == rows


def main():
    with open(sys.argv[1], "rb") as f:
        data = f.read()
    most = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for name, body, _ in chunks(data):
        for f in families(body) if name == "LUXB" else ():
            for r in f["rows"]:
                if not most:
                    return
                most -= 1
                line = f"{' '.join(r['board'].fen(en_passant='xfen').split()[:5])} 1 | {r['a']} {r['e']} {r.get('flags', 0)}"
                if "best" in r:
                    line += f" | {r['best'].uci()} |" + "".join(f" {m.uci()}:{x}" for m, x in zip(r["moves"], r["levels"]))
                if "found" in r:
                    line += f" | found {r['found'].uci()}"
                print(line)


if __name__ == "__main__":
    main()
