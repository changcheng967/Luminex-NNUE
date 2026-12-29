# luxpack

luxpack is Luminex's file format for chess positions that a teacher has scored, made for training evaluation networks. It keeps a position beside the game or the search that it comes from, so most positions cost one or two bytes for the moves that lead to them. The room that this saves goes to what the teacher said: how likely a win, a draw and a loss are, and how much she likes every legal move.

A reader needs zstd and nothing else. `luxpack.h` writes and reads the format in C++, `tool.cpp` is a command line tool with a converter to binpack, and `plain.py` is a slow reader in plain Python that shares no code with the header. The checks in `test` hold the two against each other.

Version 2, described here, is final since December 27, 2026. What its files mean does not change any more, and every later luxpack will read them. A change of the layout would get a number of its own.

## Numbers

Both formats were read by one thread on the same machine up to the same training records of 32 bytes (AMD EPYC 9V74, zstd 1.5.5, December 27, 2026). `test/run.sh speed` repeats it anywhere.

| A position with its value | Leela's games, 48 MB of test91 | | One move off our own games | |
|---|---|---|---|---|
| binpack | 2.57 bytes | 36.1 ns | 34 bytes | 31.5 ns |
| luxpack, packed | 2.01 bytes | 20.3 ns | 4.33 bytes | 32.6 ns |
| luxpack, light | 2.25 bytes | 19.2 ns | 5.30 bytes | 28.9 ns |
| luxpack, plain | 4.05 bytes | 17.6 ns | 6.58 bytes | 27.5 ns |

An older Intel Xeon at 2.3 GHz needs longer for everything and keeps the order:

| | Leela's games | One move off our own games |
|---|---|---|
| binpack | 70.2 ns | 53.6 ns |
| luxpack, packed | 37.1 ns | 54.1 ns |
| luxpack, light | 34.9 ns | 48.5 ns |
| luxpack, plain | 32.5 ns | 45.2 ns |

A writer packs each column or leaves it as it is, and every reader reads all of these forms. Packed is the smallest, for disks and networks. Light packs only the columns that shrink by a third or more. It is smaller than a binpack and quicker to read for both kinds of positions. In plain nothing is packed. A binpack is ahead in one case alone, when single positions lie in memory and the packed form is read there: by one to four percent on these two machines, by 14 on a newer Xeon (6982P). The light form is made for that case and is ahead on all three.

What the teacher said beside the value has no room in a binpack. On a million positions out of our own games a row takes 4.6 bytes with the value, 5.0 with win, draw and loss, and 10.3 with the shares of all legal moves, 25 on average.

Values are kept in 1,023 steps on a half circle. That is within 0.0016 of the teacher's number on the scale from -1 to 1, about what 16-bit arithmetic gets wrong by itself.

## What a file is made of

All numbers are little-endian. Squares count from a1 = 0, b1 = 1 to h8 = 63.

A file is a row of parts. A part begins with four letters and a u32 that says how many bytes follow. The first four of these are the CRC-32 (the one of zip and png) of the others.

| Letters | What follows the sum |
|---|---|
| `LUXP` | always first: a JSON text in UTF-8 that says who the teacher is, where the positions come from, what the kinds of rows are and which licence holds |
| `LUXB` | a block, about 65,536 rows. Each stands alone, so a reader may take any of them in any order, also by a range request over HTTP |
| `LUXI` | the index: a u32 with the number of blocks, then for each block its place in the file (u64), its rows (u32) and its families (u32) |
| `LUXE` | always the last 20 bytes of the file: the place of the index (u64) |

### Blocks

A block begins with five u32: the version (2), the rows, the families, the moves and the number of columns. Then comes a list with 16 bytes for each column: its name (four letters), a byte that is 1 when the column is packed with zstd, a byte that says how its numbers are meant, two bytes that are 0, and two u32 with its bytes in the file and its bytes once unpacked. The columns themselves follow in the same order. A reader leaves out the names that it does not know, so new columns can come later.

| Column | What is in it |
|---|---|
| `HEAD` | for each family: the number of rows that moves lead to, a byte with its kinds, the source, the number, the ply, the result |
| `ROOT` | the squares with a man in each family's first position, one byte for each rank: first the first ranks of all families, then their second ranks and so on |
| `MEN ` | the men on these squares from a1 on, four bits each, the lower half of a byte first. A family begins a new byte |
| `STAT` | three bytes for each family: state, en passant, clock |
| `RUNS` | a byte for each row that moves lead to |
| `MORE` | larger numbers for `RUNS` |
| `BAND` | the number of bytes that `LINE` has for each sixteen plies, a u32 each |
| `LINE` | a byte for each move that is kept, sixteen plies after the other |
| `SIDE` | a byte for each move that is taken back at once |
| `LINW`, `SIDW` | two bytes for each move of `LINE` and of `SIDE` that is written out |
| `WONH` | a byte for every row: won less lost, the upper eight bits |
| `WONL` | its lower two bits, those of the first row in the lowest bits of a byte |
| `DRAW` | a byte for every row: drawn. It is missing when the teacher has not said how likely a draw is |
| `FLAG` | two bits for every row, in the same way |
| `PART` | the number of bytes that `LIKE` has in each of its 32 parts, a u32 each |
| `LIKE` | how much the teacher likes each legal move, four bits each |
| `TIES` | a byte for each row in which several moves are liked most |
| `SEEK` | a byte for every row: the best move that a search has found. It is missing when none has looked |

### Families

A family is a position and what follows from it. For each one `HEAD` holds

1. the number of rows that moves lead to
2. a byte: bits 0 to 2 are the kind of the rows whose moves are kept, bits 3 to 5 that of the rows whose moves are taken back, bit 6 is set when moves of the line are taken back somewhere, and bit 7 when the first position is a row itself. The file's text says what the kinds mean
3. the source, as the difference to the family before
4. the number, as the difference to the family before if that has the same source, else as it is
5. the plies before the first position
6. a byte with the game's result: 1 White lost, 2 drawn, 3 White won, 0 not known.

All but the two bytes are numbers of any length: seven bits a byte, the lowest first, the highest bit set when another byte follows. The lowest bit of the whole is the sign, so 0, 1, 2, 3, 4 stand for 0, -1, 1, -2, 2.

A man is his kind (pawn 0, knight 1, bishop 2, rook 3, queen 4, king 5) plus 8 for Black. The byte for the state has Black to move in bit 0 and in bits 1 to 4 the rights to castle with the rook on h1, a1, h8 and a8. The byte for en passant is 0, or 1 to 8 for the file of a pawn that has just made a double step and has a pawn of the other side beside him. The clock counts the moves since a man was taken or a pawn moved, up to 255.

### Rows

If bit 7 of the family's byte is set, its first position is a row. Every other row has a byte in `RUNS`:

* bit 0 is set when the row's own move is taken back again after it
* bit 1 is set when moves of the line are taken back before anything else. How many stands in `MORE`
* bits 2 to 7 say how many moves lead on before the row's own. 63 means that 63 more than the next number in `MORE` are to come.

The moves that lead on and the row's own move are taken from `LINE` and stay on the line, or, if bit 0 is set, the row's own is taken from `SIDE` and leaves the line as it was. `LINE` does not hold them family by family. First come the moves of all families that are made at the plies 0 to 15, then those at the plies 16 to 31 and so on, and the 64th band holds everything from ply 1008 on. A move's ply is that of the family's first position plus the moves that stand on the line before it. Openings, middlegames and endgames then lie apart, and zstd gets a code of its own for each. A game with a position after a random move here and there is told in this way, and so are a game in which every position is a row and a search tree.

### Moves

The rules are those of standard chess. Every man has a place among the 32 of his side. What a place holds is the square on which its man arrived last, and a reader has to keep nothing else to know who moves. The byte of a move holds the place in its upper five bits and the step in the lower three. No other man has to be looked at to understand it.

| Places | Man | Steps |
|---|---|---|
| 0, 1 | king | 0: north, east, north east, north west, south, west, south west, south east. 1: castling with the rook on the a-file, on the h-file |
| 4 to 7, 20 to 23 | queens | along the file, along the rank, along the diagonal that climbs towards the h-file, along the other one |
| 8, 9 and 10, 11 | rooks | along the file, along the rank |
| 12, 13 and 14, 15 | bishops | along the diagonal that climbs towards the h-file, along the other one |
| 16, 17 | knights | by files and ranks: 1 2, -1 2, 2 1, -2 1, 1 -2, -1 -2, 2 -1, -2 -1 |
| 24 to 31 | pawns | a step, a double step, a take towards the a-file, a take towards the h-file, and the first, third and fourth of these with promotion to a knight |

North is where the side that moves plays to, and ranks count from its own side. A step along a file counts the squares to the north, one along a rank or a diagonal those towards the h-file, and in the opposite direction it is 8 less the number of squares. A pawn that reaches the last rank by one of its first four steps becomes a queen.

When a family begins, the men of each kind take the places of their kind in the order of their squares, a1 first, whatever their colour. When a man is taken his place keeps the square. A man who comes from a pawn takes the first place of his kind that is free: no man has been there, or no man of this kind and side stands on the square that it holds. A man for whom no place is left goes without.

A move from `SIDE` is told in the same way, but with the place that its man would have if a family began right there: the second rook of its side by the order of squares has the places 10 and 11, wherever he came from. So a reader finds him without knowing how the line came to this position.

The byte 16 stands for a move that is written out, in `LINW` if the byte is in `LINE` and in `SIDW` if it is in `SIDE`, as from + 64 to + 4096 kind. The kinds are 0 for a plain move, 2 for castling (written as the king's way onto his own rook), 3 for en passant, 4 to 7 for a promotion to a knight, bishop, rook or queen, and 8 for a side that passes. En passant, promotions to a rook or a bishop and all moves of men without a place are written out. The byte 17 stands for a side that passes, as searches do.

### What the teacher said

All values are meant for the side to move.

Won less lost, q, is a step a from 0 to 1023: `q = -cos(pi a / 1023)`. The other side sees `1023 - a`. `WONH` holds the upper eight bits and `WONL` the lower two. When the byte that says how these two columns are meant is 1, they hold the difference to the row before in the same family instead, modulo 1024. If the other side was to move there, its a counts as `1023 - a`, and before the first row a counts as 512 for the side that begins.

Drawn is a step e from 0 to m, where `m = min(a, 1023 - a) / 8`, rounded down, is the room that q leaves: `drawn = (1 - |q|) sin^2(pi e / (2 m))`, and 0 when m is 0. How much of the room is drawn changes slowly in a game, so `DRAW` holds the difference to the same share of the room as in the row before of the same family: with e' and m' of that row it is `e - (e' m + m' / 2) / m'` modulo 64, each division rounded down. Before a family's first row, and behind a row whose m was 0, e' counts as 3 and m' as 4.

Of the two bits in `FLAG` the lower one is set when the teacher's best move takes a man or promotes a pawn, the upper one when the side to move is in check. So a trainer that wants quiet positions does not have to look for them.

`LIKE` has a level from 0 to 15 for every legal move of a row. If p is the share of trust that the teacher gives to a move and p0 the least share of the position, the level is `15 (sqrt(p) - sqrt(p0))`, rounded. Since all shares add up to one, p0 follows from the levels. With n moves, s the sum of level / 15 and t the sum of its squares, `sqrt(p0) = (sqrt(s^2 - n (t - 1)) - s) / n`. When several moves share the highest level, `TIES` tells how many of these stand before her best one.

`SEEK` is 0 where no search has looked for the best move, 1 where it found the teacher's own best one, and else 2 more than the move's number in the order below. The position behind such a move is one more to learn from, since a best move keeps the value.

The levels of a block lie in 32 parts, one part after the other, two levels in a byte, the lower half first. Each part begins a new byte. A row's levels are taken one by one in the order of the moves, each from the part with the number 8 w + t. w is 1 when a man of the other side stands where the move arrives, else 2 when a pawn of that side attacks this square, else 3 when another man of that side attacks it, else 0. Attacks count as if the king of the side to move were not on the board, and castling arrives on the rook's square. t depends on the best level among the moves before in the same row: 0 for 0, 1 for 1, 2 for 2, 3 for 3, 4 for 4 and 5, 5 for 6 and 7, 6 for 8 to 10 and 7 for 11 and more. In this way levels that are alike lie together, and a move is told by what a reader knows of it anyway.

The legal moves are counted in this order, by the square of arrival within each group. Squares and directions are meant as the side to move sees the board.

1. pawns: steps, double steps, takes towards the a-file, takes towards the h-file, all without promotions and en passant
2. knights, by the eight leaps in the order above
3. bishops, rooks and queens together, by direction: north, east, north east, north west, south, west, south west, south east
4. the king
5. en passant by the pawn on the a-file's side, then by the other one
6. promotions by a step, by a take towards the a-file, by one towards the h-file, for each square knight, bishop, rook, queen
7. castling with the rook on the a-file, then with that on the h-file.

## Use

```
g++ -O3 -march=native -std=c++20 tool.cpp -o luxpack -lzstd
./luxpack info FILE
./luxpack rows FILE 10
./luxpack pack FILE OUT light
./luxpack binpack FILE OUT
./luxpack take FILE.binpack OUT TEXT.json KIND SOURCE
./luxpack join OUT TEXT.json FILE...
```

`take` turns a binpack of single positions into a luxpack file in which each position is a family of its own, 9 to 15 bytes a row in place of 34. TEXT.json is what the new file says of itself. A binpack has the teacher's value and one move. The value stays within half a step. The move stays where a search has found it (rows with the ply 9999). Any other is the teacher's own, and only whether it takes something is kept. `join` puts the blocks of several files into one, byte for byte.

In C++:

```cpp
luxpack::File file("rows.luxpack");
luxpack::Block block;
for (size_t i = 0; i < file.blocks.size(); ++i) {
    file.load(i, block, luxpack::WANT_FLAGS);
    block.quick([&](luxpack::v4 planes, luxpack::u64 men, bool black, int a, unsigned flags) { /* luxpack::value_of(a) */ });
}
```

A function with room for one number more gets the drawn part's step as well, with `WANT_DRAWN`. `Block::whole()` gives everything back, moves and shares too. The header needs a processor with AVX2 and BMI2.

## Whose ideas

The format, its places, its order of moves and its scale for values and shares are Luminex's. Telling positions by the moves that lead to them is an old idea and what Tomasz Sobczyk's binpack does, which was the measure for this format. Columns that are packed one by one come from databases. That a number is told best among its like, as the levels are, is the idea of context modelling (John Cleary and Ian Witten, 1984). That the square root of a chance has the same error everywhere goes back to Ronald Fisher (1922). Runs along the lines of a board are found with the doubling of Peter Kogge and Harold Stone, as the Chess Programming Wiki describes it for chess. zstd is by Yann Collet.
