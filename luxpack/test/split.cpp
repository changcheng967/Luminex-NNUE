// What the bytes of moves could save: split by side, by men, by both, steps told by distance, places by who moved last. Plain counts of each byte, as a packer without memory sees them
#include "../luxpack.h"
#include <fstream>
#include <map>
#include <sstream>
using namespace luxpack;
struct H { std::map<int, std::array<double, 256>> t; double n = 0; void add(int c, unsigned b) { t[c][b & 255] += 1; ++n; }
    double bits() const { double s = 0; for (const auto& [c, h] : t) { double all = 0; for (double x : h) all += x; for (double x : h) if (x > 0) s -= x * std::log2(x / all); } return s / n; } };
int main(int, char** v)
{
    std::ifstream f(v[1]); std::string line; Line l; H plain, side, men, both, rel, relmen, fine, place, step, steps_, lastman, tw, twr, twmen, second; int ply = 0; unsigned last[2] = {99, 99};
    while (std::getline(f, line)) {
        if (line[0] == 'G') { l.begin(straight(read_fen(line.substr(2)))); ply = 0; last[0] = last[1] = 99; continue; }
        std::istringstream in(line.substr(2)); int from, to, how; in >> from >> to >> how; const Way w{u8(from), u8(to), u8(how)}; const unsigned b = l.byte(w), h = b >> 3, what = PLACE.what[h]; const int n = count(l.p.all), s = int(l.side >> 5);
        const unsigned x = unsigned(from) & 7, y = unsigned(from ^ (s ? 56 : 0)) >> 3, r = what == 2 ? (h << 3 | ((b - y) & 7)) : what >= 3 && what <= 5 ? (h << 3 | ((b - x) & 7)) : b; const int m = n > 27 ? 0 : n > 22 ? 1 : n > 16 ? 2 : n > 11 ? 3 : n > 7 ? 4 : 5;
        if (line[0] == 'r') { tw.add(0, b); twr.add(0, r); twmen.add(m, r); continue; }
        plain.add(0, b); side.add(s, b); men.add(m, b); both.add(m * 2 + s, b); rel.add(0, r); relmen.add(m, r); fine.add(n, r); place.add(0, h); step.add(int(what), r & 7); steps_.add(int(what), b & 7);
        const unsigned man = l.at[from] & 31; lastman.add(man == last[s] ? 1 : 0, r); second.add(int(last[s]), r); last[s] = man; l.make(w); if (++ply > 10000) break;
    }
    std::printf("bits a kept move: plain %.3f, by side %.3f, by men %.3f, both %.3f | by distance %.3f, and men %.3f, each count of men %.3f | place %.3f and step %.3f, by distance %.3f | after the man that moved last %.3f\n", plain.bits(), side.bits(), men.bits(), both.bits(), rel.bits(), relmen.bits(), fine.bits(), place.bits(), steps_.bits(), step.bits(), second.bits());
    std::printf("bits a move beside: plain %.3f, by distance %.3f, and men %.3f\n", tw.bits(), twr.bits(), twmen.bits());
}
