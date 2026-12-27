"""part.py TAR PARTS K: the games of the k-th part of a test's file, as score.py deals them"""
import bz2, sys, tarfile
with tarfile.open(sys.argv[1]) as t:
    for i, m in enumerate(sorted((m for m in t if m.isfile()), key=lambda m: m.name)):
        if i % int(sys.argv[2]) == int(sys.argv[3]):
            b = t.extractfile(m).read()
            sys.stdout.buffer.write(bz2.decompress(b) if b[:3] == b"BZh" else b)
