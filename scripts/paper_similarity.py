"""Word five-gram fingerprints used only for duplicate screening."""
import hashlib
import re
import zlib

import numpy as np


def word_grams(body):
    # Ignore shared preambles when comparing scientific content. Preserve the
    # original text, including the preamble, in the actual model input.
    start, end = r"\begin{document}", r"\end{document}"
    if start in body:
        body = body.split(start, 1)[1].split(end, 1)[0]
    words = re.findall(r"[^\W_]+", body.casefold())
    ids = np.fromiter((zlib.crc32(s.encode()) for s in words), dtype=np.uint64, count=len(words))
    if len(ids) < 5:
        return np.empty(0, dtype=np.uint64)
    n = len(ids)-4
    mixed = ids[:n].copy()
    for i in range(1,5):
        mixed *= np.uint64(0x100000001b3)
        mixed += ids[i:i+n]
    mixed ^= mixed >> np.uint64(30)
    mixed *= np.uint64(0xbf58476d1ce4e5b9)
    mixed ^= mixed >> np.uint64(27)
    mixed *= np.uint64(0x94d049bb133111eb)
    mixed ^= mixed >> np.uint64(31)
    return np.unique(mixed)


def band_keys(grams):
    # One-permutation minwise sketch, 64 bins and 16 bands of four. Equal
    # bands nominate candidates. A band hit alone never establishes identity.
    empty = np.iinfo(np.uint64).max
    mins = np.full(64, empty, dtype=np.uint64)
    np.minimum.at(mins, (grams & np.uint64(63)).astype(np.intp), grams >> np.uint64(6))
    keys = []
    for i, band in enumerate(mins.reshape(16, 4)):
        if np.all(band != empty):
            keys.append(hashlib.blake2b(bytes([i])+band.astype('<u8').tobytes(), digest_size=8).digest())
    return keys
