"""Bounded-memory access to immutable uint16 paper token blocks."""
from bisect import bisect_right
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from .data import digest


class BlockRecords:
    def __init__(self, table):
        self.table = table

    def __len__(self):
        return self.table.num_rows

    def __iter__(self):
        for batch in self.table.to_batches(max_chunksize=2048):
            yield from batch.to_pylist()


class PaperBlocks:
    def __init__(self, path, manifest, tokenizer):
        import pyarrow.parquet as pq
        self.path = path
        self.blocks = manifest['blocks']
        self.ends = []
        end = 0
        for b in self.blocks:
            if (Path(b['file']).name != b['file'] or b['start'] != end or b['tokens'] < 2
                    or len(b['sha256']) != 64):
                raise ValueError('invalid paper block manifest')
            end += b['tokens']
            self.ends.append(end)
        if end != manifest['tokens']:
            raise ValueError('paper block token count mismatch')
        path_records = path/'records.parquet'
        if digest(path_records) != manifest['files']['records.parquet']:
            raise ValueError('paper records checksum mismatch')
        table = pq.read_table(path_records)
        self.records = BlockRecords(table)
        starts = table['start'].to_numpy()
        ends = table['end'].to_numpy()
        if (not len(starts) or starts[0] != 0 or ends[-1] != end or np.any(starts[1:] != ends[:-1])
                or np.any(ends <= starts + 1) or not np.all(np.isin(self.ends, ends))):
            raise ValueError('invalid paper offsets or block boundary')
        self.sizes = np.array([len(x) for x in tokenizer.tokens], dtype=np.int64)
        self.verified = set()
        self.current = None
        self.mapping = None
        cache = os.environ.get("MAP44M_BLOCK_CACHE")
        self.cache = Path(cache)/digest(path/"manifest.json") if cache else None
        self.cache_bytes = int(os.environ.get("MAP44M_BLOCK_CACHE_MIB", "8192"))*1024**2
        if self.cache is not None:
            if self.cache_bytes <= 0:
                raise ValueError("paper block cache size must be positive")
            self.cache.mkdir(parents=True, exist_ok=True)

    def local_block(self, b):
        source = self.path/'blocks'/b['file']
        if self.cache is None:
            return source
        local = self.cache/(b['sha256']+'.bin')
        if local.exists() and local.stat().st_size==2*b['tokens'] and digest(local)==b['sha256']:
            os.utime(local, None)
            return local
        with tempfile.TemporaryDirectory(dir=self.cache) as tmp:
            staged = Path(tmp)/'block'
            shutil.copyfile(source, staged)
            if staged.stat().st_size!=2*b['tokens'] or digest(staged)!=b['sha256']:
                raise ValueError('Drive paper token block checksum mismatch')
            os.replace(staged,local)
        # Only immutable copies in this manifest's private cache are evicted.
        known = {x['sha256']+'.bin' for x in self.blocks}
        existing = sorted((p for p in self.cache.glob('*.bin') if p.name in known and p!=local),
                          key=lambda p:p.stat().st_mtime)
        size = local.stat().st_size + sum(p.stat().st_size for p in existing)
        for old in existing:
            if size<=self.cache_bytes:
                break
            n = old.stat().st_size
            try:
                old.unlink()
                size -= n
            except PermissionError:
                pass  # Another local reader still maps the immutable bytes.
        return local

    def read(self, start, end):
        i = bisect_right(self.ends, start)
        if i == len(self.blocks) or end > self.ends[i]:
            raise ValueError('window crosses a paper block')
        if self.current != i:
            b = self.blocks[i]
            self.mapping = None
            path = self.local_block(b)
            if i not in self.verified:
                if path.stat().st_size != 2 * b['tokens'] or digest(path) != b['sha256']:
                    raise ValueError('paper token block checksum mismatch')
                self.verified.add(i)
            self.mapping = np.memmap(path, dtype='<u2', mode='r')
            self.current = i
        offset = self.blocks[i]['start']
        return self.mapping[start-offset:end-offset]


class PaperIntervals:
    def __init__(self, corpus, split, seq_len):
        import pyarrow.compute as pc
        table = corpus.blocks.records.table
        selected = table.select(['start', 'end']).filter(pc.equal(table['split'], split))
        self.start, self.end = selected['start'].to_numpy(), selected['end'].to_numpy()
        self.seq_len = seq_len
        self.cumulative = np.cumsum((self.end-self.start-1 + seq_len-1)//seq_len, dtype=np.int64)

    def __len__(self):
        return int(self.cumulative[-1]) if len(self.cumulative) else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        paper = int(np.searchsorted(self.cumulative, index, side='right'))
        previous = int(self.cumulative[paper-1]) if paper else 0
        start = int(self.start[paper]) + (index-previous)*self.seq_len
        return start, min(start+self.seq_len+1, int(self.end[paper]))


class BlockStream:
    """Shuffle groups of windows and windows within each group, once per epoch.

    Permutations are reconstructed from a seed. Checkpoints retain a cursor
    and any partially consumed window, independent of the corpus token count.
    """
    group_size = 512

    def __init__(self, dataset, seed):
        if not len(dataset):
            raise ValueError('empty training split')
        self.dataset, self.seed = dataset, seed
        self.groups = (len(dataset)+self.group_size-1)//self.group_size
        self.epoch = self.group_cursor = self.cursor = 0
        self.pending = self.current = self.windows = None
        self.group_order = self._permutation(self.groups, 'groups')

    def _permutation(self, count, scope):
        key = f'paper-blocks-v1:{self.seed}:{self.epoch}:{scope}'
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
        return torch.randperm(count, generator=torch.Generator().manual_seed(seed)).numpy()

    def _next_index(self):
        if self.windows is None:
            group = int(self.group_order[self.group_cursor])
            start = group*self.group_size
            count = min(self.group_size, len(self.dataset)-start)
            self.windows = self._permutation(count, group) + start
        index = int(self.windows[self.cursor])
        self.cursor += 1
        if self.cursor == len(self.windows):
            self.cursor, self.windows = 0, None
            self.group_cursor += 1
            if self.group_cursor == self.groups:
                self.group_cursor = 0
                self.epoch += 1
                self.group_order = self._permutation(self.groups, 'groups')
        return index

    def next(self):
        if self.pending is None:
            self.current = (self._next_index(), 0)
        else:
            self.current, self.pending = self.pending, None
        index, consumed = self.current
        x, y, sizes = self.dataset[index]
        y[:consumed] = -100
        sizes[:consumed] = 0
        return x, y, sizes

    def retain_tail(self, taken):
        index, consumed = self.current
        self.pending = (index, consumed+taken)

    def state_dict(self):
        return dict(format='paper-block-stream-v1', identity=self.dataset.identity, seed=self.seed,
                    epoch=self.epoch, group_size=self.group_size, group_cursor=self.group_cursor,
                    cursor=self.cursor, pending=self.pending)

    def load_state_dict(self, state):
        if (state['format'] != 'paper-block-stream-v1' or state['identity'] != self.dataset.identity
                or state['seed'] != self.seed or state['group_size'] != self.group_size):
            raise ValueError('paper block sampling identity changed')
        if state['epoch'] < 0 or not 0 <= state['group_cursor'] < self.groups:
            raise ValueError('invalid paper block cursor')
        self.epoch, self.group_cursor, self.cursor = state['epoch'], state['group_cursor'], state['cursor']
        self.group_order = self._permutation(self.groups, 'groups')
        start = int(self.group_order[self.group_cursor]) * self.group_size
        if not 0 <= self.cursor < min(self.group_size, len(self.dataset)-start):
            raise ValueError('invalid window cursor')
        self.pending, self.windows = state['pending'], None
        if self.pending is not None:
            i, consumed = self.pending
            if (not 0 <= i < len(self.dataset)
                    or not 0 < consumed < int((self.dataset[i][1] != -100).sum())):
                raise ValueError('invalid remaining paper targets')


class ScheduledBlockStream:
    """Shuffle whole blocks, then long windows, independently of active context.

    Short-context updates consume slices from the same windows as long-context
    updates. An optimizer boundary may split a slice again. The cursor denotes
    the next unscored target, so changing context cannot reset the permutation.
    """
    protocol = 'paper-context-stream-v2'

    def __init__(self, dataset, seed):
        if not len(dataset):
            raise ValueError('empty training split')
        self.dataset, self.seed = dataset, seed
        self.length = dataset.seq_len
        intervals = dataset.windows
        # A paper never spans blocks. Some blocks contain only held-out papers.
        papers = np.searchsorted(intervals.end, dataset.corpus.blocks.ends, side='right')
        self.bounds = np.r_[0, np.r_[0, intervals.cumulative][papers]]
        targets = np.cumsum(intervals.end - intervals.start - 1, dtype=np.int64)
        self.totals = np.r_[0, np.r_[0, targets][papers]]
        self.blocks = np.flatnonzero(np.diff(self.bounds))
        self.epoch = self.block_cursor = self.cursor = self.offset = 0
        self.current = self._window_key = None
        self._start_epoch()

    def _permutation(self, count, scope):
        key = f'{self.protocol}:{self.seed}:{self.epoch}:{scope}'
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
        return torch.randperm(count, generator=torch.Generator().manual_seed(seed)).numpy()

    def _start_epoch(self):
        self.order = self.blocks[self._permutation(len(self.blocks), 'blocks')]
        self._window_key = None

    def _windows(self):
        block = int(self.order[self.block_cursor])
        if self._window_key != block:
            first, last = map(int, self.bounds[block:block+2])
            self.windows = first + self._permutation(last-first, block)
            self._window_key = block
        return self.windows

    def next(self):
        windows = self._windows()
        index = int(windows[self.cursor])
        start, stop = self.dataset.windows[index]
        count = stop - start - 1
        begin = self.offset // self.length * self.length
        end = begin + self.length
        x, y, sizes = (a[begin:end] for a in self.dataset[index])
        if len(x) < self.length:
            # A user-selected short context need not divide the long one.
            pad = (0, self.length-len(x))
            x = np.pad(x, pad, constant_values=self.dataset.corpus.tokenizer.pad_id)
            y = np.pad(y, pad, constant_values=-100)
            sizes = np.pad(sizes, pad)
        y[:self.offset-begin] = -100
        sizes[:self.offset-begin] = 0
        self.current = (self.epoch, self.block_cursor, self.cursor, self.offset)
        self.offset = min(end, count)
        if self.offset == count:
            self.offset = 0
            self.cursor += 1
            if self.cursor == len(windows):
                self.cursor = 0
                self.block_cursor += 1
                if self.block_cursor == len(self.order):
                    self.epoch += 1
                    self.block_cursor = 0
                    self._start_epoch()
        return x, y, sizes

    def retain_tail(self, taken):
        previous_epoch = self.epoch
        self.epoch, self.block_cursor, self.cursor, offset = self.current
        self.offset = offset + taken
        if self.epoch != previous_epoch:
            self._start_epoch()

    def state_dict(self):
        return dict(format=self.protocol, identity=self.dataset.identity, seed=self.seed,
                    epoch=self.epoch, block_cursor=self.block_cursor, cursor=self.cursor,
                    offset=self.offset)

    def load_state_dict(self, state):
        if (state.get('format') != self.protocol or state.get('identity') != self.dataset.identity
                or state.get('seed') != self.seed):
            raise ValueError('paper context sampling protocol or corpus changed')
        for name in ('epoch', 'block_cursor', 'cursor', 'offset'):
            if type(state.get(name)) is not int or state[name] < 0:
                raise ValueError('invalid paper context cursor')
            setattr(self, name, state[name])
        self._start_epoch()
        if self.block_cursor >= len(self.order) or self.cursor >= len(self._windows()):
            raise ValueError('invalid paper context cursor')
        start, end = self.dataset.windows[int(self.windows[self.cursor])]
        if self.offset >= end-start-1:
            raise ValueError('invalid paper context target offset')
        self.current = None

    def consumed_targets(self):
        """Reconstruct the token counter using offsets alone, without block I/O."""
        completed = int(np.diff(self.totals)[self.order[:self.block_cursor]].sum())
        intervals = self.dataset.windows
        indices = self._windows()[:self.cursor]
        papers = np.searchsorted(intervals.cumulative, indices, side='right')
        previous = np.where(papers == 0, 0, intervals.cumulative[papers-1])
        remaining = intervals.end[papers] - intervals.start[papers] - 1
        remaining -= (indices-previous) * self.dataset.seq_len
        partial = int(np.minimum(remaining, self.dataset.seq_len).sum())
        return self.epoch * int(self.totals[-1]) + completed + partial + self.offset
