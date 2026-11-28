"""Training / dev data read directly from the released parquet files (no streaming, no
datasets cache, no modification of references or labels).

  Iqra_train (native)  target = phoneme_ref (== phoneme_aug: native speakers read correctly)
  Iqra_TTS             target = phoneme_mis (what the TTS voice actually says), reference
                       = phoneme_ref (kept only for the optional reference penalty and dev MDD)

Shuffling: each epoch the list of all row groups (~100 rows each, from every file) is
shuffled, split across GPUs and data workers, and each worker mixes `shuffle_pool` row
groups at a time, so a batch mixes random files, speakers and both datasets.
"""
import glob
import io
import math
import os
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import IterableDataset, get_worker_info

SR = 16000
COLUMNS = {"native": ("audio", "phoneme_ref", "phoneme_ref"),   # audio, reference, target
           "tts": ("audio", "phoneme_ref", "phoneme_mis")}


def expand(pattern):
    """Glob with ** support (Kaggle mounts notebook outputs at varying depths under /kaggle/input)."""
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        root = pattern.split("*")[0] or "."
        found = sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True))[:10]
        raise FileNotFoundError(f"no parquet files match {pattern}; parquet files under {root}: {found or 'none'}")
    unique = {}
    for f in files:  # the same data attached twice must not be read twice
        unique.setdefault(os.path.basename(f), f)
    return sorted(unique.values())


def read_tables(pattern):
    """Concatenate parquet tables matching a local glob or an hf://datasets/owner/repo/... glob."""
    if not pattern:
        return pd.DataFrame()
    if pattern.startswith("hf://"):
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        files = ["hf://" + f for f in sorted(fs.glob(pattern[len("hf://"):]))]
    else:
        files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"no tables match {pattern}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def cut_wave(wave, cut_sample):
    """Audio up to the cut, 10 ms fade-out, 50 ms of silence (see make_cuts.py)."""
    piece = wave[:cut_sample].copy()
    fade = min(160, len(piece))
    piece[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return np.concatenate([piece, np.zeros(int(0.05 * SR), dtype=np.float32)])


SHORT_VOWELS = {"a", "u", "i", "A", "U", "I"}


def ends_on_short_vowel(tgt):
    phones = tgt.replace("<sil>", " ").split()
    return bool(phones) and phones[-1] in SHORT_VOWELS


def decode_audio(audio):
    wave, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(1)
    if sr != SR:
        g = math.gcd(sr, SR)
        wave = resample_poly(wave, SR // g, sr // g).astype(np.float32)
    return wave


def is_tts_dev(path, rg, every):
    """Deterministic hold-out of whole TTS row groups (stable across machines and runs)."""
    name = path.replace("\\", "/").split("/")[-1]
    return zlib.crc32(f"{name}:{rg}".encode()) % every == 0


def row_groups(files, kind, keep):
    units = []
    for f in files:
        for rg in range(pq.ParquetFile(f).metadata.num_row_groups):
            if keep(f, rg):
                units.append((f, rg, kind))
    return units


def augment(wave, cfg, rng):
    if rng.random() < cfg.speed_p:
        factor = 1.0 + rng.uniform(-cfg.speed_range, cfg.speed_range)
        up, down = 100, int(round(100 * factor))            # factor > 1 -> faster -> shorter
        wave = resample_poly(wave, up, down).astype(np.float32)
    if rng.random() < cfg.noise_p:
        snr = rng.uniform(*cfg.noise_snr_db)
        power = float(np.mean(wave ** 2)) + 1e-10
        wave = wave + rng.standard_normal(len(wave)).astype(np.float32) * math.sqrt(power / 10 ** (snr / 10))
    return wave


class RowGroupShuffle(IterableDataset):
    """Infinite iterator over training examples (each rank and worker gets its own share of
    every epoch; training stops by step count, so ranks never run out at different times)."""

    def __init__(self, units, vocab, cfg, rank=0, world=1, seed=0, train=True):
        self.units, self.vocab, self.cfg = units, vocab, cfg
        self.rank, self.world, self.seed, self.train = rank, world, seed, train
        self.qps = None
        if cfg.target == "qps":  # targets for muaalem's own phoneme + tafkheem heads
            from muaalem import QPSVocab
            self.qps = QPSVocab()
        # native clips whose label disagrees too much with what a trained model hears (make_cuts.py)
        self.exclude = set()
        if cfg.judge and cfg.native_max_per < 1.0:
            j = read_tables(cfg.judge)
            self.exclude = set(map(tuple, j.loc[j["per"] > cfg.native_max_per, ["file", "row_group", "row"]].values.tolist()))
        # native clips that can be cut to end on a pronounced vowel (make_cuts.py)
        self.cuts = {}
        if cfg.cuts and cfg.cut_p > 0:
            c = read_tables(cfg.cuts)
            self.cuts = {(f, int(g), int(r)): (int(k), int(s)) for f, g, r, k, s in
                         c[["file", "row_group", "row", "k", "cut_sample"]].values.tolist()}

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([self.seed, self.rank, wid])
        handles = {}
        epoch = 0
        while True:
            order = np.random.default_rng([self.seed, epoch]).permutation(len(self.units))
            mine = order[self.rank::self.world][wid::nw]
            for start in range(0, len(mine), self.cfg.shuffle_pool):
                pool = []
                for u in mine[start:start + self.cfg.shuffle_pool]:
                    path, rg, kind = self.units[u]
                    if path not in handles:
                        handles[path] = pq.ParquetFile(path)
                    a, r, t = COLUMNS[kind]
                    keep_label = self.cfg.tts_labels if kind == "tts" and self.cfg.tts_labels != "all" else None
                    cols = list(dict.fromkeys([a, r, t] + (["label"] if keep_label else [])))
                    tab = handles[path].read_row_group(rg, columns=cols)
                    name = path.replace("\\", "/").split("/")[-1]
                    for j, row in enumerate(tab.to_pylist()):
                        if keep_label and row["label"] != keep_label:
                            continue  # e.g. --tts-labels original: skip clips with injected errors
                        cut = None
                        if kind == "native":
                            key = (name, rg, j)
                            if key in self.exclude:
                                continue  # label does not match the audio
                            if key in self.cuts and rng.random() < self.cfg.cut_p:
                                cut = self.cuts[key]
                            if cut is None and self.cfg.drop_vowel_final and ends_on_short_vowel(row[t]):
                                continue  # unreliable ending, and no cut version to use instead
                        pool.append((row[a], row[r], row[t], f"{kind}:{name}:{rg}:{j}" + (":cut" if cut else ""), cut))
                rng.shuffle(pool)
                for audio, ref, tgt, src, cut in pool:
                    ex = self.featurize(audio, ref, tgt, rng, cut)
                    if ex is not None:
                        ex["src"] = src  # dataset:file:row_group:row[:cut], for diagnostics only
                        yield ex
            epoch += 1

    def featurize(self, audio, ref, tgt, rng, cut=None):
        label = self.vocab.encode(tgt)
        if not label:
            return None
        wave = decode_audio(audio)
        if cut is not None:  # end the clip right after the k-th phoneme (a pronounced short vowel)
            k, cut_sample = cut
            wave = cut_wave(wave, cut_sample)
            label = label[:k + 1]
            ref = " ".join(tgt.replace("<sil>", " ").split()[:k + 1])
        if self.train:
            wave = augment(wave, self.cfg, rng)
        if len(wave) > self.cfg.max_seconds * SR:
            return None
        ex = {"wave": wave, "label": label, "ref": self.vocab.encode(ref)}
        if self.qps is not None:
            ex["qps"], ex["tafk"] = self.qps.encode(self.vocab.decode(label))
            if not ex["qps"]:
                return None
        return ex


def load_dev(cfg, vocab, tts_units):
    """Fixed dev list, unmodified: Iqra_train dev (native) + held-out TTS row groups."""
    rng = np.random.default_rng(123)
    out = []
    for path in expand(cfg.native_dev):
        rows = pq.read_table(path, columns=["audio", "phoneme_ref"]).to_pylist()
        for k in rng.permutation(len(rows))[:cfg.n_dev_native]:
            p = vocab.encode(rows[k]["phoneme_ref"])
            out.append({"id": f"nat{k:05d}", "wave": decode_audio(rows[k]["audio"]), "ref": p, "label": p})
    tts_rows = []
    for path, rg, _ in tts_units:
        tab = pq.ParquetFile(path).read_row_group(rg, columns=["audio", "phoneme_ref", "phoneme_mis", "label"])
        tts_rows += tab.to_pylist()
    for k in rng.permutation(len(tts_rows))[:cfg.n_dev_tts]:
        r = tts_rows[k]
        out.append({"id": f"tts{k:05d}", "wave": decode_audio(r["audio"]), "ref": vocab.encode(r["phoneme_ref"]),
                    "label": vocab.encode(r["phoneme_mis"]), "tts_label": r["label"]})
    return [x for x in out if x["label"] and len(x["wave"]) <= 60 * SR]


def build(cfg, vocab):
    """Training units (row groups) and the held-out TTS units."""
    native = row_groups(expand(cfg.native_glob), "native", lambda f, rg: True)
    tts_all = row_groups(expand(cfg.tts_glob), "tts", lambda f, rg: True)
    tts_dev = [u for u in tts_all if is_tts_dev(u[0], u[1], cfg.tts_dev_every)]
    tts_train = [u for u in tts_all if not is_tts_dev(u[0], u[1], cfg.tts_dev_every)]
    return native + tts_train, tts_dev


class Collator:
    """Pads a batch with the encoder's own feature extractor (raw waveform for wav2vec2,
    log-mel features for w2v-BERT)."""

    def __init__(self, extractor):
        self.fx = extractor

    def __call__(self, items):
        feats = self.fx([x["wave"] for x in items], sampling_rate=SR, return_tensors="pt", padding=True,
                        return_attention_mask=True)
        key = "input_values" if "input_values" in feats else "input_features"
        L = max(len(x["label"]) for x in items)
        R = max(max((len(x["ref"]) for x in items), default=0), 1)
        labels = torch.full((len(items), L), -100, dtype=torch.long)
        refs = torch.full((len(items), R), -100, dtype=torch.long)
        for i, x in enumerate(items):
            labels[i, :len(x["label"])] = torch.tensor(x["label"])
            if x["ref"]:
                refs[i, :len(x["ref"])] = torch.tensor(x["ref"])
        batch = {"inputs": feats[key], "attention_mask": feats["attention_mask"], "labels": labels, "refs": refs}
        for k in ("qps", "tafk"):  # muaalem targets (target == "qps")
            if all(k in x for x in items):
                t = torch.full((len(items), max(max(len(x[k]) for x in items), 1)), -100, dtype=torch.long)
                for i, x in enumerate(items):
                    t[i, :len(x[k])] = torch.tensor(x[k])
                batch[k] = t
        return batch
