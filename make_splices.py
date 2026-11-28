"""Realistic mispronunciations in REAL native voices by splicing (SpeechBlender-style,
El Kheir et al. 2023): the audio of phoneme Y is replaced by an instance of a confusable
phoneme X taken from the SAME clip (same speaker, pitch and room). For every error splice a
CONTROL splice is made too: Y is replaced by another instance of Y, labelled correct, so that
a splice by itself never signals an error and the model must judge the sound.

Smoothing: segment edges halfway between neighbouring phonemes (CTC forced alignment), joins
moved to zero crossings, 8 ms crossfades, donor loudness matched to the replaced segment.
Only clips whose label the judge trusts (model-vs-label PER <= 0.1) are used.

  python make_splices.py --n 20 --listen runs/splice_samples --batch 4
"""
import argparse
import html
import os

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch

from data import SR
from make_cuts import Model, load_rows, shard_files
from utils import Vocab, ctc_forced_align, greedy_ctc

# classic confusions, both directions (IqraEval symbols)
PAIRS = [("s", "S"), ("t", "T"), ("d", "D"), ("z", "Z"), ("*", "z"), ("^", "s"), ("h", "H"), ("k", "q"), ("H", "E"),
         ("<", "E")]
CONFUSE = {}
for a, b in PAIRS:
    CONFUSE.setdefault(a, set()).add(b)
    CONFUSE.setdefault(b, set()).add(a)
AR = {"s": "س", "S": "ص", "t": "ت", "T": "ط", "d": "د", "D": "ض", "z": "ز", "Z": "ظ", "*": "ذ", "^": "ث", "h": "ه",
      "H": "ح", "k": "ك", "q": "ق", "E": "ع", "<": "ء"}
XFADE = int(0.008 * SR)


def segments(frames, hop, n_samples):
    """(start, end) sample span of each token: edges halfway between neighbouring tokens."""
    spans = []
    for m, f in enumerate(frames):
        prev_end = frames[m - 1][-1] + 1 if m > 0 and frames[m - 1] else f[0]
        next_start = frames[m + 1][0] if m + 1 < len(frames) and frames[m + 1] else f[-1] + 1
        s = (prev_end + f[0]) / 2 * hop
        e = (f[-1] + 1 + next_start) / 2 * hop
        spans.append((int(max(0, s)), int(min(n_samples, e))))
    return spans


def zero_cross(wave, i, radius=80):
    lo, hi = max(1, i - radius), min(len(wave) - 1, i + radius)
    zc = np.where(np.sign(wave[lo - 1:hi - 1]) != np.sign(wave[lo:hi]))[0]
    return lo + int(zc[np.argmin(np.abs(zc + lo - i))]) if len(zc) else i


def splice(wave, target, donor):
    """Replace wave[target] with wave[donor] (sample spans), smoothed."""
    ts, te = zero_cross(wave, target[0]), zero_cross(wave, target[1])
    ds, de = zero_cross(wave, donor[0]), zero_cross(wave, donor[1])
    if te - ts < 2 * XFADE or de - ds < 2 * XFADE:
        return None
    piece = wave[ds:de].copy()
    rms_t, rms_d = np.sqrt(np.mean(wave[ts:te] ** 2)) + 1e-8, np.sqrt(np.mean(piece ** 2)) + 1e-8
    piece *= rms_t / rms_d
    left, right = wave[:ts].copy(), wave[te:].copy()
    ramp = np.linspace(0, 1, XFADE, dtype=np.float32)
    # crossfade: tail of `left` with head of `piece`, tail of `piece` with head of `right`
    joined_l = left[-XFADE:] * (1 - ramp) + piece[:XFADE] * ramp
    joined_r = piece[-XFADE:] * (1 - ramp) + right[:XFADE] * ramp
    return np.concatenate([left[:-XFADE], joined_l, piece[XFADE:-XFADE], joined_r, right[XFADE:]]).astype(np.float32)


def candidates(phones):
    """(i, j_error, j_control): target i, a confusable donor j_error, and a same-phoneme donor j_control."""
    out = []
    for i in range(1, len(phones) - 1):
        y = phones[i]
        if y not in CONFUSE:
            continue
        err = [j for j, p in enumerate(phones) if p in CONFUSE[y] and j != i]
        ctl = [j for j, p in enumerate(phones) if p == y and j != i]
        if err and ctl:
            out.append((i, err[0], ctl[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--listen", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    model = Model("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sws_arabic.txt"))
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.listen, exist_ok=True)
    path = shard_files("cached")[0]
    pf, name, items = pq.ParquetFile(path), os.path.basename(path), []
    for rg in rng.permutation(pf.metadata.num_row_groups):
        rows = load_rows(pf, name, int(rg), vocab)
        lps = model.logp([r["wave"] for r in rows], a.batch)
        for r, lp in zip(rows, lps):
            heard = vocab.decode(greedy_ctc(lp.argmax(-1), len(lp), model.blank))
            if jiwer.wer(" ".join(r["phones"]), " ".join(heard)) > 0.1:
                continue                      # label not trusted
            cands = candidates(r["phones"])
            frames = ctc_forced_align(lp, r["ids"], model.blank) if cands else None
            if not cands or frames is None or any(not f for f in frames):
                continue
            i, je, jc = cands[rng.integers(len(cands))]
            spans = segments(frames, len(r["wave"]) / len(lp), len(r["wave"]))
            err, ctl = splice(r["wave"], spans[i], spans[je]), splice(r["wave"], spans[i], spans[jc])
            if err is None or ctl is None:
                continue
            spoken = list(r["phones"]); spoken[i] = r["phones"][je]
            items.append({"r": r, "i": i, "x": r["phones"][je], "err": err, "ctl": ctl, "spoken": spoken})
            if len(items) >= a.n:
                break
        if len(items) >= a.n:
            break

    heard_err = model.transcribe([it["err"] for it in items], vocab, a.batch)
    heard_ctl = model.transcribe([it["ctl"] for it in items], vocab, a.batch)
    cards = []
    for n, (it, he, hc) in enumerate(zip(items, heard_err, heard_ctl)):
        r, i, y, x = it["r"], it["i"], it["r"]["phones"][it["i"]], it["x"]
        for tag, w in (("orig", r["wave"]), ("error", it["err"]), ("control", it["ctl"])):
            sf.write(os.path.join(a.listen, f"{n:02d}_{tag}.wav"), w, SR)
        ctx = lambda seq, mark: " ".join(seq[max(0, i - 4):i]) + f" <b>{html.escape(mark)}</b> " + " ".join(seq[i + 1:i + 5])
        win = lambda h: html.escape(" ".join(h[max(0, i - 4):i + 5]))
        cards.append(f"""<div class="item"><div class="n">#{n + 1} · clip {html.escape(str(r['key']['id']))} ·
<b>{AR.get(y, y)} ({y}) → {AR.get(x, x)} ({x})</b></div>
<div class="ar" dir="rtl">{html.escape(r['text'])}</div>
<div class="row"><span>original</span><audio controls preload="none" src="{n:02d}_orig.wav"></audio></div>
<div class="row"><span>error</span><audio controls preload="none" src="{n:02d}_error.wav"></audio></div>
<div class="row"><span>control</span><audio controls preload="none" src="{n:02d}_control.wav"></audio></div>
<div class="ph">reference: … {ctx(r['phones'], y)} …</div>
<div class="ph">error label: … {ctx(it['spoken'], x)} …</div>
<div class="ph">model hears error clip: … {win(he)} …</div>
<div class="ph">model hears control clip: … {win(hc)} …</div></div>""")
    css = ("body{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;background:#fafafa;color:#222}"
           ".item{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:12px 0}"
           ".n{color:#555;font-size:14px}.ar{font-size:22px;margin:6px 0}.row{display:flex;align-items:center;gap:12px;margin:4px 0}"
           ".row span{width:64px;color:#555}audio{width:100%;height:32px}.ph{font-family:monospace;font-size:14px;margin-top:4px}"
           "b{background:#fde8e8;padding:0 3px}")
    open(os.path.join(a.listen, "index.html"), "w", encoding="utf-8").write(
        f"<!doctype html><html><head><meta charset='utf-8'><title>Splice check</title><style>{css}</style></head><body>"
        "<h2>Spliced mispronunciations: do they sound like a real speaker's error?</h2>"
        "<p><b>error</b>: one consonant replaced by a confusable one from the same sentence. "
        "<b>control</b>: the same operation with the same consonant, so it should sound like the original. "
        "Listen for clicks, jumps in loudness or voice, and whether the new consonant is clearly audible.</p>"
        + "".join(cards) + "</body></html>")
    print(f"{len(items)} splices | listening page: {os.path.abspath(os.path.join(a.listen, 'index.html'))}")


if __name__ == "__main__":
    main()
