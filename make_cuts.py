"""One pass over native Iqra_train clips with a trained CTC model, producing two tables:

  judge_<shard>.parquet  for EVERY clip: phoneme error rate between the model's transcript and
                         the label. A high value usually means the label does not match what the
                         speaker said (labels are generated from text, assuming a perfect reading).
                         Used to drop badly labelled clips (--native-max-per in train.py).
  cuts_<shard>.parquet   clips that can be cut right after a mid-utterance short vowel, so that
                         they END on a pronounced vowel. Native labels end on sukun in 66% of
                         clips (pausal form), which teaches models to drop utterance-final vowels.

Cut rules (from listening checks):
  - a short vowel in the 40-90% part of the utterance, followed by a single obstruent
    (no l / geminate / hamza: "al-" liaison; no sonorant or E/h: no clear boundary);
  - not right after t (connected taa marbuta, often said with sukun);
  - cut at the quietest 10 ms point between the vowel and the next phoneme, at least 20 ms
    after the vowel's aligned position, with a 10 ms fade-out;
  - gate: the model re-transcribes the cut audio; kept only if its last three phonemes are
    exactly the label's (nothing missing, nothing added at the end).

  python make_cuts.py --n 40 --listen runs/cut_samples --batch 4    # listening page (small GPU)
  python make_cuts.py --shards 0-28 --out-dir cuts --batch 16       # full tables (Colab T4)
"""
import argparse
import glob
import html
import os

import jiwer
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, Wav2Vec2BertForCTC

from data import SR, decode_audio
from utils import Vocab, ctc_forced_align, greedy_ctc

MODEL = "Haitam03/iqraeval-w2vbert2-ctc"
SHORT = {"a", "u", "i", "A", "U", "I"}
VOWELS = SHORT | {"aa", "uu", "ii", "AA", "UU", "II"}
NEXT_OK = {"b", "t", "^", "j", "H", "x", "d", "*", "z", "s", "$", "S", "D", "T", "Z", "g", "f", "q", "k"}
PREV_NOT = {"t"}
MARGIN = 0.02     # s after the vowel's aligned position
TRIES = 3         # candidate cut points per clip


class Model:
    def __init__(self, device):
        self.m = Wav2Vec2BertForCTC.from_pretrained(MODEL).to(device).eval()
        if device == "cuda":
            self.m.half()
        self.fx = AutoFeatureExtractor.from_pretrained(MODEL)
        self.device = device
        self.blank = self.m.config.pad_token_id

    @torch.no_grad()
    def logp(self, waves, batch):
        """Frame log-probs for a list of waveforms (batched, sorted by length)."""
        out = [None] * len(waves)
        order = sorted(range(len(waves)), key=lambda i: len(waves[i]))
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            x = self.fx([waves[i] for i in idx], sampling_rate=SR, return_tensors="pt", padding=True,
                        return_attention_mask=True)
            mask = x["attention_mask"].to(self.device)
            feats = x["input_features"].to(self.device, next(self.m.parameters()).dtype)
            lp = torch.log_softmax(self.m(feats, attention_mask=mask).logits.float(), -1).cpu().numpy()
            lens = self.m._get_feat_extract_output_lengths(mask.sum(-1)).tolist()
            for j, i in enumerate(idx):
                out[i] = lp[j, :int(lens[j])]
        return out

    def transcribe(self, waves, vocab, batch):
        return [vocab.decode(greedy_ctc(lp.argmax(-1), len(lp), self.blank)) for lp in self.logp(waves, batch)]


def quietest_point(wave, start, end, win=160):
    start, end = max(0, int(start)), min(len(wave), int(end))
    if end - start < 2 * win:
        return (start + end) // 2
    e = [np.mean(wave[s:s + win] ** 2) for s in range(start, end - win, win // 2)]
    return start + int(np.argmin(e)) * (win // 2) + win // 2


def cut_wave(wave, cut):
    piece = wave[:cut].copy()
    fade = min(160, len(piece))
    piece[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return np.concatenate([piece, np.zeros(int(0.05 * SR), dtype=np.float32)])


def cut_points(wave, lp, phones, ids, blank, rng):
    """Candidate (k, cut_sample) pairs in random order, or [] if none."""
    frames = ctc_forced_align(lp, ids, blank)
    if frames is None:
        return []
    hop, n = len(wave) / len(lp), len(phones)
    out = []
    for k in range(max(1, int(0.4 * n)), int(0.9 * n)):
        if (phones[k] in SHORT and k + 1 < n and phones[k + 1] in NEXT_OK and phones[k - 1] not in PREV_NOT
                and frames[k] and frames[k + 1]):
            lo = (frames[k][-1] + 1) * hop + MARGIN * SR
            hi = frames[k + 1][0] * hop + hop / 2
            if hi - lo >= 0.02 * SR:
                out.append((k, quietest_point(wave, lo, hi)))
    return [out[i] for i in rng.permutation(len(out))[:TRIES]]


def process(rows, model, vocab, rng, batch):
    """rows: list of dicts with key, phones, ids, wave. Returns (judge rows, cut rows)."""
    lps = model.logp([r["wave"] for r in rows], batch)
    judge = []
    for r, lp in zip(rows, lps):
        heard = vocab.decode(greedy_ctc(lp.argmax(-1), len(lp), model.blank))
        r["per"] = jiwer.wer(" ".join(r["phones"]), " ".join(heard) or "<empty>")
        judge.append({**r["key"], "per": round(r["per"], 4), "n_phones": len(r["phones"])})
        r["cands"] = cut_points(r["wave"], lp, r["phones"], r["ids"], model.blank, rng)
    cuts, todo = [], [r for r in rows if r["cands"]]
    for t in range(TRIES):                               # each round: one candidate per clip, batched
        todo = [r for r in todo if t < len(r["cands"])]
        if not todo:
            break
        pieces = [cut_wave(r["wave"], r["cands"][t][1]) for r in todo]
        heard = model.transcribe(pieces, vocab, batch)
        left = []
        for r, piece, h in zip(todo, pieces, heard):
            k, cut = r["cands"][t]
            if h[-3:] == r["phones"][k - 2:k + 1]:
                cuts.append({**r["key"], "k": int(k), "cut_sample": int(cut), "heard_tail": " ".join(h[-4:]),
                             "_piece": piece, "_r": r})
            else:
                left.append(r)
        todo = left
    return judge, cuts


def shard_files(spec):
    if spec == "cached":
        return [hf_hub_download("IqraEval/Iqra_train", "data/train-00000-of-00029.parquet", repo_type="dataset")]
    if "*" in spec or os.path.exists(spec):
        return sorted(glob.glob(spec))
    a, b = map(int, spec.split("-"))
    return [hf_hub_download("IqraEval/Iqra_train", f"data/train-{i:05d}-of-00029.parquet", repo_type="dataset")
            for i in range(a, b + 1)]


def load_rows(pf, name, rg, vocab):
    rows = []
    for j, r in enumerate(pf.read_row_group(rg, columns=["id", "audio", "phoneme_ref", "tashkeel_sentence"]).to_pylist()):
        phones = r["phoneme_ref"].replace("<sil>", " ").split()
        ids = vocab.encode(r["phoneme_ref"])
        if len(ids) == len(phones) and len(phones) >= 8:
            rows.append({"key": {"file": name, "row_group": rg, "row": j, "id": r["id"]}, "phones": phones, "ids": ids,
                         "wave": decode_audio(r["audio"]), "text": r["tashkeel_sentence"]})
    return rows


def write_listening_page(cuts, folder):
    items = []
    for i, c in enumerate(cuts):
        r, k = c["_r"], c["k"]
        sf.write(os.path.join(folder, f"{i:02d}_orig.wav"), r["wave"], SR)
        sf.write(os.path.join(folder, f"{i:02d}_cut.wav"), c["_piece"], SR)
        tail, rest = r["phones"][max(0, k - 5):k + 1], r["phones"][k + 1:k + 4]
        items.append(f"""<div class="item"><div class="n">#{i + 1} · clip {html.escape(str(r['key']['id']))}</div>
<div class="ar" dir="rtl">{html.escape(r['text'])}</div>
<div class="row"><span>original</span><audio controls preload="none" src="{i:02d}_orig.wav"></audio></div>
<div class="row"><span>cut</span><audio controls preload="none" src="{i:02d}_cut.wav"></audio></div>
<div class="ph">label ends: … {html.escape(' '.join(tail[:-1]))} <b>{html.escape(tail[-1])}</b>
<span class="gone">✂ {html.escape(' '.join(rest))} …</span></div>
<div class="ph">model hears in the cut: … {html.escape(c['heard_tail'])}</div></div>""")
    css = ("body{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;background:#fafafa;color:#222}"
           ".item{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:12px 0}"
           ".n{color:#888;font-size:13px}.ar{font-size:22px;margin:6px 0}.row{display:flex;align-items:center;gap:12px;margin:4px 0}"
           ".row span{width:64px;color:#555}audio{width:100%;height:32px}.ph{font-family:monospace;font-size:14px;margin-top:4px}"
           ".gone{color:#b33}b{background:#e6f4ea;padding:0 3px}")
    open(os.path.join(folder, "index.html"), "w", encoding="utf-8").write(
        f"<!doctype html><html><head><meta charset='utf-8'><title>Cut clips check</title><style>{css}</style></head><body>"
        "<h2>Cut clips: does each cut end exactly after the green vowel?</h2>"
        "<p>The cut should end right after the highlighted vowel: none of it missing, none of the red sounds audible.</p>"
        + "".join(items) + "</body></html>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="cached", help='"cached" (local shard 0), "0-28", or a parquet glob')
    ap.add_argument("--out-dir", default=None, help="writes judge_<shard>.parquet and cuts_<shard>.parquet per shard")
    ap.add_argument("--listen", default=None, help="folder for WAVs + index.html")
    ap.add_argument("--n", type=int, default=None, help="listening mode: stop after N cuts")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    model = Model("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sws_arabic.txt"))
    rng = np.random.default_rng(a.seed)

    if a.listen:
        os.makedirs(a.listen, exist_ok=True)
        path = shard_files(a.shards)[0]
        pf, name, kept = pq.ParquetFile(path), os.path.basename(path), []
        for rg in rng.permutation(pf.metadata.num_row_groups):
            _, cuts = process(load_rows(pf, name, int(rg), vocab)[:12], model, vocab, rng, a.batch)
            kept += cuts
            if len(kept) >= (a.n or 40):
                break
        write_listening_page(kept[:a.n or 40], a.listen)
        print(f"listening page: {os.path.abspath(os.path.join(a.listen, 'index.html'))}")
        return

    os.makedirs(a.out_dir, exist_ok=True)
    for path in shard_files(a.shards):
        name = os.path.basename(path)
        jp, cp = os.path.join(a.out_dir, f"judge_{name}"), os.path.join(a.out_dir, f"cuts_{name}")
        if os.path.exists(jp) and os.path.exists(cp):
            print(f"{name}: done already, skipping", flush=True)
            continue
        pf, judge, cuts = pq.ParquetFile(path), [], []
        for rg in range(pf.metadata.num_row_groups):
            j, c = process(load_rows(pf, name, rg, vocab), model, vocab, rng, a.batch)
            judge += j
            cuts += [{k: v for k, v in x.items() if not k.startswith("_")} for x in c]
        pd.DataFrame(judge).to_parquet(jp, index=False)
        pd.DataFrame(cuts).to_parquet(cp, index=False)
        pers = np.array([x["per"] for x in judge])
        print(f"{name}: {len(judge)} clips, {len(cuts)} cuts | judge PER median {np.median(pers):.3f}, "
              f">0.2: {np.mean(pers > 0.2):.1%}, >0.3: {np.mean(pers > 0.3):.1%}", flush=True)


if __name__ == "__main__":
    main()
