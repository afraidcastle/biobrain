"""tokenize_v2.py — byte-level BPE for corpus_v2 + tokenised datasets.

Trains fast byte-level BPE tokenizers (vocab 4096 and 8192, using the Rust
`tokenizers` library) on corpus_v2/train.txt, reports tokens/char & round-trip
on the validation text, then encodes train/val/stream books it to uint16 .bin
files for the own-cortex trainer.

Outputs
    corpus_v2/bpe_4k.json, bpe_8k.json        (tokenizers JSON)
    corpus_v2/v2_4k/  train.bin val.bin stream/*.bin meta.json
    corpus_v2/v2_8k/  ...
    corpus_v2/tokenizer_stats.json

Usage
    python3.13 tokenize_v2.py --vocabs 4096 8192
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent
C2 = ROOT / "corpus_v2"
STATS = C2 / "tokenizer_stats.json"


def read_text(path):
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def train_bpe(vocab_size, text, out_path, n_chunks=96):
    """Train a byte-level BPE tokenizer on evenly spaced chunks of train text."""
    t0 = time.time()
    n = len(text)
    chunk = max(1, min(2_000_000, n // n_chunks))
    texts = [text[i:i + chunk] for i in range(0, n, chunk)]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size), min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(str(out_path))
    print(f"[bpe {vocab_size}] trained on {sum(len(t) for t in texts)/1e6:.1f}M chars in "
          f"{time.time()-t0:.1f}s -> {out_path} (vocab {tok.get_vocab_size()})", flush=True)
    return tok


def encode_to_bin(tok, text, out_path, max_tokens=None):
    """Encode text in chunks and write uint16 token ids to a .bin file; returns count."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    step = 500_000
    total = 0
    with out_path.open("wb") as f:
        for i in range(0, len(text), step):
            chunk = text[i:i + step]
            ids = tok.encode(chunk, add_special_tokens=False).ids
            if max_tokens is not None:
                ids = ids[:max(0, max_tokens - total)]
            if ids:
                np.asarray(ids, dtype=np.uint16).tofile(f)
                total += len(ids)
            if max_tokens is not None and total >= max_tokens:
                break
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocabs", type=int, nargs="+", default=[4096, 8192])
    ap.add_argument("--stream-limit", type=int, default=1_500_000, help="max tokens per stream book")
    args = ap.parse_args()

    train_txt = read_text(C2 / "train.txt")
    val_txt = read_text(C2 / "val.txt")
    stream_dir = C2 / "stream"
    stream_files = sorted(stream_dir.glob("*.txt"))
    stats_path = STATS
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    stats["corpus"] = {"train_chars": len(train_txt), "val_chars": len(val_txt),
                       "stream_books": len(stream_files)}

    for vs in args.vocabs:
        tag = f"{vs//1000}k"
        tok_path = C2 / f"bpe_{tag}.json"
        tok = train_bpe(vs, train_txt, tok_path)
        # validation text sample: token stats + decode round-trip
        sample = val_txt[:2_000_000]
        t0 = time.time()
        enc = tok.encode(sample, add_special_tokens=False)
        ids = enc.ids
        dec = tok.decode(ids)
        n_bytes = len(sample.encode("utf-8"))
        roundtrip = (dec == sample)
        stat = {
            "vocab_size": int(tok.get_vocab_size()),
            "tokenizer": str(tok_path.name),
            "val_sample_chars": len(sample),
            "val_sample_tokens": len(ids),
            "chars_per_token": round(len(sample) / max(len(ids), 1), 3),
            "bytes_per_token": round(n_bytes / max(len(ids), 1), 3),
            "encode_seconds_per_Mchars": round((time.time() - t0) / (len(sample) / 1e6), 2),
            "roundtrip_exact": bool(roundtrip),
        }
        print(f"[stats {tag}] {stat}", flush=True)

        out_dir = C2 / f"v2_{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stream").mkdir(exist_ok=True)
        for old in (out_dir / "stream").glob("*.bin"):
            old.unlink()
        t0 = time.time()
        n_train = encode_to_bin(tok, train_txt, out_dir / "train.bin")
        n_val = encode_to_bin(tok, val_txt, out_dir / "val.bin")
        n_stream = 0
        for sf in stream_files:
            n_stream += encode_to_bin(tok, read_text(sf), out_dir / "stream" / (sf.stem + ".bin"),
                                      max_tokens=args.stream_limit)
        dat = {"vocab_size": stat["vocab_size"], "tokenizer": str(tok_path),
               "train_tokens": int(n_train), "val_tokens": int(n_val),
               "stream_tokens": int(n_stream), "stream_books": len(stream_files),
               "chars_per_token": stat["chars_per_token"],
               "bytes_per_token": stat["bytes_per_token"],
               "built": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (out_dir / "meta.json").write_text(json.dumps(dat, indent=1))
        print(f"[bin {tag}] train {n_train/1e6:.1f}M tokens, val {n_val/1e6:.2f}M, "
              f"stream {n_stream/1e6:.2f}M ({len(stream_files)} books) in {time.time()-t0:.1f}s",
              flush=True)
        stat.update({"train_tokens": int(n_train), "val_tokens": int(n_val),
                     "stream_tokens": int(n_stream)})
        stats[tag] = stat
        stats_path.write_text(json.dumps(stats, indent=1))

    print(f"[done] {stats_path}")


if __name__ == "__main__":
    main()
