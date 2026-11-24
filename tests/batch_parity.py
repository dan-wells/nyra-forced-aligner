"""Check that batched WavLM extraction matches one-recording-at-a-time extraction.

Runs the real WavLM over LibriTTS-style wav/transcript pairs (plus a few long
concatenations that span several 30 s windows), once with every window in its
own forward pass and once packed into padded batches, then compares the raw
features and the word boundaries the aligner finds on each.

  python tests/batch_parity.py /path/to/LibriTTS/test-clean --n 64
"""

import argparse
import glob
import os
import time

import numpy as np
import soundfile as sf
import soxr
import torch

from nyra_align import Aligner
from nyra_align.features import apply_chain_torch, extract_wavlm


def load_pairs(root: str, n: int) -> list[tuple[str, np.ndarray, str]]:
    """Read the first `n` (utt id, 16 kHz audio, transcript) triples under `root`."""
    pairs = []
    for wav in sorted(glob.glob(os.path.join(root, "*/*/*.wav")))[:n]:
        audio, rate = sf.read(wav, dtype="float32")
        if rate != 16_000:
            audio = soxr.resample(audio, rate, 16_000).astype(np.float32)
        with open(wav[:-4] + ".normalized.txt") as f:
            pairs.append((os.path.basename(wav)[:-4], audio, f.read().strip()))
    return pairs


def concatenate(pairs, minutes: float, offset: int) -> tuple[str, np.ndarray, str]:
    """Join consecutive pairs from `offset` until `minutes` of audio."""
    audio, text = [], []
    total = 0
    for _uid, wav, txt in pairs[offset:] + pairs[:offset]:
        audio.append(wav)
        text.append(txt)
        total += len(wav)
        if total >= minutes * 60 * 16_000:
            break
    return f"concat{minutes:g}min", np.concatenate(audio), " ".join(text)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=type('', (
            argparse.ArgumentDefaultsHelpFormatter,
            argparse.RawDescriptionHelpFormatter,
        ), {}))
    parser.add_argument("root", help="corpus root with */*/*.wav and .normalized.txt")
    parser.add_argument("--n", type=int, default=64, help="number of utterances")
    parser.add_argument("--long-minutes", type=float, nargs="*", default=[1.2, 2.5],
                        help="durations of extra concatenated recordings")
    parser.add_argument("--batch-seconds", type=float, default=240.0)
    parser.add_argument("--model", default=None, help="nyra model dir or repo id")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default=None, help="fp16|bf16|fp32")
    args = parser.parse_args()

    aligner = Aligner(args.model, device=args.device, precision=args.precision)
    pairs = load_pairs(args.root, args.n)
    for k, minutes in enumerate(args.long_minutes):
        pairs.append(concatenate(pairs, minutes, offset=7 * k))
    waves = [torch.from_numpy(audio)[None, :] for _uid, audio, _txt in pairs]
    layer = aligner.model.meta["wavlm_layer"]
    kwargs = dict(layer=layer, device=args.device, return_torch=True)

    extract_wavlm(aligner.wavlm, waves[:2], **kwargs)       # warm-up
    torch.cuda.synchronize() if args.device.startswith("cuda") else None
    start = time.perf_counter()
    alone = [extract_wavlm(aligner.wavlm, [w], batch_seconds=0, **kwargs)[0]
             for w in waves]
    torch.cuda.synchronize() if args.device.startswith("cuda") else None
    mid = time.perf_counter()
    batched = extract_wavlm(aligner.wavlm, waves,
                            batch_seconds=args.batch_seconds, **kwargs)
    torch.cuda.synchronize() if args.device.startswith("cuda") else None
    end = time.perf_counter()
    audio_sec = sum(w.shape[1] for w in waves) / 16_000
    print(f"{len(waves)} recordings, {audio_sec:.0f} s audio, precision {aligner.precision}: "
          f"one-at-a-time {mid - start:.2f} s, batched {end - mid:.2f} s")

    arrays = aligner.model.torch_arrays(args.device)
    worst_feat, worst_bound, moved, bounds = 0.0, 0.0, 0, 0
    for (uid, _audio, text), one, many in zip(pairs, alone, batched):
        assert one.shape == many.shape, (uid, one.shape, many.shape)
        rel = float((one - many).abs().max() / one.std())
        worst_feat = max(worst_feat, rel)
        ref = aligner.align_features(apply_chain_torch(one, aligner.model.feature_chain, arrays), text)
        hyp = aligner.align_features(apply_chain_torch(many, aligner.model.feature_chain, arrays), text)
        diffs = [abs(a - b) for wr, wh in zip(ref.words, hyp.words)
                 for a, b in ((wr.start, wh.start), (wr.end, wh.end))]
        assert len(ref.words) == len(hyp.words), uid
        bounds += len(diffs)
        moved += sum(d > 1e-6 for d in diffs)
        worst_bound = max([worst_bound] + diffs)
        if rel > 1e-2 or (diffs and max(diffs) > 0.0):
            print(f"  {uid}: {one.shape[0]} frames, max |diff|/std {rel:.2e}, "
                  f"boundaries moved {sum(d > 1e-6 for d in diffs)}/{len(diffs)}, "
                  f"max {max(diffs, default=0.0) * 1000:.0f} ms")
    print(f"max feature |diff|/std {worst_feat:.2e}; word boundaries moved "
          f"{moved}/{bounds}, max {worst_bound * 1000:.0f} ms")


if __name__ == "__main__":
    main()
