"""Front-end: WavLM feature extraction + the model's projection chain.

Mirrors the training/eval feature path exactly:
  waveform (16 kHz mono)
    -> WavLM-large hidden layer 23 (20 ms frames), long audio in 30 s windows
       with 1 s overlap, each window's frames placed on the global 20 ms grid
       and the overlap split at its midpoint
    -> linear upsample 20 ms -> 10 ms
    -> feature chain from meta.json (e.g. PCA -> per-utt CMVN -> splice -> LDA)
"""

from __future__ import annotations

import numpy as np
import torch

MAX_AUDIO_SECONDS = 30
BATCH_OVERLAP_SECONDS = 1
# WavLM's convolutional front end: 400-sample receptive field, 320-sample hop.
# A 30 s window therefore gives 1499 frames, not 1500.
RECEPTIVE_FIELD = 400
HOP = 320
# Silence prepended before WavLM and cut off again afterwards. Without left
# context WavLM's first frames do not look like the silence they are, so leading
# silence was absorbed into the first word (TIMIT: 77 ms mean error on the first
# word's start, 42% of them over 100 ms). 0.24 s is 12 WavLM frames, so the
# padded frames drop off exactly and every timestamp stays on its grid. Measured
# against 0.48 s, 1 s and an extra trailing pad: 0.24 s at the start only is best.
LEAD_PAD_SAMPLES = 12 * HOP

_WAVLM_CACHE: dict[tuple, "torch.nn.Module"] = {}


def wavlm_frames(num_samples: int) -> int:
    """Frames WavLM returns for `num_samples` of 16 kHz audio in one pass."""
    return max(0, (num_samples - RECEPTIVE_FIELD) // HOP + 1)


def stitch_windows(starts: list[int], window_feats: list) -> "torch.Tensor":
    """Join per-window 20 ms frames on the global grid.

    `starts` are the windows' start samples (multiples of HOP). Frame j of the
    window starting at sample s is global frame s // HOP + j; where two windows
    overlap, each frame comes from the window it is more central in. The
    result has exactly as many frames as one pass over the whole recording.
    """
    if len(window_feats) == 1:
        return window_feats[0]
    window_frames = wavlm_frames(MAX_AUDIO_SECONDS * 16_000)

    def seam(left: int, right: int) -> int:
        return (right // HOP + left // HOP + window_frames) // 2

    pieces = []
    for i, (start, feats) in enumerate(zip(starts, window_feats)):
        first = start // HOP
        begin = 0 if i == 0 else seam(starts[i - 1], start) - first
        end = len(feats) if i == len(starts) - 1 else seam(start, starts[i + 1]) - first
        pieces.append(feats[begin:end])
    return torch.cat(pieces, dim=0)


def load_wavlm(model_name: str = "microsoft/wavlm-large",
               device: str = "cpu",
               dtype: "torch.dtype | None" = None) -> "torch.nn.Module":
    """WavLM in eval mode, shared by every caller asking for the same
    `(model_name, device, dtype)` (e.g. aligners of several languages)."""
    key = (model_name, str(torch.device(device)), dtype or torch.float32)
    if key not in _WAVLM_CACHE:
        from transformers import WavLMModel
        model = WavLMModel.from_pretrained(model_name)
        model.eval()
        model.to(device)
        if dtype is not None and dtype != torch.float32:
            model.to(dtype)
        _WAVLM_CACHE[key] = model
    return _WAVLM_CACHE[key]



def _read_file(path: str) -> tuple[np.ndarray, int]:
    """Decode an audio file -> (channels, samples) float32, sample rate.

    soundfile (bundled libsndfile: wav, flac, ogg, mp3) is the primary reader;
    torchaudio is tried only if it happens to be installed and soundfile
    cannot decode the container (e.g. m4a)."""
    import soundfile as sf
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        return data.T, int(sr)
    except Exception as sf_err:                      # noqa: BLE001
        try:
            import torchaudio
            wav, sr = torchaudio.load(path)
            return wav.numpy().astype(np.float32), int(sr)
        except Exception:                            # noqa: BLE001
            raise RuntimeError(
                f"cannot decode {path!r} ({sf_err}). Convert it to wav/flac first, "
                f"e.g. `ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav`.") from sf_err


def load_audio(audio, sample_rate: int = 16_000) -> torch.Tensor:
    """Accept a path, numpy array, or tensor; return mono 16 kHz (1, T).

    Arrays/tensors are assumed to be sampled at `sample_rate`."""
    if isinstance(audio, (str, bytes)) or hasattr(audio, "__fspath__"):
        wav, sr = _read_file(str(audio))
    else:
        wav = np.asarray(audio.detach().cpu() if isinstance(audio, torch.Tensor) else audio,
                         dtype=np.float32)
        if wav.ndim == 1:
            wav = wav[None, :]
        sr = sample_rate
    if wav.shape[0] > 1:
        wav = wav.mean(axis=0, keepdims=True)
    if sr != 16_000:
        import soxr
        wav = soxr.resample(wav[0], sr, 16_000).astype(np.float32)[None, :]
    return torch.from_numpy(np.ascontiguousarray(wav))


def window_starts(num_samples: int) -> list[int]:
    """Start samples of the 30 s windows (1 s overlap) covering a recording."""
    max_samples = MAX_AUDIO_SECONDS * 16_000
    step = max_samples - BATCH_OVERLAP_SECONDS * 16_000
    starts = [0]
    while starts[-1] + max_samples < num_samples:
        starts.append(starts[-1] + step)
    return starts


def _pack_windows(lengths: list[int], batch_samples: int) -> list[list[int]]:
    """Group window indices into batches of at most `batch_samples` padded samples.

    Windows are sorted longest first, so each batch pads to its first member
    and windows of similar length share a batch. A window longer than the
    budget still gets a batch of its own.
    """
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches: list[list[int]] = []
    for i in order:
        if batches and (len(batches[-1]) + 1) * lengths[batches[-1][0]] <= batch_samples:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


def extract_wavlm(model, waveforms: list, layer: int = 23,
                  device: str = "cpu", batch_seconds: float = 240.0,
                  return_torch: bool = False,
                  lead_pad_samples: int = LEAD_PAD_SAMPLES) -> list:
    """(1, N) waveforms -> (T_10ms, 1024) float32 features, batched.

    Each (1, N) waveform gets the leading pad and is cut into 30 s windows
    with 1 s overlap. The windows of all recordings are packed into
    zero-padded batches of at most `batch_seconds` of audio, run with an
    attention mask, and stitched back per recording. WavLM-large zeroes the
    padded frames before its positional convolution and masks them as
    attention keys, so a recording's features do not depend on what it is
    batched with (up to float rounding).

    Up to 0.2.2 the stitch dropped a fixed 50 frames per later window, as if a
    30 s window gave 1500 frames; it gives 1499, so the timeline lost 20 ms
    every 29 s (2.3 s after an hour). Audio of up to 30 s is unaffected.

    Since 0.2.5 `lead_pad_samples` of silence (0.24 s) go in front of the audio
    and their frames are dropped from the result, so frame 0 is still the
    recording's first 10 ms; see LEAD_PAD_SAMPLES. Pass 0 for 0.2.4 behaviour.

    Args:
      model: WavLM model from `load_wavlm`.
      waveforms: (1, N) float tensors at 16 kHz.
      layer: index into WavLM's `hidden_states`.
      device: device for WavLM and the stitched features.
      batch_seconds: padded audio per forward pass; tune to memory.
      return_torch: return tensors on `device` instead of numpy arrays.
      lead_pad_samples: silence prepended to each recording and dropped from
        its features afterwards, see `LEAD_PAD_SAMPLES`. 0 disables it.

    Returns:
      One (T_10ms, D) float32 array (or tensor) per waveform, in input order.
    """
    if lead_pad_samples % HOP:
        raise ValueError(f"lead_pad_samples must be a multiple of {HOP}")
    max_samples = MAX_AUDIO_SECONDS * 16_000
    windows: list[torch.Tensor] = []
    utt_starts: list[list[int]] = []
    for waveform in waveforms:
        if lead_pad_samples:
            waveform = torch.cat(
                [waveform.new_zeros((waveform.shape[0], lead_pad_samples)), waveform], dim=1)
        starts = window_starts(waveform.shape[1])
        utt_starts.append(starts)
        for start in starts:
            windows.append(waveform[0, start:start + max_samples])

    lengths = [len(w) for w in windows]
    model_dtype = next(model.parameters()).dtype
    window_feats: list[torch.Tensor] = [None] * len(windows)  # type: ignore
    with torch.no_grad():
        for batch in _pack_windows(lengths, round(batch_seconds * 16_000)):
            width = lengths[batch[0]]
            audio = torch.zeros((len(batch), width), dtype=model_dtype, device=device)
            mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
            for row, i in enumerate(batch):
                audio[row, :lengths[i]] = windows[i].to(device=device, dtype=model_dtype)
                mask[row, :lengths[i]] = 1
            # Unpadded batches go without a mask: identical output, and HF's
            # masked attention path raises a torch deprecation warning per call.
            if all(lengths[i] == width for i in batch):
                mask = None
            out = model(audio, attention_mask=mask, output_hidden_states=True)
            hidden = out.hidden_states[layer].float()
            for row, i in enumerate(batch):
                window_feats[i] = hidden[row, :wavlm_frames(lengths[i])]

    results = []
    first = 0
    for starts in utt_starts:
        feats_20ms = stitch_windows(starts, window_feats[first:first + len(starts)])
        first += len(starts)
        feats_10ms = torch.nn.functional.interpolate(
            feats_20ms.T.unsqueeze(0), scale_factor=2,
            mode="linear", align_corners=False,
        ).squeeze(0).T
        feats_10ms = feats_10ms[lead_pad_samples // (HOP // 2):].float()
        results.append(feats_10ms if return_torch
                       else feats_10ms.cpu().numpy().astype(np.float32))
    return results


def splice(feats: np.ndarray, context: int) -> np.ndarray:
    padded = np.pad(feats, ((context, context), (0, 0)), mode="edge")
    width = 2 * context + 1
    return np.lib.stride_tricks.sliding_window_view(
        padded, (width, feats.shape[1])
    ).reshape(-1, feats.shape[1] * width)[: feats.shape[0]].astype(np.float32)


def apply_chain(raw: np.ndarray, chain: list[dict],
                arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Apply the exported feature chain to raw WavLM features."""
    x = raw
    for op in chain:
        kind = op["op"]
        if kind == "linear":
            x = x @ arrays[op["W"]].T + arrays[op["b"]]
        elif kind == "cmvn":
            mean = x.mean(axis=0)
            std = np.maximum(x.std(axis=0), 1e-10)
            x = (x - mean) / std
        elif kind == "splice":
            x = splice(x, op["context"])
        else:
            raise ValueError(f"unknown chain op {kind!r}")
        x = x.astype(np.float32)
    return x


def splice_torch(x: torch.Tensor, context: int) -> torch.Tensor:
    pad_l = x[:1].expand(context, -1)
    pad_r = x[-1:].expand(context, -1)
    padded = torch.cat([pad_l, x, pad_r], dim=0)
    width = 2 * context + 1
    # (T, D, width) -> (T, width, D) -> (T, width*D), matching numpy layout
    win = padded.unfold(0, width, 1)
    return win.permute(0, 2, 1).reshape(x.shape[0], -1)


def apply_chain_torch(x: torch.Tensor, chain: list[dict],
                      tarrays: dict[str, torch.Tensor]) -> torch.Tensor:
    """GPU/torch version of apply_chain (matches the numpy path)."""
    for op in chain:
        kind = op["op"]
        if kind == "linear":
            x = x @ tarrays[op["W"]].T + tarrays[op["b"]]
        elif kind == "cmvn":
            mean = x.mean(dim=0)
            std = torch.clamp(x.std(dim=0, unbiased=False), min=1e-10)
            x = (x - mean) / std
        elif kind == "splice":
            x = splice_torch(x, op["context"])
        else:
            raise ValueError(f"unknown chain op {kind!r}")
        x = x.float()
    return x
