"""Fast tests: no model download, no GPU, no Kaldi, no espeak.

A tiny synthetic model (8 phones, 1 Gaussian per state, context-independent
tree) exercises the real graph builder, emission code and both Viterbi
backends end to end.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

PHONES = {"<eps>": 0, "SIL": 1, "AA": 2, "B": 3, "S": 4, "TH": 5, "FUM": 6, "LAU": 7, "W": 8}
DIM = 2


def _mean(phone_id: int, state: int) -> np.ndarray:
    return np.array([3.0 * phone_id, 1.5 * state], dtype=np.float32)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny_model")
    real = [p for p in PHONES.values() if p > 0]
    n_pdf = len(real) * 3
    means = np.stack([_mean(p, s) for p in real for s in range(3)])
    gconsts = (-0.5 * (DIM * math.log(2 * math.pi) + (means ** 2).sum(1))).astype(np.float32)
    max_pid = max(real)
    table = np.full((max_pid + 1, max_pid + 1, max_pid + 1, 3), -1, dtype=np.int32)
    for p in real:
        for s in range(3):
            table[:, p, :, s] = (p - 1) * 3 + s
    tuples = np.array([(p, s, (p - 1) * 3 + s, (p - 1) * 3 + s) for p in real for s in range(3)], dtype=np.int32)
    n_ts = len(tuples)
    state2id = np.zeros(n_ts + 2, dtype=np.int64)
    state2id[1:] = 1 + 2 * np.arange(n_ts + 1)
    log_probs = np.full(2 * n_ts + 1, math.log(0.5), dtype=np.float32)
    np.savez(d / "model.npz", gconsts=gconsts, means_invvars=means,
             inv_vars=np.ones_like(means), pdf_offsets=np.arange(n_pdf + 1, dtype=np.int64),
             pdf_table=table, tuples=tuples, state2id=state2id, log_probs=log_probs)
    meta = {
        "frame_shift": 0.01, "acoustic_scale": 0.1,
        "beam_ladder": [[40, 160], [100, 400], [2000, 40000]],
        "wavlm_model": "microsoft/wavlm-large", "wavlm_layer": 23,
        "feature_chain": [], "phones": PHONES, "silence_phone": "SIL",
        "topology": [{"phones": real, "states": [
            {"pdf_class": s, "transitions": [[s, 0.5], [s + 1, 0.5]]} for s in range(3)]}],
        "espeak": {"language": "en-us", "with_stress": False},
        "sound_tags": {"[UM]": "FUM", "[laughter]": "LAU"},
    }
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "lexicon.txt").write_text(
        "ab AA B\nba B AA\n[UM] FUM\n[laughter] LAU\n[um] S\nth* AA AA AA AA\n")
    (d / "phone_map.json").write_text(json.dumps({"ipa_to_canonical": {}, "manual_prons": {}}))
    return d


@pytest.fixture(scope="session")
def lexicon_model_dir(model_dir, tmp_path_factory):
    """The tiny model as a version 2 lexicon-mode export, `S` as the OOV phone."""
    d = tmp_path_factory.mktemp("tiny_lexicon_model")
    (d / "model.npz").write_bytes((model_dir / "model.npz").read_bytes())
    meta = json.loads((model_dir / "meta.json").read_text())
    for key in ("espeak", "sound_tags"):
        del meta[key]
    meta["format_version"] = 2
    meta["lexicon"] = {"mode": "lexicon", "normalizer": "chars_v1",
                       "unk_word": "<unk>", "unk_phone": "S"}
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "lexicon.txt").write_text("ab AA B\nba B AA\n<unk> S\n")
    return d


def _features(segments, frames_per_state=2, seed=0):
    """segments: list of phone names -> (feats, [(name, start_frame, end_frame)])."""
    rng = np.random.RandomState(seed)
    rows, spans, t = [], [], 0
    for name in segments:
        n = 3 * frames_per_state
        for s in range(3):
            for _ in range(frames_per_state):
                rows.append(_mean(PHONES[name], s) + 0.05 * rng.randn(DIM).astype(np.float32))
        spans.append((name, t, t + n)); t += n
    return np.stack(rows).astype(np.float32), spans


def test_language_gate():
    from nyra_align import Aligner, resolve_model
    assert resolve_model(None) == "nyralabs/nyra_forced_aligner_en"
    assert resolve_model(None, pro=True) == "nyralabs/nyra_forced_aligner_en_pro"
    assert resolve_model(None, language="en-US").endswith("_en")
    for lang in ("de", "fr-FR"):
        with pytest.raises(NotImplementedError):
            Aligner(language=lang)


def test_cutoff_and_fragment_rules():
    from nyra_align.g2p import consonant_fragment_pron, cutoff_stem, word_candidates
    assert cutoff_stem("th-") == "th" and cutoff_stem("Resched-,") == "resched"
    assert cutoff_stem("well-known") is None and cutoff_stem("the") is None
    assert consonant_fragment_pron("th") == ["TH"]
    assert consonant_fragment_pron("str") == ["S", "T", "R"]
    assert consonant_fragment_pron("so") is None          # has a vowel -> G2P instead
    assert "okay" in word_candidates("Okay.")


def test_tokenizer_conventions(model_dir):
    from nyra_align import Aligner
    al = Aligner(model_dir, device="cpu")
    toks, skipped = al.tokenize("Ab, [um] th- BA. [Laughter] [music]")
    got = {t.original: (t.word, t.prons[0]) for t in toks}
    assert got["Ab,"] == ("ab", ["AA", "B"]) and got["BA."] == ("ba", ["B", "AA"])
    assert got["[um]"] == ("[UM]", ["FUM"])          # not the junk "[um]" lexicon entry
    assert got["[Laughter]"] == ("[laughter]", ["LAU"])
    assert got["th-"] == ("th*", ["TH"])             # sounds, overriding the lexicon's letter names
    assert skipped == ["[music]"]


def test_alignment_recovers_boundaries_and_backends_agree(model_dir):
    import torch
    from nyra_align import Aligner
    from nyra_align.decoder import EmissionComputer, align_path, decode_with_ladder
    from nyra_align.decoder_gpu import _emission_costs
    from nyra_align.decoder_jit import JitDecoder
    from nyra_align.graph import build_graph

    feats, spans = _features(["SIL", "AA", "B", "SIL", "FUM", "B", "AA", "SIL"])
    al = Aligner(model_dir, device="cpu")
    res = al.align_features(feats, "ab [UM] ba")
    assert [w.word for w in res.words] == ["ab", "[UM]", "ba"]
    assert [w.type for w in res.words] == ["w", "f", "w"]
    expect = {"ab": (spans[1][1], spans[2][2]), "[UM]": (spans[4][1], spans[4][2]), "ba": (spans[5][1], spans[6][2])}
    for w in res.words:
        s, e = expect[w.word]
        assert abs(w.start - s * 0.01) <= 0.0101 and abs(w.end - e * 0.01) <= 0.0101, (w, s, e)
    assert res.events and res.events[0].word == "[UM]"
    assert "IntervalTier" in res.to_textgrid() and json.loads(res.to_json())["words"]

    tokens, _ = al.tokenize("ab [UM] ba")
    graph = build_graph(tokens, al.model)
    comp = EmissionComputer(al.model, graph.unique_pdfs, "cpu")
    E = _emission_costs(torch.from_numpy(feats), comp, 0.1).numpy()
    jit_path = JitDecoder(graph).decode(E, 40.0)
    np_path = decode_with_ladder(graph, feats, comp, 0.1, al.model.beam_ladder)
    assert jit_path is not None and np.array_equal(jit_path, np_path)
    assert [seg[1] for seg in align_path(graph, np_path, 0.01)][0] == PHONES["SIL"]


def test_positional_output_follows_whitespace_tokens(lexicon_model_dir, model_dir):
    from nyra_align import Aligner
    feats, spans = _features(["SIL", "AA", "B", "SIL", "B", "AA", "S", "SIL"])
    al = Aligner(lexicon_model_dir, device="cpu")
    res = al.align_features(feats, '-- "Ab," - ba. ... 20 --')
    assert [w.word for w in res.words] == ['"Ab,"', "ba.", "20"]
    out = res.positional()
    assert [span is None for span in out["words"]] == [True, False, True, False, True, False, True]
    assert [c is None for c in out["confidence"]] == [span is None for span in out["words"]]
    starts = {1: spans[1][1], 3: spans[4][1], 5: spans[6][1]}
    for position, frame in starts.items():
        assert abs(out["words"][position][0] - frame * 0.01) <= 0.0101
    assert al.align_features(feats[:6], "... !").positional() == {
        "words": [None, None], "confidence": [None, None]}
    with pytest.raises(ValueError):
        Aligner(model_dir, device="cpu").align_features(feats, "ab ba").positional()


def test_too_short_audio_fails_cleanly(model_dir):
    from nyra_align import Aligner
    feats, _ = _features(["AA"], frames_per_state=1)      # 3 frames, transcript needs >= 12
    with pytest.raises(RuntimeError):
        Aligner(model_dir, device="cpu").align_features(feats, "ab ba")


def test_tree_parser():
    from nyra_align.kaldi_text import parse_tree
    tree = parse_tree("ContextDependency 3 1 ToPdf TE 1 3 ( NULL CE 7 SE -1 [ 0 ] { CE 1 CE 2 } ) EndContextDependency")
    assert tree.map_pdf([0, 1, 0], 0) == 7
    assert tree.map_pdf([0, 2, 0], 0) == 1 and tree.map_pdf([0, 2, 0], 2) == 2


def test_audio_loading_without_torchaudio(tmp_path):
    """File I/O must work from a clean install: soundfile + soxr only."""
    import soundfile as sf
    import torch
    from nyra_align.features import load_audio
    sr = 8000
    t = np.arange(sr) / sr                                   # 1 s, stereo, 8 kHz
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32)
    path = tmp_path / "tone.wav"; sf.write(path, stereo, sr)
    wav = load_audio(str(path))
    assert isinstance(wav, torch.Tensor) and wav.dtype == torch.float32
    assert wav.shape[0] == 1 and abs(wav.shape[1] - 16000) <= 2      # mono, resampled to 16 kHz
    same = load_audio(np.zeros(16000, dtype=np.float32))              # arrays pass through
    assert same.shape == (1, 16000)
    with pytest.raises(RuntimeError):
        (tmp_path / "bad.m4a").write_bytes(b"not audio"); load_audio(str(tmp_path / "bad.m4a"))


def test_long_audio_windows_stitch_on_the_exact_frame_grid():
    """Each 20 ms frame lands at its own place; up to 0.2.2 a frame was lost per window."""
    import torch
    from nyra_align.features import HOP, stitch_windows, wavlm_frames

    window = 30 * 16_000
    for seconds in (1, 30, 31, 59.5, 600, 3600 + 7.3):
        n = round(seconds * 16_000)
        starts = [0]
        while starts[-1] + window < n:
            starts.append(starts[-1] + window - 16_000)
        feats = [torch.arange(wavlm_frames(min(window, n - s)), dtype=torch.float32)[:, None] + s // HOP
                 for s in starts]
        assert stitch_windows(starts, feats)[:, 0].tolist() == list(range(wavlm_frames(n)))


def test_word_confidence_separates_matching_from_mismatched_audio(model_dir):
    from nyra_align import Aligner

    feats, _ = _features(["SIL", "AA", "B", "SIL", "FUM", "B", "AA", "SIL"])
    al = Aligner(model_dir, device="cpu")
    right = al.align_features(feats, "ab [UM] ba")
    wrong = al.align_features(feats, "ba [UM] ab")
    assert all(0.0 < w.confidence <= 1.0 for w in right.words + wrong.words)
    assert min(w.confidence for w in right.words) > 0.9
    for good, bad in zip(right.words, wrong.words):
        if good.word != "[UM]":
            assert bad.confidence < good.confidence
    assert right.to_dict()["words"][0]["confidence"] == round(right.words[0].confidence, 3)


class _LocalWavLM:
    """Stand-in for WavLM whose frame j depends only on its own 400 samples."""

    def parameters(self):
        import torch
        yield torch.zeros(1)

    def __call__(self, x, attention_mask=None, output_hidden_states=True):
        from types import SimpleNamespace
        frames = x.unfold(1, 400, 320).mean(-1, keepdim=True)
        return SimpleNamespace(hidden_states=[frames] * 24)


@pytest.mark.parametrize("seconds", [2.0, 65.3])
def test_leading_pad_keeps_every_frame_in_place(seconds):
    """The 0.24 s pad changes WavLM's left context, never the frame grid."""
    import torch
    from nyra_align.features import LEAD_PAD_SAMPLES, extract_wavlm, wavlm_frames

    n = round(seconds * 16_000)
    wave = torch.linspace(-1, 1, n)[None, :]
    plain = extract_wavlm(_LocalWavLM(), [wave], layer=23, return_torch=True,
                          lead_pad_samples=0)[0]
    padded = extract_wavlm(_LocalWavLM(), [wave], layer=23, return_torch=True)[0]
    assert LEAD_PAD_SAMPLES == 3840
    assert len(plain) == len(padded) == 2 * wavlm_frames(n)
    # Frame 0 is interpolated against the pad instead of clamped; the rest match.
    assert torch.allclose(plain[1:], padded[1:], atol=1e-6)
    with pytest.raises(ValueError):
        extract_wavlm(_LocalWavLM(), [wave], layer=23, lead_pad_samples=100)


def test_batched_extraction_matches_one_recording_at_a_time():
    """Packing windows of several recordings into padded batches changes nothing."""
    import torch
    from nyra_align.features import _pack_windows, extract_wavlm

    gen = torch.Generator().manual_seed(0)
    waves = [torch.randn((1, round(s * 16_000)), generator=gen)
             for s in (2.0, 65.3, 0.5, 31.0, 12.7)]
    batched = extract_wavlm(_LocalWavLM(), waves, return_torch=True)
    for wave, feats in zip(waves, batched):
        alone = extract_wavlm(_LocalWavLM(), [wave], batch_seconds=0,
                                    return_torch=True)[0]
        assert feats.shape == alone.shape
        assert torch.allclose(feats, alone, atol=1e-6)

    batches = _pack_windows([100, 300, 200, 50], batch_samples=600)
    assert batches == [[1, 2], [0, 3]]
    assert _pack_windows([700], batch_samples=600) == [[0]]


class _TwoDimWavLM(_LocalWavLM):
    """`_LocalWavLM` with the tiny model's two feature dimensions."""

    def __call__(self, x, attention_mask=None, output_hidden_states=True):
        import torch
        from types import SimpleNamespace
        windows = x.unfold(1, 400, 320)
        frames = torch.cat([30 * windows.mean(-1, keepdim=True),
                            10 * windows.std(-1, keepdim=True)], dim=-1)
        return SimpleNamespace(hidden_states=[frames] * 24)


@pytest.mark.parametrize("load_workers", [0, 2])
def test_align_batch_matches_align(lexicon_model_dir, tmp_path, load_workers):
    import soundfile as sf
    from nyra_align import Aligner

    rng = np.random.RandomState(0)
    items = []
    for i, seconds in enumerate([1.0, 2.5, 0.05, 1.7, 3.0]):
        path = tmp_path / f"{i}.wav"
        sf.write(path, 0.3 * rng.randn(round(seconds * 16_000)).astype(np.float32), 16_000)
        items.append((str(path), "Ab, ba - ab"))
    items.insert(2, (str(tmp_path / "missing.wav"), "ab"))
    al = Aligner(lexicon_model_dir, device="cpu")
    al._wavlm = _TwoDimWavLM()
    results = dict(al.align_batch(items, group_seconds=2.0,
                                  load_workers=load_workers, decode_workers=2))
    assert sorted(results) == list(range(len(items)))
    for index, (audio, text) in enumerate(items):
        try:
            expected = al.align(audio, text)
        except Exception as error:                   # noqa: BLE001
            assert type(results[index]) is type(error)
            continue
        assert results[index].positional() == expected.positional()
    assert isinstance(results[2], RuntimeError) and isinstance(results[3], RuntimeError)


def _run_cli(monkeypatch, *argv):
    import sys
    from nyra_align import cli
    monkeypatch.setattr("nyra_align.aligner.load_wavlm", lambda *a, **k: _TwoDimWavLM())
    monkeypatch.setattr(sys, "argv", ["nyra-align", *argv])
    cli.main()


def test_manifest_mode_writes_resumable_word_timings(lexicon_model_dir, model_dir,
                                                     tmp_path, monkeypatch):
    import soundfile as sf
    from nyra_align import Aligner

    rng = np.random.RandomState(0)
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    rows = []
    for i, seconds in enumerate([1.0, 0.05, 2.0, 1.5]):
        sf.write(audio_dir / f"{i}.wav",
                 0.3 * rng.randn(round(seconds * 16_000)).astype(np.float32), 16_000)
        rows.append({"id": f"u{i}", "audio_path": f"/remote/{i}.wav", "text": "Ab, ba - ab"})
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "words.jsonl"
    common = ["--manifest", str(manifest), "--out", str(out), "--model", str(lexicon_model_dir),
              "--device", "cpu", "--load-workers", "0", "--path-prefix-map",
              f"/remote={audio_dir}"]

    _run_cli(monkeypatch, *common, "--positional", "--shard", "0/2")
    with open(out, "a") as handle:
        handle.write('{"id": "u9", "wor')                  # interrupted write
    _run_cli(monkeypatch, *common, "--positional")
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(line["id"] for line in lines) == ["u0", "u1", "u2", "u3"]
    al = Aligner(lexicon_model_dir, device="cpu")
    al._wavlm = _TwoDimWavLM()
    for line in lines:
        index = int(line["id"][1:])
        if index == 1:
            assert line["words"] is None and line["confidence"] is None
            assert line["error"].startswith("RuntimeError")
            continue
        assert line == {"id": line["id"],
                        **al.align(str(audio_dir / f"{index}.wav"), "Ab, ba - ab").positional()}
        assert line["words"][2] is None and len(line["words"]) == 4

    plain = tmp_path / "plain.jsonl"
    _run_cli(monkeypatch, *common[:2], "--out", str(plain), *common[4:])
    first = next(json.loads(line) for line in plain.read_text().splitlines()
                 if json.loads(line)["id"] == "u0")
    assert [w["word"] for w in first["words"]] == ["Ab,", "ba", "ab"]
    assert set(first["words"][0]) == {"word", "start", "end", "confidence"}

    with pytest.raises(SystemExit, match="--positional needs"):
        _run_cli(monkeypatch, *common[:5], str(model_dir), *common[6:], "--positional")
