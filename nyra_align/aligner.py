"""The user-facing Aligner: audio + transcript -> word/phone timings.

Pure-Python inference path (no Kaldi):
  WavLM features -> model projection chain -> decode graph for the transcript
  -> GMM beam Viterbi (beam ladder) -> word/phone segments.

Words get their pronunciations in one of three ways:
  * published models (no `meta.json` `lexicon`): lexicon lookup under the
    published training text rules; OOV words are phonemized with espeak
    through the same mapping used to build the training lexicon, and words
    without a pronunciation are skipped;
  * `lexicon.mode` chars: the phones are characters, and every word is spelled
    with `nyra_align.chars`;
  * `lexicon.mode` espeak: the phones are espeak's, and every word is
    pronounced with `nyra_align.espeak`;
  * `lexicon.mode` lexicon: words split and normalised with `nyra_align.chars`
    are looked up in the model's lexicon, with espeak for OOV words when the
    model has a phone map.
In all `lexicon` modes, words without a pronunciation align as the OOV word.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import (FIRST_COMPLETED, Future, ProcessPoolExecutor,
                                ThreadPoolExecutor, wait)
from pathlib import Path

import numpy as np
import torch

from . import chars, espeak
from .confidence import frame_log_likelihoods, word_confidence
from .decoder import EmissionComputer, align_path, decode_with_ladder
from .decoder_gpu import _emission_costs, viterbi_gpu
from .features import (LEAD_PAD_SAMPLES, apply_chain, apply_chain_torch,
                       extract_wavlm, load_audio, load_wavlm)

try:
    from .decoder_jit import JitDecoder
except ImportError:          # numba not installed
    JitDecoder = None
from .g2p import (G2P, consonant_fragment_pron, cutoff_stem,
                  preferred_oov_form, word_candidates)
from .graph import Token, build_graph
from .model import NyraModel
from .outputs import AlignmentResult, Phone, Word

log = logging.getLogger(__name__)

# Published models per language. `pro` = noise-robust variant.
DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "en": {"standard": "nyralabs/nyra_forced_aligner_en",
           "pro": "nyralabs/nyra_forced_aligner_en_pro"},
}
SUPPORTED_LANGUAGES = tuple(DEFAULT_MODELS)

# `align_batch`: utterances read ahead of WavLM, and utterances waiting for or
# in decoding (their features stay on the device until then)
LOAD_AHEAD = 256
MAX_PENDING_DECODES = 256


def _norm_lang(language: str) -> str:
    return language.strip().lower().replace("_", "-").split("-")[0]


def resolve_model(model: str | Path | None, language: str = "en",
                  pro: bool = False) -> str | Path:
    """Pick the published model for `language` unless an explicit model
    (local dir or Hub id) is given. Only English is published so far."""
    if model is not None:
        return model
    lang = _norm_lang(language)
    if lang not in DEFAULT_MODELS:
        raise NotImplementedError(
            f"language {language!r} is not supported yet; available: "
            f"{', '.join(SUPPORTED_LANGUAGES)}")
    return DEFAULT_MODELS[lang]["pro" if pro else "standard"]


class Aligner:
    def __init__(self, model: str | Path | None = None, *,
                 language: str = "en", pro: bool = False,
                 device: str | None = None, precision: str | None = None,
                 wavlm_batch_seconds: float = 240.0):
        """Forced aligner.

        model:     local model directory or Hugging Face repo id. Default:
                   the published model for `language` (`pro=True` selects the
                   noise-robust variant). Private repos need `HF_TOKEN` or a
                   `huggingface-cli login`.
        language:  alignment language; must match the model's. Only 'en'
                   has a published model (NotImplementedError otherwise).
        precision: 'fp16' | 'bf16' | 'fp32'. Defaults to the model's
                   `wavlm_precision` (that of its training features) if its
                   meta records one, else fp16 on CUDA (verified
                   boundary-safe for the published models, ~2x faster
                   WavLM) and fp32 on CPU.
        """
        self.language = _norm_lang(language)
        self.model = NyraModel(resolve_model(model, language, pro))
        model_lang = _norm_lang(self.model.meta.get(
            "language", self.model.meta.get("espeak", {}).get("language", "en")))
        if model_lang != self.language:
            raise NotImplementedError(
                f"model is for {model_lang!r}, requested language {self.language!r}")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if precision is None:
            precision = self.model.meta.get(
                "wavlm_precision", "fp16" if device.startswith("cuda") else "fp32")
        self.precision = precision
        self.wavlm_batch_seconds = wavlm_batch_seconds
        self._wavlm = None
        self._all_pdfs = None
        lexicon_config = self.model.lexicon_config
        if lexicon_config is not None and lexicon_config["normalizer"] not in chars.NORMALIZERS:
            raise ValueError(
                f"model text rules {lexicon_config['normalizer']!r} are not among "
                f"this nyra-align's {chars.NORMALIZERS}")
        self.letters = None
        if lexicon_config is not None and lexicon_config["normalizer"] != "chars_v1":
            self.letters = set(lexicon_config["letters"])
        self.espeak = None
        if lexicon_config is not None and lexicon_config["mode"] == "espeak":
            self.espeak = _espeak_for(lexicon_config)
        self.g2p = None
        if self.model.phone_map is not None:
            self.g2p = G2P(self.model.phone_map,
                           language=self.model.meta["espeak"]["language"],
                           with_stress=self.model.meta["espeak"]["with_stress"])
        # runtime lexicon = model lexicon + espeak-extended entries
        self.lexicon = {w: list(prons)
                        for w, prons in self.model.lexicon.items()}
        # event tags are matched case-insensitively ("[um]", "[Laughter]" ->
        # the model's "[UM]", "[laughter]") so ASR output in any casing reaches
        # the dedicated filler / vocal-event units
        self._tag_canon = {t.lower(): t for t in self.model.sound_tags
                           if t in self.lexicon}

    # -- components ---------------------------------------------------------

    @property
    def wavlm(self):
        if self._wavlm is None:
            dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                     "fp32": torch.float32}[self.precision]
            self._wavlm = load_wavlm(self.model.wavlm_path,
                                     self.device, dtype=dtype)
        return self._wavlm

    def features(self, audio) -> np.ndarray:
        return self.features_torch(audio).cpu().numpy()

    def features_torch(self, audio) -> "torch.Tensor":
        """Extract + project features fully on self.device (float32)."""
        return self.features_batch([load_audio(audio)])[0]

    def features_batch(self, waveforms: list) -> list["torch.Tensor"]:
        """Projected features of (1, N) 16 kHz waveforms, WavLM run batched."""
        raws = extract_wavlm(self.wavlm, waveforms,
                             layer=self.model.meta["wavlm_layer"],
                             lead_pad_samples=self.model.meta.get(
                                 "lead_pad_samples", LEAD_PAD_SAMPLES),
                             device=self.device,
                             batch_seconds=self.wavlm_batch_seconds,
                             return_torch=True)
        arrays = self.model.torch_arrays(self.device)
        return [apply_chain_torch(raw, self.model.feature_chain, arrays)
                for raw in raws]

    @property
    def all_pdfs(self) -> EmissionComputer:
        """Emissions of every pdf of the model, for confidence scores."""
        if self._all_pdfs is None:
            self._all_pdfs = EmissionComputer(
                self.model, np.arange(self.model.num_pdfs), self.device)
        return self._all_pdfs

    # -- transcript -----------------------------------------------------------

    def tokenize(self, text: str) -> tuple[list[Token], list[str]]:
        """Map raw transcript tokens to lexicon forms.

        Returns:
          (tokens to align, raw tokens skipped as unpronounceable).
        """
        config = self.model.lexicon_config
        if config is None:
            return self._tokenize_published(text)
        words = chars.split_text(text, self.letters).words
        if config["mode"] == "lexicon":
            prons = [self._lexicon_prons(word) for word in words]
        else:
            if config["mode"] == "chars":
                single = [chars.pronounce(word.form, config["inventory"]) for word in words]
            else:
                single = self.espeak.pronounce([word.form for word in words])
            prons = [None if pron is None else [pron] for pron in single]
        return [self._token(word, index, word_prons)
                for index, (word, word_prons) in enumerate(zip(words, prons))], []

    def _lexicon_prons(self, word: chars.TextWord) -> list[list[str]] | None:
        """Lexicon pronunciations of a word, espeaking an OOV word if possible."""
        if word.form not in self.lexicon and self.g2p is not None:
            pron = self.g2p.pronounce(word.form)
            if pron and all(p in self.model.phone_to_id for p in pron):
                self.lexicon[word.form] = [pron]
                log.info("OOV %r -> espeak %s", word.raw, " ".join(pron))
        return self.lexicon.get(word.form)

    def _token(self, word: chars.TextWord, index: int,
               prons: list[list[str]] | None) -> Token:
        """The token of a word; one without pronunciations is the OOV word."""
        if prons is None:
            config = self.model.lexicon_config
            return Token(word=config["unk_word"], original=word.raw,
                         prons=[[config["unk_phone"]]], index=index,
                         position=word.position)
        return Token(word=word.form, original=word.raw, prons=prons, index=index,
                     position=word.position)

    def _tokenize_published(self, text: str) -> tuple[list[Token], list[str]]:
        """Look words up in the lexicon under the published text rules; espeak
        the OOVs."""
        tokens: list[Token] = []
        skipped: list[str] = []
        known_phones = set(self.model.phone_to_id)
        for raw in text.split():
            core = raw.strip(".,!?;:\u2026\"'()")
            tag = self._tag_canon.get(core.lower())
            if tag is not None:
                tokens.append(Token(word=tag, original=raw,
                                    prons=self.lexicon[tag], index=len(tokens)))
                continue
            stem = cutoff_stem(raw)
            if stem is not None:            # "th-" -> cut-off form "th*"
                form = stem + "*"
                # vowel-less fragments ("th-", "s-"): use the sounds, overriding
                # espeak's letter-name spelling ("T IY EY CH"), whose minimum
                # duration cannot fit a short fragment and displaces neighbours
                frag = consonant_fragment_pron(stem)
                if frag and all(p in known_phones for p in frag):
                    self.lexicon[form] = [frag]
                elif form not in self.lexicon:
                    pron = self.g2p.pronounce(form)
                    if pron and all(p in known_phones for p in pron):
                        self.lexicon[form] = [pron]
                if form in self.lexicon:
                    tokens.append(Token(word=form, original=raw,
                                        prons=self.lexicon[form], index=len(tokens)))
                else:
                    skipped.append(raw)
                continue
            cands = word_candidates(raw)
            if not cands:
                continue
            form = next((c for c in cands if c in self.lexicon), None)
            if form is None:
                oov = preferred_oov_form(cands)
                pron = self.g2p.pronounce(oov) if oov else None
                if pron and all(p in known_phones for p in pron):
                    self.lexicon[oov] = [pron]
                    form = oov
                    log.info("OOV %r -> espeak %s", raw, " ".join(pron))
                else:
                    skipped.append(raw)
                    continue
            tokens.append(Token(word=form, original=raw,
                                prons=self.lexicon[form], index=len(tokens)))
        return tokens, skipped

    # -- main entry -------------------------------------------------------------

    def align(self, audio, text: str) -> AlignmentResult:
        feats = self.features_torch(audio)
        return self.align_features(feats, text)

    def align_batch(self, items: Iterable[tuple], *, group_seconds: float = 600.0,
                    load_workers: int = 8, decode_workers: int = 4,
                    ) -> Iterator[tuple[int, AlignmentResult | Exception]]:
        """Align many `(audio, text)` pairs for increased throughput.

        Audio paths are decoded and resampled in `load_workers` processes
        (0: in this thread) while WavLM runs on groups of about
        `group_seconds` of audio; each utterance is then aligned by
        `align_features` in one of `decode_workers` threads. Results are the
        same as `align` up to WavLM's float rounding across batch contents.

        Args:
          items: `(audio, text)` pairs; audio as for `align`. Consumed lazily.
          group_seconds: audio per WavLM call (the call still packs its
            windows into forward passes of `wavlm_batch_seconds`).
          load_workers: audio decoding processes.
          decode_workers: alignment threads.

        Yields:
          `(index, result)` in completion order, `index` being the pair's
          position in `items`; a failed utterance yields its exception as the
          result.
        """
        _ = self.wavlm, self.all_pdfs   # load before the threads share them
        loader = (ProcessPoolExecutor(
            load_workers, mp_context=multiprocessing.get_context("spawn"))
                  if load_workers > 0 else None)
        decoder = ThreadPoolExecutor(decode_workers)
        pending: dict[Future, int] = {}

        def finished(block: bool) -> Iterator[tuple[int, AlignmentResult | Exception]]:
            while pending and (block or len(pending) > MAX_PENDING_DECODES
                               or any(f.done() for f in pending)):
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    error = future.exception()
                    yield index, future.result() if error is None else error

        def submit(group: list[tuple[int, str, torch.Tensor]]):
            for (index, text, _), feats in zip(group, self._group_features(group)):
                if isinstance(feats, Exception):
                    pending[_failed(feats)] = index
                else:
                    pending[decoder.submit(self.align_features, feats, text)] = index

        try:
            group: list[tuple[int, str, torch.Tensor]] = []
            samples = 0
            for index, text, waveform in _load_ahead(items, loader):
                if isinstance(waveform, Exception):
                    yield index, waveform
                    continue
                group.append((index, text, waveform))
                samples += waveform.shape[1]
                if samples >= group_seconds * 16_000:
                    submit(group)
                    group, samples = [], 0
                    yield from finished(block=False)
            submit(group)
            yield from finished(block=True)
        finally:
            decoder.shutdown(cancel_futures=True)
            if loader is not None:
                loader.shutdown(cancel_futures=True)

    def _group_features(self, group: list[tuple]) -> list:
        """Features per utterance of a group, or the exception for one that fails."""
        waveforms = [waveform for _, _, waveform in group]
        if not waveforms:
            return []
        try:
            return self.features_batch(waveforms)
        except Exception:                            # noqa: BLE001
            results = []
            for waveform in waveforms:
                try:
                    results.extend(self.features_batch([waveform]))
                except Exception as error:           # noqa: BLE001
                    results.append(error)
            return results

    def align_features(self, feats, text: str,
                       junction_phones: list[str] | None = None,
                       junction_costs: dict[str, float] | None = None,
                       acoustic_scale: float | None = None) -> AlignmentResult:
        model = self.model
        tokens, skipped = self.tokenize(text)
        duration = len(feats) * model.frame_shift
        num_text_tokens = (len(text.split())
                           if model.lexicon_config is not None else None)
        if not tokens:
            return AlignmentResult([], [], skipped, duration, num_text_tokens)
        ac_scale = model.acoustic_scale if acoustic_scale is None else acoustic_scale

        graph = build_graph(tokens, model, junction_phones, junction_costs)
        computer = EmissionComputer(model, graph.unique_pdfs, self.device)

        feats_t = (feats if isinstance(feats, torch.Tensor)
                   else torch.from_numpy(np.ascontiguousarray(feats)))
        feats_t = feats_t.to(self.device, dtype=torch.float32)

        path = None
        if JitDecoder is not None:
            # emissions on GPU (if available), DP loop in compiled code
            E = _emission_costs(feats_t, computer, ac_scale).cpu().numpy()
            dec = JitDecoder(graph)
            for beam, retry in model.beam_ladder:
                path = dec.decode(E, beam)
                if path is None:
                    path = dec.decode(E, retry)
                if path is not None:
                    break
        elif self.device.startswith("cuda"):
            path = viterbi_gpu(graph, feats_t, computer, ac_scale)
        if path is None:
            feats_np = (feats.cpu().numpy()
                        if isinstance(feats, torch.Tensor) else feats)
            path = decode_with_ladder(graph, feats_np, computer,
                                      ac_scale, model.beam_ladder)
        if path is None:
            raise RuntimeError(
                f"alignment failed at all beams "
                f"({len(tokens)} tokens, {len(feats)} frames)")

        segs = align_path(graph, path, model.frame_shift)
        sound_tags = set(model.sound_tags.values())
        id2p = model.id_to_phone
        forced_ll, best_ll = frame_log_likelihoods(
            feats_t, self.all_pdfs, graph.pdf[path])

        words: list[Word] = []
        silences: list[Phone] = []
        spans: list[list[int]] = []
        for tok_idx, phone_id, start, end in segs:
            name = id2p[phone_id]
            if tok_idx < 0:
                silences.append(Phone(name, start, end))
                continue
            tok = tokens[tok_idx]
            f0 = round(start / model.frame_shift)
            f1 = round(end / model.frame_shift)
            if not words or words[-1]._tok_idx != tok_idx:  # type: ignore
                w = Word(word=tok.original, start=start, end=end,
                         type=_word_type(tok.word, name, sound_tags),
                         position=tok.position)
                w._tok_idx = tok_idx  # type: ignore
                words.append(w)
                spans.append([f0, f1])
            words[-1].phones.append(Phone(name, start, end))
            words[-1].end = end
            spans[-1][1] = f1
        for w, (f0, f1) in zip(words, spans):
            del w._tok_idx  # type: ignore
            w.confidence = word_confidence(forced_ll[f0:f1], best_ll[f0:f1])
        return AlignmentResult(words, silences, skipped, duration,
                               num_text_tokens)


def _espeak_for(config: dict) -> espeak.Espeak:
    """The espeak pronouncer of an `espeak` model; warns if this espeak
    library differs from the one the model was exported with."""
    if config["rules"] != espeak.RULES:
        raise ValueError(f"model espeak rules {config['rules']!r} differ from "
                         f"this nyra-align's {espeak.RULES!r}")
    version = espeak.espeak_version()
    if version != config["espeak_version"]:
        log.warning("espeak %s differs from the model's espeak %s; pronunciations "
                    "may differ from training", version, config["espeak_version"])
    return espeak.Espeak(config["language"], config["letters"], config["inventory"])


def _read_waveform(path: str) -> np.ndarray:
    """`load_audio` for a worker process, as an array (cheap to pickle)."""
    return load_audio(path).numpy()


def _failed(error: Exception) -> Future:
    future: Future = Future()
    future.set_exception(error)
    return future


def _load_ahead(items: Iterable[tuple], loader: ProcessPoolExecutor | None
                ) -> Iterator[tuple[int, str, "torch.Tensor | Exception"]]:
    """`(index, text, waveform)` in input order, paths decoded by `loader` up
    to `LOAD_AHEAD` items ahead; a failed load gives its exception."""
    queue: deque = deque()

    def resolve(index, text, audio):
        try:
            if isinstance(audio, Future):
                return index, text, torch.from_numpy(audio.result())
            return index, text, load_audio(audio)
        except Exception as error:                   # noqa: BLE001
            return index, text, error

    for index, (audio, text) in enumerate(items):
        if loader is not None and isinstance(audio, (str, os.PathLike)):
            audio = loader.submit(_read_waveform, os.fspath(audio))
        queue.append((index, text, audio))
        if len(queue) > LOAD_AHEAD:
            yield resolve(*queue.popleft())
    while queue:
        yield resolve(*queue.popleft())


def _word_type(word: str, phone: str, sound_tags: set[str]) -> str:
    if word in ("[UH]", "[UM]"):
        return "f"
    if word.startswith("[") and word.endswith("]") and phone in sound_tags:
        return "s"
    if word.endswith("*"):
        return "c"
    return "w"
