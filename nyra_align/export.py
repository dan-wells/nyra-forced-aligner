"""Export a trained Kaldi GMM-HMM aligner into the portable nyra-align format.

This is the ONLY place Kaldi binaries are used (gmm-copy / copy-tree /
copy-matrix, to dump binary files as text). The output directory is
self-contained:

    model.npz        gmm params, transition model, triphone->pdf table,
                     feature-projection matrices
    meta.json        topology, phone table, feature-chain + decoding config
    lexicon.txt      word -> canonical phones (training + eval-extended)
    phone_map.json   espeak IPA -> canonical phone mapping (G2P at inference)

`--model-src` names the training pipeline:

  * nyra: the training layout of the published models (`--model-dir` with
    `tri/`, `lang/`, `lda/`, optional `pca/` and `metadata.json`), exported
    exactly as published: lexicon with espeak G2P under the published text
    rules;
  * kaldi: a standard Kaldi LDA(+MLLT) model directory (e.g. from
    `steps/train_lda_mllt.sh`) with its lang dir and feature settings. With
    `--pron-src chars`, words are spelled by `nyra_align.chars`; with
    `--pron-src espeak`, they are pronounced by `nyra_align.espeak`; with
    `--pron-src lexicon`, they are looked up in the lang dir's lexicon after
    `nyra_align.chars` normalization, with espeak G2P for OOV words if
    `--phone-map` is given.

Usage:
    nyra-align-export --model-dir .../models/wavlm_extra_evalext \\
        --out /path/to/nyra-model-en [--kaldi-bin /path/to/kaldi/bin]
    nyra-align-export --model-src kaldi --model-dir exp/tri2 --lang-dir data/lang \\
        --feats-config data/train_wavlm/feats_config.json --pron-src chars \\
        --out nyra_model
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
from pathlib import Path

import numpy as np

from . import chars, espeak
from .kaldi_text import TransitionModel, parse_mdl, parse_tree
from .model import FORMAT_VERSION

DEFAULT_KALDI_BIN = "/home/ubuntu/miniconda3/envs/aligner/bin"

# Kaldi training `scale_opts` (steps/train_*.sh, steps/align_si.sh)
KALDI_ACOUSTIC_SCALE = 0.1
KALDI_TRANSITION_SCALE = 1.0
KALDI_SELF_LOOP_SCALE = 0.1

BEAM_LADDER = [[40, 160], [100, 400], [2000, 40000]]

DEFAULT_LETTERS = "abcdefghijklmnopqrstuvwxyz"

# espeak misreads these; hand-crafted pronunciations in training conventions
# (mirrors evaluation/extend_eval_lexicon.py).
MANUAL_PRONS = {
    "yknow": "Y AX N OW",
    "um-hum": "AH M HH AH M",
    "uh-huh": "AH HH AH",
    "th=": "TH", "ch=": "CH", "sh=": "SH", "wh=": "W",
}


def _run_text_dump(binary: str, args: list[str], kaldi_bin: str | None) -> str:
    """Run a Kaldi binary from `kaldi_bin` (or PATH if None), return stdout."""
    env = dict(os.environ)
    if kaldi_bin is not None:
        env["PATH"] = f"{kaldi_bin}:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = (f"{Path(kaldi_bin).parent}/lib:"
                                  f"{env.get('LD_LIBRARY_PATH', '')}")
    res = subprocess.run([binary, *args], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"{binary} failed:\n{res.stderr[:2000]}")
    return res.stdout


def _load_phones(lang_dir: Path) -> tuple[dict[str, int], list[str]]:
    phone_to_id: dict[str, int] = {}
    for line in (lang_dir / "phones.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            phone_to_id[parts[0]] = int(parts[1])
    real = [p for p in phone_to_id
            if not p.startswith("#") and p != "<eps>"]
    return phone_to_id, real


def _acoustic_arrays(mdl: Path, tree_path: Path, lang_dir: Path,
                     kaldi_bin: str | None
                     ) -> tuple[dict[str, np.ndarray], TransitionModel, dict[str, int], int]:
    """GMM, transition and triphone->pdf arrays of a Kaldi model.

    Returns:
      (arrays for model.npz, transition model, phone -> id, number of pdfs).
    """
    tm, gmms = parse_mdl(_run_text_dump(
        "gmm-copy", ["--binary=false", str(mdl), "-"], kaldi_bin))

    pdf_offsets = np.zeros(len(gmms) + 1, dtype=np.int64)
    for i, g in enumerate(gmms):
        pdf_offsets[i + 1] = pdf_offsets[i] + len(g.gconsts)

    # decision tree -> dense (l, c, r, pdf_class) table
    tree = parse_tree(_run_text_dump(
        "copy-tree", ["--binary=false", str(tree_path), "-"], kaldi_bin))
    if tree.context_width != 3 or tree.central_position != 1:
        raise ValueError("only triphone trees (N=3, P=1) supported")

    phone_to_id, real_phones = _load_phones(lang_dir)
    max_pid = max(phone_to_id[p] for p in real_phones)
    n_classes = max(len(e.states) for e in tm.topology)
    pdf_table = np.full((max_pid + 1, max_pid + 1, max_pid + 1, n_classes),
                        -1, dtype=np.int32)
    ctx_ids = [0] + [phone_to_id[p] for p in real_phones]
    for c_name in real_phones:
        c = phone_to_id[c_name]
        topo = tm.topo_entry(c)
        for l in ctx_ids:
            for r in ctx_ids:
                for s, (pdf_class, _trans) in enumerate(topo.states):
                    pdf = tree.map_pdf([l, c, r], pdf_class)
                    if pdf is not None:
                        pdf_table[l, c, r, s] = pdf

    arrays = dict(
        gconsts=np.concatenate([g.gconsts for g in gmms]).astype(np.float32),
        means_invvars=np.vstack([g.means_invvars for g in gmms]).astype(np.float32),
        inv_vars=np.vstack([g.inv_vars for g in gmms]).astype(np.float32),
        pdf_offsets=pdf_offsets, pdf_table=pdf_table,
        tuples=np.asarray(tm.tuples, dtype=np.int32),          # (n_tstates, 4)
        state2id=tm.state2id.astype(np.int64),
        log_probs=tm.log_probs.astype(np.float32),
    )
    return arrays, tm, phone_to_id, len(gmms)


def _topology_json(tm: TransitionModel) -> list[dict]:
    return [
        {"phones": e.phones,
         "states": [{"pdf_class": pc, "transitions": tr} for pc, tr in e.states]}
        for e in tm.topology
    ]


def _check_chain_dim(chain: list[dict], arrays: dict[str, np.ndarray]) -> None:
    dim = arrays["means_invvars"].shape[1]
    if chain[-1]["op"] == "linear":
        last_out = arrays[chain[-1]["W"]].shape[0]
        if last_out != dim:
            raise ValueError(f"chain output {last_out} != GMM dim {dim}")


def export_model(model_dir: Path, out_dir: Path, kaldi_bin: str | None,
                 phone_map_path: Path | None = None) -> Path:
    """Export a model in the nyra training layout (espeak lexicon)."""
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lang_dir = model_dir / "lang"
    tri_dir = model_dir / "tri"
    metadata = json.loads((model_dir / "metadata.json").read_text())

    arrays, tm, phone_to_id, num_pdfs = _acoustic_arrays(
        tri_dir / "final.mdl", tri_dir / "tree", lang_dir, kaldi_bin)

    # ---- feature transforms -----------------------------------------------
    chain: list[dict] = []

    pca_path = model_dir / "pca" / "pca.pkl"
    if pca_path.exists():
        with pca_path.open("rb") as f:
            pca = pickle.load(f)
        W = pca.components_.astype(np.float32)               # (k, 1024)
        arrays["pca_W"] = W
        arrays["pca_b"] = (-pca.mean_ @ W.T).astype(np.float32)
        chain.append({"op": "linear", "W": "pca_W", "b": "pca_b"})

    chain.append({"op": "cmvn"})

    with (model_dir / "lda" / "lda.pkl").open("rb") as f:
        lda = pickle.load(f)
    in_dim = lda.scalings_.shape[0]
    out_dim = lda.transform(np.zeros((1, in_dim))).shape[1]
    base_dim = int(arrays["pca_W"].shape[0]) if "pca_W" in arrays else in_dim
    if in_dim % base_dim:
        raise ValueError(f"LDA input dim {in_dim} not a multiple of {base_dim}")
    n_ctx = in_dim // base_dim
    if n_ctx % 2 == 0:
        raise ValueError(f"even splice width {n_ctx}")
    context = (n_ctx - 1) // 2
    if context:
        chain.append({"op": "splice", "context": context})
    lda_W = lda.scalings_[:, :out_dim].astype(np.float32).T   # (out, in)
    arrays["lda_W"] = lda_W
    # sklearn: svd solver centers on xbar_; eigen/lsqr solvers do not center.
    xbar = getattr(lda, "xbar_", None)
    if xbar is not None and getattr(lda, "solver", "svd") == "svd":
        arrays["lda_b"] = (-xbar @ lda_W.T).astype(np.float32)
    else:
        arrays["lda_b"] = np.zeros(out_dim, dtype=np.float32)
    chain.append({"op": "linear", "W": "lda_W", "b": "lda_b"})

    mllt_path = tri_dir / "mllt_total.npy"
    if mllt_path.exists():
        mllt = np.load(mllt_path).astype(np.float32)
        arrays["mllt_W"] = mllt
        arrays["mllt_b"] = np.zeros(mllt.shape[0], dtype=np.float32)
        chain.append({"op": "linear", "W": "mllt_W", "b": "mllt_b"})

    _check_chain_dim(chain, arrays)
    np.savez_compressed(out_dir / "model.npz", **arrays)

    # ---- lexicon + phone map ----------------------------------------------
    lex_lines = (lang_dir / "lexicon.txt").read_text().splitlines()
    (out_dir / "lexicon.txt").write_text("\n".join(lex_lines) + "\n")

    if phone_map_path is None:
        phone_map_path = Path(
            "/home/ubuntu/code/forced_alignment_training/phone_maps/english.json")
    phone_map = json.loads(Path(phone_map_path).read_text())
    phone_map["manual_prons"] = MANUAL_PRONS
    (out_dir / "phone_map.json").write_text(
        json.dumps(phone_map, indent=1, ensure_ascii=False))

    # ---- topology + meta ----------------------------------------------------
    meta = {
        "format_version": 1,
        "source_model": str(model_dir),
        "variant": metadata.get("variant"),
        "frame_shift": metadata.get("frame_shift_ms", 10) / 1000.0,
        "acoustic_scale": KALDI_ACOUSTIC_SCALE,
        "beam_ladder": BEAM_LADDER,
        "wavlm_model": "microsoft/wavlm-large",
        "wavlm_layer": 23,
        "sample_rate": 16000,
        "feature_chain": chain,
        "phones": {p: i for p, i in phone_to_id.items()},
        "silence_phone": "SIL",
        "topology": _topology_json(tm),
        "num_pdfs": num_pdfs,
        "espeak": {"language": "en-us", "with_stress": False},
        "sound_tags": {
            "[UH]": "FUH", "[UM]": "FUM", "[laughter]": "LAU",
            "[sniff]": "SNF", "[throatclearing]": "TCL", "[cough]": "COF",
            "[sigh]": "SGH", "[breath]": "BRE", "[lipsmack]": "LPS",
            "[yawn]": "YWN", "[noise]": "NSN", "[crying]": "CRY",
            "[fart]": "FRT", "[scream]": "SCR", "[sneeze]": "SNZ",
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"exported {num_pdfs} pdfs, {len(arrays['tuples'])} transition-states, "
          f"{len(lex_lines)} lexicon entries -> {out_dir}")
    return out_dir


def _read_kaldi_matrix(path: Path, kaldi_bin: str | None) -> np.ndarray:
    text = _run_text_dump("copy-matrix", ["--binary=false", str(path), "-"], kaldi_bin)
    rows = [line.replace("[", " ").replace("]", " ").split()
            for line in text.splitlines()]
    return np.asarray([row for row in rows if row], dtype=np.float64)


def _check_kaldi_model(model_dir: Path, lang_dir: Path, tm: TransitionModel,
                       phone_to_id: dict[str, int]) -> None:
    """Reject Kaldi models whose features or graph nyra cannot reproduce."""
    if list(model_dir.glob("trans.*")):
        raise ValueError(f"{model_dir} has fMLLR transforms (SAT); nyra cannot apply them")
    cmvn_opts = (model_dir / "cmvn_opts").read_text().split()
    if "--norm-vars=true" not in cmvn_opts:
        raise ValueError(f"nyra applies mean and variance CMVN; {model_dir}/cmvn_opts "
                         f"is {' '.join(cmvn_opts)!r}")
    if (lang_dir / "phones" / "word_boundary.txt").exists():
        raise ValueError(f"{lang_dir} has word-position-dependent phones")
    for entry in tm.topology:
        for state, (_pdf_class, transitions) in enumerate(entry.states):
            if sorted(dest for dest, _prob in transitions) != [state, state + 1]:
                raise ValueError(
                    f"phones {entry.phones}: state {state} is not linear "
                    f"(one self-loop and one forward transition)")


def _read_lexicon(lang_dir: Path) -> dict[str, list[list[str]]]:
    """Word -> pronunciations from the lang dir's `phones/align_lexicon.txt`.

    Its lines are `word word phones...` (the format of
    `lattice-align-words-lexicon`); the optional-silence entry `<eps>` is
    dropped.
    """
    lexicon: dict[str, list[list[str]]] = {}
    for line in (lang_dir / "phones" / "align_lexicon.txt").read_text().splitlines():
        word, _word, *phones = line.split()
        if word != "<eps>":
            lexicon.setdefault(word, []).append(phones)
    return lexicon


def _check_espeak_lexicon(lexicon: dict[str, list[list[str]]], config: dict) -> None:
    """Check that `nyra_align.espeak` with the model's settings reproduces the
    training lexicon, so inference pronounces every training word as trained."""
    pronouncer = espeak.Espeak(config["language"], config["letters"], config["inventory"])
    words = [word for word in lexicon if word != config["unk_word"]]
    prons = pronouncer.pronounce(words, njobs=min(os.cpu_count() or 1, 16))
    differ = [(word, lexicon[word], pron) for word, pron in zip(words, prons)
              if [pron] != lexicon[word]]
    if differ:
        examples = "; ".join(f"{word}: {prons} vs {pron}" for word, prons, pron in differ[:5])
        raise ValueError(f"espeak ({config['espeak_version']}, {config['language']}, "
                         f"{len(config['letters'])} letters) pronounces {len(differ)} of "
                         f"{len(words)} lexicon words differently from training, e.g. "
                         f"{examples}")


def _splice_context(model_dir: Path) -> int:
    opts = dict(re.findall(r"--(left|right)-context=(\d+)",
                           (model_dir / "splice_opts").read_text()))
    left, right = int(opts.get("left", 4)), int(opts.get("right", 4))
    if left != right:
        raise ValueError(f"asymmetric splice context {left}/{right}")
    return left


def export_kaldi(model_dir: Path, lang_dir: Path, feats_config: Path, out_dir: Path,
                 kaldi_bin: str | None, pron_src: str,
                 beam_ladder: list[list[int]] | None = None, phone_map: Path | None = None,
                 espeak_language: str = "en-us", espeak_with_stress: bool = False,
                 language: str = "en", letters: str = DEFAULT_LETTERS) -> Path:
    """Export a Kaldi LDA(+MLLT) model.

    Args:
      model_dir: `steps/train_lda_mllt.sh` output (`final.mdl`, `tree`,
        `final.mat`, `splice_opts`, `cmvn_opts`).
      lang_dir: the lang dir the model was trained with.
      feats_config: `feats_config.json` written with the training features.
      out_dir: output model directory.
      kaldi_bin: directory with the Kaldi binaries, or None to use PATH.
      pron_src: "chars" (non-silence phones are the character inventory),
        "espeak" (non-silence phones are the espeak phone inventory) or
        "lexicon" (the lang dir's lexicon).
      beam_ladder: (beam, retry beam) pairs, tried in order until one
        succeeds; None for the published models' beams.
      phone_map: espeak IPA -> model phone mapping, enabling G2P for OOV
        words (lexicon only).
      espeak_language: espeak voice for G2P or `pron_src` espeak.
      espeak_with_stress: whether the phone map expects stress marks.
      language: language code recorded in `meta.json`.
      letters: characters a word must be spelled with to be phonemized, and
        which are kept composed in lexicon forms (`pron_src` espeak, lexicon).
    """
    model_dir, lang_dir, out_dir = Path(model_dir), Path(lang_dir), Path(out_dir)
    if phone_map is not None and pron_src != "lexicon":
        raise ValueError("a phone map needs --pron-src lexicon")
    out_dir.mkdir(parents=True, exist_ok=True)
    feats = json.loads(Path(feats_config).read_text())

    arrays, tm, phone_to_id, num_pdfs = _acoustic_arrays(
        model_dir / "final.mdl", model_dir / "tree", lang_dir, kaldi_bin)
    _check_kaldi_model(model_dir, lang_dir, tm, phone_to_id)

    # Kaldi's feature pipeline: apply-cmvn --norm-vars=true | splice-feats |
    # transform-feats final.mat (an extra column is the offset)
    chain: list[dict] = [{"op": "cmvn"}]
    context = _splice_context(model_dir)
    if context:
        chain.append({"op": "splice", "context": context})
    transform = _read_kaldi_matrix(model_dir / "final.mat", kaldi_bin)
    in_dim = feats["dim"] * (2 * context + 1)
    if transform.shape[1] == in_dim + 1:
        transform, offset = transform[:, :-1], transform[:, -1]
    elif transform.shape[1] == in_dim:
        offset = np.zeros(transform.shape[0])
    else:
        raise ValueError(f"final.mat is {transform.shape}, expected input dim {in_dim}")
    arrays["lda_W"] = transform.astype(np.float32)
    arrays["lda_b"] = offset.astype(np.float32)
    chain.append({"op": "linear", "W": "lda_W", "b": "lda_b"})
    _check_chain_dim(chain, arrays)
    np.savez_compressed(out_dir / "model.npz", **arrays)

    lexicon = _read_lexicon(lang_dir)
    unk_word = (lang_dir / "oov.txt").read_text().strip()
    unk_prons = lexicon.get(unk_word, [])
    if len(unk_prons) != 1 or len(unk_prons[0]) != 1:
        raise ValueError(f"expected the OOV word {unk_word} to have one single-phone "
                         f"pronunciation, got {unk_prons}")
    lexicon_config = {"mode": pron_src, "normalizer": chars.NORMALIZER,
                      "unk_word": unk_word, "unk_phone": unk_prons[0][0]}
    if pron_src in ("chars", "espeak"):
        lexicon_config["inventory"] = (
            lang_dir / "phones" / "nonsilence.txt").read_text().split()
        summary = (f"{len(lexicon_config['inventory'])} "
                   f"{'characters' if pron_src == 'chars' else 'espeak phones'}")
    lexicon_config["letters"] = (lexicon_config["inventory"] if pron_src == "chars"
                                 else list(dict.fromkeys(letters)))
    if pron_src == "espeak":
        lexicon_config.update(rules=espeak.RULES, language=espeak_language,
                              espeak_version=espeak.espeak_version())
        _check_espeak_lexicon(lexicon, lexicon_config)
        summary += f" (espeak {lexicon_config['espeak_version']} {espeak_language})"
    elif pron_src == "lexicon":
        (out_dir / "lexicon.txt").write_text("".join(
            f"{word} {' '.join(pron)}\n"
            for word, prons in lexicon.items() for pron in prons))
        summary = f"{len(lexicon)} lexicon words"
    meta = {
        "format_version": FORMAT_VERSION,
        "source_model": str(model_dir.resolve()),
        "language": language,
        "frame_shift": feats["frame_shift"],
        "acoustic_scale": KALDI_ACOUSTIC_SCALE,
        "transition_scale": KALDI_TRANSITION_SCALE,
        "self_loop_scale": KALDI_SELF_LOOP_SCALE,
        "beam_ladder": beam_ladder if beam_ladder is not None else BEAM_LADDER,
        "wavlm_model": feats["wavlm_model"],
        "wavlm_layer": feats["wavlm_layer"],
        "wavlm_precision": feats["wavlm_precision"],
        "lead_pad_samples": feats["lead_pad_samples"],
        "sample_rate": 16000,
        "feature_chain": chain,
        "phones": phone_to_id,
        "silence_phone": (lang_dir / "phones" / "optional_silence.txt").read_text().strip(),
        "optional_silence": "once",
        "topology": _topology_json(tm),
        "num_pdfs": num_pdfs,
        "lexicon": lexicon_config,
    }
    if phone_map is not None:
        mapping = json.loads(Path(phone_map).read_text())
        if "ipa_to_canonical" not in mapping:
            raise ValueError(f"{phone_map} has no ipa_to_canonical mapping")
        (out_dir / "phone_map.json").write_text(
            json.dumps(mapping, indent=1, ensure_ascii=False))
        meta["espeak"] = {"language": espeak_language, "with_stress": espeak_with_stress}
        summary += ", espeak G2P"
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"exported {num_pdfs} pdfs, {len(arrays['tuples'])} transition-states, "
          f"{summary} -> {out_dir}")
    return out_dir


def _beam_pair(value: str) -> list[int]:
    """Parse a `beam,retry` pair of `--beam-ladder`."""
    try:
        beam, retry = (int(part) for part in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected BEAM,RETRY integers, got {value!r}")
    return [beam, retry]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=type('', (
            argparse.ArgumentDefaultsHelpFormatter,
            argparse.RawDescriptionHelpFormatter,
        ), {}))
    ap.add_argument("--model-src", choices=["nyra", "kaldi"], default="nyra",
                    help="training pipeline of the model")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kaldi-bin", default=None,
                    help=f"Kaldi binaries directory (default: PATH; nyra default: "
                    f"{DEFAULT_KALDI_BIN})")
    ap.add_argument("--phone-map", default=None,
                    help="espeak IPA -> model phone mapping; enables G2P for lexicon models")
    ap.add_argument("--lang-dir", default=None, help="Kaldi lang dir")
    ap.add_argument("--feats-config", default=None,
                    help="feats_config.json of the training features")
    ap.add_argument("--pron-src", choices=["lexicon", "chars", "espeak"], default=None,
                    help="whether to get pronunciations from a lexicon file, by "
                    "splitting words into characters or from espeak")
    ap.add_argument("--beam-ladder", type=_beam_pair, nargs="+", default=None,
                    metavar="BEAM,RETRY",
                    help="decoding beam/retry-beam pairs, tried in order until one succeeds")
    ap.add_argument("--espeak-language", default=None,
                    help="espeak voice for G2P or --pron-src espeak (default en-us)")
    ap.add_argument("--espeak-with-stress", choices=["true", "false"], default=None,
                    help="whether the phone map expects stress marks (default false)")
    ap.add_argument("--letters", default=None,
                    help=f"expected letters of words pronounced by --pron-src espeak, kept "
                    f"composed in lexicon forms (default {DEFAULT_LETTERS})")
    ap.add_argument("--language", default=None,
                    help="model language code for meta.json (default en)")
    args = ap.parse_args()

    if args.model_src == "kaldi":
        if not args.lang_dir or not args.feats_config or not args.pron_src:
            ap.error("--model-src kaldi needs --lang-dir, --feats-config and --pron-src")
        if args.espeak_with_stress and not args.phone_map:
            ap.error("--espeak-with-stress needs --phone-map")
        if args.espeak_language and not (args.phone_map or args.pron_src == "espeak"):
            ap.error("--espeak-language needs --phone-map or --pron-src espeak")
        if args.letters and args.pron_src == "chars":
            ap.error("a chars model's letters are its inventory; --letters needs "
                     "--pron-src espeak or lexicon")
        export_kaldi(Path(args.model_dir), Path(args.lang_dir), Path(args.feats_config),
                     Path(args.out), args.kaldi_bin, args.pron_src, args.beam_ladder,
                     Path(args.phone_map) if args.phone_map else None,
                     args.espeak_language or "en-us", args.espeak_with_stress == "true",
                     args.language or "en", args.letters or DEFAULT_LETTERS)
    else:
        kaldi_only = [f"--{name.replace('_', '-')}" for name in
                      ("lang_dir", "feats_config", "pron_src", "beam_ladder", "espeak_language",
                       "espeak_with_stress", "language", "letters")
                      if getattr(args, name) is not None]
        if kaldi_only:
            ap.error(f"options for --model-src kaldi only: {' '.join(kaldi_only)}")
        export_model(Path(args.model_dir), Path(args.out),
                     args.kaldi_bin or DEFAULT_KALDI_BIN,
                     Path(args.phone_map) if args.phone_map else None)

if __name__ == "__main__":
    main()
