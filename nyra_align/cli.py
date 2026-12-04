"""Command-line interface.

Single file (published English model by default; --pro = noise-robust):
    nyra-align audio.wav --text "so i uhm [laughter] went there" --out out.TextGrid

Corpus mode (paired audio + .txt/.lab transcripts, MFA-style layout):
    nyra-align corpus_dir/ --pro --out-dir aligned/ --format json

Manifest mode (JSONL rows of `id`, `audio_path`, `text` -> JSONL word timings
in completion order; rerunning skips ids already in --out):
    nyra-align --manifest rows.jsonl --out words.jsonl --model my_model --positional --gpus 0,1
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
PROGRESS_SECONDS = 30.0


def _write(result, out_path: Path, fmt: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        result.to_json(out_path)
    else:
        result.to_textgrid(out_path)


def _shard(spec: str) -> tuple[int, int]:
    """Parse `--shard I/N` (0 <= I < N)."""
    try:
        index, count = (int(part) for part in spec.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected I/N, got {spec!r}") from None
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"need 0 <= I < N, got {spec!r}")
    return index, count


def _prefix_map(spec: str) -> tuple[str, str]:
    """Parse `--path-prefix-map OLD=NEW`."""
    old, sep, new = spec.partition("=")
    if not sep or not old:
        raise argparse.ArgumentTypeError(f"expected OLD=NEW, got {spec!r}")
    return old, new


def _gpus(spec: str) -> list[str]:
    return [gpu.strip() for gpu in spec.split(",") if gpu.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=type('', (
            argparse.ArgumentDefaultsHelpFormatter,
            argparse.RawDescriptionHelpFormatter,
        ), {}))
    ap.add_argument("input", nargs="?", help="audio file or corpus directory")
    ap.add_argument("--model", default=None,
                    help="model dir or Hub id (default: published model for --language)")
    ap.add_argument("--language", default="en", help="alignment language (only 'en' so far)")
    ap.add_argument("--pro", action="store_true", help="use the noise-robust model")
    ap.add_argument("--text", default=None, help="transcript string")
    ap.add_argument("--text-file", default=None, help="transcript file")
    ap.add_argument("--out", default=None,
                    help="output file (single and manifest modes; '-' = stdout in manifest mode)")
    ap.add_argument("--out-dir", default=None, help="output dir (corpus mode)")
    ap.add_argument("--format", choices=["json", "textgrid"], default=None)
    ap.add_argument("--device", default=None, help="cpu / cuda (auto)")

    manifest = ap.add_argument_group("manifest mode")
    manifest.add_argument("--manifest", default=None,
                          help="JSONL input with `id`, `audio_path` and `text` per row ('-' = stdin)")
    manifest.add_argument("--positional", action="store_true",
                          help="one `words` and `confidence` entry per `text.split()` token, "
                               "null for punctuation-only tokens (chars and lexicon models)")
    manifest.add_argument("--path-prefix-map", type=_prefix_map, action="append", default=[],
                          metavar="OLD=NEW",
                          help="rewrite audio paths starting with OLD (repeatable; first match wins)")
    manifest.add_argument("--shard", type=_shard, default=(0, 1), metavar="I/N",
                          help="align only rows I, I+N, I+2N, ... of the manifest")
    manifest.add_argument("--gpus", type=_gpus, default=None, metavar="0,1,...",
                          help="run one aligner process per listed GPU, splitting the rows")
    manifest.add_argument("--group-seconds", type=float, default=600.0,
                          help="audio per WavLM call")
    manifest.add_argument("--load-workers", type=int, default=8,
                          help="audio decoding processes")
    manifest.add_argument("--decode-workers", type=int, default=4,
                          help="alignment threads")

    args = ap.parse_args()

    if args.manifest is not None:
        if args.input is not None or args.out is None:
            ap.error("manifest mode takes --manifest and --out, no input")
        if args.gpus is not None:
            if args.manifest == "-" or args.out == "-":
                ap.error("--gpus needs --manifest and --out to be files")
            _check_model(args)
            sys.exit(_align_manifest_gpus(args))
        _align_manifest(args, _check_model(args, args.device))
        return
    if args.input is None:
        ap.error("an input audio file or corpus directory is required")

    from .aligner import Aligner

    aligner = Aligner(args.model, language=args.language, pro=args.pro,
                      device=args.device)
    inp = Path(args.input)

    if inp.is_dir():
        out_dir = Path(args.out_dir or (inp.parent / (inp.name + "_aligned")))
        fmt = args.format or "textgrid"
        ext = ".json" if fmt == "json" else ".TextGrid"
        pairs = []
        for audio in sorted(inp.rglob("*")):
            if audio.suffix.lower() not in AUDIO_EXTS:
                continue
            for text_ext in (".txt", ".lab"):
                tf = audio.with_suffix(text_ext)
                if tf.exists():
                    pairs.append((audio, tf))
                    break
        if not pairs:
            sys.exit(f"no audio+transcript pairs found under {inp}")
        n_fail = 0
        t0 = time.time()
        for audio, tf in pairs:
            rel = audio.relative_to(inp).with_suffix(ext)
            try:
                result = aligner.align(str(audio), tf.read_text().strip())
                _write(result, out_dir / rel, fmt)
            except Exception as exc:  # noqa: BLE001
                n_fail += 1
                print(f"[fail] {audio.name}: {exc}", file=sys.stderr)
        dt = time.time() - t0
        print(f"aligned {len(pairs) - n_fail}/{len(pairs)} files "
              f"in {dt:.1f}s -> {out_dir}")
        return

    if args.text is None and args.text_file is None:
        sys.exit("--text or --text-file required for single-file mode")
    text = args.text if args.text is not None else \
        Path(args.text_file).read_text().strip()

    result = aligner.align(str(inp), text)
    if args.out:
        fmt = args.format or (
            "json" if args.out.lower().endswith(".json") else "textgrid")
        _write(result, Path(args.out), fmt)
        print(f"wrote {args.out} ({len(result.words)} words, "
              f"{len(result.skipped)} skipped)")
    else:
        print(result.to_json())


# -- manifest mode --------------------------------------------------------------

def _check_model(args, device: str = "cpu"):
    """The aligner for `args`, exiting if it cannot give the requested output.

    Args:
      args: parsed command line.
      device: device for the aligner (WavLM loads on first use).

    Returns:
      The `Aligner`.
    """
    from .aligner import Aligner

    aligner = Aligner(args.model, language=args.language, pro=args.pro, device=device)
    if args.positional and aligner.model.lexicon_config is None:
        sys.exit("--positional needs a chars or lexicon model; the published "
                 "models do not keep transcript token positions")
    return aligner


def _done_ids(path: str) -> set:
    """Ids already written to the output `path`, cutting off a partial last line."""
    done: set = set()
    if path == "-" or not os.path.exists(path):
        return done
    complete = 0
    with open(path, "rb+") as out:
        for line in out:
            if not line.endswith(b"\n"):
                break
            if line.strip():
                done.add(json.loads(line)["id"])
            complete += len(line)
        out.truncate(complete)
    return done


def _manifest_rows(args, done: set):
    """Rows of this shard not yet in the output, as `(line, row)`."""
    shard_index, shard_count = args.shard
    source = sys.stdin if args.manifest == "-" else open(args.manifest, encoding="utf-8")
    with source:
        for number, line in enumerate(source):
            if number % shard_count != shard_index or not line.strip():
                continue
            row = json.loads(line)
            missing = {"id", "audio_path", "text"} - set(row)
            if missing:
                sys.exit(f"{args.manifest} line {number + 1}: missing {sorted(missing)}")
            if row["id"] not in done:
                yield line, row


def _map_path(path: str, prefix_map: list[tuple[str, str]]) -> str:
    for old, new in prefix_map:
        if path.startswith(old):
            return new + path[len(old):]
    return path


def _result_row(utt_id, result, positional: bool) -> dict:
    """The output row of one utterance; `result` may be its exception."""
    if isinstance(result, Exception):
        row = {"id": utt_id, "words": None}
        if positional:
            row["confidence"] = None
        row["error"] = f"{type(result).__name__}: {result}"
        return row
    if positional:
        return {"id": utt_id, **result.positional()}
    return {"id": utt_id, "words": [
        {"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3),
         "confidence": None if w.confidence is None else round(w.confidence, 3)}
        for w in result.words]}


class _Progress:
    """Periodic progress lines on stderr."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.start = self.last = time.time()
        self.count = self.failed = 0

    def add(self, failed: bool) -> None:
        self.count += 1
        self.failed += failed
        now = time.time()
        if self.enabled and now - self.last >= PROGRESS_SECONDS:
            self.last = now
            self.report("")

    def report(self, prefix: str) -> None:
        elapsed = max(time.time() - self.start, 1e-9)
        print(f"{prefix}{self.count} utterances ({self.failed} failed) in "
              f"{elapsed:.0f} s, {self.count / elapsed:.1f} utt/s",
              file=sys.stderr, flush=True)


def _align_manifest(args, aligner) -> None:
    """Align the manifest rows in this process."""
    done = _done_ids(args.out)
    ids: dict[int, object] = {}

    def items():
        for index, (_, row) in enumerate(_manifest_rows(args, done)):
            ids[index] = row["id"]
            yield _map_path(row["audio_path"], args.path_prefix_map), row["text"]

    to_file = args.out != "-"
    progress = _Progress(enabled=to_file)
    out = open(args.out, "a", encoding="utf-8") if to_file else sys.stdout
    try:
        for index, result in aligner.align_batch(
                items(), group_seconds=args.group_seconds,
                load_workers=args.load_workers, decode_workers=args.decode_workers):
            row = _result_row(ids.pop(index), result, args.positional)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            progress.add("error" in row)
    finally:
        if to_file:
            out.close()
    if to_file:
        progress.report(f"skipped {len(done)} done; aligned ")


def _align_manifest_gpus(args) -> int:
    """Align the manifest rows in one child process per GPU.

    The parent splits this shard's remaining rows round-robin over the
    children through their stdin, and writes their stdout lines to --out.

    Returns:
      Exit status: 0, or 1 if any child failed.
    """
    done = _done_ids(args.out)
    if next(_manifest_rows(args, done), None) is None:
        print(f"skipped {len(done)} done; nothing left to align", file=sys.stderr)
        return 0
    command = [sys.executable, "-m", "nyra_align.cli", "--manifest", "-", "--out", "-",
               "--device", "cuda", "--language", args.language,
               "--group-seconds", str(args.group_seconds),
               "--load-workers", str(args.load_workers),
               "--decode-workers", str(args.decode_workers)]
    if args.model is not None:
        command += ["--model", str(args.model)]
    if args.pro:
        command.append("--pro")
    if args.positional:
        command.append("--positional")
    for old, new in args.path_prefix_map:
        command += ["--path-prefix-map", f"{old}={new}"]

    lines: queue.Queue = queue.Queue()
    children = [subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                                 text=True, encoding="utf-8")
                for gpu in args.gpus]

    feed_errors: list[str] = []

    def feed(rank: int, child: subprocess.Popen) -> None:
        try:
            for number, (line, _) in enumerate(_manifest_rows(args, done)):
                if number % len(children) == rank:
                    child.stdin.write(line if line.endswith("\n") else line + "\n")
        except (BrokenPipeError, OSError):          # child died; its exit status reports it
            pass
        except SystemExit as error:                 # bad manifest row
            feed_errors.append(str(error))
        finally:
            try:
                child.stdin.close()
            except OSError:
                pass

    def collect(child: subprocess.Popen) -> None:
        for line in child.stdout:
            lines.put(line)
        lines.put(None)

    threads = [threading.Thread(target=target, args=target_args, daemon=True)
               for rank, child in enumerate(children)
               for target, target_args in ((feed, (rank, child)), (collect, (child,)))]
    for thread in threads:
        thread.start()
    progress = _Progress(enabled=True)
    running = len(children)
    with open(args.out, "a", encoding="utf-8") as out:
        while running:
            line = lines.get()
            if line is None:
                running -= 1
                continue
            out.write(line)
            out.flush()
            progress.add('"error":' in line)
    failed = [gpu for gpu, child in zip(args.gpus, children) if child.wait() != 0]
    progress.report(f"skipped {len(done)} done; aligned ")
    for error in sorted(set(feed_errors)):
        print(error, file=sys.stderr)
    if failed:
        print(f"aligner processes failed on GPUs {','.join(failed)}; rerun to resume",
              file=sys.stderr)
    return 1 if failed or feed_errors else 0


if __name__ == "__main__":
    main()
