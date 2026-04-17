#!/usr/bin/env python3
"""
audio_to_transcription_1_tower.py
----------------------------------
Self-contained script: transcribe a directory of ATC tower audio files (.mp3)
and produce a single SRT file with absolute UTC timestamps.

Place this file and huggingface_token.json in the same directory.
Whisper model cache is stored under ./models/ next to this script.

Usage:
    python audio_to_transcription_1_tower.py <audio_dir> <output_srt>

    e.g.
    python audio_to_transcription_1_tower.py /data/koak_norcal_app /results/transcript_tower.srt

Optional:
    --num-workers N         Force number of parallel model instances (default: auto)
    --min-free-vram-gb X    Minimum free VRAM headroom in GB (default: 4.0)
    --quiet                 Suppress progress output
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import json
import os
import signal
import sys
import concurrent.futures
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from queue import Queue
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# ── Script-local paths (all relative to this file) ───────────────────────────
SCRIPT_DIR    = Path(__file__).resolve().parent
MODELS_DIR    = Path("/Data/mathurin.petit/models")
WSP_MODELS_DIR = MODELS_DIR / "whisper"
HF_MODELS_DIR  = MODELS_DIR / "huggingface"
TOKEN_FILE     = SCRIPT_DIR / "huggingface_token.json"

# ── Environment variables (set before any HF / CTranslate2 imports) ───────────
os.environ.setdefault("HF_HOME",                    str(HF_MODELS_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE",      str(HF_MODELS_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS",    "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("XDG_CACHE_HOME",             str(WSP_MODELS_DIR))

# ── Third-party imports ───────────────────────────────────────────────────────
import numpy as np
import librosa
import torch
from faster_whisper import WhisperModel
from mutagen.id3 import ID3

# ── Model / transcription constants ──────────────────────────────────────────
WHISPER_MODEL      = "large-v3"
SOURCE_LANGUAGE    = "en"
INITIAL_PROMPT     = "ATC communication, pilot, tower, clear, runway, heading, altitude"
TARGET_SAMPLE_RATE = 16_000

ATC_VAD_PARAMS: Dict[str, Any] = {
    "threshold":              0.3,
    "min_speech_duration_ms": 50,
    "max_speech_duration_s":  30,
    "min_silence_duration_ms": 300,
    "speech_pad_ms":          800,
}


# ── Utils (from transcript0_utils) ────────────────────────────────────────────

def _load_hf_token() -> str:
    """Load HuggingFace token from JSON file next to this script."""
    if not TOKEN_FILE.exists():
        raise FileNotFoundError(
            f"HuggingFace token file not found: {TOKEN_FILE}\n"
            f"Place huggingface_token.json in the same directory as this script."
        )
    with open(TOKEN_FILE, "r") as fh:
        return json.load(fh)["token"]


def find_files_with_extension(directory: Path, extension: str) -> List[Path]:
    """Find all files with a given extension directly under directory (non-recursive)."""
    return sorted(directory.glob(f"*{extension}"))


def find_all_audio_files(directory: Path) -> List[Path]:
    """
    Return all .mp3 files directly under directory, sorted by their filename
    timestamp (format: *_YYYYMMDD_HHMMSS.mp3).
    Files that do not match the naming convention are appended at the end.
    """
    files = find_files_with_extension(directory, ".mp3")
    if not files:
        raise FileNotFoundError(f"No .mp3 files found in {directory}")

    def _sort_key(p: Path) -> datetime:
        try:
            return datetime.strptime(p.stem[-15:], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            return datetime.max.replace(tzinfo=timezone.utc)

    return sorted(files, key=_sort_key)


# ── Metadata ──────────────────────────────────────────────────────────────────

def read_recording_timestamps(
    mp3_filepath: Path,
    verbose: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Read recording start and end timestamps from an MP3's ID3 metadata.
    Falls back to parsing the filename when no ID3 tags are found.
    Returns (start_time_str, end_time_str).
    """
    try:
        try:
            tags = ID3(str(mp3_filepath))
        except Exception:
            print(f"METADATA - No ID3 tags in {mp3_filepath.name}, using filename.")
            ts = mp3_filepath.stem[-15:]
            start_dt = datetime.strptime(ts, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
            return str(start_dt), None

        start_time = end_time = None
        for frame in tags.getall("TXXX"):
            if frame.desc == "Recording Start Time":
                start_time = str(frame.text[0])
            elif frame.desc == "Recording End Time":
                end_time = str(frame.text[0])
            if start_time and end_time:
                break

        if verbose:
            print(f"METADATA - {mp3_filepath.name}: start={start_time or 'N/A'}, end={end_time or 'N/A'}")
        return start_time, end_time

    except Exception as exc:
        print(f"[WARN] Could not read metadata from {mp3_filepath.name}: {exc}")
        return None, None


def _parse_recording_start(ts: Optional[str]) -> datetime:
    """Parse a recording-start string to an aware UTC datetime (for sorting)."""
    if not ts:
        return datetime.min.replace(tzinfo=timezone.utc)
    normalized = ts.strip().replace("Z", "+00:00").replace(" UTC", "")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def load_checkpoint(checkpoint_path: Path) -> List[Dict]:
    """Load previously completed transcription records from a JSON checkpoint."""
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            print(f"[RESUME] Loaded {len(data)} completed record(s) from {checkpoint_path.name}")
            return data
        except Exception as exc:
            print(f"[WARN] Could not load checkpoint ({exc}) — starting fresh.")
    return []


def save_checkpoint(checkpoint_path: Path, records: List[Dict]) -> None:
    """Atomically write completed records to a JSON checkpoint file."""
    tmp = checkpoint_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)
    tmp.replace(checkpoint_path)


# ── WhisperTranscriber (from transcript5_audio_transcriptor) ──────────────────

class WhisperTranscriber:
    """Wraps faster-whisper with ATC-tuned VAD and transcription parameters."""

    def __init__(
        self,
        model_size: str = WHISPER_MODEL,
        force_cpu: bool = False,
        device_index: int = 0,
        hf_token: Optional[str] = None,
    ) -> None:
        self.vad_params = dict(ATC_VAD_PARAMS)
        gpu_info = self._check_gpu_availability(force_cpu)
        self.device_str  = gpu_info["device"]
        self.compute_type = gpu_info["compute_type"]
        self.model_size_or_path = self._resolve_model(model_size)

        WSP_MODELS_DIR.mkdir(parents=True, exist_ok=True)

        self.model = WhisperModel(
            self.model_size_or_path,
            device=self.device_str,
            device_index=device_index,
            compute_type=self.compute_type,
            cpu_threads=4,
            num_workers=2,
            download_root=str(WSP_MODELS_DIR),
            use_auth_token=hf_token or _load_hf_token(),
        )

    @staticmethod
    def _check_gpu_availability(force_cpu: bool) -> Dict[str, str]:
        if force_cpu or not torch.cuda.is_available():
            return {"device": "cpu", "compute_type": "int8_float32"}
        return {"device": "cuda", "compute_type": "float16"}

    @staticmethod
    def _resolve_model(model_type: str) -> str:
        normalized = model_type.lower()
        if normalized in {"small", "medium", "large-v2", "large-v3"}:
            return normalized
        if normalized == "large":
            return "large-v3"
        return "large-v3"

    def transcribe(
        self,
        audio_input: Union[np.ndarray, str, Path],
        sr: Optional[int] = None,
        language: str = SOURCE_LANGUAGE,
        apply_vad: bool = True,
    ) -> Dict[str, Any]:
        """Run faster-whisper with ATC-tuned parameters."""
        if isinstance(audio_input, (str, Path)):
            prepared: Any = str(Path(audio_input))
        elif isinstance(audio_input, np.ndarray):
            audio = audio_input.astype(np.float32)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=0).astype(np.float32)
            if sr and sr != TARGET_SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SAMPLE_RATE).astype(np.float32)
            prepared = audio
        else:
            raise TypeError("audio_input must be a numpy array or a file path")

        segments_iter, info = self.model.transcribe(
            prepared,
            language=language,
            initial_prompt=INITIAL_PROMPT,
            beam_size=5,
            best_of=5,
            temperature=[0.0, 0.2, 0.4, 0.6],
            no_speech_threshold=float(self.vad_params.get("threshold", 0.3)),
            compression_ratio_threshold=2.4,
            log_prob_threshold=-0.7,
            word_timestamps=True,
            vad_filter=apply_vad,
            vad_parameters=self.vad_params if apply_vad else None,
        )

        segments = []
        for seg in segments_iter:
            words = []
            if getattr(seg, "words", None):
                words = [
                    {"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}
                    for w in seg.words
                ]
            segments.append({
                "start": seg.start,
                "end":   seg.end,
                "text":  seg.text.strip(),
                "words": words,
            })

        return {
            "segments": segments,
            "metadata": {
                "language":            getattr(info, "language", language),
                "language_probability": getattr(info, "language_probability", None),
                "duration":            getattr(info, "duration", None),
                "model":               self.model_size_or_path,
                "device":              self.device_str,
            },
        }

    def transcribe_file(
        self,
        path: Union[str, Path],
        language: str = SOURCE_LANGUAGE,
        apply_vad: bool = True,
    ) -> Dict[str, Any]:
        return self.transcribe(Path(path), language=language, apply_vad=apply_vad)


# ── GPU helpers ────────────────────────────────────────────────────────────────

def _count_available_gpus() -> int:
    try:
        return torch.cuda.device_count()
    except Exception:
        return 0


def _free_vram_gb() -> float:
    """Return free VRAM in GB on cuda:0, or 0.0 if CUDA is unavailable."""
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            free, _ = torch.cuda.mem_get_info(0)
            return free / 1024 ** 3
    except Exception:
        pass
    return 0.0


def _build_model_pool(
    n_gpus: int,
    model_size: str,
    hf_token: str,
    min_free_vram_gb: float,
    max_workers: Optional[int],
    verbose: bool,
) -> "Queue[WhisperTranscriber]":
    """
    Load WhisperTranscriber instances into a thread-safe queue.

    Strategy:
    - CPU             → 1 model, sequential.
    - 1 GPU, auto     → VRAM-adaptive: keep loading until free VRAM < min_free_vram_gb.
    - 1 GPU, N given  → load exactly N models.
    - Multi-GPU       → one model per GPU (round-robin), threaded.
    """
    pool: Queue = Queue()
    force_cpu = n_gpus == 0

    if force_cpu:
        if verbose:
            print("[AUTO] CPU mode — 1 model (sequential).")
        pool.put(WhisperTranscriber(model_size=model_size, force_cpu=True, hf_token=hf_token))
        return pool

    if n_gpus == 1:
        idx = 0
        while True:
            if max_workers is not None and idx >= max_workers:
                break
            free_before = _free_vram_gb()
            if idx > 0 and free_before < min_free_vram_gb:
                if verbose:
                    print(f"[AUTO] Free VRAM {free_before:.2f} GB < {min_free_vram_gb} GB "
                          f"→ stopping at {idx} model(s).")
                break
            if verbose:
                print(f"[AUTO] Loading model #{idx + 1} (free VRAM before: {free_before:.2f} GB)")
            try:
                model = WhisperTranscriber(
                    model_size=model_size, force_cpu=False, device_index=0, hf_token=hf_token
                )
            except Exception as exc:
                print(f"[AUTO] Could not load model #{idx + 1}: {exc} — stopping.")
                break
            pool.put(model)
            idx += 1
            free_after = _free_vram_gb()
            if verbose:
                print(f"[AUTO] Free VRAM after load: {free_after:.2f} GB")
            if free_after < min_free_vram_gb:
                if verbose:
                    print(f"[AUTO] Headroom {free_after:.2f} GB < {min_free_vram_gb} GB "
                          f"→ {idx} worker(s) selected.")
                break
        return pool

    # Multi-GPU: one model per GPU, round-robin
    n_workers = max_workers if max_workers is not None else n_gpus
    if verbose:
        print(f"[AUTO] Multi-GPU: {n_workers} model(s) across {n_gpus} GPU(s).")
    for i in range(n_workers):
        device_index = i % n_gpus
        if verbose:
            print(f"[AUTO] Loading model #{i + 1} on GPU {device_index}")
        pool.put(WhisperTranscriber(
            model_size=model_size, force_cpu=False, device_index=device_index, hf_token=hf_token
        ))
    return pool


# ── Core pipeline (from transcript6_srt_generator_parallel) ───────────────────

def _transcribe_one(
    path: Path,
    model_pool: "Queue[WhisperTranscriber]",
    verbose: bool,
) -> Dict:
    """
    Borrow a model from the pool, transcribe a single file, return result dict,
    and release the model back to the pool — even on error.
    """
    model = model_pool.get()
    try:
        recording_start, _ = read_recording_timestamps(path, verbose=verbose)
        result = model.transcribe_file(path)
        if verbose:
            print(f"[DONE] {path.name} — {len(result['segments'])} segments")
        return {
            "path":            str(path),
            "recording_start": recording_start,
            "segments":        result["segments"],
        }
    except Exception as exc:
        print(f"[ERROR] {path.name}: {exc}")
        raise
    finally:
        model_pool.put(model)


def transcribe_all(
    path_list: List[Path],
    model_size: str = WHISPER_MODEL,
    num_workers: Optional[int] = None,
    min_free_vram_gb: float = 4.0,
    verbose: bool = True,
    done_records: Optional[List[Dict]] = None,
    on_record_done: Optional[Callable[[List[Dict]], None]] = None,
) -> List[Dict]:
    """
    Transcribe all audio files and return results sorted chronologically.

    Args:
        done_records:    Already-completed records (from checkpoint) to skip and merge.
        on_record_done:  Callback called after each file completes, with the full sorted
                         record list so far (used for progressive SRT writing).

    Returns:
        List of dicts: {path, recording_start, segments}, sorted by recording_start.
    """
    hf_token = _load_hf_token()
    n_gpus   = _count_available_gpus()

    # Skip already-done files
    done_paths = {r["path"] for r in (done_records or [])}
    remaining  = [p for p in path_list if str(p) not in done_paths]
    if done_records and verbose:
        print(f"[RESUME] Skipping {len(done_paths)} already-transcribed file(s).")

    if verbose:
        print(f"[INFO] {len(remaining)} file(s) to transcribe. GPU(s) detected: {n_gpus}")

    records: List[Dict] = list(done_records or [])

    if not remaining:
        records.sort(key=lambda r: _parse_recording_start(r.get("recording_start")))
        return records

    model_pool = _build_model_pool(
        n_gpus=n_gpus,
        model_size=model_size,
        hf_token=hf_token,
        min_free_vram_gb=min_free_vram_gb,
        max_workers=num_workers,
        verbose=verbose,
    )
    n_loaded = model_pool.qsize()

    lock = threading.Lock()

    def _handle_result(record: Dict) -> None:
        with lock:
            records.append(record)
            records.sort(key=lambda r: _parse_recording_start(r.get("recording_start")))
            if on_record_done:
                on_record_done(list(records))

    if n_loaded == 1:
        # Sequential — no thread overhead
        if verbose:
            print(f"[INFO] 1 worker — running sequentially.")
        for i, path in enumerate(remaining, 1):
            try:
                _handle_result(_transcribe_one(path, model_pool, verbose))
            except Exception:
                pass
            if verbose:
                print(f"[PROGRESS] {i}/{len(remaining)}")
    else:
        if verbose:
            print(f"[INFO] {n_loaded} parallel thread(s).")
        _shutdown_event = threading.Event()

        def _sigint_handler(_sig, _frame):
            print("\n[INTERRUPT] Ctrl+C caught — stopping after current files finish...")
            _shutdown_event.set()

        old_handler = signal.signal(signal.SIGINT, _sigint_handler)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_loaded) as executor:
                futures = {
                    executor.submit(_transcribe_one, p, model_pool, verbose): p
                    for p in remaining
                }
                completed = 0
                for future in concurrent.futures.as_completed(futures):
                    completed += 1
                    try:
                        _handle_result(future.result())
                    except Exception:
                        pass
                    if verbose:
                        print(f"[PROGRESS] {completed}/{len(remaining)}")
                    if _shutdown_event.is_set():
                        for f in futures:
                            f.cancel()
                        break
        finally:
            signal.signal(signal.SIGINT, old_handler)

    return records


# ── SRT writer ─────────────────────────────────────────────────────────────────

def write_srt(
    records: List[Dict],
    output_path: Path,
    verbose: bool = True,
) -> None:
    """Write a single SRT file from sorted transcription records (absolute UTC timestamps)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_segments = sum(len(r["segments"]) for r in records)
    if verbose:
        print(f"[MERGE] {len(records)} file(s) · {total_segments} segment(s) → {output_path}")

    sentinel = datetime.min.replace(tzinfo=timezone.utc)
    global_idx = 0

    with open(output_path, "w", encoding="utf-8") as fh:
        for record in records:
            start_dt = _parse_recording_start(record.get("recording_start"))
            if start_dt == sentinel:
                print(f"[WARN] Unparseable timestamp for {record['path']} — skipping.")
                continue
            for segment in record["segments"]:
                global_idx += 1
                abs_start = start_dt + timedelta(seconds=segment["start"])
                abs_end   = start_dt + timedelta(seconds=segment["end"])
                fh.write(f"{global_idx}\n")
                fh.write(
                    f"{abs_start.isoformat(timespec='milliseconds')} --> "
                    f"{abs_end.isoformat(timespec='milliseconds')}\n"
                )
                fh.write(f"{segment['text'].strip()}\n\n")

    if verbose:
        print(f"[MERGE] Done — {global_idx} entr{'y' if global_idx == 1 else 'ies'} written.")


# ── Public entry point ─────────────────────────────────────────────────────────

def main(
    audio_dir: Union[str, Path],
    output_srt: Union[str, Path],
    num_workers: Optional[int] = None,
    min_free_vram_gb: float = 4.0,
    verbose: bool = True,
    resume: bool = True,
) -> None:
    """
    Transcribe all .mp3 files in audio_dir and write a single SRT to output_srt.

    Supports resuming an interrupted run: completed files are saved to a JSON
    checkpoint next to output_srt, and the SRT is updated after each file.

    Args:
        audio_dir:        Directory containing .mp3 files (direct children).
        output_srt:       Destination .srt file path (parent dirs created if needed).
        num_workers:      Number of parallel model instances (None = auto via VRAM probing).
        min_free_vram_gb: Minimum free VRAM headroom in GB when loading extra models.
        verbose:          Print progress information.
        resume:           If True, load checkpoint and skip already-done files.
    """
    audio_dir       = Path(audio_dir)
    output_srt      = Path(output_srt)
    checkpoint_path = output_srt.with_suffix(".checkpoint.json")

    # Ensure model cache directories exist
    for d in (MODELS_DIR, WSP_MODELS_DIR, HF_MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    path_list = find_all_audio_files(audio_dir)
    print(f"[INFO] Found {len(path_list)} .mp3 file(s) in {audio_dir}")

    done_records = load_checkpoint(checkpoint_path) if resume else []

    def on_record_done(records: List[Dict]) -> None:
        save_checkpoint(checkpoint_path, records)
        write_srt(records, output_srt, verbose=False)
        if verbose:
            n_seg = sum(len(r["segments"]) for r in records)
            print(f"[SAVE] SRT updated — {len(records)}/{len(path_list)} file(s), {n_seg} segment(s).")

    records = transcribe_all(
        path_list=path_list,
        model_size=WHISPER_MODEL,
        num_workers=num_workers,
        min_free_vram_gb=min_free_vram_gb,
        verbose=verbose,
        done_records=done_records,
        on_record_done=on_record_done,
    )

    write_srt(records, output_srt, verbose=verbose)

    # Remove checkpoint on clean completion
    if checkpoint_path.exists():
        checkpoint_path.unlink()
        if verbose:
            print(f"[INFO] Checkpoint removed — transcription complete.")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Transcribe ATC tower audio files (.mp3) to a single SRT with absolute UTC timestamps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "audio_dir",
        type=Path,
        help="Directory containing .mp3 files (direct children).",
    )
    parser.add_argument(
        "output_srt",
        type=Path,
        help="Output .srt file path.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        metavar="N",
        help="Number of parallel model instances (default: auto via VRAM probing).",
    )
    parser.add_argument(
        "--min-free-vram-gb",
        type=float,
        default=6.0,
        metavar="GB",
        help="Minimum free VRAM headroom to keep when loading extra model instances.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint and start from scratch.",
    )
    args = parser.parse_args()

    main(
        audio_dir=args.audio_dir,
        output_srt=args.output_srt,
        num_workers=args.num_workers,
        min_free_vram_gb=args.min_free_vram_gb,
        verbose=not args.quiet,
        resume=not args.no_resume,
    )
