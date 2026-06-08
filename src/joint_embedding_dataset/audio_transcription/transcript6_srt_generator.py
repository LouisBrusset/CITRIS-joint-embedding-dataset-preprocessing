# Standard library imports
import json
import multiprocessing as mp
import concurrent.futures
import os
import threading
from queue import Queue as _ThreadQueue
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Dict, Optional, Tuple, Union
from pathlib import Path

# Third-party imports
from mutagen.id3 import ID3

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config
from joint_embedding_dataset.audio_transcription.transcript0_utils import recover_audio_filename
from joint_embedding_dataset.audio_transcription.transcript5_audio_transcriptor import WhisperTranscriber


# ─── Metadata ─────────────────────────────────────────────────────────────────

def read_recording_timestamps(
        mp3_filepath: str,
        verbose: bool = False,
    ) -> Tuple[Optional[str], Optional[str]]:
    """Reads the recording start and end timestamps from an MP3's metadata.

    Returns a tuple ``(start_time, end_time)`` as strings when available.
    """
    try:
        try:
            tags = ID3(mp3_filepath)
        except Exception:
            print(f"METADATA - No ID3 tags found in {mp3_filepath}")
            filename = Path(mp3_filepath).stem
            start_time = filename[-15:]
            start_time = datetime.strptime(start_time, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
            return str(start_time), None

        start_time = None
        end_time = None
        for frame in tags.getall('TXXX'):
            if frame.desc == 'Recording Start Time':
                start_time = str(frame.text[0])
            if frame.desc == 'Recording End Time':
                end_time = str(frame.text[0])
            if start_time and end_time:
                break

        if verbose:
            print(f"METADATA - File: {mp3_filepath}")
            print(f"METADATA -     Recording Start: {start_time or 'Not found'}")
            print(f"METADATA -     Recording End:   {end_time or 'Not found'}")

        return start_time, end_time

    except Exception as e:
        print(f"Error reading {mp3_filepath}: {e}")
        return None, None


# ─── SRT writers ──────────────────────────────────────────────────────────────

def write_or_add_srt(
        segments: List[Dict],
        output_path: str,
        method: str = "w",
    ) -> None:
    """Write SRT using relative timecodes from segments."""
    if method == "a":
        try:
            with open(output_path, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
                last_index = int(content.split("\n\n")[-1].split("\n")[0]) if content else 0
        except FileNotFoundError:
            raise FileNotFoundError(f"Cannot append to {output_path} because it does not exist.")
    else:
        last_index = 0

    with open(output_path, method, encoding="utf-8") as fh:
        for idx, segment in enumerate(segments, 1):
            fh.write(f"{last_index + idx}\n")
            fh.write(f"{timedelta(seconds=segment['start'])} --> {timedelta(seconds=segment['end'])}\n")
            fh.write(f"{segment['text'].strip()}\n\n")


def write_or_add_srt_absolute_timestamps(
        segments: List[Dict],
        recording_start_iso: str,
        output_path: str,
        method: str = "w",
    ) -> None:
    """Write SRT using absolute UTC timestamps from a recording start datetime."""
    if not recording_start_iso:
        raise ValueError("Recording start time is required to build absolute timestamps")

    normalized = recording_start_iso.strip().replace("Z", "+00:00").replace(" UTC", "")
    try:
        start_dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"Not a valid ISO timestamp: {recording_start_iso}") from exc

    start_dt = start_dt.replace(tzinfo=timezone.utc) if start_dt.tzinfo is None else start_dt.astimezone(timezone.utc)

    if method == "a":
        try:
            with open(output_path, "r", encoding="utf-8") as fh:
                content = fh.read().strip()
                last_index = int(content.split("\n\n")[-1].split("\n")[0]) if content else 0
        except FileNotFoundError:
            raise FileNotFoundError(f"Cannot append to {output_path} because it does not exist.")
    else:
        last_index = 0

    with open(output_path, method, encoding="utf-8") as fh:
        for idx, segment in enumerate(segments, 1):
            abs_start = start_dt + timedelta(seconds=segment["start"])
            abs_end = start_dt + timedelta(seconds=segment["end"])
            fh.write(f"{last_index + idx}\n")
            fh.write(f"{abs_start.isoformat(timespec='milliseconds')} --> {abs_end.isoformat(timespec='milliseconds')}\n")
            fh.write(f"{segment['text'].strip()}\n\n")


# ─── Parallel transcription ────────────────────────────────────────────────────

# Per-process model cache (each subprocess loads its own model instance)
_worker_model: Optional[WhisperTranscriber] = None


def _pool_init(gpu_queue: mp.Queue, model_size: str, n_gpus: int) -> None:
    """
    Called once per worker process. Pops a GPU index from the shared queue,
    sets CUDA_VISIBLE_DEVICES so the process owns exactly that GPU, then
    loads the Whisper model. Disables SAVE_INTERMEDIATE to avoid write races.
    """
    global _worker_model
    # Disable intermediate saves in workers to avoid concurrent write races
    # (each subprocess has its own copy of config so this is safe)
    config.__class__.SAVE_INTERMEDIATE = False  # type: ignore[assignment]
    if n_gpus > 0:
        gpu_idx = gpu_queue.get()
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        _worker_model = WhisperTranscriber(model_size=model_size, force_cpu=False)
    else:
        _worker_model = WhisperTranscriber(model_size=model_size, force_cpu=True)


def _transcribe_one_file(task: Dict) -> str:
    """
    Worker task: transcribe a single audio file and save the result as JSON.
    If the JSON already exists the file is skipped (checkpoint/resume).
    Returns the path to the JSON temp file.
    """
    global _worker_model
    path_input = Path(task["path"])
    temp_dir = Path(task["temp_dir"])
    verbose = task.get("verbose", False)

    temp_file = temp_dir / f"{path_input.stem}_transcription.json"

    if temp_file.exists():
        if verbose:
            print(f"[SKIP] {path_input.name}")
        return str(temp_file)

    try:
        assert _worker_model is not None, "_worker_model not initialised — call _pool_init first"
        recording_start, _ = read_recording_timestamps(str(path_input), verbose=verbose)
        result = _worker_model.transcribe_file(path_input)

        data = {
            "path": str(path_input),
            "recording_start": recording_start,
            "segments": result["segments"],
        }

        # Atomic write: .tmp → final to avoid partial reads on crash
        tmp_path = temp_file.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)
        tmp_path.rename(temp_file)

        if verbose:
            print(f"[DONE] {path_input.name} — {len(result['segments'])} segments")

    except Exception as exc:
        print(f"[ERROR] {path_input.name}: {exc}")
        raise

    return str(temp_file)


def _count_available_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def _parse_recording_start(ts: Optional[str]) -> datetime:
    """Parse a recording start string to an aware UTC datetime for sorting."""
    if not ts:
        return datetime.min.replace(tzinfo=timezone.utc)
    normalized = ts.strip().replace("Z", "+00:00").replace(" UTC", "")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _free_vram_gb() -> float:
    """Return free VRAM in GB on cuda:0, or 0.0 if CUDA is unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            free, _ = torch.cuda.mem_get_info(0)
            return free / 1024 ** 3
    except Exception:
        pass
    return 0.0


def _build_model_pool(
        model_size: str,
        force_cpu: bool,
        min_free_vram_gb: float,
        max_workers: Optional[int],
        verbose: bool,
) -> "_ThreadQueue[WhisperTranscriber]":
    """
    Greedily load Whisper model instances until the remaining free VRAM would
    drop below ``min_free_vram_gb``, or ``max_workers`` is reached.

    Strategy:
    1. Load a first model unconditionally (we always need at least one).
    2. After each load, measure free VRAM.
    3. If free VRAM >= min_free_vram_gb AND the cap is not reached → load another.
    4. Stop as soon as the headroom threshold is breached.

    All instances are placed in a thread-safe Queue used as a pool:
    threads borrow a model, transcribe one file, then return it.
    """
    config.__class__.SAVE_INTERMEDIATE = False  # type: ignore[assignment]
    pool: _ThreadQueue[WhisperTranscriber] = _ThreadQueue()
    idx = 0

    while True:
        if max_workers is not None and idx >= max_workers:
            break

        free_before = _free_vram_gb()
        if idx > 0 and not force_cpu and free_before < min_free_vram_gb:
            if verbose:
                print(f"[AUTO] Free VRAM {free_before:.2f} GB < {min_free_vram_gb} GB "
                      f"→ stopping at {idx} model(s).")
            break

        if verbose:
            gpu_info = f"(free VRAM before: {free_before:.2f} GB)" if not force_cpu else "(CPU)"
            print(f"[AUTO] Loading model instance #{idx + 1} {gpu_info}")

        try:
            model = WhisperTranscriber(model_size=model_size, force_cpu=force_cpu)
        except Exception as exc:
            print(f"[AUTO] Could not load model #{idx + 1}: {exc} → stopping.")
            break

        pool.put(model)
        idx += 1

        free_after = _free_vram_gb()
        if verbose and not force_cpu:
            print(f"[AUTO] Free VRAM after load: {free_after:.2f} GB")

        # Stop if the next load would breach the threshold
        if not force_cpu and free_after < min_free_vram_gb:
            if verbose:
                print(f"[AUTO] Headroom {free_after:.2f} GB < {min_free_vram_gb} GB "
                      f"→ {idx} worker(s) selected.")
            break

    return pool


def _thread_worker_pooled(task: Dict, model_pool: "_ThreadQueue[WhisperTranscriber]") -> str:
    """
    Thread worker using a shared model pool.
    Borrows one WhisperTranscriber, transcribes the file, returns the model to
    the pool. Models are never created inside the worker — they are pre-loaded
    by _build_model_pool so VRAM is reserved before transcription starts.
    """
    path_input = Path(task["path"])
    temp_dir = Path(task["temp_dir"])
    verbose = task.get("verbose", False)

    temp_file = temp_dir / f"{path_input.stem}_transcription.json"
    if temp_file.exists():
        if verbose:
            print(f"[SKIP] {path_input.name}")
        return str(temp_file)

    model = model_pool.get()
    try:
        recording_start, _ = read_recording_timestamps(str(path_input), verbose=verbose)
        result = model.transcribe_file(path_input)
        data = {
            "path": str(path_input),
            "recording_start": recording_start,
            "segments": result["segments"],
        }
        tmp_path = temp_file.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, default=str)
        tmp_path.rename(temp_file)
        if verbose:
            print(f"[DONE] {path_input.name} — {len(result['segments'])} segments")
    except Exception as exc:
        print(f"[ERROR] {path_input.name}: {exc}")
        raise
    finally:
        model_pool.put(model)  # always return, even on error

    return str(temp_file)


def transcribe_directory_parallel(
        path_list: List[Path],
        temp_dir: Path,
        model_size: str = config.WHISPER_MODEL,
        verbose: bool = True,
        num_workers: Optional[int] = None,
        min_free_vram_gb: float = 4.0,
        resume: bool = True,
        on_file_done: Optional[Callable[[List[str]], None]] = None,
) -> List[str]:
    """
    Transcribe a list of audio files with checkpoint/resume and parallelism.

    Worker strategy (chosen automatically):
    - CPU or num_workers=1 → sequential, one model, no overhead.
    - Single GPU, num_workers=None → VRAM-adaptive: loads model instances one
      by one, stops when free VRAM < min_free_vram_gb. Uses ThreadPoolExecutor
      so all instances share the same CUDA context (lower overhead than processes).
      CTranslate2 releases the GIL → threads genuinely overlap on the GPU.
    - Single GPU, num_workers=N → loads exactly N instances (user override).
    - Multi-GPU → ProcessPoolExecutor: one process per GPU with its own
      CUDA_VISIBLE_DEVICES.

    If resume=True (default), files already transcribed (JSON in temp_dir) are
    skipped automatically. If resume=False, existing JSON files are deleted first
    so the whole directory is re-transcribed from scratch.
    JSON files are written atomically (.tmp → rename) so crashes are safe to resume.

    on_file_done: optional callback called after each file completes, receiving
    the list of all completed JSON paths so far (thread-safe). Used for progressive
    SRT updates.

    Returns the list of JSON temp file paths (in input order, including skipped).
    """
    temp_dir.mkdir(parents=True, exist_ok=True)

    if not resume:
        for p in path_list:
            temp_file = temp_dir / f"{p.stem}_transcription.json"
            if temp_file.exists():
                temp_file.unlink()

    n_gpus = _count_available_gpus()
    force_cpu = n_gpus == 0

    done_stems = {f.stem.replace("_transcription", "") for f in temp_dir.glob("*_transcription.json")}
    pending = [p for p in path_list if p.stem not in done_stems]

    # Start with already-cached files so the first callback includes them
    completed_paths: List[str] = [
        str(temp_dir / f"{p.stem}_transcription.json")
        for p in path_list if p.stem in done_stems
    ]
    _lock = threading.Lock()

    def _on_done(json_path: str) -> None:
        with _lock:
            completed_paths.append(json_path)
            if on_file_done:
                on_file_done(list(completed_paths))

    if verbose:
        print(f"[INFO] {len(path_list) - len(pending)}/{len(path_list)} already cached, "
              f"{len(pending)} to transcribe.")

    if not pending:
        if on_file_done:
            on_file_done(list(completed_paths))
        return [str(temp_dir / f"{p.stem}_transcription.json") for p in path_list]

    tasks = [{"path": str(p), "temp_dir": str(temp_dir), "verbose": verbose} for p in pending]

    if force_cpu:
        # ── CPU: always sequential, one model ─────────────────────────────────
        if verbose:
            print("[INFO] 1 worker — CPU (sequential).")
        global _worker_model
        if _worker_model is None:
            config.__class__.SAVE_INTERMEDIATE = False  # type: ignore[assignment]
            _worker_model = WhisperTranscriber(model_size=model_size, force_cpu=True)
        for i, task in enumerate(tasks, 1):
            try:
                _on_done(_transcribe_one_file(task))
            except Exception:
                pass
            if verbose:
                print(f"[PROGRESS] {i}/{len(tasks)}")

    elif n_gpus == 1:
        # ── Single GPU ────────────────────────────────────────────────────────
        if num_workers == 1:
            # Explicit single-worker: skip VRAM probing
            if verbose:
                print("[INFO] 1 worker — 1 GPU (sequential).")
            if _worker_model is None:
                config.__class__.SAVE_INTERMEDIATE = False  # type: ignore[assignment]
                _worker_model = WhisperTranscriber(model_size=model_size, force_cpu=False)
            for i, task in enumerate(tasks, 1):
                try:
                    _on_done(_transcribe_one_file(task))
                except Exception:
                    pass
                if verbose:
                    print(f"[PROGRESS] {i}/{len(tasks)}")
        else:
            # num_workers=None → VRAM-adaptive auto-detect
            # num_workers=N   → load exactly N models (still VRAM-checked)
            model_pool = _build_model_pool(
                model_size=model_size,
                force_cpu=False,
                min_free_vram_gb=min_free_vram_gb,
                max_workers=num_workers,   # None = no cap, N = hard cap
                verbose=verbose,
            )
            n_loaded = model_pool.qsize()

            if n_loaded == 1:
                # Only one model fit: run sequentially to avoid thread overhead
                if verbose:
                    print("[INFO] 1 worker — 1 GPU (sequential, VRAM-adaptive).")
                _worker_model = model_pool.get()
                for i, task in enumerate(tasks, 1):
                    try:
                        _on_done(_transcribe_one_file(task))
                    except Exception:
                        pass
                    if verbose:
                        print(f"[PROGRESS] {i}/{len(tasks)}")
            else:
                if verbose:
                    print(f"[INFO] {n_loaded} threads — 1 GPU (VRAM-adaptive).")
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_loaded) as executor:
                    futures_map = {
                        executor.submit(_thread_worker_pooled, task, model_pool): task
                        for task in tasks
                    }
                    completed = 0
                    for future in concurrent.futures.as_completed(futures_map):
                        completed += 1
                        try:
                            _on_done(future.result())
                        except Exception:
                            pass
                        if verbose:
                            print(f"[PROGRESS] {completed}/{len(tasks)}")

    else:
        # ── Multi-GPU: one process per GPU ────────────────────────────────────
        n_workers = num_workers if num_workers is not None else n_gpus
        if verbose:
            print(f"[INFO] {n_workers} processes on {n_gpus} GPU(s).")
        gpu_queue: mp.Queue = mp.Queue()
        for i in range(n_workers):
            gpu_queue.put(i % n_gpus)

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_pool_init,
            initargs=(gpu_queue, model_size, n_gpus),
        ) as executor:
            futures_map2 = {executor.submit(_transcribe_one_file, task): task for task in tasks}
            completed = 0
            for future in concurrent.futures.as_completed(futures_map2):
                completed += 1
                try:
                    _on_done(future.result())
                except Exception as exc:
                    task = futures_map2[future]
                    print(f"[ERROR] {Path(task['path']).name}: {exc}")
                if verbose:
                    print(f"[PROGRESS] {completed}/{len(tasks)}")

    return [str(temp_dir / f"{p.stem}_transcription.json") for p in path_list]


def merge_temp_jsons_to_srt(
        temp_json_paths: List[str],
        output_path: Path,
        verbose: bool = True,
) -> None:
    """
    Read all JSON transcription results, sort them chronologically by
    recording_start, then write a single SRT with re-indexed segment numbers.
    """
    records = []
    for json_path in temp_json_paths:
        p = Path(json_path)
        if not p.exists():
            print(f"[WARN] Missing temp file, skipping: {p.name}")
            continue
        with open(p, "r", encoding="utf-8") as fh:
            records.append(json.load(fh))

    records.sort(key=lambda r: _parse_recording_start(r.get("recording_start")))

    total_segments = sum(len(r["segments"]) for r in records)
    if verbose:
        print(f"[MERGE] {len(records)} files · {total_segments} segments → {output_path}")

    global_idx = 0
    with open(output_path, "w", encoding="utf-8") as fh:
        for record in records:
            recording_start = record.get("recording_start")
            if not recording_start:
                print(f"[WARN] No recording_start for {record['path']}, skipping.")
                continue

            start_dt = _parse_recording_start(recording_start)
            if start_dt == datetime.min.replace(tzinfo=timezone.utc):
                print(f"[WARN] Unparseable timestamp for {record['path']}, skipping.")
                continue

            for segment in record["segments"]:
                global_idx += 1
                abs_start = start_dt + timedelta(seconds=segment["start"])
                abs_end = start_dt + timedelta(seconds=segment["end"])
                fh.write(f"{global_idx}\n")
                fh.write(
                    f"{abs_start.isoformat(timespec='milliseconds')} --> "
                    f"{abs_end.isoformat(timespec='milliseconds')}\n"
                )
                fh.write(f"{segment['text'].strip()}\n\n")

    if verbose:
        print(f"[MERGE] Done. {global_idx} entries written.")


# ─── Public API ───────────────────────────────────────────────────────────────

def create_srt_from_directory(
        input_directory: "Union[str, Path]",
        start_time: float,
        end_time: float,
        output_path: Path = config.OUTPUT_DIR / "transcript.srt",
        temp_dir: Optional[Path] = None,
        verbose: bool = True,
        num_workers: Optional[int] = None,
        min_free_vram_gb: float = 5.0,
        resume: bool = True,
        progressive_srt: bool = False,
) -> None:
    """
    Transcribe all audio files in [start_time, end_time] and produce one SRT.

    Files are transcribed in parallel and cached as JSON so the pipeline is
    safely resumable after a crash. The final SRT is sorted chronologically
    with consecutive segment indices.

    After each file completes the SRT is updated progressively so an
    interrupted run always leaves a valid (partial) SRT on disk.

    Args:
        input_directory:  Directory containing the .mp3 files.
        start_time:       POSIX timestamp lower bound (inclusive).
        end_time:         POSIX timestamp upper bound (inclusive).
        output_path:      Destination .srt file.
        temp_dir:         Where per-file JSON caches are stored
                          (default: config.TEMP_DIR / "srt_transcriptions").
        verbose:          Print progress information.
        num_workers:      Override number of parallel workers.
                          None (default) → auto-detect via VRAM probing on
                          single GPU, or 1 per GPU on multi-GPU.
        min_free_vram_gb: Minimum VRAM headroom (GB) to keep free when
                          auto-loading additional model instances (default 4.0).
        resume:           If True (default), already-transcribed files are
                          skipped. If False, the temp cache is cleared and
                          everything is re-transcribed from scratch.
    """
    if temp_dir is None:
        temp_dir = config.TEMP_DIR / "srt_transcriptions"

    raw = recover_audio_filename(Path(input_directory), start_time, end_time)
    path_list: List[Path] = raw if isinstance(raw, list) else []
    print(f"[INFO] {len(path_list)} audio files selected for transcription.")

    def on_file_done(completed_paths: List[str]) -> None:
        merge_temp_jsons_to_srt(completed_paths, output_path, verbose=False)
        if verbose:
            print(f"[SAVE] SRT updated — {len(completed_paths)}/{len(path_list)} file(s).")

    temp_json_paths = transcribe_directory_parallel(
        path_list=path_list,
        temp_dir=temp_dir,
        model_size=config.WHISPER_MODEL,
        verbose=verbose,
        num_workers=num_workers,
        min_free_vram_gb=min_free_vram_gb,
        resume=resume,
        on_file_done=on_file_done if progressive_srt else None,
    )

    merge_temp_jsons_to_srt(temp_json_paths, output_path, verbose=verbose)

    # Clean up temp JSON files only on successful completion
    cleaned = 0
    for p in temp_json_paths:
        try:
            Path(p).unlink(missing_ok=True)
            cleaned += 1
        except Exception:
            pass
    if verbose and cleaned:
        print(f"[INFO] Temp cache cleared — {cleaned} file(s) removed.")


def srt_creation_wrapper(verbose: bool = True) -> None:
    start_time = datetime(2026, 4, 29, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    end_time = datetime(2026, 5, 17, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    create_srt_from_directory(
        input_directory=config.INPUT_DIR,
        start_time=start_time,
        end_time=end_time,
        output_path=config.OUTPUT_DIR / f"transcript_{config.TOWER_NAME}.srt",
        verbose=verbose,
        resume=config.RESUME,
    )


if __name__ == "__main__":
    mp.freeze_support()     # Required on Windows to avoid recursive subprocess spawning
    srt_creation_wrapper(verbose=True)
