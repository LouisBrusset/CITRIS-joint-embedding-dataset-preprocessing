# Standard library imports
from pathlib import Path
import os
from typing import Any, Dict, List, Tuple, Union, Optional

# Third-party imports
import numpy as np
import librosa
import torch
from faster_whisper import WhisperModel

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config
from joint_embedding_dataset.audio_transcription.transcript0_utils import save_intermediate



class WhisperTranscriber:
    def __init__(
            self, 
            model_size: str = config.WHISPER_MODEL,
            model_path: Optional[Path] = None,
            device=None,
            force_cpu: bool = False,
        ) -> None:

        self.device = device
        self.gpu_info = self._check_gpu_availability(force_cpu=force_cpu)
        self.device_str = self._normalize_device_str(device) if device is not None else self.gpu_info["device"]
        self.compute_type = "int8_float32" if self.device_str == "cpu" else self.gpu_info["compute_type"]
        self.vad_params = dict(config.ATC_VAD_PARAMS)
        self.model_size_or_path = self._choose_whisper_model(model_type=model_size, model_path=model_path)
        hf_token = config.HF_TOKEN
        
        # Load Whisper: Creat it or load it from cache  
        self.model = WhisperModel(
            self.model_size_or_path,
            device=self.device_str,
            compute_type=self.compute_type,
            cpu_threads=4,
            num_workers=2,
            download_root=str(config.WSP_MODELS_DIR),
            use_auth_token=hf_token,
        )

    @staticmethod
    def _check_gpu_availability(
            force_cpu: bool = False
        ) -> Dict[str, Any]:
        """
        Check available device and compute type for faster-whisper.
        Returns a dictionary with keys:
        - available: bool indicating if GPU is available
        - device: "cuda", "dml", "mps", or "cpu"
        - compute_type: "float16", "int8_float32", etc. based on device
        - details: additional info about the GPU if available
        """
        gpu_info = {
            "available": False,
            "device": "cpu",
            "compute_type": "int8_float32",
            "details": {},
        }
        if force_cpu:
            return gpu_info
        try:
            if torch.cuda.is_available():
                gpu_info["available"] = True
                gpu_info["device"] = "cuda"
                gpu_info["compute_type"] = "float16"
                gpu_info["details"] = {
                    "device_count": torch.cuda.device_count(),
                    "current_device": torch.cuda.current_device(),
                    "device_name": torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else "N/A",
                }
        except Exception:
            pass
        return gpu_info

    @staticmethod
    def _choose_whisper_model(
            model_type: str = config.WHISPER_MODEL, 
            model_path: Optional[Path] = None
        ) -> str:
        """
        Resolve model identifier/path for faster-whisper.
        If model_path is provided and exists, it takes precedence.
        Otherwise, map model_type to known identifiers or return as-is.
        """
        if model_path is not None:
            model_path_str = str(model_path)
            if os.path.exists(model_path_str):
                return model_path_str

        normalized = model_type.lower()
        if normalized in {"small", "medium", "large-v3", "large"}:
            return "large-v3" if normalized == "large" else normalized
        if "atc" in normalized or "finetuned" in normalized:
            return "jacktol/whisper-medium.en-fine-tuned-for-ATC-faster-whisper"
        return "small"
        
    @staticmethod
    def _normalize_device_str(device):
        """Convert any device type to string (torch.device, torch_directml, etc)."""
        if isinstance(device, str):
            return device
        if hasattr(device, "type"):
            dt = device.type
            if dt in {"cpu", "cuda", "mps"}:
                return dt
            return "cpu"
        return "cpu"

    def _prepare_audio_input(
            self, 
            audio_input: Union[np.ndarray, str, Path], 
            sr: Optional[int] = None
        ) -> Tuple[Union[np.ndarray, str], int]:
        """Prepare audio input for faster-whisper (path string or float32 array at target SR)."""
        target_sr = config.TARGET_SAMPLE_RATE
        if isinstance(audio_input, (str, Path)):
            return str(Path(audio_input)), target_sr
        
        if not isinstance(audio_input, np.ndarray):
            raise TypeError("audio_input must be a numpy array or a file path")
        if sr is None:
            raise ValueError("sr is required when audio_input is a numpy array")

        # Convert to float32 and mono if more than 1 channel detected
        audio = audio_input.astype(np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=0).astype(np.float32)
        # Resample if sampling rate doesn't match target
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr).astype(np.float32)
            sr = target_sr
        return audio, sr

    def _convert_segments_to_dict(self, segments: list) -> List[Dict[str, Any]]:
        """Convert faster-whisper segments iterator to serializable list."""
        segments_list = []
        for segment in segments:
            words = []
            if getattr(segment, "words", None):
                words = [
                    {
                        "word": word.word,
                        "start": word.start,
                        "end": word.end,
                        "probability": word.probability,
                    }
                    for word in segment.words
                ]
            segments_list.append(
                {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip(),
                    "words": words,
                }
            )
        return segments_list

    def transcribe(
                self, 
                audio_input: Union[np.ndarray, str, Path],
                sr: Optional[int] = None, 
                language: str =config.SOURCE_LANGUAGE, 
                apply_vad: bool = True
            ) -> Dict[str, Any]:
        """Run faster-whisper with optional VAD and return only Whisper output object."""
        prepared_input, _ = self._prepare_audio_input(audio_input, sr=sr)

        segments, info = self.model.transcribe(
            prepared_input,
            language=language,
            initial_prompt=config.INITIAL_PROMPT,
            beam_size=5,
            best_of=5,
            temperature=[0.0, 0.2, 0.4, 0.6],                                   # Multi-temperature fallback for difficult audio
            no_speech_threshold=float(self.vad_params.get("threshold", 0.3)),
            compression_ratio_threshold=2.4,                                    # Whisper default; triggers retry sooner → fewer runaway repetitions
            log_prob_threshold=-0.7,                                            # Whisper default; rejects low-confidence segments earlier
            word_timestamps=True,
            vad_filter=apply_vad,
            vad_parameters=self.vad_params if apply_vad else None,
        )
        segments_list = self._convert_segments_to_dict(segments)
        metadata = {
            "language": getattr(info, "language", language),
            "language_probability": getattr(info, "language_probability", None),
            "duration": getattr(info, "duration", None),
            "model": self.model_size_or_path,
            "device": self.device_str,
        }

        output = {
            "segments": segments_list,
            "metadata": metadata,
        }
        if config.SAVE_INTERMEDIATE:
            save_intermediate(output, config.TEMP_DIR / "whisper_output.json")
        return output

    def transcribe_segment(self, audio, sr=16000, language=config.SOURCE_LANGUAGE, apply_vad=True):
        """Backward-compatible wrapper for in-memory audio transcription."""
        return self.transcribe(audio, sr=sr, language=language, apply_vad=apply_vad)

    def transcribe_file(self, audio_path, language=config.SOURCE_LANGUAGE, apply_vad=True):
        """Backward-compatible wrapper for file transcription."""
        return self.transcribe(Path(audio_path), language=language, apply_vad=apply_vad)

