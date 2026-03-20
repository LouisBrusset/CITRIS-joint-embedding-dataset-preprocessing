#!/usr/bin/env python3
# Standard library imports
from pathlib import Path
import sys
import time

# Local imports
from joint_embedding_dataset.audio_transcription.transcript0_config import config
from joint_embedding_dataset.audio_transcription.transcript1_audio_processor import AudioProcessor
from joint_embedding_dataset.audio_transcription.transcript2_audio_denoiser import AudioDenoiser
from joint_embedding_dataset.audio_transcription.transcript3_overlap_detector import OverlapDetector
from joint_embedding_dataset.audio_transcription.transcript4_source_separator import SourceSeparator
from joint_embedding_dataset.audio_transcription.transcript5_audio_transcriptor import WhisperTranscriber
from joint_embedding_dataset.audio_transcription.transcript6_srt_generator import SRTGenerator
from joint_embedding_dataset.audio_transcription.transcript0_utils import ensure_dirs, cleanup_temp, save_intermediate

# Global configuration
INPUT_FILE = config.INPUT_DIR / "koak_20260209_202347.mp3"
OUTPUT_FILE = config.OUTPUT_DIR / "transcripted_koak_20260209_202347.srt"



def main():
    
    ensure_dirs()
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        print(f"File not found: {input_path}")
        sys.exit(1)
    

    print("=" * 70)
    print(f"ATC Transcription Pipeline")
    print(f"File: {input_path.name}")
    print(f"Model: {config.WHISPER_MODEL}")
    print("=" * 70)
    
    start_time = time.time()
    
    # Step 1: Load and convert audio
    print("\n[1/6] Loading audio... (+ Convert if not mono 16kHz)")
    audio_processor = AudioProcessor()
    audio, sr = audio_processor.load_audio(str(input_path))
    
    # Temporary save in WAV
    temp_wav = config.TEMP_DIR / "audio_original.wav"
    audio_processor.save_audio(audio, sr, str(temp_wav))
    print(f"    Audio loaded: {len(audio)/sr:.1f}s, {sr}Hz")
    
    # Step 2: Denoising (optional)
    if config.DENOISE:
        print("\n[2/6] Denoising...")
        denoiser = AudioDenoiser(method=config.DENOISE_METHOD, device=config.DEVICE)
        audio = denoiser.denoise(audio, sr)
        temp_wav = config.TEMP_DIR / "audio_denoised.wav"
        audio_processor.save_audio(audio, sr, str(temp_wav))
        print("    Audio denoised")
    else:
        print("\n[2/6] Denoising skipped")
    
    # Step 3: VAD and overlap detection
    print("\n[3/6] VAD and overlap detection...")
    detector = OverlapDetector(device=config.DEVICE)
    detection = detector.detect(str(temp_wav))
    
    # Save for debugging
    detection_file = save_intermediate(detection, "detection.json")
    
    single_segments = [s for s in detection['segments'] if s['type'] == 'single']
    overlap_segments = detection['overlaps']
    
    print(f"   ✓ Segments detected: {len(detection['segments'])}")
    print(f"   ✓ Overlaps detected: {len(overlap_segments)}")
    
    # Step 4: Initialize components
    separator = SourceSeparator(device=config.DEVICE)
    transcriber = WhisperTranscriber(model_size=config.WHISPER_MODEL, device=config.DEVICE)
    srt_gen = SRTGenerator()
    
    # Step 5: Process non-overlapping segments
    print(f"\n[4/6] Transcribing simple segments ({len(single_segments)})...")
    for i, segment in enumerate(single_segments):
        print(f"   [{i+1}/{len(single_segments)}] {segment['start']:.1f}s - {segment['end']:.1f}s", end="\r")
        
        # Extract segment audio
        segment_audio = audio_processor.extract_segment(audio, sr, segment['start'], segment['end'])
        
        # Transcribe segment
        try:
            transcript_segments = transcriber.transcribe_segment(segment_audio, sr)
            
            # Add each sub-segment to the SRT
            for t_seg in transcript_segments:
                srt_gen.add_segment(
                    t_seg['text'],
                    segment['start'] + t_seg['start'],
                    segment['start'] + t_seg['end']
                )
        except Exception as e:
            print(f"\n    Error on segment {segment['start']:.1f}s: {e}")
    
    print()  # New line after progress
    
    # Step 6: Process overlaps
    if overlap_segments:
        print(f"\n[5/6] Separating overlaps ({len(overlap_segments)})...")
        
        for i, overlap in enumerate(overlap_segments):
            print(f"   [{i+1}/{len(overlap_segments)}] Overlap {overlap['start']:.1f}s - {overlap['end']:.1f}s")
            
            # Separate sources
            try:
                source_files = separator.separate_segment(
                    str(temp_wav),
                    overlap['start'],
                    overlap['end'],
                    config.TEMP_DIR,
                    n_sources=2
                )
                
                # Transcribe each source
                for j, source_file in enumerate(source_files):
                    source_audio, source_sr = audio_processor.load_audio(source_file)
                    transcript_segments = transcriber.transcribe_segment(source_audio, source_sr)
                    
                    # Add to SRT with source label
                    for t_seg in transcript_segments:
                        srt_gen.add_segment(
                            t_seg['text'],
                            overlap['start'] + t_seg['start'],
                            overlap['start'] + t_seg['end'],
                            speaker_label=f"Source_{j}"
                        )
                        
            except Exception as e:
                print(f"   ⚠️ Error on overlap {overlap['start']:.1f}s: {e}")
    
    # Step 7: Generate SRT
    print("\n[6/6] Generating SRT file...")
    output_path = Path(OUTPUT_FILE)
    srt_gen.save(str(output_path))
    
    # Cleanup
    if not config.SAVE_INTERMEDIATE:
        cleanup_temp()
    
    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print("Transcription ended!")
    print(f"SRT file: {output_path.absolute()}")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Segments processed: {len(single_segments)} simple + {len(overlap_segments)} overlapping")
    print("=" * 70)

if __name__ == "__main__":
    main()