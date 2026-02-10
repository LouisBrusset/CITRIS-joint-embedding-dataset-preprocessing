# Standard library imports
from datetime import timedelta

# Local imports
import pysrt


class SRTGenerator:
    def __init__(self):
        self.subs = pysrt.SubRipFile()
        self.sub_index = 1
    
    def add_segment(self, text, start_time, end_time, speaker_label=""):
        """Add a segment to the SRT file"""
        sub = pysrt.SubRipItem()
        sub.index = self.sub_index
        self.sub_index += 1
        
        # Convert seconds to SRT time format
        start_td = timedelta(seconds=start_time)
        end_td = timedelta(seconds=end_time)
        
        sub.start = pysrt.SubRipTime.from_timedelta(start_td)
        sub.end = pysrt.SubRipTime.from_timedelta(end_td)
        
        # Add speaker label if provided
        if speaker_label:
            text = f"[{speaker_label}] {text}"
        
        sub.text = text.strip()
        self.subs.append(sub)
    
    def save(self, output_path):
        """Save the SRT file"""
        self.subs.save(output_path, encoding='utf-8')
    
    def merge_segments(self, segments, min_gap=1.0):
        """Merge segments that are too close"""
        if not segments:
            return
        
        merged = []
        current = segments[0].copy()
        
        for seg in segments[1:]:
            gap = seg['start'] - current['end']
            if gap <= min_gap and current.get('speaker') == seg.get('speaker'):
                # Merge segments
                current['text'] += ' ' + seg['text']
                current['end'] = seg['end']
            else:
                merged.append(current)
                current = seg.copy()
        
        merged.append(current)
        return merged