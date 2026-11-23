from music21 import converter
from piano_tab.extraction.features.tabular.chiu_chen import *

class FeatureExtractor():
    def __init__(self, midi_file, quantization=None):
        self.filename = midi_file
        if not quantization:
            self.score = converter.parse(midi_file, quantizePost=False, forceSource=True).stripTies()
        else:
            self.score = converter.parse(midi_file, quantizePost=True, quarterLengthDivisors=quantization, forceSource=True).stripTies()

    def calc_all_features(self):
        playing_speed = PlayingSpeedFeature(self.score).extract()
        pitch_entropy = PitchEntropyFeature(self.score).extract()
        average_pitch = AveragePitchFeature(self.score).extract()
        pitch_range = PitchRangeFeature(self.score).extract()
        bpm = BPMPerQuarterFeature(self.score).extract()
        average_note_duration = AverageNoteDurationFeature(self.score).extract()
        shortest_rhythm_value = ShortestRhythmValueFeature(self.score).extract()
        duration_deviation = NoteDurationDeviationFeature(self.score).extract()
        pitch_value_deviation = PitchValueDeviationFeature(self.score).extract()
        pitch_class_deviation = PitchClassDeviationFeature(self.score).extract()
        key_signature = KeySignatureFeature(self.score).extract()

        extracted = {}
        extracted["playing_speed"] = float(playing_speed)
        extracted["pitch_entropy"] = float(pitch_entropy)
        extracted["average_pitch"] = float(average_pitch)
        extracted["pitch_range"] = pitch_range
        extracted["bpm"] = bpm
        extracted["average_note_duration"] = float(average_note_duration)
        extracted["shortest_rhythm_value"] = float(shortest_rhythm_value)
        extracted["duration_deviation"] = float(duration_deviation)
        extracted["pitch_value_deviation"] = float(pitch_value_deviation)
        extracted["pitch_class_deviation"] = float(pitch_class_deviation)
        extracted["key_signature"] = key_signature
        return extracted
