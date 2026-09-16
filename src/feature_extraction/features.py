from music21 import converter, tempo, analysis
import math
import logging
import numpy as np
from music21.features.jSymbolic import MinimumNoteDurationFeature, VariabilityOfNoteDurationFeature

logger = logging.getLogger(__name__)

class FeatureExtractor():
    def __init__(self, midi_file, quantization=None):
        self.filename = midi_file
        if not quantization:
            self.score = converter.parse(midi_file, quantizePost=False, forceSource=True).stripTies()
        else:
            self.score = converter.parse(midi_file, quantizePost=True, quarterLengthDivisors=quantization, forceSource=True).stripTies()

    def playing_speed(self):
        '''
        Playing speed formula as proposed by Chiu and Chen in
        "A Study on Difficulty Level Recognition of Piano Sheet Music"
        '''
        metronome_marks = self.score.recurse().getElementsByClass(tempo.MetronomeMark)

        if metronome_marks:
            bpm = metronome_marks[0].getQuarterBPM()
        else:
            logger.warning(f"Could not calculate playing speed for {self.filename}. Reason: No Metronome Mark")
            return None
        
        total_beats = 0
        total_notes = 0
        for note in self.score.recurse().notes:
            if note.isChord:
                for chord_note in note:
                    total_beats += chord_note.quarterLength
                    total_notes += 1
            else:
                total_beats += note.quarterLength
                total_notes += 1
        
        playing_speed = (60 / bpm) * (1 / total_notes) * total_beats
        return playing_speed

    def pitch_entropy(self):
        '''
        Shannon entropy formula applied to pitches
        '''
        pitch_occurrences = {}
        total_occurrences = 0

        # Calculate how many times a pitch shows up in the music (such as A2 or C4)
        for note in self.score.recurse().notes:
            for pitch in note.pitches:
                if pitch.nameWithOctave not in pitch_occurrences:
                    pitch_occurrences[pitch.nameWithOctave] = 1
                else:
                    pitch_occurrences[pitch.nameWithOctave] += 1
                total_occurrences += 1

        sum = 0
        for pitch in pitch_occurrences:
            pitch_probability = pitch_occurrences[pitch] / total_occurrences
            sum += pitch_probability * math.log2(pitch_probability)
        return -sum

    def pitch_range(self):
        '''
        Returns the difference between the largest and smallest
        pitches found in the midi file.
        '''
        ambitus = analysis.discrete.Ambitus()
        pitch_span = ambitus.getPitchSpan(self.score)
        if not pitch_span:
            logger.warning(f"Could not calculate pitch range for {self.filename}. Reason: No pitch found")
            return None
        
        min_pitch = pitch_span[0].midi
        max_pitch = pitch_span[1].midi

        return max_pitch - min_pitch

    def average_pitch(self):
        '''
        Returns the average midi value of all notes in the midi file
        '''
        total = 0
        notes_count = 0
        for note in self.score.recurse().notes:
            for pitch in note.pitches:
                total += pitch.midi
                notes_count += 1

        return total / notes_count
    
    def bpm_per_quarter(self):
        '''
        BPM per quarter note.
        '''
        metronome_marks = self.score.recurse().getElementsByClass(tempo.MetronomeMark)

        if metronome_marks:
            bpm = metronome_marks[0].getQuarterBPM()
        else:
            logger.warning(f"Could not get BPM for {self.filename}. Reason: No Metronome Mark")
            return None
        return bpm
    
    def average_note_duration(self):
        '''
        Returns the average duration (in beats) of all notes in the midi file
        '''
        total_beats = 0
        total_notes = 0
        for note in self.score.recurse().notes:
            if note.isChord:
                for chord_note in note:
                    total_beats += chord_note.quarterLength
                    total_notes += 1
            else:
                total_beats += note.quarterLength
                total_notes += 1

        return total_beats / total_notes
    
    def shortest_rhythm_value(self):
        '''
        Duration of the shortest note (in seconds).
        '''
        feature = MinimumNoteDurationFeature(self.score).extract()
        return feature.vector[0]
    
    def note_duration_standard_deviation(self):
        '''
        Standard deviation of note durations in seconds.
        '''
        feature = VariabilityOfNoteDurationFeature(self.score).extract()
        return feature.vector[0]
    
    def pitch_value_deviation(self):
        '''
        Standard deviation of all pitches in the music (calculated via each pitch's midi value).
        '''
        note_pitches = []
        for note in self.score.recurse().notes:
            for pitch in note.pitches:
                note_pitches.append(pitch.midi)
        return np.std(note_pitches)
    
    def pitch_class_deviation(self):
        '''
        Standard deviation of all pitch classes in the music, whereby the
        pitch class is represented as a number where C = 0, Db = 1, E = 2 and so forth,
        up until B = 11. As such, octaves are ignored, and only pitches themselves
        from C to B are considered.
        '''
        pitch_classes = []
        for note in self.score.recurse().notes:
            for pitch in note.pitches:
                pitch_classes.append(pitch.pitchClass)
        return np.std(pitch_classes)
    
    def key_signature(self):
        '''
        Returns the key signature for the piece formatted as a number,
        where negative numbers mean a key composed of flats and
        positive numbers a key composed of sharps. E.g. if the key
        is detected as G major, then it returns +1; if E flat major then -3,
        and so on.
        '''
        return self.score.analyze("key").sharps

    def calc_all_features(self):
        extracted = {}
        extracted["playing_speed"] = float(self.playing_speed())
        extracted["pitch_entropy"] = float(self.pitch_entropy())
        extracted["average_pitch"] = float(self.average_pitch())
        extracted["pitch_range"] = self.pitch_range()
        extracted["bpm"] = self.bpm_per_quarter()
        extracted["average_note_duration"] = float(self.average_note_duration())
        extracted["shortest_rhythm_value"] = float(self.shortest_rhythm_value())
        extracted["duration_deviation"] = float(self.note_duration_standard_deviation())
        extracted["pitch_value_deviation"] = float(self.pitch_value_deviation())
        extracted["pitch_class_deviation"] = float(self.pitch_class_deviation())
        extracted["key_signature"] = self.key_signature()
        return extracted
