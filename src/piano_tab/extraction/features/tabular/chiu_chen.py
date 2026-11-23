from music21 import tempo, analysis
import math
import numpy as np
from music21.features.jSymbolic import MinimumNoteDurationFeature, VariabilityOfNoteDurationFeature
from piano_tab.extraction.features.base import Feature
from music21.stream import Score

class PlayingSpeedFeature(Feature[float]):
    '''Playing speed feature as proposed by Chiu and Chen in
    "A Study on Difficulty Level Recognition of Piano Sheet Music"
    '''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
        metronome_marks = self.score.recurse().getElementsByClass(tempo.MetronomeMark)

        if metronome_marks:
            bpm = metronome_marks[0].getQuarterBPM()
        else:
            raise ValueError(f"Could not calculate playing speed: no metronome mark found.")
        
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

class PitchEntropyFeature(Feature[float]):
    '''Shannon entropy formula applied to pitches'''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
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

class PitchRangeFeature(Feature[int]):
    '''Returns the difference between the largest and smallest
    pitches found in the MIDI file.
    '''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> int:
        ambitus = analysis.discrete.Ambitus()
        pitch_span = ambitus.getPitchSpan(self.score)
        if not pitch_span:
            raise ValueError(f"Could not calculate pitch range: No pitch found")
        
        min_pitch = pitch_span[0].midi
        max_pitch = pitch_span[1].midi

        return max_pitch - min_pitch

class AveragePitchFeature(Feature[float]):
    '''Returns the average MIDI value of all notes in the score'''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
        total = 0
        notes_count = 0
        for note in self.score.recurse().notes:
            for pitch in note.pitches:
                total += pitch.midi
                notes_count += 1

        return total / notes_count

class BPMPerQuarterFeature(Feature[float]):
    '''BPM per quarter note.'''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
        metronome_marks = self.score.recurse().getElementsByClass(tempo.MetronomeMark)

        if metronome_marks:
            bpm = metronome_marks[0].getQuarterBPM()
        else:
            raise ValueError(f"Could not get BPM: No Metronome Mark.")
        return bpm

class AverageNoteDurationFeature(Feature[float]):
    '''Returns the average duration (in beats) of all notes in the midi file'''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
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

class ShortestRhythmValueFeature(Feature[float]):
    '''Duration of the shortest note (in seconds).'''
        
    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
        feature = MinimumNoteDurationFeature(self.score).extract()
        return feature.vector[0]

class NoteDurationDeviationFeature(Feature[float]):
    '''Standard deviation of note durations in seconds.'''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:    
        feature = VariabilityOfNoteDurationFeature(self.score).extract()
        return feature.vector[0]

class PitchValueDeviationFeature(Feature[float]):
    '''Standard deviation of all pitches in the music (calculated via each pitch's midi value).'''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
        note_pitches = []
        for note in self.score.recurse().notes:
            for pitch in note.pitches:
                note_pitches.append(pitch.midi)
        return np.std(note_pitches)

class PitchClassDeviationFeature(Feature[float]):
    '''Standard deviation of all pitch classes in the music, whereby the
    pitch class is represented as a number where C = 0, Db = 1, E = 2 and so forth,
    up until B = 11. As such, octaves are ignored, and only pitches themselves
    from C to B are considered.
    '''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> float:
        pitch_classes = []
        for note in self.score.recurse().notes:
            for pitch in note.pitches:
                pitch_classes.append(pitch.pitchClass)
        return np.std(pitch_classes)

class KeySignatureFeature(Feature[int]):
    '''Returns the key signature for the piece formatted as a number,
    where negative numbers mean a key composed of flats and
    positive numbers a key composed of sharps. E.g. if the key
    is detected as G major, then it returns +1; if E flat major then -3,
    and so on.
    '''

    def __init__(self, score: Score):
        self.score = score

    def extract(self) -> int:
        return self.score.analyze("key").sharps