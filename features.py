from music21 import converter, tempo, analysis
import math

def calculate_playing_speed(midi_file):
    '''
    Playing speed formula as proposed by Chiu and Chen in
    "A Study on Difficulty Level Recognition of Piano Sheet Music"
    '''
    score = converter.parse(midi_file, quantizePost=True)
    metronome_marks = score.recurse().getElementsByClass(tempo.MetronomeMark)

    if metronome_marks:
        bpm = metronome_marks[0].getQuarterBPM()
    else:
        log_to_file(f"Could not calculate playing speed for {midi_file}. Reason: No Metronome Mark")
        return None
    
    total_beats = 0
    total_notes = 0
    for note in score.recurse().notes:
        total_beats += note.quarterLength * len(note.pitches)
        total_notes += len(note.pitches)
    
    playing_speed = (60 / bpm) * (1 / total_notes) * total_beats
    return playing_speed


def calculate_pitch_entropy(midi_file):
    '''
    Shannon entropy formula applied to pitches
    '''
    score = converter.parse(midi_file, quantizePost=True)

    pitch_occurrences = {}
    total_occurrences = 0

    # Calculate how many times a pitch shows up in the music (such as A2 or C4)
    for note in score.recurse().notes:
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


def calculate_pitch_range(midi_file):
    '''
    Returns the difference between the largest and smallest
    pitches found in the midi file.
    '''
    score = converter.parse(midi_file, quantizePost=True)

    ambitus = analysis.discrete.Ambitus()
    pitch_span = ambitus.getPitchSpan(score)
    if not pitch_span:
        log_to_file(f"Could not calculate pitch range for {midi_file}. Reason: No pitch found")

    min_pitch = pitch_span[0].midi
    max_pitch = pitch_span[1].midi

    return max_pitch - min_pitch


def calculate_average_pitch(midi_file):
    '''
    Returns the average midi value of all notes in the midi file
    '''
    score = converter.parse(midi_file, quantizePost=True)

    total = 0
    notes_count = 0
    for note in score.recurse().notes:
        for pitch in note.pitches:
            total += pitch.midi
            notes_count += 1

    return total / notes_count


def log_to_file(content):
    print(content)

