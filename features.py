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


BWV_941_MIDI = "midis/bwv_941.mid"
GRIEG_OP12_NO1_MIDI = "midis/grieg_op12_no1.mid"
LISZT_S172_NO4_MIDI = "midis/liszt_s172_no4.mid"

bwv_941_playing_speed = calculate_playing_speed(BWV_941_MIDI)
grieg_playing_speed = calculate_playing_speed(GRIEG_OP12_NO1_MIDI)
liszt_playing_speed = calculate_playing_speed(LISZT_S172_NO4_MIDI)

print(f"BWV 941 playing speed: {bwv_941_playing_speed}")
print(f"Grieg Op12 No1 playing speed: {grieg_playing_speed}")
print(f"Liszt S172 No4 playing speed: {liszt_playing_speed}")
print("-"*50)

bwv_941_pitch_entropy = calculate_pitch_entropy(BWV_941_MIDI)
grieg_pitch_entropy = calculate_pitch_entropy(GRIEG_OP12_NO1_MIDI)
liszt_pitch_entropy = calculate_pitch_entropy(LISZT_S172_NO4_MIDI)

print(f"BWV 941 pitch entropy: {bwv_941_pitch_entropy}")
print(f"Grieg Op12 No1 pitch entropy: {grieg_pitch_entropy}")
print(f"Liszt S172 No4 pitch entropy: {liszt_pitch_entropy}")
print("-"*50)

bwv_941_pitch_range = calculate_pitch_range(BWV_941_MIDI)
grieg_pitch_range = calculate_pitch_range(GRIEG_OP12_NO1_MIDI)
liszt_pitch_range = calculate_pitch_range(LISZT_S172_NO4_MIDI)
print("-"*50)

print(f"BWV 941 pitch range: {bwv_941_pitch_range}")
print(f"Grieg Op12 No1 pitch range: {grieg_pitch_range}")
print(f"Liszt S172 No4 pitch range: {liszt_pitch_range}")

bwv_941_average_pitch = calculate_average_pitch(BWV_941_MIDI)
grieg_average_pitch = calculate_average_pitch(GRIEG_OP12_NO1_MIDI)
liszt_average_pitch = calculate_average_pitch(LISZT_S172_NO4_MIDI)
print("-"*50)

print(f"BWV 941 average pitch: {bwv_941_average_pitch}")
print(f"Grieg Op12 No1 average pitch: {grieg_average_pitch}")
print(f"Liszt S172 No4 average pitch: {liszt_average_pitch}")