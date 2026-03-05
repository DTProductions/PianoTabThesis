from music21 import converter, tempo

def calculate_playing_speed(midi_file):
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
    
def log_to_file(content):
    print(content)

bwv_941_playing_speed = calculate_playing_speed("midis/bwv_941.mid")
grieg_playing_speed = calculate_playing_speed("midis/grieg_op12_no1.mid")
liszt_playing_speed = calculate_playing_speed("midis/liszt_s172_no4.mid")

print(f"BWV 941 playing speed: {bwv_941_playing_speed}")
print(f"Grieg Op12 No1 playing speed: {grieg_playing_speed}")
print(f"Liszt S172 No4 playing speed: {liszt_playing_speed}")