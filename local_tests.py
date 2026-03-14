import features

BWV_941_MIDI = "midis/bwv_941.mid"
GRIEG_OP12_NO1_MIDI = "midis/grieg_op12_no1.mid"
LISZT_S172_NO4_MIDI = "midis/liszt_s172_no4.mid"

bwv_941_playing_speed = features.calculate_playing_speed(BWV_941_MIDI)
grieg_playing_speed = features.calculate_playing_speed(GRIEG_OP12_NO1_MIDI)
liszt_playing_speed = features.calculate_playing_speed(LISZT_S172_NO4_MIDI)

print(f"BWV 941 playing speed: {bwv_941_playing_speed}")
print(f"Grieg Op12 No1 playing speed: {grieg_playing_speed}")
print(f"Liszt S172 No4 playing speed: {liszt_playing_speed}")
print("-"*50)

bwv_941_pitch_entropy = features.calculate_pitch_entropy(BWV_941_MIDI)
grieg_pitch_entropy = features.calculate_pitch_entropy(GRIEG_OP12_NO1_MIDI)
liszt_pitch_entropy = features.calculate_pitch_entropy(LISZT_S172_NO4_MIDI)

print(f"BWV 941 pitch entropy: {bwv_941_pitch_entropy}")
print(f"Grieg Op12 No1 pitch entropy: {grieg_pitch_entropy}")
print(f"Liszt S172 No4 pitch entropy: {liszt_pitch_entropy}")
print("-"*50)

bwv_941_pitch_range = features.calculate_pitch_range(BWV_941_MIDI)
grieg_pitch_range = features.calculate_pitch_range(GRIEG_OP12_NO1_MIDI)
liszt_pitch_range = features.calculate_pitch_range(LISZT_S172_NO4_MIDI)
print("-"*50)

print(f"BWV 941 pitch range: {bwv_941_pitch_range}")
print(f"Grieg Op12 No1 pitch range: {grieg_pitch_range}")
print(f"Liszt S172 No4 pitch range: {liszt_pitch_range}")

bwv_941_average_pitch = features.calculate_average_pitch(BWV_941_MIDI)
grieg_average_pitch = features.calculate_average_pitch(GRIEG_OP12_NO1_MIDI)
liszt_average_pitch = features.calculate_average_pitch(LISZT_S172_NO4_MIDI)
print("-"*50)

print(f"BWV 941 average pitch: {bwv_941_average_pitch}")
print(f"Grieg Op12 No1 average pitch: {grieg_average_pitch}")
print(f"Liszt S172 No4 average pitch: {liszt_average_pitch}")