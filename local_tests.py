from features import FeatureExtractor
import logging

logging.basicConfig(filename="extraction.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

BWV_941_MIDI = "midis/bwv_941.mid"
GRIEG_OP12_NO1_MIDI = "midis/grieg_op12_no1.mid"
LISZT_S172_NO4_MIDI = "midis/liszt_s172_no4.mid"

bwv_941 = FeatureExtractor(BWV_941_MIDI, (4,3))
grieg_op_12_no1 = FeatureExtractor(GRIEG_OP12_NO1_MIDI, (4,3))
liszt_s172_no4 = FeatureExtractor(LISZT_S172_NO4_MIDI, (4,3))

print(f"BWV 941{bwv_941.calc_all_features()}")
print(f"GRIEG OP12 NO1: {grieg_op_12_no1.calc_all_features()}")
print(f"LISZT S172 NO4: {liszt_s172_no4.calc_all_features()}")