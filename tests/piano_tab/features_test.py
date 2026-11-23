from pathlib import Path
from music21 import converter
import json
from piano_tab.extraction.features.tabular.chiu_chen import *
import pytest

PIANO_TAB_TESTS_DIR = Path(__file__).parent
MIDI_FIXTURE_DIR = PIANO_TAB_TESTS_DIR / f"fixtures/ground_truth_mid/"
GROUND_TRUTH_PATH = PIANO_TAB_TESTS_DIR / f"fixtures/ground_truth.json"

class TestFeatures:
    @staticmethod
    def load_pieces(quantized: bool) -> dict:
        with open(GROUND_TRUTH_PATH, encoding="utf-8") as file:
            pieces = json.load(file)

        if quantized:
            return [
                {
                    "piece": piece["name"],
                    "difficulty": piece["difficulty"],
                    "score": converter.parse(
                        MIDI_FIXTURE_DIR / Path(f"{piece["name"]}.mid"),
                        quantizePost=True,
                        quarterLengthDivisors=(8,),
                        forceSource=True
                    ).stripTies(),
                    "expected": piece["expected"]
                }
                for piece in pieces
            ]

        return [
            {
                "piece": piece["name"],
                "difficulty": piece["difficulty"],
                "score": converter.parse(
                    MIDI_FIXTURE_DIR / Path(f"{piece["name"]}.mid"),
                    quantizePost=False,
                    forceSource=True
                ).stripTies(),
                "expected": piece["expected"]
            }
            for piece in pieces
        ]

    def test_playing_speed(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            playing_speed = PlayingSpeedFeature(piece["score"]).extract()
            assert round(playing_speed, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["playing_speed"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            playing_speed = PlayingSpeedFeature(piece["score"]).extract()
            assert round(playing_speed, 5) == pytest.approx(float(piece["expected"]["quantized"]["playing_speed"]))

    def test_pitch_entropy(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            pitch_entropy = PitchEntropyFeature(piece["score"]).extract()
            assert round(pitch_entropy, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["pitch_entropy"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            pitch_entropy = PitchEntropyFeature(piece["score"]).extract()
            assert round(pitch_entropy, 5) == pytest.approx(float(piece["expected"]["quantized"]["pitch_entropy"]))

    def test_pitch_range(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            pitch_range = PitchRangeFeature(piece["score"]).extract()
            assert pitch_range == int(piece["expected"]["non_quantized"]["pitch_range"])

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            pitch_range = PitchRangeFeature(piece["score"]).extract()
            assert pitch_range == int(piece["expected"]["quantized"]["pitch_range"])

    def test_average_pitch(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            average_pitch = AveragePitchFeature(piece["score"]).extract()
            assert round(average_pitch, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["average_pitch"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            average_pitch = AveragePitchFeature(piece["score"]).extract()
            assert round(average_pitch, 5) == pytest.approx(float(piece["expected"]["quantized"]["average_pitch"]))

    def test_bpm_per_quarter(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            bpm = BPMPerQuarterFeature(piece["score"]).extract()
            assert bpm == pytest.approx(float(piece["expected"]["non_quantized"]["BPM"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            bpm = BPMPerQuarterFeature(piece["score"]).extract()
            assert bpm == pytest.approx(float(piece["expected"]["quantized"]["BPM"]))

    def test_average_note_duration(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            average_note_duration = AverageNoteDurationFeature(piece["score"]).extract()
            assert round(average_note_duration, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["average_note_duration"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            average_note_duration = AverageNoteDurationFeature(piece["score"]).extract()
            assert round(average_note_duration, 5) == pytest.approx(float(piece["expected"]["quantized"]["average_note_duration"]))

    def test_shortest_rhythm_value(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            shortest_rhythm_value = ShortestRhythmValueFeature(piece["score"]).extract()
            assert round(shortest_rhythm_value, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["shortest_rhythm_value"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            shortest_rhythm_value = ShortestRhythmValueFeature(piece["score"]).extract()
            assert round(shortest_rhythm_value, 5) == pytest.approx(float(piece["expected"]["quantized"]["shortest_rhythm_value"]))

    def test_duration_deviation(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            duration_deviation = NoteDurationDeviationFeature(piece["score"]).extract()
            assert round(duration_deviation, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["duration_deviation"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            duration_deviation = NoteDurationDeviationFeature(piece["score"]).extract()
            assert round(duration_deviation, 5) == pytest.approx(float(piece["expected"]["quantized"]["duration_deviation"]))

    def test_pitch_value_deviation(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            pitch_value_deviation = PitchValueDeviationFeature(piece["score"]).extract()
            assert round(pitch_value_deviation, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["pitch_value_deviation"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            pitch_value_deviation = PitchValueDeviationFeature(piece["score"]).extract()
            assert round(pitch_value_deviation, 5) == pytest.approx(float(piece["expected"]["quantized"]["pitch_value_deviation"]))

    def test_pitch_class_deviation(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            pitch_class_deviation = PitchClassDeviationFeature(piece["score"]).extract()
            assert round(pitch_class_deviation, 5) == pytest.approx(float(piece["expected"]["non_quantized"]["pitch_class_deviation"]))

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            pitch_class_deviation = PitchClassDeviationFeature(piece["score"]).extract()
            assert round(pitch_class_deviation, 5) == pytest.approx(float(piece["expected"]["quantized"]["pitch_class_deviation"]))

    def test_key_signature(self):
        non_quantized_pieces = TestFeatures.load_pieces(quantized=False)
        for piece in non_quantized_pieces:
            key_signature = KeySignatureFeature(piece["score"]).extract()
            assert key_signature == int(piece["expected"]["non_quantized"]["key_signature"])

        quantized_pieces = TestFeatures.load_pieces(quantized=True)
        for piece in quantized_pieces:
            key_signature = KeySignatureFeature(piece["score"]).extract()
            assert key_signature == int(piece["expected"]["quantized"]["key_signature"])

