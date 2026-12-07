"""Check strict FEN placement scoring, board orientation, and paired coverage."""

import unittest

from competition.muse_chess.score import canonicalize_piece_placement, score_board, score_run

PLACEMENT = "r6k/8/2p5/8/4N3/8/8/K7"
ROTATED = "7K/8/8/3N4/8/5p2/8/k6r"
EMPTY = "8/8/8/8/8/8/8/8"
ROW = {
    "id": "position-a",
    "image": "example.png",
    "image_sha256": "a" * 64,
    "piece_placement": PLACEMENT,
    "orientation": "black",
    "theme": "chessnut",
    "group": "familiar",
    "split": "test",
}


class ScoreBoardTest(unittest.TestCase):
    def test_canonicalizes_contiguous_empty_runs_without_changing_piece_color(self):
        equivalent = "r33k/44/2p23/8/13N12/62/35/K34"
        self.assertEqual(canonicalize_piece_placement(equivalent), PLACEMENT)
        self.assertTrue(score_board(PLACEMENT, f"  {equivalent}\n")["exact"])
        wrong_color = score_board(PLACEMENT, PLACEMENT.replace("N", "n"))
        self.assertTrue(wrong_color["parse"])
        self.assertFalse(wrong_color["exact"])
        self.assertEqual(wrong_color["squares_correct"], 63)
        self.assertEqual(wrong_color["occupied_correct"], 4)
        self.assertEqual(wrong_color["empty_correct"], 59)

    def test_refuses_non_placement_text_without_awarding_empty_squares(self):
        invalid = (
            "",
            "8/8/8/8/8/8/8",
            "8/8/8/8/8/8/8/7",
            "8/8/8/8/8/8/8/81",
            "8/8/8/8/8/8/8/80",
            "8/8/8/8/8/8/8/9",
            "8/8/8/8/8/8/8/7x",
            "8/8/8/8/8/8/8/７K",
            f"```fen\n{PLACEMENT}\n```",
            f"{PLACEMENT} w - - 0 1",
            f"FEN: {PLACEMENT}",
            f"{PLACEMENT}\n{PLACEMENT}",
        )
        for text in invalid:
            with self.subTest(text=text):
                scored = score_board(PLACEMENT, text)
                self.assertFalse(scored["parse"])
                self.assertFalse(scored["exact"])
                self.assertEqual(scored["squares_correct"], 0)
                self.assertEqual(scored["occupied_correct"], 0)
                self.assertEqual(scored["empty_correct"], 0)

    def test_uses_gold_coordinates_even_when_image_is_black_oriented(self):
        gold_rows = [ROW]
        before = [{"id": ROW["id"], "text": ROTATED}]
        after = [{"id": ROW["id"], "text": PLACEMENT}]
        report = score_run(gold_rows, after, before)
        self.assertEqual(report["base"]["orientations"]["black"]["exact"]["correct"], 0)
        self.assertEqual(report["candidate"]["orientations"]["black"]["exact"]["correct"], 1)
        self.assertEqual(report["paired"]["orientations"]["black"]["wrong_to_right"], 1)


class ScoreRunTest(unittest.TestCase):
    def test_reports_micro_square_accuracy_and_paired_deltas_by_id(self):
        rows = [ROW, {**ROW, "id": "position-b", "orientation": "white", "group": "unseen_style", "theme": "fantasy"}]
        color_error = PLACEMENT.replace("N", "n")
        base = [{"id": "position-a", "text": color_error}, {"id": "position-b", "text": PLACEMENT}]
        candidate = [{"id": "position-b", "text": ""}, {"id": "position-a", "text": PLACEMENT}]
        report = score_run(rows, candidate, base)
        self.assertEqual(report["candidate"]["overall"]["count"], 2)
        self.assertEqual(report["candidate"]["overall"]["parse"], {"correct": 1, "rate": 0.5})
        self.assertEqual(report["candidate"]["overall"]["squares"], {"correct": 64, "count": 128, "rate": 0.5})
        self.assertEqual(report["candidate"]["overall"]["occupied"], {"correct": 5, "count": 10, "rate": 0.5})
        self.assertEqual(report["candidate"]["groups"]["unseen_style"]["empty"]["correct"], 0)
        self.assertEqual(report["base"]["overall"]["occupied"]["correct"], 9)
        self.assertEqual(report["paired"]["overall"]["wrong_to_right"], 1)
        self.assertEqual(report["paired"]["overall"]["right_to_wrong"], 1)
        self.assertEqual(report["paired"]["groups"]["familiar"]["net_correct_delta"], 1)
        self.assertEqual(report["paired"]["orientations"]["white"]["net_correct_delta"], -1)
        self.assertEqual([case["id"] for case in report["cases"]], ["position-a", "position-b"])

    def test_micro_counts_follow_gold_occupancy_and_false_positives(self):
        rows = [ROW, {**ROW, "id": "position-b", "piece_placement": EMPTY}]
        predictions = [
            {"id": "position-a", "text": PLACEMENT.replace("/8/", "/7P/", 1)},
            {"id": "position-b", "text": EMPTY},
        ]
        metrics = score_run(rows, predictions)["candidate"]["overall"]
        self.assertEqual(metrics["squares"]["correct"], 127)
        self.assertEqual(metrics["occupied"], {"correct": 5, "count": 5, "rate": 1.0})
        self.assertEqual(metrics["empty"]["correct"], 122)

    def test_refuses_missing_extra_and_duplicate_ids_for_either_arm(self):
        valid = {"id": ROW["id"], "text": PLACEMENT}
        for predictions in ([], [valid, valid], [valid, {"id": "unknown", "text": PLACEMENT}]):
            with self.subTest(predictions=predictions):
                with self.assertRaisesRegex(ValueError, "prediction|ID"):
                    score_run([ROW], predictions)
                with self.assertRaisesRegex(ValueError, "prediction|ID"):
                    score_run([ROW], [valid], predictions)
        with self.assertRaisesRegex(ValueError, "Duplicate gold ID"):
            score_run([ROW, ROW], [valid])


if __name__ == "__main__":
    unittest.main()
