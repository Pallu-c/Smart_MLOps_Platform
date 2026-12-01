import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile, unittest
from services.parsers import load_table

class BasketParserTests(unittest.TestCase):
    def test_fixed_width_market_basket_csv_is_detected_and_first_row_kept(self):
        rows = [
            ["shrimp", "almonds", "avocado", "vegetables mix", "green grapes", "whole weat flour"],
            ["burgers", "meatballs", "eggs", "", "", ""],
            ["chutney", "", "", "", "", ""],
            ["turkey", "avocado", "", "", "", ""],
        ]
        # Repeat sparse rows enough to exercise the conservative basket heuristic.
        rows = rows + [["item_a", "item_b" if i % 2 else "", "", "", "", ""] for i in range(30)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "Market_Basket_Optimisation.csv"
            path.write_text("\n".join(",".join(r) for r in rows), encoding="utf-8")
            frame = load_table(path)
            self.assertEqual(frame.attrs.get("data_mode"), "market_basket")
            self.assertEqual(frame.iloc[0, 0], "shrimp")
            self.assertGreaterEqual(len(frame), len(rows))

if __name__ == "__main__": unittest.main()
