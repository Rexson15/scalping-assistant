import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from replay_adaptive_paper import _write_events_xlsx


class ReplayAdaptivePaperTests(unittest.TestCase):
    def test_xlsx_keeps_numeric_columns_numeric_and_sets_column_layout(self):
        event = {
            "timestamp": "2026-11-26 10:18:00",
            "event": "PAPER_BUY",
            "index": "SENSEX",
            "symbol": "SENSEX26NOV84400CE",
            "expiry": "2026-11-26",
            "option_type": "CE",
            "lots": "2",
            "price": "181.25",
            "stop": "172.85",
            "target_1": "189.65",
            "target_2": "198.05",
            "exit_reason": "",
            "points_captured": "",
            "pnl_inr": "",
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_file = Path(temporary_directory) / "events.xlsx"
            _write_events_xlsx(output_file, [event])

            with ZipFile(output_file) as workbook:
                sheet = ElementTree.fromstring(
                    workbook.read("xl/worksheets/sheet1.xml")
                )

        namespace = {
            "x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        }
        cells = {
            cell.attrib["r"]: cell
            for cell in sheet.findall(".//x:sheetData/x:row/x:c", namespace)
        }
        self.assertEqual(cells["G2"].findtext("x:v", namespaces=namespace), "2")
        self.assertEqual(cells["G2"].attrib["s"], "3")
        self.assertEqual(
            cells["H2"].findtext("x:v", namespaces=namespace),
            "181.25",
        )
        self.assertNotIn("t", cells["H2"].attrib)
        self.assertEqual(
            cells["B2"].findtext("x:is/x:t", namespaces=namespace),
            "PAPER_BUY",
        )
        self.assertEqual(
            sheet.find("x:autoFilter", namespace).attrib["ref"],
            "A1:N2",
        )


if __name__ == "__main__":
    unittest.main()
