from pathlib import Path

import numpy as np

from paperscan.intake.tables import cell_name, col_number, decimals_of, numeric_series, read_workbook

from .helpers import column, write_xlsx


def test_cell_names_round_trip():
    assert cell_name(7, 4) == "D7" and cell_name(1, 28) == "AB1" and col_number("AB") == 28


def test_decimals_ignore_floating_point_noise():
    assert decimals_of("1.0576140000000001") == 6  # how Excel stores 1.057614
    assert decimals_of("1.0496799999999999") == 5  # 1.04968: a trailing zero is not stored
    assert decimals_of("1.4200000000000001E-2") == 4
    assert decimals_of("10") == 0 and decimals_of("6.25") == 2 and decimals_of("1e-05") == 5


def test_decimals_of_text_formats_keep_trailing_zeros():
    assert decimals_of("1.049680", keep_trailing_zeros=True) == 6
    assert decimals_of("3.50e-2", keep_trailing_zeros=True) == 4


def test_xlsx_cells_series_and_headers(tmp_path):
    cells = column([("raw", "1.0576140000000001"), 2.5, 3.25, 4.0, 5.125, 6.5, 7.75], col=4, first_row=7, header="alpha")
    cells[(5, 4)] = "WT - 0.4%"
    cells.update(column(["x", 1, 2], col=6))  # too short to be a series
    cells[(20, 2)] = "=RAND()"
    wb = read_workbook(write_xlsx(tmp_path / "t.xlsx", {"Figure 6": cells}, creator="Andrew"))
    assert wb.error is None and wb.meta["creator"] == "Andrew" and wb.sheets[0].name == "Figure 6"
    assert wb.sheets[0].cells[(20, 2)].formula == "RAND()"
    series = numeric_series(wb)
    assert len(series) == 1
    s = series[0]
    assert s.orient == "column" and s.ref(0, 6) == "D7:D13" and s.header == "WT - 0.4% / alpha"
    assert s.values[0] == 1.057614 and s.decimals.tolist() == [6, 1, 2, 0, 3, 1, 2]


def test_block_series_reads_adjacent_columns_row_by_row(tmp_path):
    cells = {}
    for r in range(8):
        for c in range(3):
            cells[(r + 2, c + 2)] = r * 3 + c + 0.5
    wb = read_workbook(write_xlsx(tmp_path / "b.xlsx", {"S": cells}))
    block = [s for s in numeric_series(wb) if s.orient == "block"]
    assert len(block) == 1 and block[0].values.tolist() == [i + 0.5 for i in range(24)]
    assert block[0].ref(0, 23).startswith("B2:D9")


def test_csv_keeps_written_precision(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("id,score\n" + "\n".join(f"{i},{1.5 + i:.3f}" for i in range(8)) + "\n")
    wb = read_workbook(p)
    cols = [s for s in numeric_series(wb) if s.orient == "column"]
    assert len(cols) == 2 and np.all(cols[1].decimals == 3) and cols[1].ref(0, 7) == "B2:B9"


def test_unreadable_file_reports_an_error(tmp_path):
    p = tmp_path / "bad.xlsx"
    p.write_bytes(b"not a zip")
    assert read_workbook(p).error


def test_old_excel_format_is_read():
    wb = read_workbook(Path(__file__).parent / "data" / "tiny.xls")
    assert wb.error is None and [(s.name, s.state) for s in wb.sheets] == [("Fig 2B", "visible"), ("old", "hidden")]
    sheet = wb.sheets[0]
    assert sheet.cells[(1, 2)].text == "Latency (ms)" and (sheet.cells[(4, 2)].raw, sheet.cells[(5, 2)].raw) == ("9.072", "153.7")
    series = [s for s in numeric_series(wb) if s.orient == "column"]
    assert len(series) == 1 and series[0].header == "Latency (ms)" and series[0].decimals.tolist() == [1, 2, 3, 1, 1, 2, 2, 2]
