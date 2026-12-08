"""Add source notes and readable formatting outside the plotted chart ranges."""
from copy import copy
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import openpyxl
from openpyxl.styles import Font, Alignment


root = Path(__file__).resolve().parent
sources = {
    "package.xlsx": ("clip_zeroshot/prompts.json, val_accuracy for three prompt pairs. N=10000.", "0.00%"),
    "package2.xlsx": ("clip_zeroshot/metrics.csv, ROC AUC for clip_raw/res/fft on jpeg_q90/q70/q50.", "0.000"),
    "package3.xlsx": ("clip_zeroshot/metrics.csv, ROC AUC for clip_raw/res/fft on blur_s0.5/s1.0/s1.5.", "0.000"),
    "package4.xlsx": ("clip_zeroshot/metrics.csv, accuracy for clip_raw/res/fft on othergen_a/b. N=5000 each.", "0.00%"),
}
with ZipFile(root / "candidate.pptx") as original:
    with ZipFile(root / "candidate-sourced.pptx", "w") as result:
        for item in original.infolist():
            data = original.read(item.filename)
            if item.filename.endswith(".xlsx"):
                name = Path(item.filename).name
                note, number_format = sources[name]
                book = openpyxl.load_workbook(BytesIO(data))
                for sheet in book:
                    for row in sheet:
                        for cell in row:
                            font = copy(cell.font)
                            font.name = "Tahoma"
                            font.sz = 12
                            cell.font = font
                            if isinstance(cell.value, float):
                                cell.number_format = number_format
                    for column in range(1, sheet.max_column + 1):
                        sheet.column_dimensions[openpyxl.utils.get_column_letter(column)].width = 24
                    if sheet.max_column == 2:
                        sheet.column_dimensions["B"].width = 70
                    source_row = sheet.max_row + 2
                    sheet.cell(source_row, 1, "Source")
                    sheet.cell(source_row, 2, note)
                    if sheet.max_column > 2:
                        sheet.merge_cells(start_row=source_row, start_column=2,
                                          end_row=source_row, end_column=sheet.max_column)
                    for col in (1, 2):
                        sheet.cell(source_row, col).font = Font(name="Tahoma", size=11)
                        sheet.cell(source_row, col).alignment = Alignment(wrap_text=True, vertical="top")
                    sheet.row_dimensions[source_row].height = 55
                stream = BytesIO()
                book.save(stream)
                data = stream.getvalue()
            result.writestr(item, data)
