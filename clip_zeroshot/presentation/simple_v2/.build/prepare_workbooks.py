"""Keep embedded chart data readable and numeric caches aligned."""
from copy import copy
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import openpyxl
from openpyxl.styles import Alignment, Font

root = Path(__file__).resolve().parent
sources = [
    "clip_zeroshot/metrics.csv, accuracy for clip_raw/res/fft on clean test, N=20000.",
    "clip_zeroshot/metrics.csv, clip_raw accuracy on clean, JPEG 90/70/50 and blur 0.5/1.0/1.5.",
    "clip_zeroshot/metrics.csv, clip_raw accuracy on OtherGen A/B, N=5000 each.",
]
ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
      "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
for prefix, uri in [("c", ns["c"]), ("a", "http://schemas.openxmlformats.org/drawingml/2006/main"),
                    ("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")]:
    ET.register_namespace(prefix, uri)

with ZipFile(root / "candidate.pptx") as original:
    replacements = {}
    for index, source in enumerate(sources, 1):
        name = "package" + (str(index) if index > 1 else "") + ".xlsx"
        book_path = "ppt/slides/charts/embeddings/" + name
        book = openpyxl.load_workbook(BytesIO(original.read(book_path)))
        for sheet in book:
            for row in sheet:
                for cell in row:
                    font = copy(cell.font)
                    font.name = "Tahoma"
                    font.sz = 12
                    cell.font = font
                    if isinstance(cell.value, float):
                        cell.number_format = "0.00%"
            sheet.column_dimensions["A"].width = 26
            sheet.column_dimensions["B"].width = 70
            source_row = sheet.max_row + 2
            sheet.cell(source_row, 1, "Source")
            sheet.cell(source_row, 2, source)
            for column in (1, 2):
                sheet.cell(source_row, column).font = Font(name="Tahoma", size=11)
                sheet.cell(source_row, column).alignment = Alignment(wrap_text=True, vertical="top")
            sheet.row_dimensions[source_row].height = 55
        stream = BytesIO()
        book.save(stream)
        replacements[book_path] = stream.getvalue()
        with ZipFile(BytesIO(stream.getvalue())) as workbook:
            sheet_xml = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        values = {cell.attrib["r"]: cell.find("s:v", ns).text
                  for cell in sheet_xml.findall(".//s:c", ns) if cell.find("s:v", ns) is not None}
        chart_path = f"ppt/slides/charts/chart{index}.xml"
        chart = ET.fromstring(original.read(chart_path))
        for ref in chart.findall(".//c:numRef", ns):
            match = re.search(r"\$(\w+)\$(\d+):\$\w+\$(\d+)", ref.find("c:f", ns).text)
            column, start, _ = match.groups()
            for point in ref.findall("c:numCache/c:pt", ns):
                point.find("c:v", ns).text = values[column + str(int(start) + int(point.attrib["idx"]))]
        replacements[chart_path] = ET.tostring(chart, encoding="utf-8", xml_declaration=True)
    with ZipFile(root / "candidate-ready.pptx", "w") as output:
        for info in original.infolist():
            output.writestr(info, replacements.get(info.filename, original.read(info.filename)))
