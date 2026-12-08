"""Refresh numeric chart caches from the exact embedded worksheet values."""
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile


root = Path(__file__).resolve().parent
ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
      "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
for prefix, uri in [("c", ns["c"]), ("a", "http://schemas.openxmlformats.org/drawingml/2006/main"),
                    ("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")]:
    ET.register_namespace(prefix, uri)

with ZipFile(root / "candidate-sourced.pptx") as original:
    replacements = {}
    for index in range(2, 6):
        chart_name = f"ppt/slides/charts/chart{index}.xml"
        book_name = "package" + (str(index - 1) if index > 2 else "") + ".xlsx"
        with ZipFile(BytesIO(original.read("ppt/slides/charts/embeddings/" + book_name))) as book:
            sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
        cells = {cell.attrib["r"]: cell.find("s:v", ns).text
                 for cell in sheet.findall(".//s:c", ns) if cell.find("s:v", ns) is not None}
        chart = ET.fromstring(original.read(chart_name))
        for reference in chart.findall(".//c:numRef", ns):
            formula = reference.find("c:f", ns).text
            match = re.search(r"\$(\w+)\$(\d+):\$\w+\$(\d+)", formula)
            if match is None:
                raise ValueError(formula)
            column, start, end = match.groups()
            for point in reference.findall("c:numCache/c:pt", ns):
                row = int(start) + int(point.attrib["idx"])
                if row > int(end):
                    raise ValueError(formula)
                point.find("c:v", ns).text = cells[column + str(row)]
        replacements[chart_name] = ET.tostring(chart, encoding="utf-8", xml_declaration=True)
    with ZipFile(root / "candidate-ready.pptx", "w") as output:
        for item in original.infolist():
            output.writestr(item, replacements.get(item.filename, original.read(item.filename)))
