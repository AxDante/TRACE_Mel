import re
import xml.etree.ElementTree as ET
from typing import Optional, Tuple

from score_rounding import round_score

FOV_MM = 20.0


def _find_text(root, tag: str):
    el = root.find(tag)
    if el is None or el.text is None:
        return None
    return el.text.strip()


def _int(value):
    if value is None:
        return None
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return None


def _float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def diameter_proxy_from_mm(diameter_mm: float | int | None, fov_mm: float = FOV_MM):
    diam = _float(diameter_mm)
    if diam is None:
        return None
    return round_score(max(1.0, min(5.0, 1.0 + (diam / fov_mm) * 4.0)))


def tds_from_components(A, B, C, D):
    if None in (A, B, C, D):
        return None
    return round_score(float(A) * 1.3 + float(B) * 0.1 + float(C) * 0.5 + float(D) * 0.5)


def _repair_abcd_xml(xml_str: str) -> str:
    # Gemma4 and similar thinking models sometimes drop </DIAMETER> when it
    # is the last child before </ABCD_ANALYSIS>, producing two consecutive
    # closing tags that the model elides. Insert the missing tag.
    xml_str = xml_str.replace("</ASYMMY_ANALYSIS>", "</ASYMMETRY>")
    xml_str = xml_str.replace("</ASYMMYETRY>", "</ASYMMETRY>")
    if "<DIAMETER>" in xml_str and "</DIAMETER>" not in xml_str:
        xml_str = xml_str.replace("</ABCD_ANALYSIS>", "</DIAMETER>\n</ABCD_ANALYSIS>")
    return xml_str


def parse_abcd_xml(raw_text: str) -> Tuple[Optional[dict], Optional[str]]:
    text = re.sub(r"```[a-zA-Z]*\n?", "", raw_text).strip()
    matches = list(re.finditer(r"<ABCD_ANALYSIS>.*?</ABCD_ANALYSIS>", text, re.DOTALL))
    if not matches:
        return None, "No <ABCD_ANALYSIS> block found in response"

    last_error = None
    for match in matches:
        xml_str = match.group(0)
        try:
            root = ET.fromstring(xml_str)
        except ET.ParseError as exc:
            xml_str = _repair_abcd_xml(xml_str)
            try:
                root = ET.fromstring(xml_str)
            except ET.ParseError as repaired_exc:
                last_error = f"XML parse error: {repaired_exc}"
                continue

        asym = root.find("ASYMMETRY")
        border = root.find("BORDER")
        color = root.find("COLOR")
        diff = root.find("DIFFERENTIAL_STRUCTURES")
        diam = root.find("DIAMETER")

        parsed = {
            "A": _int(_find_text(asym, "score")) if asym is not None else None,
            "B": _int(_find_text(border, "score")) if border is not None else None,
            "C": _int(_find_text(color, "score")) if color is not None else None,
            "white": _int(_find_text(color, "white")) if color is not None else None,
            "red": _int(_find_text(color, "red")) if color is not None else None,
            "light_brown": _int(_find_text(color, "light_brown")) if color is not None else None,
            "dark_brown": _int(_find_text(color, "dark_brown")) if color is not None else None,
            "blue_gray": _int(_find_text(color, "blue_gray")) if color is not None else None,
            "black": _int(_find_text(color, "black")) if color is not None else None,
            "pigment_network": _int(_find_text(diff, "pigment_network")) if diff is not None else None,
            "branched_streaks": _int(_find_text(diff, "branched_streaks")) if diff is not None else None,
            "dots": _int(_find_text(diff, "dots")) if diff is not None else None,
            "aggregated_globules": _int(_find_text(diff, "aggregated_globules")) if diff is not None else None,
            "structureless_areas": _int(_find_text(diff, "structureless_areas")) if diff is not None else None,
            "D_diff_structs": _int(_find_text(diff, "score")) if diff is not None else None,
            "estimated_diameter_mm": _float(_find_text(diam, "estimated_mm")) if diam is not None else None,
        }

        missing = [k for k in ("A", "B", "C", "D_diff_structs") if parsed[k] is None]
        if missing:
            last_error = f"Missing required fields: {missing}"
            continue
        return parsed, None

    return None, last_error or "No parseable <ABCD_ANALYSIS> block found"


def compute_derived(parsed: dict, measured_diameter_mm: float | int | None = None) -> dict:
    A = parsed["A"]
    B = parsed["B"]
    C = parsed["C"]
    D = parsed["D_diff_structs"]
    diam = measured_diameter_mm if measured_diameter_mm is not None else parsed.get("estimated_diameter_mm")

    tds_diff = tds_from_components(A, B, C, D)

    d_proxy = diameter_proxy_from_mm(diam)
    tds_diam = tds_from_components(A, B, C, d_proxy)

    result = {
        **parsed,
        "TDS_diff_structs": tds_diff,
        "D_diameter_proxy": d_proxy,
        "TDS_diameter": tds_diam,
    }
    if measured_diameter_mm is not None:
        result["provided_diameter_mm"] = _float(measured_diameter_mm)
        result["diameter_source"] = "provided"
    elif parsed.get("estimated_diameter_mm") is not None:
        result["diameter_source"] = "estimated"
    else:
        result["diameter_source"] = None
    return result


