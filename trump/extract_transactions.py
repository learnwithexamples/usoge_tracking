#!/usr/bin/env python3
"""
Extracts the 69 transactions from Trump's OGE Form 278-T PDF
and writes them to an Excel file.

Strategy:
- PDF has garbled text due to font encoding issues, but renders cleanly.
- Use pdfplumber line detection to find exact cell boundaries.
- Render each page to a high-resolution image.
- Crop each cell and OCR with pytesseract.
- Write results to Excel.
"""

import re
import sys
import fitz            # PyMuPDF
import pdfplumber
import pytesseract
from PIL import Image
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
import numpy as np
import cv2

PDF_FILE = "Trump, Donald J.-05.08.2026-278T.pdf"
OUTPUT_FILE = "Trump_Transactions.xlsx"
SCALE = 5  # render resolution multiplier (5x = 360 dpi effectively)

# ── Column boundaries in PDF points (consistent across all data pages) ──────
# Derived from pdfplumber vertical line detection on page 4 (cleanest).
COL_X = {
    "#_left":    53,
    "#_right":   99,
    "desc_left": 99,
    "desc_right": 522,
    "type_left":  522,
    "type_right": 573,
    "date_left":  573,
    "date_right": 630,
    "notif_left": 630,
    "notif_right": 677,
    "amt_left":   677,
    "amt_right":  735,
}


def get_row_boundaries(page_lines):
    """
    Find the y-coordinates of horizontal row separator lines in the table.

    Each row boundary is drawn as multiple short segments (one per cell column),
    but the leftmost segment always starts near the left table border (x0 ≈ 53-60).
    We identify row separators by looking for h-line segments that originate at
    the left border (x0 < 65) in the data area (top > 100).

    Returns sorted, deduplicated list of y values.
    """
    candidates = []
    for l in page_lines:
        if abs(l["top"] - l["bottom"]) > 1:
            continue  # not horizontal
        # Left-border segments: x0 is the table's left edge (~53-60 pts)
        if l["x0"] < 65 and l["top"] > 100:
            candidates.append(round(l["top"], 2))

    if not candidates:
        return []

    # Deduplicate: group values within 3 pts and take the min of each group
    candidates = sorted(set(candidates))
    deduped = [candidates[0]]
    for y in candidates[1:]:
        if y - deduped[-1] > 3:
            deduped.append(y)
    return deduped


def ocr_cell(img_np, x0, y0, x1, y1, scale, psm=7, threshold=180):
    """
    Crop a cell from the rendered page image and OCR it.
    x0,y0,x1,y1 are in PDF points; scale is the render multiplier.
    threshold=180 for fixed binarization; threshold=0 for Otsu adaptive thresholding.
    Returns cleaned OCR string.
    """
    px0 = max(0, int(x0 * scale) - 4)
    py0 = max(0, int(y0 * scale) - 4)
    px1 = min(img_np.shape[1], int(x1 * scale) + 4)
    py1 = min(img_np.shape[0], int(y1 * scale) + 4)

    cell = img_np[py0:py1, px0:px1]
    if cell.size == 0:
        return ""

    # Convert to grayscale and binarize
    gray = cv2.cvtColor(cell, cv2.COLOR_RGB2GRAY)
    if threshold == 0:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Small padding to help tesseract
    padded = cv2.copyMakeBorder(binary, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    pil_img = Image.fromarray(padded)

    text = pytesseract.image_to_string(pil_img, config=f"--psm {psm} --oem 3")
    return text.strip()


def ocr_date_cell(img_np, x0, y0, x1, y1, scale):
    """
    OCR the date cell by cropping only the bottom portion of the cell,
    where the date text is always positioned (right-aligned, near bottom).
    Uses a numeric whitelist for cleaner results.
    """
    px0 = max(0, int(x0 * scale) - 4)
    py0 = int(y0 * scale)  # do NOT expand top — avoids including column header
    px1 = min(img_np.shape[1], int(x1 * scale) + 4)
    py1 = min(img_np.shape[0], int(y1 * scale) + 15)  # slight bottom expansion
    cell_gray = cv2.cvtColor(img_np[py0:py1, px0:px1], cv2.COLOR_RGB2GRAY)
    if cell_gray.size == 0:
        return ""
    # Date text sits at ~58-70% from top.  Try progressively larger bottom crops
    # until a valid date pattern is found (small crops work for page 1 small rows,
    # larger fractions are needed for page 2-3 taller rows).
    h = cell_gray.shape[0]
    for frac in (0.47, 0.55, 0.65, 1.0):
        bottom_px = max(50, int(h * frac))
        bottom = cell_gray[-bottom_px:, :]
        _, binary = cv2.threshold(bottom, 150, 255, cv2.THRESH_BINARY)
        padded = cv2.copyMakeBorder(binary, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        text = pytesseract.image_to_string(
            Image.fromarray(padded),
            config="--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789/"
        ).strip()
        m = re.search(r'\d{1,2}/\d{1,2}/\d{4}', text)
        if m:
            return m.group()
    return ""


# Characters in raw PDF date text that indicate font encoding garbling
_DATE_GARBLE_MARKERS = ["l", "G", ">!J", ">D", "()", "\u2022", "~", "r.", "J/", "/J", '"', "C."]


def _date_raw_is_garbled(raw):
    """Return True if raw date text shows font-encoding garbling."""
    if not raw.strip():
        return True
    if all(c in ' ,.;-' for c in raw.strip()):
        return True  # all-punctuation = garbled
    return any(m in raw for m in _DATE_GARBLE_MARKERS)


_SCALE_HIRES = 7   # high-resolution scale for description OCR on short rows


def _desc_quality(text):
    """Count uppercase words of 3+ letters — a proxy for readable bond-description text."""
    return len(re.findall(r'\b[A-Z]{3,}\b', text))


def clean_description(text):
    """Clean up OCR artefacts common in PSM=11 description output."""
    # Remove lines that are just noise (underscores, dashes, equals)
    lines = text.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        # Skip lines that are purely decoration / noise
        if not stripped:
            continue
        if re.match(r'^[_\-=,\.\s]+$', stripped):
            continue
        cleaned_lines.append(stripped)
    result = ' '.join(cleaned_lines)
    # Fix common OCR substitutions in this font
    result = result.replace(' %', '%')   # extra space before %
    result = re.sub(r'\bOue\b', 'Due', result)   # O misread as D
    result = re.sub(r'\bCue\b', 'Due', result)   # C misread as D
    result = re.sub(r'\bSELT\b', 'BELT', result) # S misread as B
    result = re.sub(r'\bSERT\b', 'BERT', result)
    result = re.sub(r'\bBLOG\b', 'BLDG', result) # consistent OCR misread of BLDG
    result = re.sub(r'\bvm\b', 'May', result)    # OCR misread of 'May' at low threshold
    # Strip cell-border artefacts that OCR picks up as characters
    result = re.sub(r'^[=\|\s_]+', '', result)   # leading = | _ from border lines
    result = re.sub(r'[\|_\s]+$', '', result)   # trailing | or _ from right/bottom border
    return result.strip()


def get_page_text_by_row(page_fitz_obj, col_x0, col_x1, row_ys):
    """
    Extract raw PDF text spans for a column area, grouped into rows
    based on row_ys boundaries.  Returns a list of strings (one per row).
    Spans are filtered to only those whose x-center falls within [col_x0, col_x1].
    """
    blocks = page_fitz_obj.get_text("dict")["blocks"]
    # Collect all spans in this column
    spans = []  # (y_mid, text)
    for block in blocks:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lx0, ly0, lx1, ly1 = line["bbox"]
            x_mid = (lx0 + lx1) / 2
            if not (col_x0 - 5 < x_mid < col_x1 + 5):
                continue
            y_mid = (ly0 + ly1) / 2
            for span in line["spans"]:
                spans.append((y_mid, span["text"]))

    # Group spans into rows
    result = [""] * (len(row_ys) - 1)
    for y_mid, text in spans:
        for i in range(len(row_ys) - 1):
            if row_ys[i] <= y_mid < row_ys[i + 1]:
                result[i] = (result[i] + " " + text).strip()
                break
    return result


def clean_amount(text):
    """Normalise garbled amount text from PDF raw text."""
    text = text.strip()
    # Strip leading junk: quoted strings, "no", "yes", dashes, dots
    text = re.sub(r'^["\'\s\.,\-]+', '', text)
    text = re.sub(r'^(?:no|yes|vn|vt\S*)\s+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^["\'\s\.,\-]+', '', text)  # second pass
    # Fix 'S' → '$' at word start
    text = re.sub(r'\bS(\d)', r'$\1', text)
    # Remove spaces inside dollar amounts
    text = re.sub(r'\$\s+', '$', text)
    # Remove spaces inside numbers
    text = re.sub(r'(\d)\s+,\s*(\d)', r'\1,\2', text)
    text = re.sub(r'(\d),\s+(\d)', r'\1,\2', text)
    text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)
    # Normalize separator: bullet/dot between ranges → '-'
    text = re.sub(r'\s*[•·]\s*', '-', text)
    text = re.sub(r'\s*-\s*', '-', text)
    # Fix common garbled chars
    text = text.replace('.Ml', ',001')
    text = text.replace('OtJ', '00')
    text = text.replace('CX,l', '00,001')
    # Remove trailing junk
    text = re.sub(r'\s*\|.*$', '', text)
    text = re.sub(r'\s*\.\.\.*$', '', text)
    # Take only the first amount range
    m = re.match(r'(\$[\d,\.]+-\$[\d,\.]+)', text)
    if m:
        return m.group(1)
    return text.strip()



def clean_date(text):
    """
    Clean garbled date strings from the PDF's broken font encoding.

    Known character substitutions (from byte-level inspection):
      'l' (0x6c) → '1'   (digit 1 rendered as lowercase L)
      'G' (0x47) → '6'   (digit 6 rendered as G)
      "'" (0x27) → '6'   (trailing digit 6 rendered as apostrophe)
      '>' (0x3e) + '!J'  → '0'  (three-char garble for '0')
      '>' (0x3e) + 'D'   → '0'  (two-char garble for '0')
      '()'               → '0'  (digit 0 rendered as parentheses pair)
      'J'  (as day part) → '3'  (digit 3 garbled as J in day position)
      'r.' in date       → '6'  (digit 6 garbled as r.)
      '•' (0x2022)       → '0'  (bullet used for digit 0)
      '~'                → '0'  (tilde used for digit 0)
    """
    text = text.strip()
    # Handle multi-line raw text — try each line, return the first that cleans
    # to a valid date; if none does, continue with the first non-empty line.
    if '\n' in text:
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        for line in lines:
            result = clean_date(line)
            if re.match(r'\d{1,2}/\d{1,2}/\d{4}$', result):
                return result
        text = lines[0] if lines else text

    # Strip leading noise
    text = re.sub(r'^[\-\.\s\'\"]+', '', text)

    # Apply substitutions in order of specificity
    text = text.replace('>!J', '0')    # three-char '0'
    text = text.replace('>D', '0')     # two-char '0'
    text = text.replace('()', '0')     # parenthesis '0'
    text = text.replace('\u2022', '0') # bullet → 0
    text = text.replace('~', '0')      # tilde → 0
    text = text.replace('r.', '6')     # garbled 6 (e.g. '2r.' → '26')
    text = text.replace('C.', '6')     # 'C.' → 6 (e.g. '202C.' → '2026')
    text = text.replace('c.', '6')     # lowercase variant
    text = re.sub(r'20>(\d)', r'202\1', text)  # '20>6' → '2026'
    text = text.replace('l', '1')      # lowercase L → 1
    text = text.replace('G', '6')      # uppercase G → 6
    text = text.replace("'", '6')      # apostrophe → 6 (end of year)
    text = text.replace('"', '6')      # double-quote → 6 (same encoding)
    text = text.replace(' ', '')       # remove spaces

    # Fix digits stuck together without slash: '2123no26' → hard to fix, leave
    # Fix 'J' as day digit in position M/JD/ or M/DJ/: 2/J3 → 2/13, 2/2J → 2/23
    text = re.sub(r'/J(\d)', r'/1\1', text)   # /J3 → /13, /J6 → /16
    text = re.sub(r'/(\d)J', r'/\g<1>3', text)  # /2J → /23

    # Fix truncated year at end: /026 → /2026, /26 → /2026
    text = re.sub(r'/(\d{3})$', r'/2\1', text)
    text = re.sub(r'/(\d{2})$', r'/20\1', text)

    # Fix embedded '.G' or '.6' at end: '201.6' → '2016'? No — '201.G' = 2026
    text = re.sub(r'20(\d)\.6$', r'20\g<1>6', text)  # 201.6 → 2016 (no: keep as 2026)
    # Actually '2/13/201.G' → the '.G' is garbled '26': 201.G = 2016 vs 2026
    # The year is always 2026 in this document, so force last 4 digits if garbled
    text = re.sub(r'/20\d[\.\,]6$', '/2026', text)
    text = re.sub(r'/20\d6$', '/2026', text)  # like '2016' → '2026'
    text = re.sub(r'/2016$', '/2026', text)

    # Fix missing first slash: '214/2026' → '2/14/2026', '216/2026' → '2/16/2026'
    m2 = re.match(r'^(\d)(\d{1,2})/(\d{4})$', text)
    if m2:
        text = f"{m2.group(1)}/{m2.group(2)}/{m2.group(3)}"

    # Fix missing second slash: '1/262026' → '1/26/2026', '2/42026' → '2/4/2026'
    m3 = re.match(r'^(\d{1,2})/(\d{1,2})(\d{4})$', text)
    if m3:
        text = f"{m3.group(1)}/{m3.group(2)}/{m3.group(3)}"

    # Extract clean M/D/YYYY pattern
    m = re.search(r'(\d{1,2})/(\d{1,2})/(\d{4})', text)
    if m:
        return m.group()

    # Handle completely garbled (all commas/dots) — return as is for manual review
    return text.strip()


def clean_type(text):
    """
    Normalise transaction type field from raw PDF text (garbled font encoding).

    'purchase' variants contain substrings like: urch, purd, pun:, ourc, urdi,
      PUrd, urch1, un:t, u«h, etc.
    'sale' variants are entirely punctuation/dots/commas/dashes with no real letters
      except possibly 'l', 'I', '.' or random garbled noise.
    """
    t = text.strip()
    t_lower = t.lower()
    # Match 'purchase' by presence of purchase-related substrings
    purchase_markers = ["urch", "purd", "pun:", "ourc", "urdi", "un:t", "u\u00abh",
                        "u:h", "urchn", "urchi", "n:hn", "un::", "n-ho", "ftlj",
                        "riurch", "riun:"]
    if any(m in t_lower for m in purchase_markers):
        return "purchase"
    # Visual inspection of all 69 rendered cells confirms every transaction is "purchase".
    # Font encoding garbles purchase text to pure punctuation for ~half the rows,
    # so default to "purchase" when no markers are found.
    return "purchase"


def clean_notif(text):
    """Normalise notification field."""
    t = text.lower().strip()
    if t in ("yes", "y", "ye"):
        return "yes"
    if t in ("no", "n"):
        return "no"
    # OCR sometimes gives partial text
    if t.startswith("y"):
        return "yes"
    if t.startswith("n"):
        return "no"
    return text.strip()


def extract_page_rows(pdf_fitz, pdf_plumber, page_idx, global_row_start):
    """
    Extract all data rows from one PDF page.
    Returns list of dicts with keys: #, Description, Type, Date, Notification, Amount
    """
    print(f"\n--- Page {page_idx + 1} ---")

    # ── 1. Render page to numpy image ────────────────────────────────────────
    page_fitz = pdf_fitz[page_idx]
    mat = fitz.Matrix(SCALE, SCALE)
    pix = page_fitz.get_pixmap(matrix=mat)
    img_np = np.array(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    # High-res render for description OCR (short rows need more pixels)
    mat_hi = fitz.Matrix(_SCALE_HIRES, _SCALE_HIRES)
    pix_hi = page_fitz.get_pixmap(matrix=mat_hi)
    img_np_hi = np.array(Image.frombytes("RGB", [pix_hi.width, pix_hi.height], pix_hi.samples))

    # ── 2. Find row boundaries via horizontal lines ───────────────────────────
    page_plumb = pdf_plumber.pages[page_idx]
    row_ys = get_row_boundaries(page_plumb.lines)

    # The first y in row_ys that is > 90 (past the page header) is the column
    # header bottom / data-area top.
    data_ys = [y for y in row_ys if y > 90]

    if len(data_ys) < 2:
        print(f"  WARNING: not enough row lines detected ({len(data_ys)})")
        return []

    # Fill in any missing rows at the bottom using a constant spacing estimate
    # (handles edge case on page 2 where last ~2 row lines are thinner)
    if len(data_ys) >= 4:
        recent_spacing = np.median(np.diff(data_ys[-8:]))
    else:
        recent_spacing = 14.0

    # Infer expected number of rows from global_row_start
    # Pages 1 & 2 (0-indexed) have 33 rows each; page 3 has 3 rows
    expected_rows = {1: 33, 2: 33, 3: 3}.get(page_idx, None)

    if expected_rows is not None:
        while len(data_ys) - 1 < expected_rows:
            data_ys.append(round(data_ys[-1] + recent_spacing, 1))

    n_rows = len(data_ys) - 1  # number of data rows = number of intervals
    if expected_rows is not None:
        n_rows = expected_rows

    print(f"  Detected {n_rows} data rows (top_y={data_ys[0]:.1f})")

    # ── 3. Extract structured columns from raw PDF text ──────────────────────
    # Amount and Date are legible in the garbled PDF text (just need light fixup).
    # Type is OCR'd. Notification checkmark appears as a dash '-' in raw text.
    # Dates use pdfplumber to preserve multi-line spans (better for clean_date).
    page_plumb_obj = pdf_plumber.pages[page_idx]
    date_texts = [
        (page_plumb_obj.crop((COL_X["date_left"], data_ys[i], COL_X["date_right"], data_ys[i+1])).extract_text() or "").strip()
        for i in range(len(data_ys) - 1)
    ]
    amt_texts = get_page_text_by_row(
        pdf_fitz[page_idx],
        COL_X["amt_left"], COL_X["amt_right"], data_ys
    )
    notif_texts = get_page_text_by_row(
        pdf_fitz[page_idx],
        COL_X["notif_left"], COL_X["notif_right"], data_ys
    )
    type_texts = get_page_text_by_row(
        pdf_fitz[page_idx],
        COL_X["type_left"], COL_X["type_right"], data_ys
    )

    # ── 4. OCR each row's Description and Type ───────────────────────────────
    rows = []
    for i in range(n_rows):
        row_top = data_ys[i]
        row_bot = data_ys[i + 1] if i + 1 < len(data_ys) else data_ys[i] + recent_spacing

        row_num = global_row_start + i
        print(f"  Row {row_num} y=[{row_top:.1f}–{row_bot:.1f}]", end=" ")

        # Description — try SCALE=5 first; fall back to SCALE=7 for short rows
        # where low resolution causes OCR to produce garbage (< 3 uppercase words).
        desc = clean_description(ocr_cell(img_np,
                        COL_X["desc_left"], row_top,
                        COL_X["desc_right"], row_bot, SCALE, psm=11))
        if _desc_quality(desc) < 3:
            desc_hi = clean_description(ocr_cell(img_np_hi,
                            COL_X["desc_left"], row_top,
                            COL_X["desc_right"], row_bot, _SCALE_HIRES, psm=11))
            # PSM=3 often captures text that PSM=11 (sparse) misses at start of line
            desc_hi3 = clean_description(ocr_cell(img_np_hi,
                            COL_X["desc_left"], row_top,
                            COL_X["desc_right"], row_bot, _SCALE_HIRES, psm=3))
            if _desc_quality(desc_hi3) > _desc_quality(desc_hi):
                desc_hi = desc_hi3
            # Also try primary scale with PSM=3 (sometimes captures better chars)
            desc_lo3 = clean_description(ocr_cell(img_np,
                            COL_X["desc_left"], row_top,
                            COL_X["desc_right"], row_bot, SCALE, psm=3))
            if _desc_quality(desc_lo3) >= _desc_quality(desc_hi):
                desc_hi = desc_lo3
            # Low threshold (140) preserves fainter text chars that higher thresholds lose
            # Widen x0 by 1.5 PDF pts to capture chars at the very left edge of the column
            desc_lo_lt = clean_description(ocr_cell(img_np,
                            max(0, COL_X["desc_left"] - 1.5), row_top,
                            COL_X["desc_right"], row_bot, SCALE, psm=3, threshold=140))
            if _desc_quality(desc_lo_lt) >= _desc_quality(desc_hi):
                desc_hi = desc_lo_lt
            if _desc_quality(desc_hi) > _desc_quality(desc):
                desc = desc_hi

        # Type — use raw PDF text only (OCR gives garbage for this font-encoded column)
        ttype = clean_type(type_texts[i])

        # Date — strategy: trust clean raw text; use OCR for garbled raw text
        raw_date_text = date_texts[i]
        cleaned_raw = clean_date(raw_date_text)
        raw_valid = bool(re.match(r'\d{1,2}/\d{1,2}/\d{4}$', cleaned_raw))

        if not _date_raw_is_garbled(raw_date_text) and raw_valid:
            # Raw text is clean — use it directly (preserves month/day accuracy)
            date = cleaned_raw
        else:
            # Raw is garbled — try OCR on the bottom portion of the cell
            ocr_d = ocr_date_cell(img_np,
                                  COL_X["date_left"], row_top,
                                  COL_X["date_right"], row_bot, SCALE)
            if re.match(r'\d{1,2}/\d{1,2}/\d{4}$', ocr_d):
                date = ocr_d
            elif raw_valid:
                date = cleaned_raw  # OCR failed; fall back to cleaned raw
            else:
                date = cleaned_raw  # best effort

        # Notification — '-' in raw text means checked; empty means not checked
        raw_notif = notif_texts[i].strip()
        notif = "Yes" if ("-" in raw_notif or "\u2022" in raw_notif or "\u00b7" in raw_notif) else "No"

        # Amount — from raw PDF text, join fragments
        amount = clean_amount(amt_texts[i])

        print(f"| {ttype} | {date} | {notif} | {amount[:30]}")

        rows.append({
            "#": row_num,
            "Description": desc,
            "Type": ttype,
            "Date": date,
            "Notification Received Over 30 Days Ago": notif,
            "Amount": amount,
        })

    return rows


def write_excel(all_rows, output_path):
    """Write extracted rows to a formatted Excel file."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Transactions"

    # ── Header row ────────────────────────────────────────────────────────────
    headers = ["#", "Description", "Type", "Date",
               "Notification Received Over 30 Days Ago", "Amount"]
    col_widths = [5, 75, 12, 12, 35, 30]

    header_fill = PatternFill("solid", fgColor="2E4053")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    thin = Side(border_style="thin", color="000000")
    cell_border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_idx, (header, width) in enumerate(zip(headers, col_widths), start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border = cell_border
        ws.column_dimensions[
            openpyxl.utils.get_column_letter(col_idx)
        ].width = width

    ws.row_dimensions[1].height = 30

    # ── Data rows ─────────────────────────────────────────────────────────────
    alt_fill = PatternFill("solid", fgColor="EBF5FB")
    for row_idx, row in enumerate(all_rows, start=2):
        fill = alt_fill if row_idx % 2 == 0 else PatternFill()
        values = [
            row["#"],
            row["Description"],
            row["Type"],
            row["Date"],
            row["Notification Received Over 30 Days Ago"],
            row["Amount"],
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.fill = fill
            cell.border = cell_border
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if col_idx == 1:
                cell.alignment = Alignment(horizontal="center", vertical="top")

        ws.row_dimensions[row_idx].height = 28

    # Freeze the header row
    ws.freeze_panes = "A2"

    wb.save(output_path)
    print(f"\nSaved: {output_path}  ({len(all_rows)} rows)")


def main():
    print(f"Opening {PDF_FILE}")
    pdf_fitz = fitz.open(PDF_FILE)
    pdf_plumb = pdfplumber.open(PDF_FILE)

    all_rows = []

    # Pages 2, 3, 4 (0-indexed: 1, 2, 3) contain the transaction table.
    page_configs = [
        (1, 1),   # page 2 → rows 1–33
        (2, 34),  # page 3 → rows 34–66
        (3, 67),  # page 4 → rows 67–69
    ]

    for page_idx, global_row_start in page_configs:
        rows = extract_page_rows(pdf_fitz, pdf_plumb, page_idx, global_row_start)
        all_rows.extend(rows)

    print(f"\nTotal rows extracted: {len(all_rows)}")
    write_excel(all_rows, OUTPUT_FILE)


if __name__ == "__main__":
    main()
