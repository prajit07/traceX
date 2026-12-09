from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Flowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# traceX institutional palette (ported from the alphacodets tracer workbench)
NAVY_DEEP = colors.HexColor("#10243A")
NAVY_INST = colors.HexColor("#172F49")
STEEL_BLUE = colors.HexColor("#49657F")
TEAL = colors.HexColor("#168C89")

ROW_HEADER_BG = colors.HexColor("#F1F5F9")
GRID_BORDER = colors.HexColor("#CBD5E1")
GRID_STRONG = colors.HexColor("#94A3B8")
TEXT_MAIN = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")

SEV_COLORS = {
    "critical": colors.HexColor("#B91C1C"),
    "high": colors.HexColor("#B45309"),
    "review": colors.HexColor("#334155"),
    "low": colors.HexColor("#0F766E"),
    "verified": colors.HexColor("#0F766E"),
    "approved": colors.HexColor("#0F766E"),
    "manual_review": colors.HexColor("#B45309"),
    "escalated": colors.HexColor("#B45309"),
    "rejected": colors.HexColor("#B91C1C"),
    "rejected_by_officer": colors.HexColor("#B91C1C"),
}

PAGE_W, PAGE_H = A4
MARGIN_X = 15 * mm
CONTENT_W = PAGE_W - 2 * MARGIN_X
LOGO_PATH = Path(__file__).resolve().parent.parent / "web" / "logo.png"


def _register_fonts():
    """Register corporate sans-serif TTF fonts when readable, falling back to Helvetica."""
    candidates = [
        (
            "MulexSans",
            Path(r"C:\Windows\Fonts\calibri.ttf"),
            Path(r"C:\Windows\Fonts\calibrib.ttf"),
            Path(r"C:\Windows\Fonts\calibrii.ttf"),
        ),
        (
            "MulexSans",
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
            Path(r"C:\Windows\Fonts\ariali.ttf"),
        ),
        (
            "MulexSans",
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"),
        ),
        (
            "MulexSans",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        ),
    ]
    for family, reg, bold, ital in candidates:
        try:
            if reg.exists() and bold.exists():
                if family not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(family, str(reg)))
                    pdfmetrics.registerFont(TTFont(f"{family}-Bold", str(bold)))
                    if ital.exists():
                        pdfmetrics.registerFont(TTFont(f"{family}-Italic", str(ital)))
                italic_name = f"{family}-Italic" if ital.exists() else family
                return family, f"{family}-Bold", italic_name, True
        except Exception:
            continue
    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique", False


FONT_REG, FONT_BOLD, FONT_ITALIC, UNICODE_READY = _register_fonts()


def _clean_text(val):
    text = str(val if val is not None else "")
    if not UNICODE_READY:
        text = text.replace("\u2192", "->").replace("\u20b9", "INR ").replace("\u2026", "...")
    return escape(text)


def _money(amount):
    return f"INR {float(amount):,.2f}"


def _styles():
    base = getSampleStyleSheet()
    return {
        "th": ParagraphStyle(
            "MulexTh",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.2,
            leading=10.5,
            textColor=NAVY_DEEP,
        ),
        "th_num": ParagraphStyle(
            "MulexThNum",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.2,
            leading=10.5,
            textColor=NAVY_DEEP,
            alignment=TA_RIGHT,
        ),
        "td": ParagraphStyle(
            "MulexTd",
            parent=base["Normal"],
            fontName=FONT_REG,
            fontSize=8.3,
            leading=11,
            textColor=TEXT_MAIN,
        ),
        "td_bold": ParagraphStyle(
            "MulexTdBold",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.3,
            leading=11,
            textColor=NAVY_DEEP,
        ),
        "td_num": ParagraphStyle(
            "MulexTdNum",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.3,
            leading=11,
            textColor=NAVY_DEEP,
            alignment=TA_RIGHT,
        ),
        "muted": ParagraphStyle(
            "MulexMuted",
            parent=base["Normal"],
            fontName=FONT_REG,
            fontSize=8,
            leading=11,
            textColor=TEXT_MUTED,
        ),
        "disclaimer": ParagraphStyle(
            "MulexDisclaimer",
            parent=base["Normal"],
            fontName=FONT_ITALIC,
            fontSize=7.8,
            leading=10.5,
            textColor=TEXT_MUTED,
            alignment=TA_LEFT,
        ),
    }


class _SectionHeader(Flowable):
    """Circular vector icon badge paired with a bold section title (matches clean form theme)."""

    def __init__(self, icon_kind, title, badge_color=NAVY_INST):
        super().__init__()
        self.icon_kind = icon_kind
        self.title = title
        self.badge_color = badge_color
        self.width = CONTENT_W
        self.height = 10.5 * mm
        self.keepWithNext = True

    def draw(self):
        c = self.canv
        c.saveState()
        r = 4.2 * mm
        cx = r
        cy = self.height / 2.0

        # Circular icon badge
        c.setFillColor(self.badge_color)
        c.circle(cx, cy, r, stroke=0, fill=1)

        # Clean white vector glyph inside the circle
        c.setStrokeColor(colors.white)
        c.setFillColor(colors.white)
        c.setLineWidth(0.9)
        c.setLineCap(1)
        c.setLineJoin(1)

        if self.icon_kind == "doc":
            c.rect(cx - 2.0 * mm, cy - 2.3 * mm, 4.0 * mm, 4.6 * mm, stroke=1, fill=0)
            c.line(cx - 1.2 * mm, cy + 0.9 * mm, cx + 1.2 * mm, cy + 0.9 * mm)
            c.line(cx - 1.2 * mm, cy, cx + 1.2 * mm, cy)
            c.line(cx - 1.2 * mm, cy - 0.9 * mm, cx + 0.5 * mm, cy - 0.9 * mm)
        elif self.icon_kind == "case":
            c.rect(cx - 2.1 * mm, cy - 2.1 * mm, 4.2 * mm, 4.2 * mm, stroke=1, fill=0)
            c.line(cx - 0.9 * mm, cy - 0.8 * mm, cx + 1.5 * mm, cy + 1.6 * mm)
        elif self.icon_kind == "check":
            for dy in (1.3 * mm, 0, -1.3 * mm):
                c.line(cx - 2.0 * mm, cy + dy, cx - 1.3 * mm, cy + dy)
                c.line(cx - 0.6 * mm, cy + dy, cx + 2.0 * mm, cy + dy)
        elif self.icon_kind == "network":
            c.circle(cx - 1.5 * mm, cy + 1.2 * mm, 0.7 * mm, stroke=0, fill=1)
            c.circle(cx + 1.6 * mm, cy + 1.0 * mm, 0.7 * mm, stroke=0, fill=1)
            c.circle(cx, cy - 1.6 * mm, 0.7 * mm, stroke=0, fill=1)
            c.line(cx - 1.5 * mm, cy + 1.2 * mm, cx + 1.6 * mm, cy + 1.0 * mm)
            c.line(cx - 1.5 * mm, cy + 1.2 * mm, cx, cy - 1.6 * mm)
            c.line(cx + 1.6 * mm, cy + 1.0 * mm, cx, cy - 1.6 * mm)
        elif self.icon_kind == "trail":
            c.line(cx - 2.2 * mm, cy + 0.9 * mm, cx + 2.0 * mm, cy + 0.9 * mm)
            c.line(cx + 1.1 * mm, cy + 1.7 * mm, cx + 2.0 * mm, cy + 0.9 * mm)
            c.line(cx + 2.0 * mm, cy - 0.9 * mm, cx - 2.2 * mm, cy - 0.9 * mm)
            c.line(cx - 1.1 * mm, cy - 1.7 * mm, cx - 2.2 * mm, cy - 0.9 * mm)
        else:  # shield / vcip
            p = c.beginPath()
            p.moveTo(cx, cy + 2.5 * mm)
            p.lineTo(cx + 2.1 * mm, cy + 1.6 * mm)
            p.lineTo(cx + 2.1 * mm, cy - 0.2 * mm)
            p.curveTo(cx + 2.1 * mm, cy - 1.7 * mm, cx, cy - 2.5 * mm, cx, cy - 2.5 * mm)
            p.curveTo(cx, cy - 2.5 * mm, cx - 2.1 * mm, cy - 1.7 * mm, cx - 2.1 * mm, cy - 0.2 * mm)
            p.lineTo(cx - 2.1 * mm, cy + 1.6 * mm)
            p.close()
            c.drawPath(p, stroke=1, fill=0)

        # Bold dark heading
        c.setFillColor(NAVY_DEEP)
        c.setFont(FONT_BOLD, 10.8)
        c.drawString(2 * r + 3.5 * mm, cy - 1.3 * mm, self.title)
        c.restoreState()


class _CheckMarkCell(Flowable):
    """Small crisp circle/checked dot indicator for checklist tables."""

    def __init__(self, checked=False, accent=TEAL):
        super().__init__()
        self.checked = checked
        self.accent = accent
        self.width = 4.5 * mm
        self.height = 4.5 * mm

    def draw(self):
        c = self.canv
        c.saveState()
        cx, cy = self.width / 2, self.height / 2
        if self.checked:
            c.setFillColor(self.accent)
            c.circle(cx, cy, 1.8 * mm, stroke=0, fill=1)
        else:
            c.setStrokeColor(GRID_STRONG)
            c.setLineWidth(0.8)
            c.circle(cx, cy, 1.8 * mm, stroke=1, fill=0)
        c.restoreState()


class _NumberedCanvas(canvas.Canvas):
    """Canvas drawing the solid banner header on page 1 and crisp footer on every page."""

    def __init__(self, *args, meta=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []
        self._meta = meta or {}

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages):
        page_num = self._pageNumber
        m = self._meta
        self.saveState()

        if page_num == 1:
            banner_h = 22 * mm
            y0 = PAGE_H - banner_h
            self.setFillColor(NAVY_INST)
            self.rect(0, y0, PAGE_W, banner_h, fill=1, stroke=0)
            self.setFillColor(TEAL)
            self.rect(0, y0, PAGE_W, 1.0 * mm, fill=1, stroke=0)

            # Large crisp report title on left
            self.setFillColor(colors.white)
            self.setFont(FONT_BOLD, 16.5)
            self.drawString(MARGIN_X, PAGE_H - 13.2 * mm, m.get("heading", "Investigation Report"))

            # MULEX brand logo + identity on right
            rx = PAGE_W - MARGIN_X
            if LOGO_PATH.exists():
                self.drawImage(
                    str(LOGO_PATH),
                    rx - 52 * mm,
                    PAGE_H - 18.0 * mm,
                    width=17.5 * mm,
                    height=13.5 * mm,
                    mask="auto",
                    preserveAspectRatio=True,
                    anchor="c",
                )
            else:
                self.setStrokeColor(colors.HexColor("#7890A8"))
                self.setLineWidth(0.9)
                self.roundRect(rx - 44 * mm, PAGE_H - 15.8 * mm, 9 * mm, 9.5 * mm, 1.8, stroke=1, fill=0)
                self.setFillColor(TEAL)
                self.circle(rx - 39.5 * mm, PAGE_H - 11.0 * mm, 1.8 * mm, stroke=0, fill=1)

            self.setFillColor(colors.white)
            self.setFont(FONT_BOLD, 9.8)
            self.drawString(rx - 32.5 * mm, PAGE_H - 10.2 * mm, "traceX")
            self.setFillColor(colors.HexColor("#B7C8D8"))
            self.setFont(FONT_REG, 7.8)
            self.drawString(rx - 32.5 * mm, PAGE_H - 14.4 * mm, "Fraud Intelligence")
        else:
            bar_h = 10.5 * mm
            y0 = PAGE_H - bar_h
            self.setFillColor(NAVY_INST)
            self.rect(0, y0, PAGE_W, bar_h, fill=1, stroke=0)
            self.setFillColor(TEAL)
            self.rect(0, y0, PAGE_W, 0.7 * mm, fill=1, stroke=0)
            self.setFillColor(colors.white)
            self.setFont(FONT_BOLD, 8.5)
            self.drawString(MARGIN_X, PAGE_H - 6.8 * mm, f"traceX  |  {m.get('heading', '')} ({m.get('entity', '')})")
            self.setFillColor(colors.HexColor("#B7C8D8"))
            self.setFont(FONT_REG, 7.8)
            self.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 6.8 * mm, "Fraud Intelligence")

        # Clean centered/balanced footer like reference template
        foot_y = 10.5 * mm
        self.setStrokeColor(GRID_BORDER)
        self.setLineWidth(0.5)
        self.line(MARGIN_X, foot_y + 4.2 * mm, PAGE_W - MARGIN_X, foot_y + 4.2 * mm)

        self.setFillColor(TEXT_MUTED)
        self.setFont(FONT_REG, 7.5)
        sha = m.get("sha256", "")
        gen = m.get("generated_at", "")
        self.drawString(MARGIN_X, foot_y, f"traceX Workbench  |  SHA-256: {sha[:24]}...  |  UTC: {gen[:19]}")
        self.setFont(FONT_BOLD, 7.8)
        self.setFillColor(NAVY_INST)
        self.drawRightString(PAGE_W - MARGIN_X, foot_y, f"Page {page_num} of {total_pages}")

        self.restoreState()


def _grid_table(headers, rows, col_widths, st, right_cols=()):
    """Clean light form table matching the reference template."""
    data = []
    if headers:
        data.append(
            [
                Paragraph(_clean_text(h), st["th_num"] if i in right_cols else st["th"])
                for i, h in enumerate(headers)
            ]
        )
    data.extend(rows)
    tbl = Table(data, colWidths=col_widths, repeatRows=1 if headers else 0)
    style = [
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.75, GRID_STRONG),
        ("INNERGRID", (0, 0), (-1, -1), 0.55, GRID_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if headers:
        style.append(("BACKGROUND", (0, 0), (-1, 0), ROW_HEADER_BG))
        style.append(("LINEBELOW", (0, 0), (-1, 0), 0.9, GRID_STRONG))
    tbl.setStyle(TableStyle(style))
    return tbl


def _kv_grid(pairs, st, col_widths=None):
    """2-column or 4-column structured form grid (label | value | label | value)."""
    tbl = Table(pairs, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.75, GRID_STRONG),
                ("INNERGRID", (0, 0), (-1, -1), 0.55, GRID_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _build_pdf(title, meta, story):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=15 * mm,
        bottomMargin=18 * mm,
        title=title,
    )
    story_with_lead = [Spacer(1, 10.5 * mm)] + story
    doc.build(
        story_with_lead,
        canvasmaker=lambda *a, **kw: _NumberedCanvas(*a, meta=meta, **kw),
    )
    return buffer.getvalue()


def _signoff_block(reviewer_label, reviewer_value, st):
    sign_rows = [
        [
            Paragraph(f"<b>{_clean_text(reviewer_label)}</b>", st["td_bold"]),
            Paragraph(_clean_text(reviewer_value), st["td"]),
            Paragraph("<b>Digital Digest:</b> Verified on export", st["muted"]),
        ]
    ]
    tbl = Table(sign_rows, colWidths=[CONTENT_W * 0.34, CONTENT_W * 0.38, CONTENT_W * 0.28])
    tbl.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 0.6, GRID_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return tbl


def _kpi_strip(metric_map, st):
    """Four-tile headline strip (Precision / Recall / F1 / Account Accuracy)."""
    tiles = [
        ("Precision", "PRECISION"),
        ("Recall", "RECALL"),
        ("F1-score", "F1-SCORE"),
        ("Account accuracy", "ACCOUNT ACCURACY"),
    ]
    label_style = ParagraphStyle(
        "KpiLabel", parent=st["muted"], fontName=FONT_REG, fontSize=7.5, leading=10,
        textColor=colors.HexColor("#B7C8D8"), alignment=TA_LEFT,
    )
    value_style = ParagraphStyle(
        "KpiValue", parent=st["td_bold"], fontName=FONT_BOLD, fontSize=16, leading=19,
        textColor=colors.white, alignment=TA_LEFT,
    )
    row_labels = [Paragraph(f"<b>{label}</b>", label_style) for _, label in tiles]
    row_values = [
        Paragraph(_clean_text(str(metric_map.get(key, "—"))), value_style) for key, _ in tiles
    ]
    tbl = Table([row_labels, row_values], colWidths=[CONTENT_W * 0.25] * 4)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY_INST),
                ("BOX", (0, 0), (-1, -1), 0.75, GRID_STRONG),
                ("INNERGRID", (0, 0), (-1, -1), 0.55, colors.HexColor("#34506E")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 7),
            ]
        )
    )
    return tbl


def _level(score):
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0
    return "Critical" if score >= 85 else "High" if score >= 65 else "Moderate" if score >= 45 else "Low"


def _evidence_text(t):
    parts = [str(s) for s in (t.get("signals") or [])]
    if t.get("dataset_suspicious") is True:
        parts.append("Dataset flagged")
    stage = t.get("dataset_stage") or ""
    if stage and stage != "Normal":
        parts.append(str(stage))
    complaints = t.get("complaints") or []
    if complaints:
        parts.append(f"{len(complaints)} linked complaint" + ("s" if len(complaints) != 1 else ""))
        parts.append("; ".join(f"{c.get('id', '')} {c.get('category', '')}".strip() for c in complaints if isinstance(c, dict)))
    return "; ".join(p for p in parts if p) or "No rules triggered"


def _transfer_rows(transfers, st, limit=200):
    rows = []
    shown = transfers[:limit]
    for t in shown:
        if not isinstance(t, dict):
            continue
        score = t.get("score", 0)
        try:
            score_text = f"{int(score)} ({_level(score)})"
        except (TypeError, ValueError):
            score_text = str(score)
        rows.append(
            [
                Paragraph(_clean_text(t.get("timestamp") or ""), st["td"]),
                Paragraph(_clean_text(t.get("id") or ""), st["td_bold"]),
                Paragraph(_clean_text(f"{t.get('from') or ''} -> {t.get('to') or ''}"), st["td"]),
                Paragraph(_clean_text(t.get("channel") or ""), st["td"]),
                Paragraph(_clean_text(_money(t.get("amount") or 0)), st["td_num"]),
                Paragraph(_clean_text(score_text), st["td_num"]),
                Paragraph(_clean_text(_evidence_text(t)), st["td"]),
            ]
        )
    return rows, shown


TRANSFER_HEADERS = ["Timestamp (IST)", "Transfer ID", "From -> To", "Channel", "Amount", "Risk", "Signals / Evidence"]
TRANSFER_WIDTHS = [CONTENT_W * 0.16, CONTENT_W * 0.12, CONTENT_W * 0.19, CONTENT_W * 0.11, CONTENT_W * 0.12, CONTENT_W * 0.10, CONTENT_W * 0.20]


def _transfer_table(transfers, st, limit=200):
    rows, shown = _transfer_rows(transfers, st, limit)
    parts = []
    if rows:
        parts.append(_grid_table(TRANSFER_HEADERS, rows, TRANSFER_WIDTHS, st, right_cols=(4, 5)))
    if len(transfers) > limit:
        parts.append(Spacer(1, 3))
        parts.append(Paragraph(f"First {limit} transfers shown.", st["muted"]))
    return parts


def investigation_report(payload):
    """Build the traceX investigation PDF from the browser analysis snapshot."""
    if not isinstance(payload, dict):
        raise ValueError("Report payload must be a JSON object")
    trails = payload.get("trails") or []
    flagged = payload.get("flagged") or []
    if not isinstance(trails, list) or not isinstance(flagged, list):
        raise ValueError("Report trails and flagged transfers must be lists")
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    dataset = str(payload.get("dataset") or "traceX dataset")
    selected = str(payload.get("selected_trail") or "")
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    generated_at = datetime.now(timezone.utc).isoformat()
    meta = {
        "heading": "Investigation Report",
        "dataset": dataset,
        "entity": selected or dataset,
        "generated_at": generated_at,
        "sha256": digest,
    }

    st = _styles()
    story = []

    dataset_flagged = summary.get("dataset_flagged")
    unlinked = payload.get("unlinked_complaints") or []
    if not isinstance(unlinked, list):
        unlinked = []
    top_grid = [
        [
            Paragraph("<b>Dataset</b>", st["td_bold"]),
            Paragraph(_clean_text(dataset), st["td"]),
            Paragraph("<b>Period</b>", st["td_bold"]),
            Paragraph(_clean_text(payload.get("range_label") or ""), st["td"]),
        ],
        [
            Paragraph("<b>Transactions Reviewed</b>", st["td_bold"]),
            Paragraph(_clean_text(str(summary.get("transactions_reviewed", 0))), st["td_bold"]),
            Paragraph("<b>Rule-Flagged</b>", st["td_bold"]),
            Paragraph(_clean_text(str(summary.get("rule_flagged", len(flagged)))), ParagraphStyle("ValRed2", parent=st["td_bold"], textColor=SEV_COLORS["critical"])),
        ],
        [
            Paragraph("<b>Dataset-Flagged</b>", st["td_bold"]),
            Paragraph(_clean_text("Unavailable" if dataset_flagged is None else str(dataset_flagged)), st["td"]),
            Paragraph("<b>Linked Complaints</b>", st["td_bold"]),
            Paragraph(_clean_text(f"{summary.get('linked_complaints', 0)} ({len(unlinked)} without a matching transfer)"), st["td"]),
        ],
        [
            Paragraph("<b>Trails Reviewed</b>", st["td_bold"]),
            Paragraph(_clean_text(str(len(trails))), st["td_bold"]),
            Paragraph("<b>Generated (UTC)</b>", st["td_bold"]),
            Paragraph(_clean_text(generated_at[:19] + "Z"), st["td"]),
        ],
    ]
    story.append(_kv_grid(top_grid, st, col_widths=[CONTENT_W * 0.19, CONTENT_W * 0.34, CONTENT_W * 0.18, CONTENT_W * 0.29]))

    metrics = payload.get("metrics") or []
    metric_map = {
        str(m[0]): str(m[1])
        for m in metrics
        if isinstance(m, (list, tuple)) and len(m) >= 2
    }
    if any(k in metric_map for k in ("Precision", "Recall", "F1-score", "Account accuracy")):
        story.append(Spacer(1, 4))
        story.append(_kpi_strip(metric_map, st))
    story.append(Spacer(1, 3))
    story.append(_SectionHeader("case", "Detection Performance", NAVY_INST))
    metric_rows = [
        [Paragraph(_clean_text(str(m[0])), st["td"]), Paragraph(_clean_text(str(m[1])), st["td_bold"])]
        for m in metrics
        if isinstance(m, (list, tuple)) and len(m) >= 2
    ]
    if metric_rows:
        story.append(_grid_table(["Metric", "Value"], metric_rows, [CONTENT_W * 0.55, CONTENT_W * 0.45], st))
        evaluation = summary.get("evaluation") if isinstance(summary.get("evaluation"), dict) else {}
        if evaluation:
            story.append(Spacer(1, 3))
            story.append(
                Paragraph(
                    _clean_text(
                        f"Confusion counts at flag threshold >= {evaluation.get('flag_threshold', 45)}: "
                        f"true positives {evaluation.get('true_positives', 0)} · "
                        f"false positives {evaluation.get('false_positives', 0)} · "
                        f"false negatives {evaluation.get('false_negatives', 0)} "
                        f"(evaluated {evaluation.get('evaluated', 0)} transactions)"
                    ),
                    st["muted"],
                )
            )
    else:
        story.append(_kv_grid([[Paragraph("<b>Metrics</b>", st["td_bold"]), Paragraph("No detection metrics available for this period.", st["td"])]], st, col_widths=[CONTENT_W * 0.25, CONTENT_W * 0.75]))

    story.append(Spacer(1, 3))
    story.append(_SectionHeader("network", "Trails With Review Evidence", NAVY_INST))
    if trails:
        for c in trails:
            if not isinstance(c, dict):
                continue
            edges = c.get("edges") or []
            kv = [
                [
                    Paragraph("<b>Trail</b>", st["td_bold"]),
                    Paragraph(_clean_text(f"{c.get('id', '')} - {c.get('title', '')}"), st["td_bold"]),
                    Paragraph("<b>Kind</b>", st["td_bold"]),
                    Paragraph(_clean_text(c.get("kind") or ""), st["td"]),
                ],
                [
                    Paragraph("<b>Accounts</b>", st["td_bold"]),
                    Paragraph(_clean_text(", ".join(str(a) for a in (c.get("nodes") or []))), st["td"]),
                    Paragraph("<b>Gross Volume</b>", st["td_bold"]),
                    Paragraph(_clean_text(f"{_money(c.get('total') or 0)} (max risk {c.get('score', 0)})"), st["td_bold"]),
                ],
            ]
            story.append(_kv_grid(kv, st, col_widths=[CONTENT_W * 0.15, CONTENT_W * 0.38, CONTENT_W * 0.16, CONTENT_W * 0.31]))
            story.append(Spacer(1, 3))
            story.extend(_transfer_table(edges, st))
            story.append(Spacer(1, 6))
    else:
        story.append(_kv_grid([[Paragraph("<b>Trails</b>", st["td_bold"]), Paragraph("No trails with flagged transfers or linked complaints in this period.", st["td"])]], st, col_widths=[CONTENT_W * 0.25, CONTENT_W * 0.75]))

    story.append(Spacer(1, 3))
    story.append(_SectionHeader("trail", f"Rule-Flagged Transactions ({len(flagged)})", TEAL))
    if flagged:
        story.extend(_transfer_table(flagged, st))
    else:
        story.append(_kv_grid([[Paragraph("<b>Flagged</b>", st["td_bold"]), Paragraph("No transactions met the rule-flag threshold in this period.", st["td"])]], st, col_widths=[CONTENT_W * 0.25, CONTENT_W * 0.75]))

    if unlinked:
        story.append(Spacer(1, 3))
        story.append(_SectionHeader("doc", "Complaints Without a Matching Transfer", NAVY_INST))
        comp_rows = [
            [
                Paragraph(_clean_text(c.get("id") or ""), st["td_bold"]),
                Paragraph(_clean_text(c.get("account") or ""), st["td"]),
                Paragraph(_clean_text(c.get("category") or ""), st["td"]),
            ]
            for c in unlinked
            if isinstance(c, dict)
        ]
        if comp_rows:
            story.append(_grid_table(["Complaint ID", "Account", "Category"], comp_rows, [CONTENT_W * 0.3, CONTENT_W * 0.3, CONTENT_W * 0.4], st))

    story.append(Spacer(1, 8))
    story.append(_signoff_block("Report Prepared By:", "traceX Investigation Workbench", st))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Scores prioritise investigative review and are not findings of wrongdoing. Linked transfers represent candidate routes preserving exact ledger references. Gross volume sums recorded transfers across hops.",
            st["disclaimer"],
        )
    )
    title = f"traceX investigation {selected}" if selected else "traceX investigation report"
    return _build_pdf(title, meta, story)
