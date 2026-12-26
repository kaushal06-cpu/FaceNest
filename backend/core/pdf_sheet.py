"""Zero-dependency pure-Python Contact Sheet PDF generator (PDF 1.4).

Embeds real JPEG images directly as /DCTDecode XObject streams into multi-page
A4 contact sheets with editorial headers, captions, and page numbers. Works
even when Pillow or reportlab is not installed (and uses FFmpeg/raw JPEG when
non-JPEG inputs are supplied).
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

# A4 portrait in points (72 dpi)
PAGE_W = 595.0
PAGE_H = 842.0


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Reads true pixel width & height from a JPEG SOF marker."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError("Not a valid JPEG stream")
    i = 2
    n = len(data)
    while i < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD8, 0xD9):
            continue
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 7 <= n:
                h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                return int(w), int(h)
        i += seg_len
    raise ValueError("Could not locate JPEG dimensions")


def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", "replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _to_thumbnail_jpeg(path: Path, tmp_dir: Path, idx: int, max_dim: int = 420) -> tuple[bytes, int, int] | None:
    """Returns JPEG bytes + (width, height), transcoding non-JPEG files via FFmpeg if needed."""
    if path.suffix.lower() in {".jpg", ".jpeg"} and path.stat().st_size <= 450_000:
        data = path.read_bytes()
        try:
            w, h = _jpeg_dimensions(data)
            return data, w, h
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        out = tmp_dir / f"thumb_{idx:05d}.jpg"
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-vf",
                f"scale='min({max_dim},iw)':-2",
                "-q:v",
                "4",
                "-frames:v",
                "1",
                str(out),
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and out.exists():
            data = out.read_bytes()
            try:
                w, h = _jpeg_dimensions(data)
                return data, w, h
            except Exception:
                return None

    # Fallback: embed raw JPEG as-is if readable
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        data = path.read_bytes()
        try:
            w, h = _jpeg_dimensions(data)
            return data, w, h
        except Exception:
            return None
    return None


def generate_contact_sheet_pdf(
    image_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    title: str = "FaceNest Contact Sheet",
    subtitle: str | None = None,
    cols: int = 4,
    rows: int = 5,
    captions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Generates a valid multi-page A4 contact sheet PDF containing real JPEG images."""
    valid = [(Path(p).resolve(), captions[i] if captions and i < len(captions) else Path(p).name)
             for i, p in enumerate(image_paths) if Path(p).is_file()]
    if not valid:
        raise ValueError("No valid images were provided for the contact sheet PDF.")

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    safe_cols = max(1, min(6, int(cols)))
    safe_rows = max(1, min(8, int(rows)))
    per_page = safe_cols * safe_rows

    prepared: list[tuple[bytes, int, int, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for i, (img_path, label) in enumerate(valid):
            got = _to_thumbnail_jpeg(img_path, tdir, i)
            if got is not None:
                data, w, h = got
                prepared.append((data, w, h, label))

    if not prepared:
        raise RuntimeError("Could not decode any images into JPEG streams for the PDF.")

    # PDF object builder (1-indexed IDs)
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    font_regular_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_serif_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>")

    margin_x = 36.0
    margin_top = 86.0
    margin_bottom = 44.0
    gutter_x = 12.0
    gutter_y = 20.0
    cell_w = (PAGE_W - 2 * margin_x - (safe_cols - 1) * gutter_x) / safe_cols
    cell_h = (PAGE_H - margin_top - margin_bottom - (safe_rows - 1) * gutter_y) / safe_rows
    date_label = subtitle or time.strftime("%Y-%m-%d %H:%M")

    page_ids: list[int] = []
    total_pages = (len(prepared) + per_page - 1) // per_page

    for page_idx in range(total_pages):
        slice_items = prepared[page_idx * per_page : (page_idx + 1) * per_page]
        xobj_entries: list[str] = []
        content_lines: list[str] = [
            # Subtle warm paper background
            "0.965 0.953 0.933 rg",
            f"0 0 {PAGE_W:.1f} {PAGE_H:.1f} re f",
            # Header title & hairline rule
            "0.090 0.082 0.059 rg",
            "BT /F2 20 Tf 36 802 Td (" + _pdf_escape(title) + ") Tj ET",
            "0.396 0.369 0.322 rg",
            "BT /F1 8.5 Tf 36 786 Td (" + _pdf_escape(f"{date_label}  |  {len(prepared)} images  |  Page {page_idx + 1} of {total_pages}") + ") Tj ET",
            "0.847 0.816 0.765 RG 0.7 w",
            f"36 774 m {PAGE_W - 36:.1f} 774 l S",
        ]

        for idx, (jpg_bytes, img_w, img_h, caption) in enumerate(slice_items):
            r = idx // safe_cols
            c = idx % safe_cols
            cell_x = margin_x + c * (cell_w + gutter_x)
            cell_top_y = PAGE_H - margin_top - r * (cell_h + gutter_y)
            img_box_h = cell_h - 14.0
            img_box_y = cell_top_y - img_box_h

            # Frame outline
            content_lines.append("1 1 1 rg")
            content_lines.append(f"{cell_x:.2f} {img_box_y:.2f} {cell_w:.2f} {img_box_h:.2f} re f")
            content_lines.append("0.847 0.816 0.765 RG 0.5 w")
            content_lines.append(f"{cell_x:.2f} {img_box_y:.2f} {cell_w:.2f} {img_box_h:.2f} re S")

            # Fit image inside cell preserving aspect ratio
            scale = min((cell_w - 4.0) / max(1, img_w), (img_box_h - 4.0) / max(1, img_h))
            draw_w = img_w * scale
            draw_h = img_h * scale
            draw_x = cell_x + (cell_w - draw_w) / 2.0
            draw_y = img_box_y + (img_box_h - draw_h) / 2.0

            img_obj_id = add_obj(
                (
                    f"<< /Type /XObject /Subtype /Image /Width {img_w} /Height {img_h} "
                    f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
                    f"/Length {len(jpg_bytes)} >>\nstream\n"
                ).encode("ascii")
                + jpg_bytes
                + b"\nendstream"
            )
            im_name = f"Im{idx}"
            xobj_entries.append(f"/{im_name} {img_obj_id} 0 R")
            content_lines.append(f"q {draw_w:.2f} 0 0 {draw_h:.2f} {draw_x:.2f} {draw_y:.2f} cm /{im_name} Do Q")

            short_cap = caption if len(caption) <= 22 else caption[:20] + ".."
            content_lines.append("0.20 0.18 0.15 rg")
            content_lines.append(
                f"BT /F1 6.5 Tf {cell_x:.2f} {img_box_y - 9.5:.2f} Td ({_pdf_escape(short_cap)}) Tj ET"
            )

        # Footer rule & label
        content_lines.extend(
            [
                "0.847 0.816 0.765 RG 0.5 w",
                f"36 30 m {PAGE_W - 36:.1f} 30 l S",
                "0.396 0.369 0.322 rg",
                "BT /F1 7.5 Tf 36 18 Td (FaceNest Offline Contact Sheet) Tj ET",
            ]
        )

        stream_bytes = "\n".join(content_lines).encode("latin-1", "replace")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"\nendstream"
        )
        xobj_dict = " ".join(xobj_entries)
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 {PAGE_W:.0f} {PAGE_H:.0f}] "
                f"/Resources << /Font << /F1 {font_regular_id} 0 R /F2 {font_serif_id} 0 R >> "
                f"/XObject << {xobj_dict} >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    # Write PDF file with accurate byte xref offsets
    chunks: list[bytes] = [b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"]
    offsets: list[int] = [0]
    cursor = len(chunks[0])
    for obj_num, body in enumerate(objects, 1):
        entry = f"{obj_num} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        offsets.append(cursor)
        chunks.append(entry)
        cursor += len(entry)

    xref_pos = cursor
    xref_lines = [f"xref\n0 {len(objects) + 1}\n", "0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n")
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )
    chunks.append("".join(xref_lines).encode("ascii"))
    chunks.append(trailer.encode("ascii"))
    out_file.write_bytes(b"".join(chunks))

    return {
        "output_path": str(out_file),
        "pages": len(page_ids),
        "image_count": len(prepared),
        "file_size_bytes": out_file.stat().st_size,
    }
