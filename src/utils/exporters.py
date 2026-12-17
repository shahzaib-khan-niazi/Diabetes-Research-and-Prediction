"""Phase 5: Publication-quality CSV, multi-sheet Excel, and LaTeX table exporters."""

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from config.settings import LATEX_DIR, TABLE_DIR


def export_all_tables(tables_dict: dict) -> dict:
    """Export all research tables to CSV, formatted Excel workbook, and LaTeX."""
    csv_paths = {}
    latex_paths = {}

    for key, df in tables_dict.items():
        csv_path = TABLE_DIR / f"{key}.csv"
        df.to_csv(csv_path, index=False)
        csv_paths[key] = csv_path

        tex_path = LATEX_DIR / f"{key}.tex"
        tex_str = df.to_latex(index=False, escape=True, float_format="%.4f")
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_str)
        latex_paths[key] = tex_path

    # Multi-sheet formatted Excel workbook
    xlsx_path = TABLE_DIR / "Research_Tables.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for key, df in tables_dict.items():
            sheet_name = key[:31]  # Excel 31-char limit
            df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=1)
            ws = writer.sheets[sheet_name]

            # Title row
            ws.cell(row=1, column=1, value=key.replace("_", " ").title()).font = Font(
                name="Calibri", size=12, bold=True, color="101B2D"
            )

            header_fill = PatternFill(start_color="101B2D", end_color="101B2D", fill_type="solid")
            header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
            alt_fill = PatternFill(start_color="F2F6FA", end_color="F2F6FA", fill_type="solid")
            thin_border = Border(bottom=Side(style="thin", color="D0D7DE"))

            for col_idx in range(1, len(df.columns) + 1):
                cell = ws.cell(row=2, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

            for r_idx in range(3, len(df) + 3):
                for c_idx in range(1, len(df.columns) + 1):
                    c = ws.cell(row=r_idx, column=c_idx)
                    c.font = Font(name="Calibri", size=10)
                    c.border = thin_border
                    if r_idx % 2 == 0:
                        c.fill = alt_fill

            for col_idx, col_name in enumerate(df.columns, start=1):
                max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].head(50)])
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 42)

            ws.freeze_panes = "A3"

    return {"csv": csv_paths, "latex": latex_paths, "excel": xlsx_path}
