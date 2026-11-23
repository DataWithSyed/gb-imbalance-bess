"""Download Elexon system prices + APX MID for the study window and write data/panel.csv."""
from datetime import date
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gbimb.data import build_panel  # noqa: E402

START, END = date(2024, 11, 1), date(2026, 11, 1)

if __name__ == "__main__":
    p = build_panel(START, END)
    out = Path(__file__).resolve().parents[1] / "data" / "panel.csv"
    p.to_csv(out)
    print(len(p), "rows; missing SPs filled:", p.attrs.get("n_missing_sp"),
          "; MID missing:", int(p["mid_missing"].sum()))
