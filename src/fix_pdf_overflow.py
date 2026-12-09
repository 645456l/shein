from __future__ import annotations

from pathlib import Path

TARGET = Path(__file__).resolve().parent / "build_report_pdf.py"

COMPACT_CSS = """
  /* 第 1 / 3 / 5 页防底部溢出紧凑微调 */
  .p1 {{ font-size: 8.5pt; line-height: 1.36; }}
  .p1 .banner {{ padding: 3.8mm 5.5mm; margin-bottom: 2.8mm; }}
  .p1 .banner h1 {{ font-size: 13.6pt; }}
  .p1 h2.sec-title {{ margin: 0 0 1.6mm 0; font-size: 10.6pt; }}
  .p1 p, .p1 ul {{ margin-bottom: 1.4mm; }}
  .p1 li {{ margin-bottom: 0.65mm; }}
  .p1 .kpi-grid {{ margin: 1.8mm 0 2.4mm 0; }}
  .p1 .kpi-card {{ padding: 1.8mm 2.2mm; }}
  .p1 table {{ margin: 1.4mm 0 2.0mm 0; font-size: 7.5pt; line-height: 1.24; }}
  .p1 th, .p1 td {{ padding: 1.05mm 1.6mm; }}
  .p1 .code-box {{ font-size: 7.0pt; line-height: 1.28; padding: 1.9mm 2.6mm; margin: 1.2mm 0 0 0; }}

  .p3 {{ font-size: 8.6pt; line-height: 1.37; }}
  .p3 h2.sec-title {{ margin: 0 0 1.8mm 0; }}
  .p3 h3.sub-title {{ margin: 2.0mm 0 1.1mm 0; }}
  .p3 p, .p3 ul {{ margin-bottom: 1.4mm; }}
  .p3 li {{ margin-bottom: 0.7mm; }}
  .p3 .math-box {{ padding: 1.5mm 2.8mm; margin: 1.5mm 0; }}
  .p3 .fig-wrap {{ margin: 1.4mm 0 1.6mm 0; }}
  .p3 table {{ margin: 1.4mm 0 0 0; font-size: 7.2pt; line-height: 1.20; }}
  .p3 th, .p3 td {{ padding: 0.95mm 1.15mm; }}

  .p5 {{ font-size: 8.6pt; line-height: 1.38; }}
  .p5 h2.sec-title {{ margin: 0 0 1.8mm 0; }}
  .p5 h3.sub-title {{ margin: 2.0mm 0 1.1mm 0; }}
  .p5 p {{ margin-bottom: 1.4mm; }}
  .p5 .math-box {{ padding: 1.5mm 2.6mm; margin: 1.5mm 0; font-size: 8.6pt; }}
  .p5 .callout {{ padding: 1.8mm 2.6mm; font-size: 8.2pt; line-height: 1.34; }}
  .p5 table {{ margin: 1.4mm 0 1.8mm 0; font-size: 7.3pt; line-height: 1.20; }}
  .p5 th, .p5 td {{ padding: 0.95mm 1.3mm; }}
"""


def main() -> None:
    text = TARGET.read_text(encoding="utf-8")
    if ".p1 .code-box" in text:
        print("[SKIP] 紧凑排版补丁已存在，无需重复应用。")
        return

    replacements = [
        (
            "  .badge.red {{ background: #FEE2E2; color: #991B1B; }}",
            "  .badge.red {{ background: #FEE2E2; color: #991B1B; }}" + COMPACT_CSS,
        ),
        (
            "<!-- ==================== 第 1 页：作品说明单 ==================== -->\n<div class=\"page\">",
            "<!-- ==================== 第 1 页：作品说明单 ==================== -->\n<div class=\"page p1\">",
        ),
        (
            "<!-- ==================== 第 3 页：第 1 章 赛题解构与数据深度诊断 ==================== -->\n<div class=\"page\">",
            "<!-- ==================== 第 3 页：第 1 章 赛题解构与数据深度诊断 ==================== -->\n<div class=\"page p3\">",
        ),
        (
            '<img src="{f1}" style="max-height: 76mm; width: auto; max-width: 100%;" alt="图1">',
            '<img src="{f1}" style="max-height: 61mm; width: auto; max-width: 100%;" alt="图1">',
        ),
        (
            "<!-- ==================== 第 5 页：第 3 章 异构概率分位建模与跨家族 SuperBlend ==================== -->\n<div class=\"page\">",
            "<!-- ==================== 第 5 页：第 3 章 异构概率分位建模与跨家族 SuperBlend ==================== -->\n<div class=\"page p5\">",
        ),
    ]

    for old, new in replacements:
        assert old in text, f"未匹配到锚点，请检查 build_report_pdf.py: {old[:60]}"
        text = text.replace(old, new, 1)

    TARGET.write_text(text, encoding="utf-8")
    print(f"[OK] 已成功修补第 1 / 3 / 5 页防溢出样式: {TARGET}")


if __name__ == "__main__":
    main()