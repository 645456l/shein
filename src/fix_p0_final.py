from __future__ import annotations

import re
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
WORK_DIR = SRC_DIR.parent
BUILD_PDF_PY = SRC_DIR / "build_report_pdf.py"
CONFIG_PY = SRC_DIR / "config.py"
AI_LOG_MD = WORK_DIR / "report" / "SHEIN_F4_AI协作记录.md"
README_MD = WORK_DIR / "README.md"

REPO_URL = "https://github.com/645456l/shein"

# ==================== 按实际情况核对以下 6 项（均已去方括号） ====================
AI_LOG_VALUES = {
    "gemini_quota": "订阅制（已有个人会员，无额外按量费用）",
    "local_tool_name": "Google Antigravity（本地 AI 编程助手）",
    "local_tool_quota": "订阅制（无额外按量费用）",
    "total_hours": "约 24 小时（2026-12-08 至 12-09 集中开发与验证）",
    "total_cost": "0 元（仅使用已有订阅额度，无额外 API 费用）",
    "saved_hours": "约 15–20 小时（主要节省在向量化代码编写与排版调试）",
}
# ==============================================================================


def fix_build_report_pdf() -> None:
    text = BUILD_PDF_PY.read_text(encoding="utf-8")

    # 1. 写入真实 GitHub 链接与干净的团队成员字段
    text, n_url = re.subn(
        r'"repo_url":\s*".*?"',
        f'"repo_url": "{REPO_URL}"',
        text,
        count=1,
    )
    assert n_url == 1, "未匹配到 TEAM_INFO['repo_url']"

    text, _ = re.subn(
        r'"members":\s*".*?"',
        '"members": "刘思维（共 1 人）"',
        text,
        count=1,
    )

    # 2. 将 && 命令拆成两行（兼容 Windows PowerShell 5.1）
    split_pat = r"python make_report_figures\.py\s*(?:&amp;&amp;|&&)\s*python build_report_pdf\.py[^\n]*"
    split_rep = (
        "python make_report_figures.py                     # 7. 复现全部 6 张高清图 (&lt;10 s)\n"
        "python build_report_pdf.py                        # 8. 构建终版 9 页 PDF (&lt;5 s)"
    )
    text, n_cmd = re.subn(split_pat, split_rep, text, count=1)
    if n_cmd:
        print("[P0-1] 已将 build_report_pdf.py 中的 && 拆为两行（PowerShell 兼容）")
    else:
        print("[P0-1] build_report_pdf.py 命令已是分行写法，跳过")

    # 微调第 1 页代码块行高，抵消多出 1 行的高度，确保绝不触底溢出
    text = text.replace(
        ".p1 .code-box {{ font-size: 7.0pt; line-height: 1.28; padding: 1.9mm 2.6mm; margin: 1.2mm 0 0 0; }}",
        ".p1 .code-box {{ font-size: 6.9pt; line-height: 1.20; padding: 1.5mm 2.4mm; margin: 1.0mm 0 0 0; }}",
    )

    assert "[可访问" not in text and "[待填" not in text, "build_report_pdf.py 仍存在未清理占位符"
    BUILD_PDF_PY.write_text(text, encoding="utf-8")
    print(f"[P0-1 OK] 已更新仓库链接为 {REPO_URL}: {BUILD_PDF_PY}")


def fix_ai_log() -> None:
    if not AI_LOG_MD.exists():
        raise FileNotFoundError(f"未找到 {AI_LOG_MD}，请先运行 python split_ai_log.py")

    text = AI_LOG_MD.read_text(encoding="utf-8")
    replacements = [
        ("[请按实核对：免费额度 / 订阅制]", AI_LOG_VALUES["gemini_quota"]),
        ("本地 AI 编程助手（按实际使用工具核对版本）", AI_LOG_VALUES["local_tool_name"]),
        ("[请按实核对：无 / 订阅制]", AI_LOG_VALUES["local_tool_quota"]),
        ("[请按实核对：约 XX 小时（2026-12-08 至 12-09 集中冲刺）]", AI_LOG_VALUES["total_hours"]),
        ("[请按实核对：约 XX 元 / 仅使用已有订阅额度]", AI_LOG_VALUES["total_cost"]),
        ("[请按实核对：约 15–20 小时，主要节省在向量化代码编写与排版调试]", AI_LOG_VALUES["saved_hours"]),
    ]

    for old, new in replacements:
        if old in text:
            text = text.replace(old, new, 1)

    leftover = re.findall(r"\[请按实核对.*?\]|\[待填.*?\]", text)
    assert not leftover, f"AI 协作记录仍残留占位符: {leftover}"
    AI_LOG_MD.write_text(text, encoding="utf-8")
    print(f"[P0-2 OK] 已清理全部 6 处占位符: {AI_LOG_MD}")


def fix_config_paths() -> None:
    text = CONFIG_PY.read_text(encoding="utf-8")

    new_block = (
        "WORK_DIR = Path(__file__).resolve().parent.parent\n"
        'DATA_DIR = WORK_DIR / "data"\n'
        '_PACK_DATA = WORK_DIR / "F4_包裹何时到_资料包" / "data"\n'
        "RAW_DIR = _PACK_DATA if _PACK_DATA.exists() else DATA_DIR"
    )

    if "_PACK_DATA = WORK_DIR /" in text:
        print(f"[P0-3] {CONFIG_PY} 已是相对路径写法，跳过")
        return

    # 匹配原硬编码 WORK_DIR 与 RAW_DIR 两行
    pat = (
        r'WORK_DIR\s*=\s*Path\([^)]+\)\s*\n'
        r'(?:DATA_DIR\s*=\s*[^\n]+\n)?'
        r'RAW_DIR\s*=\s*Path\([^)]+\)'
    )
    text, n_cfg = re.subn(pat, new_block, text, count=1)
    assert n_cfg == 1, "未匹配到 config.py 中的 WORK_DIR / RAW_DIR 硬编码行，请手动核对第 1–10 行"

    CONFIG_PY.write_text(text, encoding="utf-8")
    print(f"[P0-3 OK] 已改为自动兼容相对路径: {CONFIG_PY}")


def sync_readme() -> None:
    if not README_MD.exists():
        return
    text = README_MD.read_text(encoding="utf-8")
    text, n = re.subn(
        r"python make_report_figures\.py\s*&&\s*python build_report_pdf\.py[^\n]*",
        "python make_report_figures.py                         # 7. 复现全部 6 张高清图 (<10 s)\n"
        "    python build_report_pdf.py                            # 8. 构建终版 9 页 PDF (<5 s)",
        text,
        count=1,
    )
    if n:
        README_MD.write_text(text, encoding="utf-8")
        print(f"[SYNC OK] README.md 同步拆分为两行: {README_MD}")


def main() -> None:
    fix_build_report_pdf()
    fix_ai_log()
    fix_config_paths()
    sync_readme()
    print("\n[ALL 3 P0 FIXES DONE] 请运行 python build_report_pdf.py 重导终版 PDF 并推送 Git。")


if __name__ == "__main__":
    main()