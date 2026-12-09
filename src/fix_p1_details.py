from __future__ import annotations

import re
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "build_report_pdf.py"


def main() -> None:
    text = TARGET.read_text(encoding="utf-8")

    p1_replacements = [
        (
            "P1-1 (第1页01表)",
            "MD5/行数校验全通过",
            "ID 对齐/行数/合规校验全通过",
        ),
        (
            "P1-2 (第2页C5)",
            "并逐像素检出图 1/3/4/5 局部遮挡",
            "并逐像素检出图 1/3/4 局部遮挡",
        ),
        (
            "P1-3a (第6页§4.3 包络定理表述)",
            "恰好等于其对偶总影子价格",
            "可近似表征为其对偶总影子价格",
        ),
        (
            "P1-3b (第6页§4.3 小样本占比口径)",
            "对占比不足 1% 的 <code>LSP_0001 / 0005 / 0008</code>",
            "对占比最小（< 2.5%）的小样本组 <code>LSP_0001 / 0005 / 0008</code>",
        ),
        (
            "P1-4 (第9页§6 Holdout 均值舍入)",
            "本地 Holdout 最优预测（244.48h / 245.45h）",
            "本地 Holdout 最优预测（244.52h / 245.45h）",
        ),
        (
            "P1-5 (第10页§7.1 内存规格)",
            "峰值内存 < 6 GB",
            "常规 16–32 GB 内存",
        ),
    ]

    for tag, old, new in p1_replacements:
        if old in text:
            text = text.replace(old, new, 1)
            print(f"[FIXED] {tag}")
        elif new in text:
            print(f"[SKIP ] {tag} 已是最新版")
        else:
            raise AssertionError(f"未找到目标片段 [{tag}]: {old}")

    # 顺手清理第 1 页 TEAM_INFO 残留方括号与重复姓名（若尚未手动改掉）
    cleanup_pairs = [
        ('"[hanhanhan]"', '"hanhanhan"'),
        ('"[海南比勒费尔德应用科学大学]"', '"海南比勒费尔德应用科学大学"'),
    ]
    for old, new in cleanup_pairs:
        if old in text:
            text = text.replace(old, new, 1)
            print(f"[CLEAN] {old} -> {new}")

    text, n_mem = re.subn(
        r'"members":\s*"刘思维\[.*?\]"',
        '"members": "刘思维（共 1 人）"',
        text,
        count=1,
    )
    if n_mem:
        print('[CLEAN] members -> "刘思维（共 1 人）"')

    TARGET.write_text(text, encoding="utf-8")
    print(f"\n[DONE] 全部 P1 严谨度细节已写入: {TARGET}")


if __name__ == "__main__":
    main()