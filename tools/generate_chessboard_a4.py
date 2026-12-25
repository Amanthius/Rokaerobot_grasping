# -*- coding: utf-8 -*-
"""
生成标准 A4 横向 (297mm × 210mm) 1:1 实际尺寸手眼标定棋盘格。
默认规格：10×7 个黑白方格 -> BOARD_SIZE = (9, 6) 内角点（奇偶非对称，无 90°/180° 歧义），
单格边长 25.0 mm (SQUARE_SIZE = 0.025 m)，附带 100 mm 直尺校验标尺。

输出：
  - config/chessboard_A4_9x6_25mm.pdf  (矢量 PDF，推荐用于 100% 实际大小打印)
  - config/chessboard_A4_9x6_25mm.png  (300 DPI 位图备份，可直接用 OpenCV 校验)
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# ================= 棋盘格参数区 =================
A4_WIDTH_MM = 297.0
A4_HEIGHT_MM = 210.0

INNER_CORNERS_COLS = 9     # 横向内角点数 (= 横向格子数 - 1)
INNER_CORNERS_ROWS = 6     # 纵向内角点数 (= 纵向格子数 - 1)
SQUARE_SIZE_MM = 25.0      # 单个方格边长 (毫米)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
OUTPUT_BASENAME = "chessboard_A4_9x6_25mm"
# =================================================


def generate_chessboard(output_dir=OUTPUT_DIR, basename=OUTPUT_BASENAME):
    os.makedirs(output_dir, exist_ok=True)

    n_cols = INNER_CORNERS_COLS + 1  # 10 格
    n_rows = INNER_CORNERS_ROWS + 1  # 7 格
    board_w = n_cols * SQUARE_SIZE_MM  # 250.0 mm
    board_h = n_rows * SQUARE_SIZE_MM  # 175.0 mm

    margin_x = (A4_WIDTH_MM - board_w) / 2.0  # 23.5 mm
    margin_y = (A4_HEIGHT_MM - board_h) / 2.0  # 17.5 mm

    fig_w_in = A4_WIDTH_MM / 25.4
    fig_h_in = A4_HEIGHT_MM / 25.4
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, A4_WIDTH_MM)
    ax.set_ylim(0.0, A4_HEIGHT_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # 白色背景
    ax.add_patch(Rectangle((0, 0), A4_WIDTH_MM, A4_HEIGHT_MM, facecolor="white", edgecolor="none"))

    # 绘制 10x7 棋盘格（左上角设为黑格，四周保留完整白边便于角点检测）
    for r in range(n_rows):
        for c in range(n_cols):
            # y 轴向上，第 0 行在最上方
            x = margin_x + c * SQUARE_SIZE_MM
            y = margin_y + (n_rows - 1 - r) * SQUARE_SIZE_MM
            if (r + c) % 2 == 0:
                ax.add_patch(
                    Rectangle((x, y), SQUARE_SIZE_MM, SQUARE_SIZE_MM, facecolor="black", edgecolor="none")
                )

    # 顶部标题与参数说明（位于上方留白区）
    header_y = margin_y + board_h + 7.5
    ax.text(
        A4_WIDTH_MM / 2.0,
        header_y,
        (
            f"A4 100% Actual Size (No Scaling)  |  {n_cols}x{n_rows} Squares  |  "
            f"BOARD_SIZE = ({INNER_CORNERS_COLS}, {INNER_CORNERS_ROWS})  |  "
            f"SQUARE_SIZE = {SQUARE_SIZE_MM:.1f} mm ({SQUARE_SIZE_MM / 1000.0:.3f} m)"
        ),
        ha="center",
        va="center",
        fontsize=8.5,
        color="#222222",
        fontweight="bold",
    )

    # 底部 100 mm 物理校验标尺（用于打印后用直尺核验无缩放）
    bar_x0 = (A4_WIDTH_MM - 100.0) / 2.0
    bar_y = 6.5
    tick_h = 3.2
    ax.plot([bar_x0, bar_x0 + 100.0], [bar_y, bar_y], color="black", linewidth=1.2)
    for mm, label in [(0, "0"), (25, "25"), (50, "50"), (75, "75"), (100, "100 mm")]:
        x_tick = bar_x0 + mm
        h = tick_h if mm in (0, 50, 100) else tick_h * 0.65
        ax.plot([x_tick, x_tick], [bar_y, bar_y + h], color="black", linewidth=1.0)
        ax.text(x_tick, bar_y - 1.6, label, ha="center", va="top", fontsize=6.5, color="#333333")

    ax.text(
        bar_x0 - 4.0,
        bar_y + 1.0,
        "Ruler Check (4 squares = 100 mm):",
        ha="right",
        va="center",
        fontsize=6.5,
        color="#333333",
    )

    pdf_path = os.path.join(output_dir, f"{basename}.pdf")
    png_path = os.path.join(output_dir, f"{basename}.png")

    fig.savefig(pdf_path, format="pdf", facecolor="white", dpi=300)
    fig.savefig(png_path, format="png", facecolor="white", dpi=300)
    plt.close(fig)

    print(f">>> 已生成 A4 矢量标定板 PDF: {pdf_path}")
    print(f">>> 已生成 A4 300DPI 备份 PNG: {png_path}")
    print(
        f"    规格: {n_cols}x{n_rows} 格 | BOARD_SIZE=({INNER_CORNERS_COLS}, {INNER_CORNERS_ROWS}) | "
        f"SQUARE_SIZE={SQUARE_SIZE_MM:.1f} mm ({SQUARE_SIZE_MM / 1000.0:.3f} m)"
    )
    print(f"    边距: 左右 {margin_x:.1f} mm, 上下 {margin_y:.1f} mm (打印请选择 100% 实际大小/无缩放)")
    return pdf_path, png_path


if __name__ == "__main__":
    generate_chessboard()
