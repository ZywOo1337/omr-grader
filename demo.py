"""汇报用简化入口：按顺序展示五步算法，底层与桌面界面共用。

运行：python demo.py                  严格填涂策略
      python demo.py --lenient        兼容浅痕策略
输出：outputs/demo/report.html 或 outputs/demo_lenient/report.html
"""
import argparse

from omr import (ROOT, grade, load_templates, locate_options, normalize_lighting,
                 read_answers, read_image, rectify, segment_otsu)
from reporting import histogram_image, save_result, write_report


def analyze_card(card_id, config, output, policy="strict"):
    """一张照片的完整处理流程：读图 → 五步处理 → 保存。"""
    # 标准答案单独取出，图像识别阶段只接收布局信息。
    template = config.copy()
    answer_key = template.pop("answer_key")
    image_path = ROOT / "data" / f"{card_id}.png"
    image = read_image(image_path)

    # 第1步：几何校正。
    # 第一张找粉色表格四角；后两张找四个黑色定位块。
    # 将四点映射到固定矩形，得到正视图，便于统一定位选项。
    warped, geometry, corners = rectify(image, template)

    # 第2步：预处理与选项定位。
    # 灰度化、补偿阴影；在模板预计位置附近寻找实际选项轮廓。
    gray, normalized, strokes = normalize_lighting(warped)
    rows = locate_options(normalized, template)

    # 第3步：直方图阈值分割。
    # Otsu自动求阈值T，反向二值化后白色代表深色墨迹。
    threshold, binary, samples = segment_otsu(normalized, rows)

    # 第4步：填涂识别。
    # 计算内部墨迹比例，区分唯一深涂、多选、浅痕待定和空白。
    result = read_answers(rows, binary, normalized, strokes, template, policy)

    # 第5步：自动评分。到这一步才使用标准答案。
    # 每张卡满分100分，各题等分；默认浅痕待定题暂不计分。
    grade(result, answer_key, points=100)

    # 以下只负责输出，不改变上面的识别、评分结果。
    result.update(template_id=card_id, template_name=config["name"],
                  source=str(image_path), geometry=geometry, threshold=threshold)
    images = {"01_corners": corners, "02_rectified": warped, "03_gray": gray,
              "04_normalized": normalized, "05_binary": binary,
              "07_histogram": histogram_image(samples, threshold), "08_strokes": strokes}
    save_result(output / card_id, result, images, template)
    return result


def main():
    # 保留一个策略开关，汇报时重点讲算法，不必解释复杂命令行参数。
    parser = argparse.ArgumentParser(description="答题卡五步流程演示")
    parser.add_argument("--lenient", action="store_true", help="接受唯一浅痕，仍提示复核")
    args = parser.parse_args()
    policy = "lenient" if args.lenient else "strict"
    output = ROOT / "outputs" / ("demo_lenient" if args.lenient else "demo")
    templates = load_templates()
    results = []
    for card_id, template in templates.items():
        result = analyze_card(card_id, template, output, policy)
        results.append(result)
        print(f"{card_id}: {result['recognized']} | "
              f"答对{result['correct_count']}/{result['question_count']}题 | "
              f"{result['score']:g}分 | 待复核{result['review_questions']}")
    report = write_report(output, results, list(templates))
    print(f"报告：{report}")


if __name__ == "__main__":
    main()
