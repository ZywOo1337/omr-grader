"""完整程序入口：--gui打开界面；--demo处理三张样例；--image处理单张照片。

汇报代码优先看 demo.py，本文件保留原来的命令行功能。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import webbrowser

from omr import ROOT, OMRError, load_templates, process_file
from reporting import write_report


def parser() -> argparse.ArgumentParser:
    """声明用户可设置的图片、版式、标准答案、策略和输出目录。"""
    cli = argparse.ArgumentParser(description="Python/OpenCV答题卡自动识别与评分系统")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="处理随项目附带的三张样例（默认）")
    mode.add_argument("--gui", action="store_true", help="打开桌面图形界面")
    mode.add_argument("--image", type=Path, help="待识别照片")
    cli.add_argument("--template", choices=("card1", "card2", "card3"), help="照片对应的打印版式")
    cli.add_argument("--answers", help="自定义标准答案；只用于评分，不参与识别")
    cli.add_argument("--templates", type=Path, help="自定义版式JSON文件")
    cli.add_argument("--output", type=Path, help="结果目录，默认outputs（单图为outputs/single）")
    cli.add_argument("--policy", choices=("strict", "lenient"), default="strict", help="严格填涂或兼容浅痕")
    cli.add_argument("--points", type=float, default=100, help="每张卡的总分，默认100")
    cli.add_argument("--open", action="store_true", help="完成后在浏览器打开离线报告")
    return cli


def main(argv: list[str] | None = None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    if args.gui:
        # 界面与命令行调用同一套核心算法。
        from gui import launch
        launch()
        return 0
    if args.image and not args.template:
        cli.error("单图识别需要 --template card1/card2/card3")
    if not args.image and (args.answers or args.template):
        cli.error("--answers与--template仅用于--image单图模式")
    templates = load_templates(args.templates)
    output = (args.output or ROOT / "outputs" / ("single" if args.image else "")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(args.image, args.template, "")] if args.image else [
        (ROOT / "data" / f"card{n}.png", f"card{n}", f"card{n}") for n in (1, 2, 3)]
    results, folders, errors = [], [], []
    # 每张卡独立处理；某张失败时记录原因，继续处理其他卡。
    for image, template_id, folder in jobs:
        try:
            result = process_file(image, template_id, output / folder, args.answers,
                                  args.policy, args.points, templates)
        except (OMRError, OSError) as exc:
            errors.append({"image": str(image), "error": str(exc)})
            print(f"[失败] {image}: {exc}", file=sys.stderr)
            continue
        results.append(result)
        folders.append(folder)
        print(f"{template_id}: {result['recognized']} | "
              f"{result['correct_count']}/{result['question_count']} | "
              f"{result['score']:g}/{result['total_points']:g} | "
              f"review={result['review_questions']} | T={result['threshold']:g}")
    summary = [{key: r[key] for key in ("template_id", "recognized", "answer_key", "score", "correct_count",
                                        "question_count", "threshold", "policy", "review_questions", "provisional")}
               for r in results]
    (output / "summary.json").write_text(json.dumps({"results": summary, "errors": errors},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    if results:
        # 把已有计算结果生成报告，报告代码不参与识别判定。
        report = write_report(output, results, folders)
        print(f"Report: {report}")
        if args.open:
            webbrowser.open(report.as_uri())
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
