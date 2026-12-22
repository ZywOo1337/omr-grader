"""结果展示与导出：绘图、CSV、JSON和离线HTML报告。

汇报算法时先看 demo.py 和 omr.py；本文件负责把计算结果展示出来。
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np

from omr import STATUS, save_image


def histogram_image(samples: np.ndarray, threshold: float) -> np.ndarray:
    """绘制选项内部灰度直方图，红线是Otsu自动求出的阈值。"""
    chart = np.full((400, 850, 3), 255, np.uint8)
    hist = np.bincount(samples.ravel(), minlength=256).astype(float)
    heights = np.log1p(hist) / max(1, np.log1p(hist.max())) * 270
    for i, height in enumerate(heights):
        x = 48 + i * 3
        color = (120, 90, 40) if i <= threshold else (170, 170, 170)
        cv2.line(chart, (x, 330), (x, 330 - int(height)), color, 2)
    tx = 48 + round(threshold) * 3
    cv2.line(chart, (tx, 45), (tx, 333), (20, 40, 220), 2)
    cv2.putText(chart, f"ROI histogram | Otsu T={threshold:.0f} | log(1+count)",
                (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1)
    for tick in (0, 50, 100, 150, 200, 255):
        cv2.putText(chart, str(tick), (40 + tick * 3, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1)
    cv2.putText(chart, "Normalized gray level (0=black, 255=white)",
                (190, 386), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    return chart


def annotate(result: dict, warped: np.ndarray, template: dict) -> np.ndarray:
    """用绿/红/蓝/橙色标记正确、错误、标准答案和待复核痕迹。"""
    canvas = warped.copy()
    ew, eh = template["option_size"]
    for q in result["questions"]:
        for option in q["options"]:
            letter = option["option"]
            if letter == q["answer"]:
                color = (20, 150, 20) if q["correct"] else (40, 40, 230)
            elif letter in q["weak"] or letter in q["filled"]:
                color = (0, 160, 230)
            elif letter == q["standard"]:
                color = (230, 120, 0)
            else:
                continue
            x, y = option["center"]
            cv2.rectangle(canvas, (x - ew // 2 - 3, y - eh // 2 - 3),
                          (x + ew // 2 + 3, y + eh // 2 + 3), color, 2)
        first = q["options"][0]["center"]
        label = f"Q{q['number']}:{q['answer'] or ('-' if q['status']=='blank' else '?')}"
        cv2.putText(canvas, label, (max(2, first[0] - ew // 2), max(15, first[1] - eh // 2 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 if eh < 50 else 0.6,
                    (0, 120, 0) if q["correct"] else (30, 30, 230), 1, cv2.LINE_AA)
    banner = np.full((85, canvas.shape[1], 3), 248, np.uint8)
    cv2.putText(banner, f"Score: {result['score']:.1f}/{result['total_points']:g} | "
                f"Correct: {result['correct_count']}/{result['question_count']} | "
                f"Review: {len(result['review_questions'])}",
                (20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2)
    cv2.putText(banner, "Green=correct  Red=wrong  Blue=key  Orange=review", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (65, 65, 65), 1)
    return np.vstack([banner, canvas])


def save_result(output: Path, result: dict, images: dict, template: dict) -> None:
    """保存中间图、逐题裁图、JSON和CSV，便于展示与核对。"""
    output.mkdir(parents=True, exist_ok=True)
    images["09_graded"] = annotate(result, images["02_rectified"], template)
    for name, image in images.items():
        save_image(output / f"{name}.png", image)
    # 每题额外保存一张原始选项裁图，方便复核浅痕和多涂。
    warped = images["02_rectified"]
    ew, eh = template["option_size"]
    for q in result["questions"]:
        centers = np.asarray([o["center"] for o in q["options"]])
        x0, y0 = np.maximum(centers.min(axis=0) - [ew // 2 + 5, eh // 2 + 8], 0)
        x1, y1 = np.minimum(centers.max(axis=0) + [ew // 2 + 6, eh // 2 + 9],
                            [warped.shape[1], warped.shape[0]])
        save_image(output / f"question_{q['number']:02d}.png", warped[y0:y1, x0:x1])
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "details.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["题号", "识别答案", "深涂选项", "浅痕选项", "标准答案", "状态", "是否正确", "得分",
                         "需复核", "A填涂比例", "B填涂比例", "C填涂比例", "D填涂比例", "说明"])
        for q in result["questions"]:
            writer.writerow([q["number"], q["answer"] or "", "".join(q["filled"]), "".join(q["weak"]),
                             q["standard"], STATUS[q["status"]], int(q["correct"]), round(q["points"], 4),
                             int(q["needs_review"]), *[round(o["ink_ratio"], 4) for o in q["options"]], q["reason"]])


def write_report(output: Path, results: list[dict], folders: list[str]) -> Path:
    """生成可离线打开的HTML报告；转义文本，避免文本被当作HTML执行。"""
    e = html.escape
    cards = []
    for result, folder in zip(results, folders):
        prefix = f"{folder}/" if folder else ""
        rows = []
        for q in result["questions"]:
            ratios = " / ".join(f"{o['ink_ratio']:.0%}" for o in q["options"])
            answer = q["answer"] or ("空白" if q["status"] == "blank" else "待定")
            candidates = f"深涂 {''.join(q['filled']) or '—'} · 浅痕 {''.join(q['weak']) or '—'}"
            rows.append(f"<tr class='{'review' if q['needs_review'] else ''}'><td>{q['number']}</td>"
                        f"<td><img class='strip' alt='第{q['number']}题选项' loading='lazy' src='{e(prefix)}question_{q['number']:02d}.png'></td>"
                        f"<td><b>{e(answer)}</b><small>{e(candidates)}</small></td><td>{q['standard']}</td>"
                        f"<td>{'✓' if q['correct'] else '×'}</td><td>{q['points']:g}</td>"
                        f"<td>{e(ratios)}</td><td>{e(STATUS[q['status']])}<small>{e(q['reason'])}</small></td></tr>")
        figures = []
        for filename, label in [("01_corners", "原图定位"), ("02_rectified", "几何校正"),
                                ("04_normalized", "光照归一化"), ("05_binary", "Otsu阈值分割"),
                                ("07_histogram", "选项内部灰度直方图"), ("09_graded", "评分标注")]:
            figures.append(f"<figure><a href='{e(prefix + filename)}.png' target='_blank'>"
                           f"<img alt='{label}' loading='lazy' src='{e(prefix + filename)}.png'></a><figcaption>{label}</figcaption></figure>")
        review = "、".join(map(str, result["review_questions"])) or "无"
        policy = "严格填涂" if result["policy"] == "strict" else "兼容浅痕"
        cards.append(f"<section id='{e(result['template_id'])}'><h2>{e(result['template_name'])}</h2>"
                     f"<div class='metrics'><strong>{result['score']:g}<span> / {result['total_points']:g}分"
                     f"{'（暂定）' if result['provisional'] else ''}</span></strong>"
                     f"<p>答对 {result['correct_count']} / {result['question_count']} 题 · {policy}策略 · "
                     f"Otsu阈值 {result['threshold']:g}</p></div>"
                     f"<p>识别：<code>{e(result['recognized'])}</code><br>标准：<code>{result['answer_key']}</code></p>"
                     f"<p class='notice'>待复核题号：{review}。? 表示待定，- 表示空白。"
                     "绿色=正确，红色=错误，蓝色=标准答案，橙色=待复核痕迹。</p>"
                     f"<div class='gallery'>{''.join(figures)}</div>"
                     f"<p><a href='{e(prefix)}details.csv'>逐题CSV</a> · <a href='{e(prefix)}result.json'>完整JSON</a></p>"
                     "<div class='table-wrap'><table><thead><tr><th>题号</th><th>原始选项裁图（A→D）</th>"
                     "<th>识别</th><th>标准</th><th>判定</th><th>得分</th><th>填涂比例 A/B/C/D</th><th>状态与依据</th>"
                     f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>")
    navigation = " · ".join(f"<a href='#{e(r['template_id'])}'>{e(r['template_name'].split('：')[0])}</a>" for r in results)
    document = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>答题卡识别与评分报告</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#182c42;font:15px/1.65 'Microsoft YaHei',sans-serif}
main{max-width:1440px;margin:auto;padding:32px}header,section{background:white;border:1px solid #dfe7ef;border-radius:16px;padding:28px;margin-bottom:24px}
h1{font-size:30px;margin:0 0 10px}h2{margin:0 0 14px}p{margin:12px 0}a{color:#126caf}code{font-family:Consolas,monospace;letter-spacing:2px;font-size:17px}
.metrics{border-left:5px solid #148088;padding-left:18px}.metrics strong{font-size:42px;color:#116c73}.metrics span{font-size:19px;font-weight:400}
.notice{background:#fff5da;padding:12px;border-radius:7px}.gallery{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:20px 0}
figure{margin:0;background:#f5f7fa;border-radius:9px;padding:10px}figure img{width:100%;height:290px;object-fit:contain}figcaption{text-align:center;font-weight:bold}
.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid #e1e7ed;text-align:left;padding:9px;vertical-align:middle}
th{background:#edf3f8;white-space:nowrap}.review{background:#fffaf0}.strip{width:240px;max-height:80px;object-fit:contain}small{display:block;color:#5d6d7d;min-width:130px}
@media(max-width:800px){main{padding:12px}header,section{padding:16px}.gallery{grid-template-columns:repeat(2,1fr)}figure img{height:190px}}
</style><main><header><h1>答题卡自动识别与评分</h1><p>Python + OpenCV · 四点透视校正 → 光照补偿 → 灰度直方图 / Otsu → 逐格填涂识别 → 自动评分</p>
<p>默认每卡100分、各题等分。严格策略只接受唯一明显填涂；浅涂、勾叉等稀疏笔画留待复核。
明显填涂旁的浅痕会提示复核，暂按深涂计分。分数是依照当前策略计算的结果，包含复核项时标为暂定。</p>"""
    document += f"<nav>{navigation}</nav></header>{''.join(cards)}</main></html>"
    path = output / "report.html"
    path.write_text(document, encoding="utf-8")
    return path
