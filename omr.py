"""答题卡核心算法：几何校正 → 灰度预处理 → Otsu分割 → 填涂识别 → 评分。

汇报先看 demo.py 中的五步调用，再按需展开本文件中的对应函数。
模板只描述校正后的打印布局；标准答案只在最后评分时使用，不参与图像识别。
绘图和文件导出已移到 reporting.py，避免与算法混在一起。
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
LETTERS = "ABCD"
STATUS = {"single": "正常填涂", "blank": "未填涂", "multiple": "多选",
          "uncertain": "浅涂/稀疏笔画", "accepted_mark": "兼容接受浅涂/笔画"}


class OMRError(ValueError):
    """照片或模板不符合要求时，给出明确错误信息。"""


# 输入：读取模板和照片

def load_templates(path: str | Path | None = None) -> dict:
    """读取三种卡片的布局、选项尺寸及默认标准答案。"""
    return json.loads(Path(path or ROOT / "templates.json").read_text(encoding="utf-8"))


def read_image(path: str | Path) -> np.ndarray:
    """读取彩色照片；fromfile + imdecode 可兼容Windows中文路径。"""
    path = Path(path)
    if not path.is_file():
        raise OMRError(f"找不到图片：{path}")
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OMRError(f"无法解码图片：{path}")
    if min(image.shape[:2]) < 200:
        raise OMRError("图片过小，请使用清晰原图（短边至少200像素）。")
    return image


# 第1步　几何校正

def rectify(image: np.ndarray, template: dict) -> tuple[np.ndarray, dict, np.ndarray]:
    """第1步：把倾斜拍摄的卡片，透视变换为统一尺寸的正视图。"""
    # 缩图用于快速找四角，透视变换仍使用原图，保留填涂细节。
    scale = min(1.0, 1600.0 / max(image.shape[:2]))
    working = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image.copy()
    corners = (find_magenta_table(working) if template["geometry"] == "magenta_table"
               else find_markers(working))
    width, height = template["size"]
    destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    # H为3×3单应矩阵，四组对应点即可求出平面透视变换。
    matrix = cv2.getPerspectiveTransform(corners / scale, destination)
    warped = cv2.warpPerspective(image, matrix, (width, height))
    preview = working.copy()
    cv2.polylines(preview, [corners.astype(np.int32)], True, (0, 180, 0), 3)
    for number, (x, y) in enumerate(corners):
        cv2.circle(preview, (round(float(x)), round(float(y))), 8, (0, 0, 255), -1)
        cv2.putText(preview, ["TL", "TR", "BR", "BL"][number],
                    (round(float(x)) + 10, round(float(y)) + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    geometry = {"method": template["geometry"], "corners_original": (corners / scale).tolist(),
                "homography": matrix.tolist(), "output_size": [width, height]}
    return warped, geometry, preview


def find_magenta_table(image: np.ndarray) -> np.ndarray:
    """第1张：利用粉红边框的HSV颜色特征，提取表格外侧四边形。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (140, 55, 50), (179, 255, 255))
    mask |= cv2.inRange(hsv, (0, 55, 50), (10, 255, 255))
    # 闭运算连接边框的小缝隙，再找面积最大的外轮廓。
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise OMRError("未检测到粉色表格边框，请检查图片与模板是否匹配。")
    contour = max(contours, key=cv2.contourArea)
    polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
    if len(polygon) != 4 or cv2.contourArea(polygon) < 0.15 * image.shape[0] * image.shape[1]:
        raise OMRError("粉色表格边框不完整，无法进行可靠的四点校正。")
    return order_corners(polygon)


def find_markers(image: np.ndarray) -> np.ndarray:
    """第2、3张：筛选实心黑方块，再寻找包围卡片的四个定位块。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 101, 15)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    candidates = []
    for contour in contours:
        # 先用面积、四边形和长宽比去掉文字、线条等干扰。
        area = cv2.contourArea(contour)
        if not 0.0004 * height * width < area < 0.004 * height * width:
            continue
        polygon = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        rw, rh = cv2.minAreaRect(contour)[1]
        if rh == 0 or not 0.65 < rw / rh < 1.5 or area / (rw * rh) < 0.8:
            continue
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if not np.any(mask):
            continue
        if cv2.mean(binary, mask=mask)[0] < 0.8 * 255 or cv2.mean(gray, mask=mask)[0] > 100:
            continue
        center = np.mean(polygon.reshape(4, 2), axis=0)
        if all(np.linalg.norm(center - c) > 10 for c in candidates):
            candidates.append(center)
    if len(candidates) < 4:
        raise OMRError(f"只检测到{len(candidates)}个黑色定位块，需要四角定位块完整可见。")
    # 示例区也有黑色方块，选择包围面积最大的四点组合来排除内部方块。
    # 限制候选数量，防止复杂背景导致组合过多。
    if len(candidates) > 24:
        raise OMRError("黑色方块候选过多，请裁掉复杂背景后重试。")
    choices = []
    for combo in combinations(candidates, 4):
        try:
            polygon = order_corners(combo)
        except OMRError:
            continue
        area = cv2.contourArea(polygon)
        if area > 0.3 * height * width:
            choices.append((area, polygon))
    if not choices:
        raise OMRError("定位块面积/分布不符合整张答题卡，请检查照片或模板。")
    return max(choices, key=lambda item: item[0])[1]


def order_corners(points: np.ndarray) -> np.ndarray:
    """将大致摆正的卡片四角统一排序：左上、右上、右下、左下。"""
    points = np.asarray(points, np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()
    # x+y最小为左上、最大为右下；y-x最小为右上、最大为左下。
    ordered = points[[sums.argmin(), diffs.argmin(), sums.argmax(), diffs.argmax()]]
    if len(np.unique(ordered, axis=0)) != 4 or not cv2.isContourConvex(ordered):
        raise OMRError("定位点无法组成有效四边形，请将答题卡大致摆正。")
    return ordered


# 第2步　预处理与选项定位

def normalize_lighting(warped: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """第2步：灰度化并补偿不均匀光照，同时提取浅铅笔笔画。"""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), 15)
    # 原灰度 / 平滑背景 × 255，减小阴影造成的整体灰度差异。
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    # 黑帽 = 小尺度闭运算 - 原灰度，突出浅笔画，供第3张的待复核判断使用。
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    strokes = cv2.subtract(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, small), gray)
    return gray, normalized, strokes


def locate_options(normalized: np.ndarray, template: dict) -> list[list[dict]]:
    """按模板在附近找选项轮廓，修正纸张轻微弯曲造成的中心偏移。"""
    binary = cv2.adaptiveThreshold(normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 35, 8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    _, solid = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    solid_contours, _ = cv2.findContours(solid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = list(contours) + list(solid_contours)
    ew, eh = template["option_size"]
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        # 允许涂写略微超框；候选中心还必须接近模板预计位置。
        if 0.65 * ew < width < 1.8 * ew and 0.65 * eh < height < 1.6 * eh:
            candidates.append((x + width / 2, y + height / 2, width, height))
    output = []
    for row in expected_centers(template):
        options = []
        for index, (px, py) in enumerate(row):
            near = [c for c in candidates if abs(c[0] - px) < template["search_radius"]
                    and abs(c[1] - py) < template["search_radius"]]
            localized = bool(near)
            if near:
                cx, cy, _, _ = min(near, key=lambda c: ((c[0] - px) ** 2 + (c[1] - py) ** 2)
                                  / 100 + abs(c[2] / ew - 1) + abs(c[3] / eh - 1))
            else:
                cx, cy = px, py
            x, y = round(float(cx)), round(float(cy))
            options.append({"option": LETTERS[index], "center": [x, y],
                            "localized": localized, "localization_method": "contour" if localized else "template",
                            "mask": option_mask(normalized.shape, [x, y], template)})
        # 若某个填涂与字母连成一个轮廓，用同一行另外三个选项拟合缺失中心。
        anchors = [i for i, o in enumerate(options) if o["localized"]]
        if len(anchors) == 3:
            design = np.column_stack([np.ones(3), anchors])
            targets = np.array([options[i]["center"] for i in anchors])
            coefficients = np.linalg.lstsq(design, targets, rcond=None)[0]
            if np.max(np.abs(design @ coefficients - targets)) < 4:
                missing = next(i for i in range(4) if i not in anchors)
                predicted = np.array([1, missing]) @ coefficients
                previous = options[missing]["center"]
                if np.max(np.abs(predicted - previous)) < template["search_radius"]:
                    x, y = np.rint(predicted).astype(int).tolist()
                    options[missing].update(center=[x, y],
                                            mask=option_mask(normalized.shape, [x, y], template), localized=True,
                                            localization_method="row_fit")
        output.append(options)
    matched = sum(o["localized"] for row in output for o in row)
    total = 4 * len(output)
    if matched < 0.8 * total:
        raise OMRError(f"仅{matched}/{total}个选项匹配当前模板（要求至少80%）。"
                       "请先确认照片与所选card版式一致，再检查方向和清晰度。")
    return output


def expected_centers(template: dict) -> list[list[np.ndarray]]:
    """从模板生成每题A/B/C/D的预计中心；两列卡先左列1—10题，再右列11—20题。"""
    if "columns" in template:
        return [[np.array([x, y], float) for x in template["columns"]] for y in template["rows"]]
    centers = []
    rows = template["rows_per_group"]
    for group in template["groups"]:
        tl, tr, br, bl = np.asarray(group, float)
        for row in range(rows):
            left = tl + (bl - tl) * row / (rows - 1)
            right = tr + (br - tr) * row / (rows - 1)
            centers.append([left + (right - left) * col / 3 for col in range(4)])
    return centers


def option_mask(shape: tuple, center: list, template: dict) -> np.ndarray:
    """只采样选项内部，避开印刷边框；统一封装，避免重复绘制代码。"""
    x, y = center
    width, height = template["option_size"]
    mask = np.zeros(shape, np.uint8)
    if template["shape"] == "circle":
        axes = (int(width * 0.32), int(height * 0.32))
        cv2.ellipse(mask, (x, y), axes, 0, 0, 360, 255, -1)
    else:
        dx, dy = int(width * 0.33), int(height * 0.31)
        cv2.rectangle(mask, (x - dx, y - dy), (x + dx, y + dy), 255, -1)
    if np.count_nonzero(mask) < 50:
        raise OMRError("选项采样区域过小或超出图像边界。")
    return mask


# 第3步　Otsu直方图阈值分割

def segment_otsu(normalized: np.ndarray, rows: list) -> tuple:
    """第3步：汇总选项内部灰度，Otsu自动分割，不使用桌面/标题的像素求阈值。"""
    samples = np.concatenate([normalized[o["mask"] > 0] for row in rows for o in row])
    if float(samples.std()) < 3:
        raise OMRError("选项区域几乎没有灰度变化，无法进行可靠的直方图分割。")
    # Otsu依据256级直方图，选择使前景/背景类间方差最大的阈值T。
    threshold, _ = cv2.threshold(samples, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # 反向二值化：灰度≤T变255（白色墨迹），其余变0（黑色背景）。
    _, binary = cv2.threshold(normalized, threshold, 255, cv2.THRESH_BINARY_INV)
    return float(threshold), binary, samples


# 第4步　填涂识别

def read_answers(rows: list, binary: np.ndarray, normalized: np.ndarray,
                 strokes: np.ndarray, template: dict, policy: str = "strict") -> dict:
    """计算每个选项的填涂比例，再汇总各题识别结果；仍不读取标准答案。"""
    questions = []
    for q, row in enumerate(rows, 1):
        for option in row:
            mask = option.pop("mask") > 0
            # 比例 = 采样区内白色前景像素数 / 采样区总像素数。
            option["ink_ratio"] = float(np.mean(binary[mask] > 0))
            # 浅笔画比例仅用于提示复核，不能直接当作正常深涂。
            option["stroke_ratio"] = float(np.mean(strokes[mask] > 10))
            option["mean_gray"] = float(np.mean(normalized[mask]))
        question = decide_question(row, template, policy)
        question["number"] = q
        questions.append(question)
    return {"policy": policy,
              "question_count": len(rows), "questions": questions,
              "recognized": "".join(q["answer"] or ("-" if q["status"] == "blank" else "?")
                                    for q in questions)}


def decide_question(options: list[dict], template: dict, policy: str) -> dict:
    """第4步的判定规则：唯一深涂、多选、浅痕待定、空白。"""
    filled = [o["option"] for o in options if o["ink_ratio"] >= template["fill_min"]]
    weak = [o["option"] for o in options if o["option"] not in filled and (
        o["ink_ratio"] >= template["uncertain_min"] or (
            template["shape"] == "rectangle" and o["stroke_ratio"] >= template["weak_stroke_min"]))]
    answer = None
    if len(filled) > 1:
        status, reason = "multiple", "多个选项达到深涂阈值，单选题不得分。"
    elif len(filled) == 1:
        status, answer = "single", filled[0]
        reason = "唯一明显填涂。" if not weak else "明显填涂旁有浅痕，暂按深涂计分；请复核擦除/多涂情况。"
    elif weak:
        status, reason = "uncertain", "只有浅涂或稀疏笔画，严格策略暂不计分；请复核。"
        if policy == "lenient" and len(weak) == 1:
            status, answer = "accepted_mark", weak[0]
            reason = "兼容策略接受唯一浅痕/笔画，仍需人工复核。"
    else:
        status, reason = "blank", "未检测到有效填涂。"
    localization_warning = any(not o["localized"] for o in options)
    if localization_warning:
        reason += " 部分选项使用模板预测位置，请检查定位。"
    return {"answer": answer, "status": status, "filled": filled, "weak": weak,
            "needs_review": bool(weak or len(filled) > 1 or localization_warning), "reason": reason,
            "options": options}


# 第5步　自动评分

def grade(recognition: dict, answer_key: str, points: float = 100.0) -> dict:
    """第5步：逐题与标准答案比较；总分 = 答对题数 / 总题数 × 满分。"""
    answer_key = "".join(answer_key.upper().split())
    if len(answer_key) != recognition["question_count"] or set(answer_key) - set(LETTERS):
        raise OMRError(f"标准答案必须为{recognition['question_count']}个A/B/C/D字母。")
    if not np.isfinite(points) or points <= 0:
        raise OMRError("总分必须是有限正数。")
    correct = 0
    for question, standard in zip(recognition["questions"], answer_key):
        question["standard"] = standard
        question["correct"] = question["answer"] == standard
        question["points"] = points / len(answer_key) if question["correct"] else 0.0
        correct += int(question["correct"])
    recognition.update({"answer_key": answer_key, "correct_count": correct,
                        "total_points": points, "score": correct * points / len(answer_key),
                        "review_questions": [q["number"] for q in recognition["questions"] if q["needs_review"]],
                        "blank_questions": [q["number"] for q in recognition["questions"] if q["status"] == "blank"]})
    recognition["provisional"] = bool(recognition["review_questions"])
    return recognition


# 结果输出与完整流程入口

def save_image(path: Path, image: np.ndarray) -> None:
    """保存图片，同时兼容中文目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OMRError(f"无法保存图像：{path}")
    encoded.tofile(str(path))


def recognize(image: np.ndarray, template: dict, policy: str = "strict") -> tuple[dict, dict]:
    """串起图像识别流程；不读取标准答案，返回识别结果和各阶段图像。"""
    from reporting import histogram_image

    if policy not in ("strict", "lenient"):
        raise OMRError("评分策略必须为strict或lenient。")
    # 1. 几何校正：把照片中的答题区域变成固定尺寸。
    warped, geometry, corners = rectify(image, template)
    # 2. 预处理：减小阴影影响，再定位每个选项的内部采样区域。
    gray, normalized, strokes = normalize_lighting(warped)
    rows = locate_options(normalized, template)
    # 3. 直方图分割：Otsu自动求灰度阈值，将墨迹变为白色前景。
    threshold, binary, samples = segment_otsu(normalized, rows)
    # 4. 填涂识别：按内部墨迹比例判断A/B/C/D，保留空白和待定状态。
    result = read_answers(rows, binary, normalized, strokes, template, policy)
    result.update(geometry=geometry, threshold=threshold)
    overlay = warped.copy()
    ew, eh = template["option_size"]
    for row in result["questions"]:
        for option in row["options"]:
            x, y = option["center"]
            cv2.rectangle(overlay, (x - ew // 2, y - eh // 2), (x + ew // 2, y + eh // 2),
                          (170, 130, 30), 1)
    images = {"01_corners": corners, "02_rectified": warped, "03_gray": gray,
              "04_normalized": normalized, "05_binary": binary, "06_options": overlay,
              "07_histogram": histogram_image(samples, threshold), "08_strokes": strokes}
    return result, images


def process_file(image_path: str | Path, template_id: str, output: str | Path,
                 answer_key: str | None = None, policy: str = "strict", points: float = 100,
                 templates: dict | None = None) -> dict:
    """供桌面界面和命令行共用：读取 → 识别 → 评分 → 保存结果。"""
    from reporting import save_result

    templates = templates or load_templates()
    if template_id not in templates:
        raise OMRError(f"未知模板：{template_id}")
    template = templates[template_id]
    result, images = recognize(read_image(image_path), template, policy)
    result.update({"template_id": template_id, "template_name": template["name"],
                   "source": str(Path(image_path).resolve())})
    grade(result, answer_key if answer_key is not None else template["answer_key"], points)
    save_result(Path(output), result, images, template)
    return result
