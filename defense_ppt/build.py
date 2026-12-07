"""Build the graduate defence deck for the PAF-Net thesis."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from deck_kit import *  # noqa
import deck_kit as K

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "paper_figures")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "PAF-Net_硕士学位论文答辩.pptx")
TOTAL = 19


def new(prs, kicker=None, title=None, num=None, foot=True):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    if title:
        header(s, kicker, title, num, TOTAL)
    if foot:
        footer(s)
    return s


def chip(s, x, y, w, text, color, size=9):
    band(s, x, y, w, 0.235, color, rounded=True, adj=0.35)
    tf = textbox(s, x, y + 0.035, w, 0.2)
    para(tf, text, size=size, color=WHITE, bold=True, align=PP_ALIGN.CENTER, first=True)


prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)

# ═══════════════════════════════════════════════════════ 01 封面
s = prs.slides.add_slide(prs.slide_layouts[6])
band(s, 0, 0, SW, SH, NAVY)
band(s, 0, 0, 0.16, SH, BLUE)

tf = textbox(s, 1.05, 1.42, 9.0, 0.3)
para(tf, "硕 士 学 位 论 文 答 辩", size=11.5, color=PALE, bold=True, first=True)

tf = textbox(s, 1.05, 1.92, 10.9, 2.1)
para(tf, "面向小样本县级面板的", size=33, color=WHITE,
     bold=True, first=True, line=1.22)
para(tf, "PAF-Net 单产预测模型研究", size=33, color=WHITE, bold=True, line=1.22)

band(s, 1.05, 4.18, 1.5, 0.05, BLUE)

tf = textbox(s, 1.05, 4.42, 10.4, 0.8)
para(tf, "县内网格不先平均 · 逐格逐日加权 · 土壤定基线 · 低维绿度 · 一个县年一个单产",
     size=14.5, color=PALE, first=True, line=1.35)

tf = textbox(s, 1.05, 5.62, 11.0, 0.36)
para(tf, [("答辩人：", {"color": PALE}), ("＿＿＿＿＿", {"color": WHITE}),
          ("      指导教师：", {"color": PALE}), ("＿＿＿＿＿", {"color": WHITE}),
          ("      统计学院", {"color": PALE})],
     size=13, first=True)

tf = textbox(s, 1.05, 6.10, 11.0, 0.32)
para(tf, "2026 年 12 月", size=12, color=PALE, first=True)

# ═══════════════════════════════════════════════════════ 02 目录
s = new(prs, "CONTENTS", "汇报框架", 2)
items = [
    ("01", "研究背景与问题", "县级单产为何重要 · 数据构成 · 两个结构性难点"),
    ("02", "现有方法的不足", "已有深度模型与本任务的四处错配"),
    ("03", "模型与创新", "PAF-Net 的亮点：县内网格不先平均 · 逐网格逐日加权 · 低维绿度"),
    ("04", "实证结果与结论", "时间外推 · 输入消融 · 生长季截断 · 空间五折"),
]
for i, (n, t, d) in enumerate(items):
    y = 1.95 + i * 1.20
    tf = textbox(s, 0.95, y - 0.04, 0.9, 0.55)
    para(tf, n, size=26, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, 2.05, y, 3.9, 0.4)
    para(tf, t, size=19, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, 5.95, y + 0.06, 6.6, 0.4)
    para(tf, d, size=13.5, color=GRAY, first=True, line=1.15)
    hairline(s, 0.95, y + 0.72, CW - 0.2, RULE)

# ═══════════════════════════════════════════════════════ 03 背景
s = new(prs, "01 ｜ 研究背景", "县级单产是区域产量预测的核心不确定性", 3)
band(s, ML, 1.92, 6.55, 1.32, BLUE_TINT, rounded=True, adj=0.06)
tf = textbox(s, ML + 0.32, 2.02, 6.0, 0.42)
para(tf, mstr("Q_{y} = Σ_{c} A_{cy} · Y_{cy}", size=21), first=True, line=1.0)
tf = textbox(s, ML + 0.32, 2.55, 5.95, 0.6)
para(tf, "区域总产 = 收获面积 × 单产。面积可由遥感较稳定识别，因此单产的预测误差是总产误差的主要来源；县级误差按面积加权累积到州级与全国供给预期。",
     size=11.5, color=GRAY, first=True, line=1.22)

tf = textbox(s, ML, 3.50, 6.55, 3.1)
para(tf, [("产业链传导。", {"bold": True, "color": NAVY}),
          ("玉米进入饲料、淀粉、燃料乙醇与出口，产量冲击沿产业链与全球谷物市场传导。", {})],
     size=13.5, first=True, bullet="•", line=1.28)
para(tf, [("决策场景。", {"bold": True, "color": NAVY}),
          ("农业保险定价、灾害损失评估、粮食供需研判，以及期货套保比例与期权结构选择。", {})],
     size=13.5, space_before=13, bullet="•", line=1.28)
para(tf, [("信息时点。", {"bold": True, "color": NAVY}),
          ("USDA 月度 WASDE 报告持续被市场定价；县级预测的价值在于「收获前、按月更新」。", {})],
     size=13.5, space_before=13, bullet="•", line=1.28)
para(tf, [("估计对象。", {"bold": True, "color": NAVY}),
          ("对每个县—年给出一个单产点预测，并且要区分县际水平差异与年际波动这两个来源。", {})],
     size=13.5, space_before=13, bullet="•", line=1.28)

card(s, 7.75, 1.92, 4.80, 3.62, fill=PAPER, accent=BLUE)
tf = textbox(s, 8.05, 2.10, 4.25, 0.3)
para(tf, "本文要回答的问题", size=11.5, color=BLUE, bold=True, first=True)
tf = textbox(s, 8.05, 2.48, 4.25, 1.2)
para(tf, "在只有 4446 个县年标签的县级面板上，如何用一个模型同时利用静态土壤、逐日气象与月度遥感，并在生长季内逐月更新预测？",
     size=14, color=INK, first=True, line=1.38)
hairline(s, 8.05, 3.92, 4.05, color=RULE)
tf = textbox(s, 8.05, 4.02, 4.15, 0.86)
para(tf, "三个词对应三项设计：面板结构 → 静态条件化；多源融合 → 变量按（网格、日）选择；提前预测 → 日粒度时间轴。",
     size=10.5, color=GRAY, first=True, line=1.3)
for i, t in enumerate(["面板结构", "多源融合", "提前预测"]):
    x = 8.05 + i * 1.35
    band(s, x, 4.98, 1.22, 0.30, BLUE, rounded=True, adj=0.4)
    tf = textbox(s, x, 5.02, 1.22, 0.24)
    para(tf, t, size=9.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, first=True)

# ═══════════════════════════════════════════════════════ 04 数据
s = new(prs, "01 ｜ 研究对象", "29 州 741 县的平衡面板（2017—2022）", 4)
tiles = [("741", "个县 · 29 个州", "有完整六年记录"),
         ("4,446", "个县年观测", "741 × 6 年平衡面板"),
         ("6", "个年度", "2017—2022，每年 741 个县"),
         ("512,244", "幅网格—月影像", "Sentinel-2 RGB")]
tw = (CW - 3 * 0.18) / 4
for i, (v, l1, l2) in enumerate(tiles):
    x = ML + i * (tw + 0.18)
    band(s, x, 1.90, tw, 1.02, PAPER, rounded=True, adj=0.08)
    band(s, x, 1.90, tw, 0.045, BLUE)
    tf = textbox(s, x + 0.22, 2.00, tw - 0.4, 0.42)
    para(tf, v, size=22, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, x + 0.22, 2.42, tw - 0.4, 0.26)
    para(tf, l1, size=10.5, color=INK, first=True, line=1.0)
    tf = textbox(s, x + 0.22, 2.63, tw - 0.4, 0.24)
    para(tf, l2, size=9, color=GRAY, first=True, line=1.0)

rows = [
    ["层次", "内容", "粒度与维度"],
    ["监督目标", [("USDA 县级玉米单产 Y", {}), ("cy", {"size": 8, "sub": True}),
              ("（bu/ac）", {})], "县—年"],
    ["动态气象", "11 个原始日气象变量 + 累积生长度日（CumGDD）", "12 变量 × 168 日（4—9 月每月 28 天）"],
    ["遥感", "Sentinel-2 RGB 影像，4—9 月共 6 期", "10 个可见光植被指数"],
    ["静态", "SSURGO 土壤 0—30 cm（黏土、有机质、pH 等）", "7 维，县级"],
    ["空间", "网格经纬度；县内平均 19.2 个网格（1—321）", "位置编码"],
]
table(s, ML, 3.16, CW, rows, [1.9, 5.9, 4.0], head_h=0.38, row_h=0.50,
      size=11.5, head_size=10.5,
      align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT], bold_col0=True)

note_box(s, ML, 6.08, CW, 0.70,
         "影像为 RGB 三个波段，可用的遥感特征是 10 个可见光指数；县内网格在数据层不做平均，"
         "留给模型自己汇总。标准化参数只用训练数据估计。")

# ═══════════════════════════════════════════════════════ 05 两个难点
s = new(prs, "01 ｜ 问题定义", "两个结构性难点决定了模型设计", 5)
for i, (kick, head, pts) in enumerate([
    ("难点一", "样本小、县际差异主导",
     ["可用的年度标签共 4446 个县年，而要估计的是县 × 年的水平",
      "对数单产的方差主要来自县与县之间——土壤、气候带与管理习惯决定；同一年份内部的年际变化只占一小部分",
      "风险：通用深度模型容易把县别差异当成主要信号，年际变化学得不够"]),
    ("难点二", "多源、异频、异构",
     ["逐日网格气象（168 步）与月度遥感（6 期）频率不同，需要明确的对齐规则",
      "高容量图像编码器需要大量配对样本；把遥感压缩成低维指数，才能在 4446 个年度标签上端到端训练",
      "让静态土壤在多个环节参与，把县与县的长期差异写进每一步计算"])]):
    x = ML + i * 6.02
    band(s, x, 1.86, 5.78, 2.66, PAPER, rounded=True, adj=0.06)
    band(s, x, 1.86, 5.78, 0.055, BLUE if i == 0 else BLUE_DK)
    tf = textbox(s, x + 0.34, 1.98, 4.9, 0.26)
    para(tf, kick, size=10.5, color=BLUE, bold=True, first=True)
    tf = textbox(s, x + 0.34, 2.24, 5.1, 0.36)
    para(tf, head, size=16.5, color=NAVY, bold=True, first=True)
    tf = textbox(s, x + 0.34, 2.70, 5.08, 1.70)
    for j, p in enumerate(pts):
        para(tf, p, size=11.5, color=INK, first=(j == 0), bullet="•", line=1.28,
             space_before=0 if j == 0 else 8)

tf = textbox(s, ML, 4.66, CW, 0.26)
para(tf, "由此确定的三项设计要求", size=10.5, color=GRAY, bold=True, first=True)
cw4 = (CW - 2 * 0.16) / 3
for i, (n, h, b) in enumerate([
        ("①", "土壤定基线", "土壤给出县的长期水平，并参与后面的每一步计算"),
        ("②", "逐格逐日权衡", "每个网格、每一天自己判断哪些气象变量更重要"),
        ("③", "以天为步长", "168 天序列，生长季内任意一天截止都能出预测")]):
    x = ML + i * (cw4 + 0.16)
    band(s, x, 4.96, cw4, 0.94, BLUE_TINT, rounded=True, adj=0.08)
    tf = textbox(s, x + 0.26, 5.06, 0.4, 0.26)
    para(tf, n, size=11, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, x + 0.62, 5.07, cw4 - 0.85, 0.26)
    para(tf, h, size=11.5, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, x + 0.26, 5.40, cw4 - 0.5, 0.42)
    para(tf, b, size=9.5, color=GRAY, first=True, line=1.2)

band(s, ML, 6.14, CW, 0.62, NAVY, rounded=True, adj=0.14)
tf = textbox(s, ML + 0.4, 6.14, CW - 0.8, 0.62, anchor=MSO_ANCHOR.MIDDLE)
para(tf, [("这两点共同要求：", {"color": PALE, "size": 13.5}),
          ("显式的面板结构处理", {"color": WHITE, "bold": True, "size": 13.5}),
          (" 与 ", {"color": PALE, "size": 13.5}),
          ("参数可控的融合机制", {"color": WHITE, "bold": True, "size": 13.5}),
          ("。", {"color": PALE, "size": 13.5})],
     first=True)

# ═══════════════════════════════════════════════════════ 07 现存不足
s = new(prs, "02 ｜ 现存不足", "已有深度模型与本任务的四处错配", 6)
rows = [
    ("01", "县内异质性被抹平",
     "CNN-RNN、GNN-RNN 先把县内网格平均成县级序列；UNet-ConvLSTM 对网格等权汇总——网格级信息在第一步就消失"),
    ("02", "静态信息只在末端拼接",
     "土壤大多只在最后一层与其他输入拼接，前面的每一步都由动态输入独自解读天气"),
    ("03", "融合结构与样本量不匹配",
     "跨模态注意力参数大；MMST-ViT、PhenoYieldNet 还需要额外的预训练或表示适配阶段，在 4446 个年度标签上容易过拟合"),
    ("04", "评价不充分",
     "多为单次运行、口径不一；很少区分「县别识别」与「年际变化」各自的贡献，也不检验提前预测能力"),
]
for i, (n, h, b) in enumerate(rows):
    y = 1.84 + i * 1.08
    tf = textbox(s, ML, y, 0.8, 0.5)
    para(tf, n, size=22, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.95, y - 0.02, 3.5, 0.33)
    para(tf, h, size=15, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.95, y + 0.36, CW - 1.1, 0.55)
    para(tf, b, size=11.5, color=GRAY, first=True, line=1.25)
    if i < 3:
        hairline(s, ML, y + 0.96, CW, RULE)

band(s, ML, 6.14, CW, 0.62, NAVY, rounded=True, adj=0.14)
tf = textbox(s, ML + 0.4, 6.14, CW - 0.8, 0.62, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "需要的是一种参数少、能显式利用面板结构、并且能被规范评价的融合方式。",
     size=13, color=WHITE, first=True)

# ═══════════════════════════════════════════════════════ 09 创新点
s = new(prs, "03 ｜ 本文工作", "主要创新：PAF-Net", 7)

band(s, ML, 1.86, CW, 3.62, PAPER, rounded=True, adj=0.05)
band(s, ML, 1.86, CW, 0.055, BLUE)
tf = textbox(s, ML + 0.46, 2.10, CW - 0.9, 0.42)
para(tf, "把面板结构保留到模型内部", size=20, color=NAVY, bold=True,
     first=True, line=1.0)
hairline(s, ML + 0.46, 2.66, 1.2, BLUE, h=0.03)
tf = textbox(s, ML + 0.46, 2.92, CW - 0.9, 2.4)
for j, p in enumerate([
        "县内网格不先平均：网格与逐日气象一直保留到模型内部，汇总方式由模型自己学",
        "由模型自己学：每个网格、每一天哪些变量更重要，县内哪些网格更能代表全县",
        "土壤给出县的长期水平，气象与绿度给出当年变化；直接预测单产水平，不需要该县历史产量",
        "遥感压成 10 个绿度指标，全模型 3022 万参数，配小学习率与早停"]):
    para(tf, p, size=14, color=INK, first=(j == 0), bullet="•", line=1.30,
         space_before=0 if j == 0 else 24)

note_box(s, ML, 5.72, CW, 0.82,
         "PAF-Net 把县内差异保留到模型内部，用小参数学出汇总方式，"
         "最后才得到县—年的单产预测。",
         size=13, fill=NAVY, bar=BLUE, color=WHITE)

# ═══════════════════════════════════════════════════════ 10 架构图
s = prs.slides.add_slide(prs.slide_layouts[6])
tf = textbox(s, ML, 0.42, 3.2, 0.26)
para(tf, "03 ｜ 模型结构", size=10.5, color=BLUE, bold=True, first=True)
tf = textbox(s, ML, 0.68, CW - 1.6, 0.40)
para(tf, "PAF-Net 的完整流程", size=16, color=NAVY, bold=True, first=True,
     line=1.0)
hairline(s, ML, 1.10, CW)
hairline(s, ML, 1.095, 1.05, BLUE, h=0.035)
tf = textbox(s, SW - MR - 1.0, BOT_FOOT, 1.0, 0.22)
para(tf, f"08 / {TOTAL:02d}", size=9.5, color=GRAY_LT,
     align=PP_ALIGN.RIGHT, first=True)

picture(s, os.path.join(FIG, "fig4_1_architecture_plain.png"), 0.55, 1.22, w=6.35)

# 右栏：完整流程六步
xc = 7.30
tf = textbox(s, xc, 1.36, 5.20, 0.30)
para(tf, "整张图是一条主线", size=15, color=NAVY, bold=True, first=True,
     line=1.0)
hairline(s, xc, 1.78, 5.15, RULE)

steps = [
    ("① 拆县", "每个县拆成 G 个网格（1—321 个）；土壤、逐日气象、月度绿度、坐标四类输入各自编码。"),
    ("② 逐格逐日", "每个网格、每一天，12 个气象变量加权合成该网格当天的表示，权重由模型算。"),
    ("③ 县内汇总", "同一天，把县内 G 个网格合成一个县—日状态；哪些网格更重要由模型判断。"),
    ("④ 读时间轴", "沿 168 天依次读取县—日状态，得到整个生长季的表示。"),
    ("⑤ 挑时段", "回看生长季里的关键时段，使用当前及以前的信息。"),
    ("⑥ 出预测", "预测头输出该县该年的单产，一个县年一个数。"),
]
for j, (h, b) in enumerate(steps):
    y = 1.90 + j * 0.72
    tf = textbox(s, xc, y, 5.20, 0.24)
    para(tf, h, size=11.5, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, xc + 0.02, y + 0.25, 5.12, 0.44)
    para(tf, b, size=9.6, color=INK, first=True, line=1.18)

band(s, xc, 6.24, 5.15, 0.72, BLUE_TINT, rounded=True, adj=0.10)
band(s, xc, 6.24, 0.05, 0.72, BLUE)
tf = textbox(s, xc + 0.24, 6.29, 4.82, 0.62, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "六步里，网格与逐日气象一直保留到最后一步，汇总交给模型。",
     size=10.5, color=INK, first=True, line=1.2)

# ═══════════════════════════════════════════════════════ 09 创新设计① 两处加权
s = new(prs, "03 ｜ 模型结构", "创新设计①：两处加权，权重都由模型算", 9)
for i, (tag, title, formula, note, bullets, tip) in enumerate([
    ("第一处 · 网格内",
     "同一天，12 个气象变量谁更重要",
     "x = Σ_{j} α_{j} x_{j}",
     "j = 1, …, 12",
     ["α 由该网格当天的气象、土壤与绿度算出：每个网格、每一天一套",
      "非负、和为 1；花期前后与灌浆期可以给出不同权重",
      "12 个变量的加权和，就是该网格当天的表示 x"],
     "权重即份额：每个变量在当天合成里占多大比重，逐日可变。"),
    ("第二处 · 县内",
     "同一天，县内 G 个网格谁更能代表全县",
     "v = Σ_{g} a_{g} x_{g}",
     "g = 1, …, G",
     ["a 由当天各网格的状态算出，随数据与生长阶段改变",
      "非负、和为 1；县内差异在这一步由模型汇总",
      "G 个网格的加权和，就是该县当天的状态 v"],
     "县内等权平均是它的特例：所有网格权重相等时，就退化为平均。"),
]):
    x = ML + i * 6.06
    band(s, x, 1.86, 5.72, 3.24, PAPER, rounded=True, adj=0.055)
    band(s, x, 1.86, 5.72, 0.055, BLUE if i == 0 else BLUE_DK)
    tf = textbox(s, x + 0.34, 2.06, 5.0, 0.24)
    para(tf, tag, size=10.5, color=BLUE, bold=True, first=True)
    tf = textbox(s, x + 0.34, 2.34, 5.05, 0.36)
    para(tf, title, size=14.5, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, x + 0.34, 2.80, 5.0, 0.44)
    para(tf, mstr(formula, size=20) + [("　" + note, {"size": 10.5, "color": GRAY})],
         first=True, line=1.0)
    tf = textbox(s, x + 0.34, 3.36, 4.95, 1.24)
    for j, b in enumerate(bullets):
        para(tf, b, size=10.8, color=INK, first=(j == 0), bullet="•", line=1.26,
             space_before=0 if j == 0 else 11)
    hairline(s, x + 0.34, 4.50, 4.98, RULE)
    tf = textbox(s, x + 0.34, 4.60, 4.95, 0.42)
    para(tf, [("要点　", {"bold": True, "color": BLUE}), (tip, {"color": GRAY})],
         size=10.3, first=True, line=1.2)

band(s, ML, 5.42, CW, 0.92, NAVY, rounded=True, adj=0.12)
tf = textbox(s, ML + 0.40, 5.42, CW - 0.8, 0.92, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "两处权重都由数据学出：模型自己决定怎么读气象、怎么汇总县内，"
         "网格与逐日气象一直保留到输出前。", size=12.5, color=WHITE, first=True,
     line=1.2)
para(tf, "下一页：绿度状态如何进入这套权重。", size=10.5, color=PALE,
     line=1.1)

# ═══════════════════════════════════════════════════════ 09b 遥感条件化
s = new(prs, "03 ｜ 模型结构", "创新设计②：绿度状态参与决定气象权重", 10)
tf = textbox(s, ML, 1.86, 6.55, 3.9)
for j, (h, b) in enumerate([
        ("做法。", "每个网格、每一天，取最近一期绿度状态，与土壤属性组成条件向量。"),
        ("作用。", "条件进入加权计算：同一网格、同一天，绿度阶段不同，"
                  "气象变量的权重不同。"),
        ("意义。", "遥感在这里是「决定怎么读气象」的上下文，而不仅是多一路输入；"
                  "花期前后、灌浆期的权重可以分开学。"),
        ("代价。", "条件只经过一个小型映射，参数不随网格数与月份数增加；"
                  "删除遥感支路后 RMSE 上升 4.63 bu/ac。")]):
    para(tf, [(h, {"bold": True, "color": NAVY}), (b, {"color": INK})],
         size=12, first=(j == 0), bullet="•", line=1.32,
         space_before=0 if j == 0 else 14)

band(s, ML, 5.36, 6.55, 1.16, BLUE_TINT, rounded=True, adj=0.07)
band(s, ML, 5.36, 0.05, 1.16, BLUE)
tf = textbox(s, ML + 0.30, 5.44, 6.0, 0.30)
para(tf, "权重怎么来", size=11, color=BLUE, bold=True, first=True)
tf = textbox(s, ML + 0.30, 5.74, 6.05, 0.70)
para(tf, mstr("α = softmax( GRN( 气象嵌入, c ) )", size=16),
     first=True, line=1.0)
tf = textbox(s, ML + 0.30, 6.12, 6.05, 0.30)
para(tf, "c = 条件向量（土壤 + 最近一期绿度）", size=10, color=GRAY,
     first=True)

# 右：条件流
xc = 7.55
half = 2.30
for i, (h, b) in enumerate([("最近一期绿度", "10 个指数 · 月→日对齐"),
                            ("土壤属性", "7 维 · 县级静态")]):
    x = xc + i * (half + 0.22)
    band(s, x, 1.92, half, 0.72, PAPER, rounded=True, adj=0.12)
    tc = textbox(s, x + 0.20, 1.99, half - 0.3, 0.24)
    para(tc, h, size=10.5, color=NAVY, bold=True, first=True, line=1.0)
    tc = textbox(s, x + 0.20, 2.25, half - 0.3, 0.22)
    para(tc, b, size=9, color=GRAY, first=True, line=1.0)
    tf = textbox(s, x + half / 2 - 0.2, 2.66, 0.4, 0.24)
    para(tf, "↓", size=12, color=BLUE, bold=True, first=True,
         align=PP_ALIGN.CENTER, line=1.0)

band(s, xc, 2.96, 2 * half + 0.22, 0.66, BLUE_TINT, rounded=True, adj=0.12)
tf = textbox(s, xc + 0.22, 3.01, 2 * half - 0.3, 0.26)
para(tf, "条件向量 c", size=11, color=BLUE, bold=True, first=True, line=1.0)
tf = textbox(s, xc + 0.22, 3.27, 2 * half - 0.2, 0.24)
para(tf, "与每个气象变量的嵌入一起进入加权", size=9.5, color=GRAY,
     first=True, line=1.0)

tf = textbox(s, xc + half + 0.11 - 0.2, 3.66, 0.4, 0.24)
para(tf, "↓", size=12, color=BLUE, bold=True, first=True,
     align=PP_ALIGN.CENTER, line=1.0)

band(s, xc, 3.96, 2 * half + 0.22, 0.72, NAVY, rounded=True, adj=0.12)
tf = textbox(s, xc + 0.22, 4.02, 2 * half - 0.2, 0.26)
para(tf, "12 个气象变量的权重 α", size=11, color=WHITE, bold=True, first=True,
     line=1.0)
tf = textbox(s, xc + 0.22, 4.30, 2 * half - 0.1, 0.24)
para(tf, "每个网格、每一天各一套；非负、和为 1", size=9.5, color=PALE,
     first=True, line=1.0)

tf = textbox(s, xc + half + 0.11 - 0.2, 4.72, 0.4, 0.24)
para(tf, "↓", size=12, color=BLUE, bold=True, first=True,
     align=PP_ALIGN.CENTER, line=1.0)

band(s, xc, 5.02, 2 * half + 0.22, 0.66, PAPER, rounded=True, adj=0.12)
tf = textbox(s, xc + 0.22, 5.07, 2 * half - 0.2, 0.26)
para(tf, "该网格当天的表示 x", size=11, color=NAVY, bold=True, first=True,
     line=1.0)
tf = textbox(s, xc + 0.22, 5.33, 2 * half - 0.1, 0.24)
para(tf, "12 个变量按权重加权求和", size=9.5, color=GRAY, first=True, line=1.0)

# ═══════════════════════════════════════════════════════ 14 评价协议
s = new(prs, "03 ｜ 评价设计", "四类证据，各回答一个问题", 11)
rows = [
    ["设计", "训练 / 测试", "回答的问题"],
    ["单折时间外推", "2017—2021 训练，2022 测试（已见县）", "能否迁移到一个新年份"],
    ["生长季内截断", "同一检查点，把输入截到各月末", "能否在收获前给出预测"],
    ["删除式输入消融", "删掉支路后完整重新训练", "该类输入的作用有多大"],
    ["县分组五折", "留出县 2017—2022 全部县年", "能否预测一个没见过的县"],
]
table(s, ML, 1.86, CW, rows, [2.55, 4.35, 4.85], head_h=0.42, row_h=0.88,
      size=11.5, head_size=10.5,
      align=[PP_ALIGN.LEFT] * 3, bold_col0=True)
note_box(s, ML, 5.96, CW, 0.66,
         "四个模型共用同一配方：AdamW、学习率 1e-5、权重衰减 0.05、10 轮预热 + 余弦退火、≤100 轮、"
         "随机 10% 训练县年早停、种子 0。", size=11)

# ═══════════════════════════════════════════════════════ 15 主结果
s = new(prs, "04 ｜ 主要结果", "2022 年时间外推：RMSE 22.63 bu/ac", 12)
tw3 = (CW - 2 * 0.22) / 3
for i, (v, l, sub) in enumerate([("22.63", "RMSE（bu/ac）· 741 个测试县", "三个基线为 31.11—35.86"),
                                ("0.704", "R²（以测试均值预测为基准）", "三个基线为 0.256—0.440"),
                                ("0.840", "Pearson r（预测与观测）", "三个基线为 0.585—0.727")]):
    stat(s, ML + i * (tw3 + 0.22), 1.84, tw3, 1.24, v, l, sub)

rows = [
    ["模型", "有标签训练数据", "RMSE", "R²", "r", "参数量"],
    ["PAF-Net", "2017—2021", "22.63", "0.704", "0.840", "3022 万"],
    ["GNN-RNN", "2017—2021（仅 2021 有标签）", "31.11", "0.440", "0.727", "65 万"],
    ["UNet-ConvLSTM", "2017—2021", "31.45", "0.427", "0.663", "173 万"],
    ["PhenoYieldNet", "2017—2021（2021 监督微调）", "35.86", "0.256", "0.585", "8336 万"],
]
table(s, ML, 3.24, CW, rows, [2.5, 3.9, 1.3, 1.1, 1.1, 1.5], head_h=0.40,
      row_h=0.44, size=12.5, head_size=10.5, bold_col0=True, highlight=1)

tf = textbox(s, ML, 5.72, CW, 1.0)
para(tf, [("同一数据、同一划分、同一预测目标（绝对水平）、同一配方与早停规则。", {})],
     size=11, color=GRAY, first=True, bullet="•", line=1.25)
para(tf, [("RMSE 比 UNet-ConvLSTM 低 ", {}), ("28.1%", {"bold": True, "color": BLUE}),
          ("、比 GNN-RNN 低 ", {}), ("27.3%", {"bold": True, "color": BLUE}),
          ("、比 PhenoYieldNet 低 ", {}), ("36.9%", {"bold": True, "color": BLUE}), ("。", {})],
     size=11, color=GRAY, space_before=6, bullet="•", line=1.25)
para(tf, [("每个配置运行一次（种子 0）；主模型重复一次为 22.75，单次运行波动 0.12 bu/ac。", {})],
     size=11, color=GRAY, space_before=6, bullet="•", line=1.25)

# ═══════════════════════════════════════════════════════ 16 散点
s = new(prs, "04 ｜ 主要结果", "预测整体贴合 1:1 线，低产县的高估明显减弱", 13)
picture(s, os.path.join(FIG, "fig5_1_scatter.png"), ML, 1.86, w=8.45)
caption(s, "图 5-1　2022 年 741 个县的观测与预测单产；(a) PAF-Net，(b) 三个基线中最优的 GNN-RNN。虚线为 1:1 线。",
        y=6.02, w=8.45)
xr = 9.45
for i, (h, b) in enumerate([
        ("沿 1:1 线更紧", "RMSE 22.63 对 31.11，R² 0.704 对 0.440"),
        ("低产县不再被系统性高估", "GNN-RNN 把 120—150 bu/ac 的县预测在 125 附近"),
        ("但这是「已见县」外推", "测试县在 2017—2021 年出现过，水平可由县际差异推断")]):
    y = 2.00 + i * 1.50
    band(s, xr, y, 3.10, 0.035, BLUE)
    tf = textbox(s, xr, y + 0.12, 3.10, 0.3)
    para(tf, h, size=12.5, color=NAVY, bold=True, first=True, line=1.05)
    tf = textbox(s, xr, y + 0.44, 3.10, 0.75)
    para(tf, b, size=10, color=GRAY, first=True, line=1.25)


# ═══════════════════════════════════════════════════════ 18 消融
s = new(prs, "04 ｜ 主要结果", "删除式输入消融：三类输入都有实际贡献", 14)
rows = [
    ["配置", "参数（万）", "RMSE", "差值", "州内上升"],
    ["PAF-Net（主模型）", "3022", "22.63", "—", "—"],
    ["删除遥感支路", "3022", "27.26", "+4.63", "24/29"],
    ["删除土壤静态支路", "2414", "26.35", "+3.72", "22/29"],
    ["去掉累积生长度日", "2889", "29.49", "+6.86", "20/29"],
]
table(s, ML, 1.86, 6.55, rows, [2.35, 1.35, 1.1, 1.05, 1.2], head_h=0.40,
      row_h=0.50, size=11.5, head_size=10.5, bold_col0=True, highlight=1)
tf = textbox(s, ML, 4.42, 6.55, 1.9)
para(tf, [("幅度排序：", {"bold": True, "color": NAVY}),
          ("CumGDD +6.86 > 遥感 +4.63 > 土壤 +3.72 bu/ac。", {})],
     size=11.5, color=INK, first=True, bullet="•", line=1.28)
para(tf, [("各州普遍受益：", {"bold": True, "color": NAVY}),
          ("逐州配对后分别有 24/29、22/29、20/29 个州误差上升。", {})],
     size=11.5, color=INK, space_before=10, bullet="•", line=1.28)
para(tf, [("遥感的作用来自信息：", {"bold": True, "color": NAVY}),
          ("删去只少 5,632 个参数，误差却升 4.63 bu/ac。", {})],
     size=11.5, color=INK, space_before=10, bullet="•", line=1.28)
picture(s, os.path.join(FIG, "fig5_3_ablation.png"), 7.72, 1.92, w=4.85)
caption(s, "图 5-3　输入消融的 2022 年 RMSE", x=7.72, y=4.12, w=4.85, size=9.5)
note_box(s, 7.72, 4.72, 4.85, 1.05,
         "口径说明：删除支路后完整重新训练，同时改变了输入与优化过程，"
         "因此幅度作为该支路贡献在完整重训下的点估计。", size=10.5, fill=PAPER,
         bar=WARN)

# ═══════════════════════════════════════════════════════ 19 生长季内
s = new(prs, "04 ｜ 主要结果", "同一组参数，8 月末即可接近全季精度", 15)
rows = [
    ["截点", "日步", "RMSE", "R²", "r"],
    ["4 月末", "28", "83.76", "−3.06", "0.225"],
    ["5 月末", "56", "81.43", "−2.84", "0.122"],
    ["6 月末", "84", "66.69", "−1.57", "0.138"],
    ["7 月末", "112", "49.53", "−0.42", "0.535"],
    ["8 月末", "140", "25.54", "0.622", "0.820"],
    ["9 月末", "168", "22.63", "0.704", "0.840"],
]
table(s, ML, 1.86, 5.55, rows, [1.4, 0.9, 1.15, 1.05, 1.05], head_h=0.38,
      row_h=0.40, size=11, head_size=10, highlight=6)
tf = textbox(s, ML, 4.72, 5.55, 1.9)
para(tf, [("7 月末以前：", {"bold": True, "color": NAVY}),
          ("R² 为负、r ≈ 0.12—0.23，预测接近训练均值，几乎不含县际信息。", {})],
     size=10.5, color=INK, first=True, bullet="•", line=1.25)
para(tf, [("6 → 8 月末：", {"bold": True, "color": NAVY}),
          ("RMSE 由 66.69 降到 25.54，r 由 0.138 升到 0.820——灌浆期信号集中进入。", {})],
     size=10.5, color=INK, space_before=8, bullet="•", line=1.25)

picture(s, os.path.join(FIG, "fig5_4_inseason.png"), 6.55, 1.90, w=6.20)
caption(s, "图 5-4　生长季内各月末截点的精度", x=6.55, y=4.52, w=6.2, size=9)
tf = textbox(s, 6.55, 4.80, 6.20, 1.7)
para(tf, [("8 月末比全季高 2.91 bu/ac（12.9%），县际排序 0.820 对 0.840。", {})],
     size=10.5, color=INK, first=True, bullet="•", line=1.25)
para(tf, [("逐县预测的平均绝对更新 16.4 / 21.1 / 22.9 / 27.7 / 12.2 bu/ac：每个时点重新读取截至该日的信息。", {})],
     size=10.5, color=INK, space_before=8, bullet="•", line=1.25)
para(tf, [("口径：", {"bold": True, "color": WARN}),
          ("训练始终使用完整生长季，截断只发生在测试时，早期截点属于分布外输入。", {"color": GRAY})],
     size=10, space_before=8, bullet="•", line=1.25)

# ═══════════════════════════════════════════════════════ 20 空间五折
s = new(prs, "04 ｜ 主要结果", "陌生县外推：县分组五折 RMSE 17.54 bu/ac", 16)
rows = [
    ["方法", "RMSE", "R²", "县年"],
    ["PAF-Net", "17.54", "0.751", "4446"],
    ["PhenoYieldNet", "27.50", "0.388", "4446"],
    ["GNN-RNN", "29.25", "0.323", "2964（19—22）"],
    ["UNet-ConvLSTM", "31.39", "0.202", "4446"],
]
table(s, ML, 1.86, 6.0, rows, [2.2, 1.1, 1.0, 1.7], head_h=0.38, row_h=0.44,
      size=11.5, head_size=10, bold_col0=True, highlight=1)
tf = textbox(s, ML, 4.28, 6.0, 2.1)
para(tf, [("留出县 2017—2022 全部县年不参与训练与标准化；5 折拼接覆盖 4446 个县年。", {})],
     size=10.5, color=INK, first=True, bullet="•", line=1.25)
para(tf, [("比 UNet 低 ", {}), ("44.1%", {"bold": True, "color": BLUE}),
          ("、比 Pheno 低 ", {}), ("36.2%", {"bold": True, "color": BLUE}),
          ("；与 GNN 在它可预测的 2964 个县年上比低 ", {}),
          ("38.6%", {"bold": True, "color": BLUE}), ("（17.97 对 29.25）。", {})],
     size=10.5, color=INK, space_before=8, bullet="•", line=1.25)
para(tf, [("6 个年份逐一比较，PAF-Net 都低于 UNet 与 Pheno。", {})],
     size=10.5, color=INK, space_before=8, bullet="•", line=1.25)
para(tf, [("逐年 RMSE：16.34 / 16.91 / 18.85 / 16.40 / 16.95 / 19.51 bu/ac（2017—2022）。", {})],
     size=10.5, color=INK, space_before=8, bullet="•", line=1.25)
para(tf, [("口径：", {"bold": True, "color": BLUE}),
          ("空间五折回答「同一年、换一个县」，时间外推回答「换一个年份」，"
           "两个数各自对照自己的问题。", {"color": GRAY})],
     size=10, space_before=8, bullet="•", line=1.25)
picture(s, os.path.join(FIG, "fig5_5_spatial.png"), 7.35, 1.92, w=5.40)
caption(s, "图 5-5　县分组五折交叉验证的逐年 RMSE", x=7.35, y=4.72, w=5.4, size=9)
note_box(s, 7.35, 5.20, 5.40, 0.95,
         "训练集包含同一年份其他县的标签，所有模型都能借同年份的总体水平——"
         "这正是空间外推低于时间外推的原因，两类结果回答不同的问题。", size=10, fill=PAPER)

# ═══════════════════════════════════════════════════════ 21 结论
s = new(prs, "04 ｜ 结论", "主要结论", 17)
concl = [
    ("在统一目标、统一配方与统一早停规则下，PAF-Net 优于三个已有深度模型。",
     "RMSE 22.63 bu/ac，对 31.11—35.86；R² 0.704，r 0.840。"),
    ("删除任一输入支路，误差都上升；遥感以低维形式即可稳定训练。",
     "删除遥感 +4.63、土壤 +3.72、CumGDD +6.86 bu/ac，且多数州同向。"),
    ("未来屏蔽与日粒度时间轴，使同一组参数在生长季内持续更新。",
     "8 月末 25.54 bu/ac，与全季相差 12.9%；县际排序 0.820 对 0.840。"),
    ("对陌生县仍具预测能力，但这是同州内的插值式外推。",
     "县分组五折 17.54 bu/ac；不回答跨区域与研究区外的问题。"),
]
for i, (h, b) in enumerate(concl):
    y = 1.84 + i * 1.16
    band(s, ML, y + 0.10, 0.42, 0.42, BLUE, rounded=True, adj=0.2)
    tf = textbox(s, ML, y + 0.14, 0.42, 0.32)
    para(tf, str(i + 1), size=13, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         first=True, line=1.0)
    tf = textbox(s, ML + 0.62, y + 0.02, CW - 0.7, 0.36)
    para(tf, h, size=14.5, color=NAVY, bold=True, first=True, line=1.1)
    tf = textbox(s, ML + 0.62, y + 0.46, CW - 0.7, 0.4)
    para(tf, b, size=11.5, color=GRAY, first=True, line=1.15)

band(s, ML, 6.26, CW, 0.66, NAVY, rounded=True, adj=0.14)
tf = textbox(s, ML + 0.4, 6.26, CW - 0.8, 0.66, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "同一组参数同时给出县际水平与年际变化的预测，并在生长季内随信息增加而更新。",
     size=12.5, color=WHITE, first=True)

# ═══════════════════════════════════════════════════════ 22 不足与展望
s = new(prs, "04 ｜ 讨论", "不足与后续工作", 18)
for i, (head, color, items) in enumerate([
    ("研究不足", WARN, [
        "单一种子、单次运行：模型间较小的差异落在训练随机性范围之内",
        "随机 10% 验证集服务于早停；年份间的整体水平移动留给 2022 年测试检验",
        "州际差异明显：中西部玉米带最稳，西部部分州误差偏高",
        "遥感特征粗糙：仅 RGB、无种植面积掩码、县内等权",
        "比较模型各只运行一次，未逐一做同等强度的调参",
        "只给点预测，没有预测区间"]),
    ("后续工作", BLUE, [
        "2023 年及以后的前瞻性检验",
        "验证集改为留出完整年份，使早停能感知分布移动",
        "玉米像元掩码、近红外指数、物候特征",
        "州级校准与误差诊断",
        "复核县内汇总方式：先平均再建模 vs 保留每个网格",
        "连接期货期权：产量意外 → 价格与波动率 → 严格样本外回测"])]):
    x = ML + i * 6.02
    band(s, x, 1.86, 5.78, 3.86, PAPER, rounded=True, adj=0.045)
    band(s, x, 1.86, 5.78, 0.055, color)
    tf = textbox(s, x + 0.32, 2.00, 5.0, 0.32)
    para(tf, head, size=15.5, color=NAVY, bold=True, first=True)
    tf = textbox(s, x + 0.32, 2.48, 5.15, 3.1)
    for j, p in enumerate(items):
        para(tf, p, size=11, color=INK, first=(j == 0), bullet="•", line=1.34,
             space_before=0 if j == 0 else 19)

# ═══════════════════════════════════════════════════════ 23 结束
s = prs.slides.add_slide(prs.slide_layouts[6])
band(s, 0, 0, SW, SH, NAVY)
band(s, 0, 0, 0.16, SH, BLUE)
tf = textbox(s, 1.05, 2.35, 10.5, 0.9)
para(tf, "请各位老师批评指正", size=40, color=WHITE, bold=True, first=True)
band(s, 1.05, 3.48, 1.5, 0.05, BLUE)
tf = textbox(s, 1.05, 3.78, 10.6, 1.2)
para(tf, "感谢导师的指导与课题组在数据、算力上的支持", size=14, color=PALE,
     first=True, line=1.5)
para(tf, "741 个县 · 4,446 个县年 · 2017—2022", size=12, color=PALE, line=1.5)

NOTES = {
    1: "开场自我介绍与题目。一句话点明研究对象：用县级面板数据预测美国玉米单产，"
       "要同时回答县际水平与年际变化两个问题。",
    2: "说明报告的四个部分。提醒老师第 3 部分先讲完整流程，再讲两处创新设计。",
    3: "从恒等式讲起：总产 = 面积 × 单产。面积可由遥感较稳定识别，所以误差主要来自单产。"
       "再说明县级预测在产业链、保险与政策上的用途，以及「收获前、按月更新」这个时间要求。",
    4: "交代数据规模：29 州 741 县、2017—2022 共 4446 个县年，每年 741 个县，全部有 USDA 单产标签。"
       "影像为 RGB 三个波段，可构造 10 个可见光指数。",
    5: "两个难点决定设计：一是可用的年度标签共 4446 个，而方差主要来自县与县之间；"
       "二是气象逐日、遥感按月、土壤静态，频率与结构都不同。右侧三条要求对应后面模型的三处设计。",
    6: "四处错配来自复现三个基线后的观察：县内网格被平均、静态信息只在末端拼接、"
       "融合结构参数量与样本量不匹配、评价口径不一致。由此需要一种参数少、显式利用面板结构的融合方式——"
       "下面直接看我们的模型。",
    7: "只讲一项创新：PAF-Net 模型。先点一句和其他模型最大的不同——别人在输入端就把县内网格平均掉了，"
       "我们把网格保留到模型内部，让模型自己学。评价方式不在本页出现，第 11 页单独讲；"
       "「直接预测水平」是设计约束，也不是创新。",
    8: "先把整条流程走一遍，不展开公式：①把县拆成网格、四类输入分别编码；"
       "②每个网格、每一天把 12 个气象变量加权成一个当日表示；③同一天把县内网格汇成县—日状态；"
       "④沿 168 天读取；⑤回看关键时段；⑥预测头给出一个县年一个数。"
       "收一句：网格与逐日气象一直保留到最后一步，汇总交给模型。"
       "老师若问「和 TFT 什么关系」，一句话：借用它的四类计算块，没有用它的多步解码器。",
    9: "第一项创新设计：两处加权。①网格内——同一天里 12 个气象变量谁更重要，"
       "权重 α 由该网格当天的气象、土壤与绿度算出；②县内——同一天里哪些网格更能代表全县，"
       "权重 a 由当天各网格的状态算出。两处都是非负、和为 1 的加权平均，权重逐日变化。"
       "不用「变量选择」「注意力」这些术语。总参数约 3022 万。",
    10: "第二项创新设计：遥感条件化。绿度作为上下文进入加权计算，"
        "决定当天 12 个气象变量的权重怎么分配：同一个网格，花期和灌浆期的绿度状态不同，权重就不同。"
        "条件只经过一个小型映射，参数不随网格数与月份数增加。"
        "最后指向第 14 页的消融（删除遥感 +4.63）。",
    11: "四类证据各回答一个问题；四个模型共用同一配方与早停规则，"
        "差距只来自结构、模态与实现。标准化参数只用训练年份估计，测试年份不参与——被问到时说明这一点即可。",
    12: "主要结果：2022 年 RMSE 22.63、R² 0.704、r 0.840，三个基线在 31.11—35.86。"
        "要主动说明是单种子，重复一次为 22.75，单次运行波动约 0.12，小于 0.12 的差距不应解读。",
    13: "散点图看两件事：整体贴合 1:1 线；低产县不再被系统性高估。"
        "但要说明这是「已见县」的外推——测试县在此前年份出现过，水平可由县际差异推断。",
    14: "删除式消融：删遥感 +4.63、删土壤 +3.72、去 CumGDD +6.86。"
        "这是各支路重新训练后的点估计，不是因果效应；三类都伴随多数州误差同向上升。"
        "若问遥感只有 10 个绿度指标是否够：够用但不充分，第 18 页把特征改进列为后续方向。",
    15: "同一组参数，把输入截到各月末再预测。7 月末以前几乎不含县际信息，"
        "8 月末已接近全季，差 2.91 bu/ac（12.9%）。要说明截断只发生在测试时，"
        "早期截点对模型属于分布外输入。",
    16: "县分组五折：留出县完全不参与训练与标准化。17.54 低于 31.39、27.50 与 29.25，"
        "但训练集包含同年其他县的标签，这是插值式外推，不能与时间外推的 22.63 比大小。",
    17: "四条结论按证据强度排列；最后点明唯一创新是 PAF-Net 模型，评价只是检验手段。",
    18: "主动说明不足：单种子、验证集只能用于早停、州际差异、遥感特征粗糙、"
        "基线未做同等调参、没有预测区间；后面是对应的后续工作。",
    19: "致谢并请老师提问。准备好回答三个问题：为什么不用固定效应；"
        "空间与时间结果为何不能比较；单种子下结论如何成立。",
}

for i, sl in enumerate(prs.slides, 1):
    if i in NOTES:
        sl.notes_slide.notes_text_frame.text = NOTES[i]

prs.save(OUT)
print("saved:", OUT, "slides:", len(prs.slides._sldIdLst))
