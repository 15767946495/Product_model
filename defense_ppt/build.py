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
TOTAL = 21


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
para(tf, "面向小样本县级面板的面板感知融合网络", size=33, color=WHITE,
     bold=True, first=True, line=1.22)
para(tf, "及美国玉米产区单产预测研究", size=33, color=WHITE, bold=True, line=1.22)

band(s, 1.05, 4.18, 1.5, 0.05, BLUE)

tf = textbox(s, 1.05, 4.42, 10.4, 0.8)
para(tf, "取用时间融合变换器的四类构件 · 补充三处面板专用设计 · 统一的评价协议",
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
    ("03", "模型与创新", "PAF-Net 的取用、补充与舍弃 · 统计口径 · 评价设计"),
    ("04", "实证结果与结论", "时间外推 · 分州 · 输入消融 · 生长季截断 · 空间五折"),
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
         "影像只有 RGB 三个波段，无法计算 NDVI 等需要近红外的指数；县内网格在数据层不做平均，"
         "由模型内部的空间注意力汇总。标准化参数只用训练数据估计。")

# ═══════════════════════════════════════════════════════ 05 两个难点
s = new(prs, "01 ｜ 问题定义", "两个结构性难点决定了模型设计", 5)
for i, (kick, head, pts) in enumerate([
    ("难点一", "样本小、县际差异主导",
     ["有标签的样本只有 4446 个县年，而要估计的是县 × 年的水平",
      "对数单产的方差主要来自县与县之间——土壤、气候带与管理习惯决定；同一年份内部的年际变化只占一小部分",
      "后果：通用深度模型可能只学会「识别县别」，而不是预测年际变化"]),
    ("难点二", "多源、异频、异构",
     ["逐日网格气象（168 步）与月度遥感（6 期）频率不同，需要明确的对齐规则",
      "高容量图像编码器需要大量配对样本；4446 个年度标签不足以端到端训练",
      "静态土壤不应只在最后拼接，而要在多个环节调节动态输入"])]):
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
        ("①", "静态条件化", "土壤进入变量选择、状态初始化与时间注意力"),
        ("②", "变量层面的选择", "11 个相关气象变量按（网格，日）分别加权"),
        ("③", "日粒度时间轴", "168 步序列，可在生长季内任意截断")]):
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
          ("，而不是更大的注意力模块。", {"color": PALE, "size": 13.5})],
     first=True)

# ═══════════════════════════════════════════════════════ 07 现存不足
s = new(prs, "02 ｜ 现存不足", "已有深度模型与本任务的四处错配", 6)
rows = [
    ("01", "县内异质性被抹平",
     "CNN-RNN、GNN-RNN 先把县内网格平均成县级序列；UNet-ConvLSTM 对网格等权汇总——网格级信息在第一步就消失"),
    ("02", "静态信息只在末端拼接",
     "土壤大多只在最后一层与动态特征拼接，无法进入变量选择、状态初始化等环节来调节模型对天气的解读"),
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

band(s, ML, 1.86, 7.35, 3.62, PAPER, rounded=True, adj=0.05)
band(s, ML, 1.86, 7.35, 0.055, BLUE)
tf = textbox(s, ML + 0.34, 2.04, 0.9, 0.55)
para(tf, "01", size=24, color=BLUE, bold=True, first=True, line=1.0)
tf = textbox(s, ML + 0.34, 2.62, 6.6, 0.24)
para(tf, "模型", size=10.5, color=GRAY, bold=True, first=True)
tf = textbox(s, ML + 0.34, 2.86, 6.6, 0.34)
para(tf, "面向小样本县级面板的 PAF-Net", size=16, color=NAVY, bold=True,
     first=True, line=1.0)
tf = textbox(s, ML + 0.34, 3.32, 6.62, 2.0)
for j, p in enumerate([
        "静态土壤编码县级背景；动态输入按（网格，日）做变量选择，县内网格由注意力汇总",
        "直接预测对数单产水平，不把县历史均值当作偏移量——不需要测试县的历史标签",
        "遥感以低维可见光植被指数接入，不用高容量图像编码器",
        "3022 万参数，配小学习率、权重衰减与验证早停"]):
    para(tf, p, size=11.5, color=INK, first=(j == 0), bullet="•", line=1.30,
         space_before=0 if j == 0 else 16)

x2 = ML + 7.35 + 0.35
band(s, x2, 1.86, 4.07, 3.62, BLUE_TINT, rounded=True, adj=0.06)
band(s, x2, 1.86, 4.07, 0.055, PALE)
tf = textbox(s, x2 + 0.32, 2.04, 3.4, 0.24)
para(tf, "评价方式", size=10.5, color=GRAY, bold=True, first=True)
tf = textbox(s, x2 + 0.32, 2.34, 3.45, 0.34)
para(tf, "四类证据检验模型", size=15, color=NAVY, bold=True, first=True, line=1.0)
tf = textbox(s, x2 + 0.32, 2.88, 3.45, 2.4)
for j, p in enumerate([
        "同一目标、同一配方下比较四个深度模型",
        "删除式输入消融：删掉支路后完整重训",
        "县分组五折：评价陌生县",
        "生长季内逐月末截断输入"]):
    para(tf, p, size=11, color=INK, first=(j == 0), bullet="•", line=1.30,
         space_before=0 if j == 0 else 20)

note_box(s, ML, 5.72, CW, 0.82,
         "同一组参数，回答三类问题：已见县的新年份、陌生县、以及生长季内的提前预测。",
         size=12, fill=NAVY, bar=BLUE, color=WHITE)

# ═══════════════════════════════════════════════════════ 10 架构图
s = new(prs, "03 ｜ 模型结构", "PAF-Net：从「网格—日」到「县—年」", 8)
steps = [("①", "遥感输入", "10 个可见光指数 → 512 维线性映射（≈5.6 千参数）"),
         ("②", "变量选择", "逐（网格，日）；土壤与最近遥感状态作条件"),
         ("③", "空间聚合", "CLS 查询 + 位置编码，逐日把 G 个网格汇成县日状态"),
         ("④", "时序编码", "单向 LSTM（168 步，土壤初始化）+ 4 头未来屏蔽注意力"),
         ("⑤", "输出", "GRN 预测头 → log 单产 → exp 还原")]
for i, (n, h, b) in enumerate(steps):
    y = 1.84 + i * 1.03
    tf = textbox(s, ML, y - 0.02, 0.34, 0.3)
    para(tf, n, size=13, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.38, y - 0.03, 3.55, 0.26)
    para(tf, h, size=12, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.38, y + 0.24, 3.55, 0.66)
    para(tf, b, size=10, color=GRAY, first=True, line=1.22)

picture(s, os.path.join(FIG, "fig4_1_architecture.png"), 4.98, 1.64, w=5.35)
tf = textbox(s, 4.98, 6.82, 5.35, 0.18)
para(tf, "图 4-1　PAF-Net 的模型架构", size=8, color=GRAY_LT, first=True)

for i, (v, l) in enumerate([("3022 万", "可变参数"), ("≈79 万", "新增空间注意力"),
                            ("168", "日时间步"), ("12 + 10", "动态 + 遥感变量")]):
    y = 1.90 + i * 1.18
    tf = textbox(s, 10.55, y, 2.0, 0.4)
    para(tf, v, size=17, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, 10.55, y + 0.38, 2.0, 0.3)
    para(tf, l, size=9.5, color=GRAY, first=True, line=1.1)

# ═══════════════════════════════════════════════════════ 11 取用/补充/舍弃
s = new(prs, "03 ｜ 设计取舍", "取用 · 补充 · 舍弃", 9)
cols = [
    ("取用", "TFT 的四类构件", BLUE_TINT, BLUE,
     ["静态协变量编码器", "变量选择网络", "门控残差网络（GRN）", "LSTM + 未来屏蔽注意力"],
     "它们共同满足第 5 页的三项设计要求"),
    ("补充", "三处面板专用设计", BLUE_TINT, BLUE,
     ["变量选择作用于（网格，日）：县内网格不先平均",
      "逐日县内空间注意力：唯一新增的完整模块，≈79 万参数",
      "日粒度时间轴（168 步）+ 月→日前向对齐：任一月末都可用截至该日的信息"],
     "TFT 面向单条序列，未处理多网格与日—月混合频率"),
    ("舍弃", "与多步预测绑定的部分", WARN_TINT, WARN,
     ["解码器与分位数输出", "已知未来协变量", "多步预测损失"],
     "它们都服务于多步预测，而本任务只有一个县年标签"),
]
wid = [3.30, 5.20, 3.00]
gaps = [0.28, 0.28]
x = ML
for i, (kick, head, fill, accent, pts, foot) in enumerate(cols):
    band(s, x, 1.86, wid[i], 3.34, fill, rounded=True, adj=0.045)
    band(s, x, 1.86, wid[i], 0.055, accent)
    tf = textbox(s, x + 0.30, 2.00, wid[i] - 0.6, 0.26)
    para(tf, kick, size=11, color=accent, bold=True, first=True)
    tf = textbox(s, x + 0.30, 2.26, wid[i] - 0.6, 0.32)
    para(tf, head, size=14.5, color=NAVY, bold=True, first=True, line=1.05)
    tf = textbox(s, x + 0.30, 2.70, wid[i] - 0.58, 1.75)
    for j, p in enumerate(pts):
        para(tf, p.rstrip("\n"), size=11.5 if i != 1 else 11, color=INK,
             first=(j == 0), bullet="•", bullet_color=accent, line=1.30,
             space_before=0 if j == 0 else 12)
    tf = textbox(s, x + 0.30, 4.52, wid[i] - 0.58, 0.56)
    para(tf, foot, size=9.5, color=GRAY, first=True, line=1.15)
    x += wid[i] + gaps[i] if i < 2 else 0

note_box(s, ML, 5.62, CW, 0.60,
         "监督信号只有最后一个有效日的县年标签：一个县年一个标量；四个模型都以绝对水平为目标。",
         size=11)

# ═══════════════════════════════════════════════════════ 12 统计口径
s = new(prs, "03 ｜ 统计口径", "目标、标准化与损失：三处都有统计依据", 10)
blocks = [
    ("A", "预测目标",
     mstr("Z_{cy} = log Y_{cy}　→　直接预测 Z_{cy} 的水平", size=13.5),
     "Y > 0 且高产年份的绝对波动更大，故取对数；平方损失给出对数尺度的条件均值 E(Z | X)，"
     "其指数在原尺度为条件几何均值（对数正态下即条件中位数）"),
    ("B", "标准化口径",
     mstr("标准化： x ← ( x − μ_{tr} ) / σ_{tr}", size=13.5),
     "μ、σ 只用训练数据的县 × 月 × 网格估计；不按县中心化，保留县际气候与绿度差异；"
     "坐标只按 /180 固定缩放；测试年份不参与任何参数估计"),
    ("C", "损失函数",
     [("条件正态 + 同方差　⇒　负对数似然　⇒　MSE", {"bold": True, "color": NAVY,
                                              "size": 13.5})],
     "平方损失下最优预测为 E(Z | X)；同方差是工作假设、未作检验，只用于推导准则"),
]
for i, (tag, h, eq, b) in enumerate(blocks):
    y = 1.86 + i * 1.60
    band(s, ML, y, CW, 1.38, PAPER, rounded=True, adj=0.05)
    band(s, ML, y, 0.055, 1.38, BLUE)
    tf = textbox(s, ML + 0.30, y + 0.18, 0.4, 0.3)
    para(tf, tag, size=13, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.75, y + 0.17, 2.0, 0.28)
    para(tf, h, size=11.5, color=GRAY, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.75, y + 0.50, CW - 1.1, 0.32)
    para(tf, eq, size=13.5, first=True, line=1.0)
    tf = textbox(s, ML + 0.75, y + 0.88, CW - 1.1, 0.42)
    para(tf, b, size=11, color=GRAY, first=True, line=1.2)

# ═══════════════════════════════════════════════════════ 13 遥感
s = new(prs, "03 ｜ 输入设计", "用低维植被指数替代图像编码器", 11)
pts = [("约束。", "CropNet 只提供 RGB 三个波段，没有近红外，无法计算 NDVI 等指数。"),
       ("做法。", "逐像素计算 10 个可见光指数（ExG、VARI、GCC、RGBVI、NGRDI、MGRVI 等），在影像内取均值、中位数与覆盖比例，再用训练年份统计量标准化，线性映射到 512 维。"),
       ("成本。", "10H + H ≈ 5.6 千参数；对照 UNet-ConvLSTM 为 173 万、PhenoYieldNet 为 8336 万——而有标签的县年只有 4446 个。"),
       ("语义。", "县域绿度是县际水平的信号：ExG 由 4 月 0.08 升至 8 月 0.47；有价值的不是年份间平均，而是同一年份内的县际差异。"),
       ("局限。", "网格等权、无玉米种植面积掩码，反映的是县域整体绿度而非玉米冠层状态。")]
tf = textbox(s, ML, 1.90, 6.95, 4.9)
for j, (h, b) in enumerate(pts):
    para(tf, [(h, {"bold": True, "color": NAVY}), (b, {"color": INK})],
         size=12, first=(j == 0), bullet="•", line=1.32,
         space_before=0 if j == 0 else 13)
picture(s, os.path.join(FIG, "fig3_1_exg_seasonal.png"), 8.02, 2.10, w=4.55)
caption(s, "图 3-1　各年份县均值超绿指数（ExG）的季节轨迹", x=8.02, y=4.98, w=4.55)
note_box(s, ML, 5.52, 6.95, 0.90,
         "第 5.4 节：删除遥感支路后 RMSE 上升 4.63 bu/ac——这一低维形式确实承载了信息，"
         "但仍受上述特征局限的约束。", size=10.5, bar=BLUE)

# ═══════════════════════════════════════════════════════ 14 评价协议
s = new(prs, "03 ｜ 评价设计", "四类证据，各回答一个问题", 12)
rows = [
    ["设计", "训练 / 测试", "回答的问题", "不能回答"],
    ["单折时间外推", "2017—2021 训练，2022 测试（已见县）", "能否迁移到一个新年份", "陌生的县"],
    ["生长季内截断", "同一检查点，把输入截到各月末", "能否在收获前给出预测", "各截点不是独立训练"],
    ["删除式输入消融", "删掉支路后完整重新训练", "该类输入的作用有多大", "因果效应（重训改变了输入与优化）"],
    ["县分组五折", "留出县 2017—2022 全部县年", "陌生县的插值式外推", "与时间外推比大小；研究区外"],
]
table(s, ML, 1.86, CW, rows, [2.35, 4.35, 2.75, 3.6], head_h=0.42, row_h=0.88,
      size=11.5, head_size=10.5,
      align=[PP_ALIGN.LEFT] * 4, bold_col0=True)
note_box(s, ML, 5.96, CW, 0.66,
         "四个模型共用同一配方：AdamW、学习率 1e-5、权重衰减 0.05、10 轮预热 + 余弦退火、≤100 轮、"
         "随机 10% 训练县年早停、种子 0。", size=11)

# ═══════════════════════════════════════════════════════ 15 主结果
s = new(prs, "04 ｜ 主要结果", "2022 年时间外推：RMSE 22.63 bu/ac", 13)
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
para(tf, [("同一数据、同一划分、同一预测目标（绝对水平）、同一配方与早停规则；差距不能单独归因于注意力算子。", {})],
     size=11, color=GRAY, first=True, bullet="•", line=1.25)
para(tf, [("RMSE 比 UNet-ConvLSTM 低 ", {}), ("28.1%", {"bold": True, "color": BLUE}),
          ("、比 GNN-RNN 低 ", {}), ("27.3%", {"bold": True, "color": BLUE}),
          ("、比 PhenoYieldNet 低 ", {}), ("36.9%", {"bold": True, "color": BLUE}), ("。", {})],
     size=11, color=GRAY, space_before=6, bullet="•", line=1.25)
para(tf, [("每个配置运行一次（种子 0）；主模型重复一次为 22.75，单次运行波动 0.12 bu/ac。", {})],
     size=11, color=GRAY, space_before=6, bullet="•", line=1.25)

# ═══════════════════════════════════════════════════════ 16 散点
s = new(prs, "04 ｜ 主要结果", "预测整体贴合 1:1 线，低产县的高估明显减弱", 14)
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

# ═══════════════════════════════════════════════════════ 17 分州
s = new(prs, "04 ｜ 主要结果", "分州结果：21/29 州更低，但并非处处更优", 15)
pts = [("总体。", "29 个州中，PAF-Net 在 21 个州低于最好的基线 GNN-RNN，降幅中位数 9.11 bu/ac。"),
       ("改进最大。", "爱达荷 −62.18、俄克拉何马 −40.67、得克萨斯 −37.35、堪萨斯 −33.96 bu/ac。"),
       ("变差。", "科罗拉多 +16.38、伊利诺伊 +9.31、明尼苏达 +4.21（其余 5 州均在 4.3 以内）。"),
       ("四个模型中，PAF-Net 在 19 个州是 RMSE 最低者。"),
       ("误差集中。", "科罗拉多 8 个县占 2022 年 MSE 的 14.1%，州内灌溉县与旱作县单产差 115—165 bu/ac。")]
tf = textbox(s, ML, 1.90, 7.15, 4.3)
for j, item in enumerate(pts):
    if isinstance(item, tuple):
        parts = [(item[0], {"bold": True, "color": NAVY}), (item[1], {"color": INK})]
    else:
        parts = [(item, {"color": INK})]
    para(tf, parts, size=11.5, first=(j == 0), bullet="•", line=1.30,
         space_before=0 if j == 0 else 12)
band(s, ML, 5.62, 7.15, 1.02, WARN_TINT)
band(s, ML, 5.62, 0.05, 1.02, WARN)
tf = textbox(s, ML + 0.28, 5.66, 6.75, 0.94, anchor=MSO_ANCHOR.MIDDLE)
para(tf, [("这是「直接预测水平」的代价：", {"bold": True, "color": WARN}),
          ("模型没有专门从静态属性推断陌生县水平的模块；县际图结构在核心玉米带提供的信息，强于土壤与坐标。",
           {"color": GRAY})], size=10.5, first=True, line=1.2)
picture(s, os.path.join(FIG, "fig5_2_state_rmse.png"), 8.30, 1.84, w=4.20)
caption(s, "图 5-2　分州 RMSE 哑铃图（PAF-Net vs GNN-RNN）", x=8.30, y=6.58, w=4.2,
        size=9)

# ═══════════════════════════════════════════════════════ 18 消融
s = new(prs, "04 ｜ 主要结果", "删除式输入消融：三类输入都有实际贡献", 16)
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
para(tf, [("不是靠一两个州：", {"bold": True, "color": NAVY}),
          ("逐州配对后分别有 24/29、22/29、20/29 个州误差上升。", {})],
     size=11.5, color=INK, space_before=10, bullet="•", line=1.28)
para(tf, [("遥感的作用来自信息：", {"bold": True, "color": NAVY}),
          ("删去只少 5,632 个参数，误差却升 4.63 bu/ac。", {})],
     size=11.5, color=INK, space_before=10, bullet="•", line=1.28)
picture(s, os.path.join(FIG, "fig5_3_ablation.png"), 7.72, 1.92, w=4.85)
caption(s, "图 5-3　输入消融的 2022 年 RMSE", x=7.72, y=4.12, w=4.85, size=9.5)
note_box(s, 7.72, 4.72, 4.85, 1.05,
         "口径说明：删除支路后完整重新训练，同时改变了输入与优化过程，"
         "因此幅度只作为该支路贡献的点估计，不是因果效应。", size=10.5, fill=PAPER,
         bar=WARN)

# ═══════════════════════════════════════════════════════ 19 生长季内
s = new(prs, "04 ｜ 主要结果", "同一组参数，8 月末即可接近全季精度", 17)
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
s = new(prs, "04 ｜ 主要结果", "陌生县外推：县分组五折 RMSE 17.54 bu/ac", 18)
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
para(tf, [("边界：", {"bold": True, "color": WARN}),
          ("训练集含测试年份其他县的标签，17.54 不能与时间外推的 22.63 比大小。", {"color": GRAY})],
     size=10, space_before=8, bullet="•", line=1.25)
para(tf, [("这是「同州内、未见县」的插值式外推；误差仍集中在科罗拉多（49.82）。",
          {"color": GRAY})], size=10, space_before=8, bullet="•", line=1.25)
picture(s, os.path.join(FIG, "fig5_5_spatial.png"), 7.35, 1.92, w=5.40)
caption(s, "图 5-5　县分组五折交叉验证的逐年 RMSE", x=7.35, y=4.72, w=5.4, size=9)
note_box(s, 7.35, 5.20, 5.40, 0.95,
         "训练集包含同一年份其他县的标签，所有模型都能借同年份的总体水平——"
         "这正是空间外推低于时间外推的原因，两类结果回答不同的问题。", size=10, fill=PAPER)

# ═══════════════════════════════════════════════════════ 21 结论
s = new(prs, "04 ｜ 结论", "主要结论", 19)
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
s = new(prs, "04 ｜ 讨论", "不足与后续工作", 20)
for i, (head, color, items) in enumerate([
    ("研究不足", WARN, [
        "单一种子、单次运行：较小的模型间差异无法与训练随机性分离",
        "随机 10% 验证集只能用于早停，察觉不到年份间的整体水平移动",
        "州际差异大：科罗拉多、伊利诺伊、明尼苏达不如 GNN-RNN",
        "遥感特征粗糙：仅 RGB、无种植面积掩码、县内等权",
        "比较模型各只运行一次，未逐一做同等强度的调参",
        "只给点预测，没有预测区间"]),
    ("后续工作", BLUE, [
        "2023 年及以后的前瞻性检验",
        "验证集改为留出完整年份，使早停能感知分布移动",
        "玉米像元掩码、近红外指数、物候特征",
        "州级校准与误差诊断",
        "复核县内融合方式：先平均再选择 vs 网格—日选择 + 空间注意力",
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
    2: "说明报告的四个部分。提醒老师第 3 部分只讲取用了什么、补充了什么、舍弃了什么，"
       "不逐层讲实现细节。",
    3: "从恒等式讲起：总产 = 面积 × 单产。面积可由遥感较稳定识别，所以误差主要来自单产。"
       "再说明县级预测在产业链、保险与政策上的用途，以及「收获前、按月更新」这个时间要求。",
    4: "交代数据规模：29 州 741 县、2017—2022 共 4446 个县年，2017—2022 每年 741 个县，全部有 USDA 单产标签。"
       "影像只有 RGB 三个波段，所以只能构造可见光指数。",
    5: "两个难点决定设计：一是只有 4446 个县年标签，而方差主要来自县与县之间；"
       "二是气象逐日、遥感按月、土壤静态，频率与结构都不同。右侧三条要求对应后面模型的三处设计。",
    6: "四处错配来自复现三个基线后的观察：县内网格被平均、静态信息只在末端拼接、"
       "融合结构参数量与样本量不匹配、评价口径不一致。由此需要一种参数少、显式利用面板结构的融合方式——"
       "下面直接看我们的模型。",
    7: "只讲一项创新：PAF-Net 模型。右侧的评价方式只作为检验手段介绍，不要说成创新；"
       "「直接预测水平」是设计约束，也不是创新。",
    8: "按数据流讲一遍：四路输入各自编码；气象与遥感在「网格—日」粒度做变量选择；"
       "县内网格用空间注意力汇总成日状态；再进入 168 步单向 LSTM 与未来屏蔽注意力；"
       "最后经 GRN 预测头输出对数单产。总参数约 3022 万，其中新增的空间注意力约 79 万。"
       "老师若问「和 TFT 什么关系」，一句话：借用它的四类计算块，没有用它的多步解码器。",
    9: "讲清「取了什么、补了什么、弃了什么」。补充的三处是本文真正新增的设计，"
       "尤其是变量选择放在网格—日粒度、县内先不平均。",
    10: "三处统计依据：目标取对数是因为单产为正且高值年份绝对波动更大；"
        "标准化参数只用训练数据估计，测试年份不参与；损失用 MSE 是条件正态加同方差下的负对数似然，"
        "同方差是工作假设，只用来说明损失的选择，未做检验。",
    11: "遥感只有 RGB，无法计算 NDVI。本文构造 10 个可见光指数并线性映射到 512 维，"
        "参数约 5.6 千；对照基线的图像编码器是 173 万到 8336 万。图显示 ExG 的季节轨迹稳定，"
        "说明这一低维形式确实承载了生长信息。",
    12: "四类证据各回答一个问题，也各有不能回答的部分；四个模型共用同一配方与早停规则，"
        "差距只来自结构、模态与实现。",
    13: "主要结果：2022 年 RMSE 22.63、R² 0.704、r 0.840，三个基线在 31.11—35.86。"
        "要主动说明是单种子，重复一次为 22.75，单次运行波动约 0.12，小于 0.12 的差距不应解读。",
    14: "散点图看两件事：整体贴合 1:1 线；低产县不再被系统性高估。"
        "但要说明这是「已见县」的外推——测试县在此前年份出现过，水平可由县际差异推断。",
    15: "分州结果如实报告：21 个州低于 GNN-RNN，但科罗拉多、伊利诺伊、明尼苏达变差。"
        "科罗拉多的误差集中在 8 个县，灌溉县与旱作县单产差 115—165 bu/ac，"
        "模型没有专门机制推断这种县际水平差异。",
    16: "删除式消融：删遥感 +4.63、删土壤 +3.72、去 CumGDD +6.86。"
        "这是各支路重新训练后的点估计，不是因果效应；三类都伴随多数州误差同向上升。",
    17: "同一组参数，把输入截到各月末再预测。7 月末以前几乎不含县际信息，"
        "8 月末已接近全季，差 2.91 bu/ac（12.9%）。要说明截断只发生在测试时，"
        "早期截点对模型属于分布外输入。",
    18: "县分组五折：留出县完全不参与训练与标准化。17.54 低于 31.39、27.50 与 29.25，"
        "但训练集包含同年其他县的标签，这是插值式外推，不能与时间外推的 22.63 比大小。",
    19: "四条结论按证据强度排列，最后一句话说明贡献的位置：重组现有构件、给出与证据强度匹配的评价。",
    20: "主动说明不足：单种子、验证集只能用于早停、州际差异、遥感特征粗糙、"
        "基线未做同等调参、没有预测区间；后面是对应的后续工作。",
    21: "致谢并请老师提问。准备好回答三个问题：为什么不用固定效应；"
        "空间与时间结果为何不能比较；单种子下结论如何成立。",
}
for i, sl in enumerate(prs.slides, 1):
    if i in NOTES:
        sl.notes_slide.notes_text_frame.text = NOTES[i]

prs.save(OUT)
print("saved:", OUT, "slides:", len(prs.slides._sldIdLst))
