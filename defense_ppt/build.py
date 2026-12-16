"""Build the graduate defence deck for the PAF-Net thesis.

Main narrative (15 slides): 背景 → 现有问题 → 怎么做 → 结果比较.
Technical detail lives in appendix slides after the closing page.
"""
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
TOTAL = 15


def new(prs, kicker=None, title=None, num=None, foot=True):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    if title:
        header(s, kicker, title, num, TOTAL)
    if foot:
        footer(s)
    return s


def new_appendix(prs, tag, title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "备用 ｜ " + tag, title)
    footer(s, "PAF-Net ｜ 备用页 · 答辩提问时使用")
    tf = textbox(s, SW - MR - 1.0, BOT_FOOT, 1.0, 0.22)
    para(tf, tag.split(" ")[0], size=9.5, color=GRAY_LT,
         align=PP_ALIGN.RIGHT, first=True)
    return s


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
para(tf, "保留县内网格 · 气象逐日加权 · 土壤与绿度共同参与 · 县—年单产预测",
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
    ("01", "研究背景", "问题与数据", "县级单产预测的意义、数据构成与结构性难点"),
    ("02", "过往研究的不足", "研究现状", "三个代表性方法的不足"),
    ("03", "模型设计", "方法", "完整流程与三项关键设计"),
    ("04", "结果与结论", "实证", "时间外推 · 输入消融 · 生长季截断 · 空间外推"),
]
for i, (n, t, tag, d) in enumerate(items):
    y = 1.95 + i * 1.20
    tf = textbox(s, 0.95, y - 0.04, 0.9, 0.55)
    para(tf, n, size=26, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, 2.05, y - 0.02, 3.3, 0.4)
    para(tf, t, size=19, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, 2.05, y + 0.38, 1.6, 0.28)
    para(tf, tag, size=11, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, 5.60, y + 0.05, 6.9, 0.4)
    para(tf, d, size=13.5, color=GRAY, first=True, line=1.15)
    hairline(s, 0.95, y + 0.72, CW - 0.2, RULE)

# ═══════════════════════════════════════════════════════ 03 背景
s = new(prs, "01 ｜ 研究背景", "县级单产是区域产量预测的核心不确定性", 3)
band(s, ML, 1.86, 6.55, 1.12, BLUE_TINT, rounded=True, adj=0.07)
tf = textbox(s, ML + 0.32, 1.94, 6.0, 0.42)
para(tf, mstr("Q_{y} = Σ_{c} A_{cy} · Y_{cy}", size=20), first=True, line=1.0)
tf = textbox(s, ML + 0.32, 2.42, 5.95, 0.5)
para(tf, "区域总产等于收获面积与单产之积。面积可由遥感较稳定识别；单产受气象、土壤与管理影响，是预测误差的主要来源。",
     size=10.8, color=GRAY, first=True, line=1.22)

tf = textbox(s, ML, 3.15, 6.55, 3.0)
para(tf, [("产业传导。", {"bold": True, "color": NAVY}),
          ("玉米是饲料、淀粉、燃料乙醇与出口贸易的重要原料，县级减产会沿产业链传导至价格。", {})],
     size=12.5, first=True, bullet="•", line=1.26)
para(tf, [("应用场景。", {"bold": True, "color": NAVY}),
          ("农业保险定价、灾害损失评估、粮食供需研判与期货套期保值。", {})],
     size=12.5, space_before=12, bullet="•", line=1.26)
para(tf, [("时间要求。", {"bold": True, "color": NAVY}),
          ("预测需在收获前给出，并支持生长季内按月更新。", {})],
     size=12.5, space_before=12, bullet="•", line=1.26)
para(tf, [("估计对象。", {"bold": True, "color": NAVY}),
          ("每个县每个年度一个单产预测值，需同时刻画县际水平差异与年际波动。", {})],
     size=12.5, space_before=12, bullet="•", line=1.26)

card(s, 7.75, 1.86, 4.80, 3.58, fill=PAPER, accent=BLUE)
tf = textbox(s, 8.05, 2.04, 4.25, 0.3)
para(tf, "研究问题", size=11.5, color=BLUE, bold=True, first=True)
tf = textbox(s, 8.05, 2.40, 4.25, 1.30)
para(tf, "在仅有 741 个县、6 个年度、共 4446 个县年标签的条件下，如何利用气象、卫星与土壤信息，对每个县每一年的单产作出估计。",
     size=13.5, color=INK, first=True, line=1.36)
hairline(s, 8.05, 3.84, 4.05, color=RULE)
tf = textbox(s, 8.05, 3.94, 4.15, 0.80)
para(tf, "对应三项设计：保留县内网格、气象逐日加权、以土壤与绿度共同确定气象权重。",
     size=10.5, color=GRAY, first=True, line=1.3)
for i, t in enumerate(["保留县内网格", "气象逐日加权", "绿度参与加权"]):
    x = 8.05 + i * 1.35
    band(s, x, 4.78, 1.24, 0.30, BLUE, rounded=True, adj=0.4)
    tf = textbox(s, x, 4.82, 1.24, 0.24)
    para(tf, t, size=9.2, color=WHITE, bold=True, align=PP_ALIGN.CENTER, first=True)

band(s, ML, 5.90, CW, 0.64, NAVY, rounded=True, adj=0.14)
tf = textbox(s, ML + 0.4, 5.90, CW - 0.8, 0.64, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "难点不在模型规模，而在标签稀少、县际差异显著，且需在生长季内尽早给出预测。",
     size=13, color=WHITE, first=True)

# ═══════════════════════════════════════════════════════ 04 数据
s = new(prs, "01 ｜ 数据构成", "741 个县、连续六个年度，全部具备 USDA 单产标签", 4)
tiles = [("741", "个县", "29 个州，六个年度记录完整"),
         ("4,446", "个县年观测", "741 个县 × 6 个年度"),
         ("6", "个年度", "2017—2022"),
         ("512,244", "幅卫星影像", "六个年度合计，网格 × 月")]
tw = (CW - 3 * 0.18) / 4
for i, (v, l1, l2) in enumerate(tiles):
    x = ML + i * (tw + 0.18)
    band(s, x, 1.86, tw, 1.02, PAPER, rounded=True, adj=0.08)
    band(s, x, 1.86, tw, 0.045, BLUE)
    tf = textbox(s, x + 0.22, 1.96, tw - 0.4, 0.42)
    para(tf, v, size=22, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, x + 0.22, 2.38, tw - 0.4, 0.26)
    para(tf, l1, size=10.5, color=INK, first=True, line=1.0)
    tf = textbox(s, x + 0.22, 2.60, tw - 0.4, 0.24)
    para(tf, l2, size=9, color=GRAY, first=True, line=1.0)

cards4 = [
    ("气象 · 逐日", "12 个指标 × 168 天", "温度、降水、光照、湿度等", "刻画生长季逐日气象条件"),
    ("卫星 · 逐月", "6 期 × 10 个绿度指标", "4—9 月每月一期，计算为植被指数", "反映作物物候与冠层状态"),
    ("土壤 · 静态", "7 项 × 每县一套", "黏土、有机质、pH 等", "提供县级地力背景"),
    ("监督目标", "USDA 县级单产", "每县每年度一个观测值", "模型预测目标"),
]
cw4 = (CW - 3 * 0.18) / 4
for i, (tag, head, body, use) in enumerate(cards4):
    x = ML + i * (cw4 + 0.18)
    band(s, x, 3.14, cw4, 2.18, PAPER, rounded=True, adj=0.07)
    band(s, x, 3.14, cw4, 0.05, BLUE if i < 3 else NAVY)
    tf = textbox(s, x + 0.24, 3.28, cw4 - 0.45, 0.26)
    para(tf, tag, size=10.5, color=BLUE if i < 3 else NAVY, bold=True, first=True)
    tf = textbox(s, x + 0.24, 3.58, cw4 - 0.45, 0.5)
    para(tf, head, size=14.5, color=NAVY, bold=True, first=True, line=1.05)
    tf = textbox(s, x + 0.24, 4.12, cw4 - 0.45, 0.55)
    para(tf, body, size=10.3, color=GRAY, first=True, line=1.25)
    hairline(s, x + 0.24, 4.76, cw4 - 0.48, RULE)
    tf = textbox(s, x + 0.24, 4.86, cw4 - 0.45, 0.32)
    para(tf, use, size=10, color=INK, first=True, line=1.15)

# —— 数据层级：县 → 网格 → 网格内的逐日 / 逐月特征
band(s, ML, 5.46, CW, 1.36, PAPER, rounded=True, adj=0.06)
band(s, ML, 5.46, 0.05, 1.36, BLUE)
tf = textbox(s, ML + 0.26, 5.54, 1.35, 0.26)
para(tf, "数据的层级", size=10.5, color=BLUE, bold=True, first=True)
tf = textbox(s, ML + 1.62, 5.54, CW - 1.9, 0.26)
para(tf, "每个县包含多个网格；每个网格都有逐日气象与逐月遥感，土壤属性为县内共享。",
     size=9.8, color=GRAY, first=True)
cw5 = (CW - 0.5 - 3 * 0.16) / 4
for i, (h, b) in enumerate([
        ("县—年", "共 4,446 个；每个县年 1 个标签"),
        ("县内网格", "县内空间单元；平均 19 个（1—321）"),
        ("网格—日", "12 个气象特征 × 168 天"),
        ("网格—月", "10 个绿度特征 × 6 期")]):
    x = ML + 0.25 + i * (cw5 + 0.16)
    band(s, x, 5.86, cw5, 0.82, WHITE, rounded=True, adj=0.10)
    tf = textbox(s, x + 0.18, 5.94, cw5 - 0.32, 0.26)
    para(tf, h, size=10.2, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, x + 0.18, 6.20, cw5 - 0.32, 0.42)
    para(tf, b, size=9.2, color=GRAY, first=True, line=1.18)

# ═══════════════════════════════════════════════════════ 05 现有问题
s = new(prs, "02 ｜ 研究现状", "过往研究的不足", 5)
band(s, ML, 1.84, CW, 0.58, BLUE_TINT, rounded=True, adj=0.14)
tf = textbox(s, ML + 0.30, 1.84, CW - 0.6, 0.58, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "本文对照三个已有方法：GNN-RNN、UNet-ConvLSTM 与 PhenoYieldNet。三者均能利用气象与时序信息，差异在于县内网格的汇总方式、土壤的利用方式以及网格编码的代价。",
     size=12, color=INK, first=True)
rows = [
    ("01", "县内差异在建模过程中被压缩",
     "GNN-RNN 先将网格平均为县级序列，再进入时序模型；UNet-ConvLSTM 在输出前对网格作等权汇总。二者都在建模过程中或输出前压缩了县内差异。"),
    ("02", "土壤未参与气象权重的确定",
     "UNet 与 PhenoYieldNet 不使用土壤；GNN-RNN 仅将土壤与气象拼接，未用于调节气象权重。"),
    ("03", "网格编码依赖大规模图像编码器",
     "PhenoYieldNet 先用大规模预训练的遥感图像编码器逐网格编码影像，再以注意力聚合县内网格；其参数量达 8336 万，且本实验协议中仅 2021 年具备监督标签，须依赖大规模预训练。"),
]
for i, (n, h, b) in enumerate(rows):
    y = 2.70 + i * 1.12
    tf = textbox(s, ML, y, 0.8, 0.5)
    para(tf, n, size=22, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.95, y - 0.02, 9.8, 0.33)
    para(tf, h, size=15.5, color=NAVY, bold=True, first=True, line=1.0)
    tf = textbox(s, ML + 0.95, y + 0.38, CW - 1.1, 0.55)
    para(tf, b, size=11.8, color=GRAY, first=True, line=1.25)
    if i < 2:
        hairline(s, ML, y + 1.00, CW, RULE)

band(s, ML, 6.14, CW, 0.62, NAVY, rounded=True, adj=0.14)
tf = textbox(s, ML + 0.4, 6.14, CW - 0.8, 0.62, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "由此确定设计方向：县内差异不预先压缩，气象权重由土壤与绿度共同确定，网格编码保持轻量。",
     size=13, color=WHITE, first=True)

# ═══════════════════════════════════════════════════════ 06 完整流程
s = prs.slides.add_slide(prs.slide_layouts[6])
tf = textbox(s, ML, 0.42, 3.2, 0.26)
para(tf, "03 ｜ 模型设计", size=10.5, color=BLUE, bold=True, first=True)
tf = textbox(s, ML, 0.68, CW - 1.6, 0.40)
para(tf, "PAF-Net 的完整流程：由网格到县、由生长季到年度单产", size=16, color=NAVY, bold=True,
     first=True, line=1.0)
hairline(s, ML, 1.10, CW)
hairline(s, ML, 1.095, 1.05, BLUE, h=0.035)
tf = textbox(s, SW - MR - 1.0, BOT_FOOT, 1.0, 0.22)
para(tf, f"06 / {TOTAL:02d}", size=9.5, color=GRAY_LT,
     align=PP_ALIGN.RIGHT, first=True)

picture(s, os.path.join(FIG, "fig4_1_architecture_plain.png"), 0.55, 1.22, w=6.35)

xc = 7.30
tf = textbox(s, xc, 1.34, 5.20, 0.30)
para(tf, "流程分为五个步骤", size=15, color=NAVY, bold=True, first=True,
     line=1.0)
hairline(s, xc, 1.76, 5.15, RULE)

steps = [
    ("① 网格划分", "将每个县划分为若干网格，每个网格包含土壤、气象、绿度与位置信息。"),
    ("② 逐网格逐日编码", "对每个网格的每一天，将 12 个气象指标合成为当天的状态表示。"),
    ("③ 县内汇总", "在同一天内，将县内各网格的状态汇总为县级状态。"),
    ("④ 时序建模", "沿 4—9 月读取县级状态序列，并对生长季关键时段进行回溯。"),
    ("⑤ 输出预测", "对每个县每个年度输出一个单产预测值。"),
]
for j, (h, b) in enumerate(steps):
    y = 1.94 + j * 0.88
    tf = textbox(s, xc, y, 5.20, 0.24)
    para(tf, h, size=12, color=BLUE, bold=True, first=True, line=1.0)
    tf = textbox(s, xc + 0.02, y + 0.27, 5.10, 0.52)
    para(tf, b, size=10.2, color=INK, first=True, line=1.22)

band(s, xc, 6.34, 5.15, 0.62, BLUE_TINT, rounded=True, adj=0.12)
band(s, xc, 6.34, 0.05, 0.62, BLUE)
tf = textbox(s, xc + 0.24, 6.34, 4.82, 0.62, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "关键设计：网格与逐日气象保留至最后一步，汇总方式由模型学习。",
     size=10.8, color=INK, first=True, line=1.2)

# ═══════════════════════════════════════════════════════ 07 三个设计
s = new(prs, "03 ｜ 模型设计", "三项关键设计：注意力机制、自适应加权与条件化", 7)
tf = textbox(s, ML, 1.66, CW, 0.28)
para(tf, "统计上，单产是县内网格的加权汇总：空间权重决定网格、变量权重决定气象，"
         "条件权重使二者随土壤与绿度变化。",
     size=11, color=GRAY, first=True, line=1.0)

designs = [
    ("设计 ① ｜ 空间权重", "县内网格的加权汇总",
     [("s_{g,t} = q_{t} · k_{g,t} / √d_{k}", 13.6),
      ("a_{g,t} = softmax_{g}( s_{g,t} )", 13.6),
      ("v_{c,t} = Σ_{g} a_{g,t} v_{g,t}", 13.6)],
     "县查询 q 与网格键 k 的点积给出相关性得分，softmax 定权后加权汇总。",
     "等权平均是 a ≡ 1/G 的特例；县内差异不再被平均掉。"),
    ("设计 ② ｜ 变量权重", "气象指标的加权合成",
     [("e_{g,t} = GRN( w_{g,t} )", 13.6),
      ("α_{j,g,t} = softmax_{j}( e_{j,g,t} )", 13.6),
      ("h_{g,t} = Σ_{j} α_{j,g,t} e_{j,g,t}", 13.6)],
     "12 个气象指标先各自编码，再由 softmax 权重合成当日表示。",
     "GRN 为带门控的两层网络；α 逐网格、逐日变化。"),
    ("设计 ③ ｜ 条件权重", "权重随土壤与绿度变化",
     [("c_{g,t} = [ s_{c} ; z_{g,τ(t)} ]", 13.6),
      ("e_{g,t} = GRN( w_{g,t}, c_{g,t} )", 13.4),
      ("α_{j,g,t} = softmax_{j}( e_{j,g,t} )", 13.6)],
     "土壤与最近一期绿度拼成条件向量，进入权重网络。",
     "同一气象在不同地力、不同生育阶段的权重不同。"),
]
cw3 = (CW - 2 * 0.22) / 3
for i, (tag, head, formulas, reading, note) in enumerate(designs):
    x = ML + i * (cw3 + 0.22)
    band(s, x, 2.04, cw3, 4.48, PAPER, rounded=True, adj=0.05)
    band(s, x, 2.04, cw3, 0.055, BLUE if i < 2 else BLUE_DK)
    tf = textbox(s, x + 0.30, 2.18, cw3 - 0.55, 0.22)
    para(tf, tag, size=10.5, color=BLUE, bold=True, first=True)
    tf = textbox(s, x + 0.30, 2.44, cw3 - 0.55, 0.42)
    para(tf, head, size=16.5, color=NAVY, bold=True, first=True, line=1.05)
    tf = textbox(s, x + 0.30, 2.94, cw3 - 0.46, 1.24)
    for k, (f, fs) in enumerate(formulas):
        para(tf, mstr(f, size=fs, color=BLUE_DK, bold=False),
             first=(k == 0), line=1.22, space_before=0 if k == 0 else 5)
    band(s, x + 0.24, 4.32, cw3 - 0.48, 0.86, WHITE, rounded=True, adj=0.10)
    band(s, x + 0.24, 4.32, 0.045, 0.86, BLUE)
    tf = textbox(s, x + 0.42, 4.40, cw3 - 0.72, 0.70)
    para(tf, [("读法　", {"bold": True, "color": BLUE}),
              (reading, {"color": INK})],
         size=10.4, first=True, line=1.22)
    tf = textbox(s, x + 0.30, 5.38, cw3 - 0.58, 0.95)
    para(tf, note, size=10.4, color=GRAY, first=True, bullet="•", line=1.28)

# ═══════════════════════════════════════════════════════ 08 四种比法
s = new(prs, "04 ｜ 结果比较", "评价设计：四类检验及其对应问题", 8)
rows = [
    ["检验", "设置", "对应问题"],
    ["时间外推", "2017—2021 年训练，2022 年测试", "迁移至新的年度是否仍然准确"],
    ["生长季截断", "仅提供截至 4 / 5 / 6 / 7 / 8 月末的气象", "能否在收获前给出预测"],
    ["输入消融", "删除某一路输入后重新训练", "各类输入是否具有实际贡献"],
    ["空间外推", "留出一批县完全不参与训练", "对未参与训练的县是否仍然准确"],
]
table(s, ML, 1.86, CW, rows, [2.1, 5.0, 4.6], head_h=0.42, row_h=0.78,
      size=12.5, head_size=11,
      align=[PP_ALIGN.LEFT] * 3, bold_col0=True)
note_box(s, ML, 5.52, CW, 1.18,
         "文中 RMSE 指平均误差（单位：蒲式耳/英亩），数值越小越好；"
         "R² 表示县际差异被解释的比例，越接近 1 越好。"
         "四个模型采用同一训练配方与同一目标口径（均直接预测单产水平），差异仅来自模型本身。",
         size=11.2)

# ═══════════════════════════════════════════════════════ 09 结果① 换一年
s = new(prs, "04 ｜ 结果① 时间外推", "2022 年：平均误差 22.63，三个已有方法为 31—36", 9)
tw3 = (CW - 2 * 0.22) / 3
for i, (v, l, sub) in enumerate([
        ("22.63", "平均误差 RMSE（蒲式耳/英亩）", "741 个测试县；三个已有方法为 31.11—35.86"),
        ("0.704", "R²：县际差异的解释比例", "三个已有方法为 0.256—0.440"),
        ("0.840", "预测值与真实值的相关系数", "三个已有方法为 0.585—0.727")]):
    stat(s, ML + i * (tw3 + 0.22), 1.82, tw3, 1.22, v, l, sub)

rows = [
    ["模型", "训练数据", "平均误差", "R²", "相关系数", "参数量"],
    ["PAF-Net", "2017—2021", "22.63", "0.704", "0.840", "3022 万"],
    ["GNN-RNN", "仅 2021 年有监督标签", "31.11", "0.440", "0.727", "65 万"],
    ["UNet-ConvLSTM", "2017—2021", "31.45", "0.427", "0.663", "173 万"],
    ["PhenoYieldNet", "2021 年监督微调", "35.86", "0.256", "0.585", "8336 万"],
]
table(s, ML, 3.22, CW, rows, [2.4, 2.7, 1.7, 1.3, 1.5, 1.6], head_h=0.40,
      row_h=0.44, size=12.5, head_size=10.5, bold_col0=True, highlight=1)

tf = textbox(s, ML, 5.62, CW, 0.95)
para(tf, [("比 UNet-ConvLSTM 低 ", {}), ("28%", {"bold": True, "color": BLUE}),
          ("，比 GNN-RNN 低 ", {}), ("27%", {"bold": True, "color": BLUE}),
          ("，比 PhenoYieldNet 低 ", {}), ("37%", {"bold": True, "color": BLUE}),
          ("。", {})],
     size=11.8, color=INK, first=True, bullet="•", line=1.25)
para(tf, "单种子运行；主模型重复一次为 22.75，波动约 0.12，小于该幅度的差异不作解读。",
     size=11, color=GRAY, space_before=7, bullet="•", line=1.25)

# ═══════════════════════════════════════════════════════ 10 结果② 拆输入
s = new(prs, "04 ｜ 结果② 输入消融", "删除任一路输入后，误差均上升", 10)
rows = [
    ["配置", "平均误差", "变化", "误差上升的州数"],
    ["PAF-Net（主模型）", "22.63", "—", "—"],
    ["删除遥感", "27.26", "+4.63", "24 / 29"],
    ["删除土壤", "26.35", "+3.72", "22 / 29"],
    ["删除生长度日", "29.49", "+6.86", "20 / 29"],
]
table(s, ML, 1.86, 6.35, rows, [2.7, 1.35, 1.35, 1.5], head_h=0.40,
      row_h=0.50, size=11.5, head_size=10.5, bold_col0=True, highlight=1)

tf = textbox(s, ML, 4.44, 6.35, 1.8)
para(tf, [("幅度排序：", {"bold": True, "color": NAVY}),
          ("生长度日 +6.86 > 卫星 +4.63 > 土壤 +3.72（蒲式耳/英亩）。", {})],
     size=11.2, color=INK, first=True, bullet="•", line=1.26)
para(tf, [("各州方向一致：", {"bold": True, "color": NAVY}),
          ("分别有 24、22、20 个州的误差上升。", {})],
     size=11.2, color=INK, space_before=8, bullet="•", line=1.26)
para(tf, [("遥感贡献不依赖参数量：", {"bold": True, "color": NAVY}),
          ("遥感支路仅含 5,632 个参数，删除后误差仍上升 4.63。", {})],
     size=11.2, color=INK, space_before=8, bullet="•", line=1.26)

picture(s, os.path.join(FIG, "fig5_3_ablation.png"), 7.62, 1.92, w=4.95)
caption(s, "图 5-3　输入消融的 2022 年平均误差", x=7.62, y=4.20, w=4.95, size=9.5)
note_box(s, 7.62, 4.68, 4.95, 1.10,
         "口径：删除某一路输入后，模型完整重新训练，而非将输入置零；"
         "因此该数值估计的是整条支路的贡献。", size=10.5, fill=PAPER, bar=WARN)

# ═══════════════════════════════════════════════════════ 11 结果③ 提前报
s = new(prs, "04 ｜ 结果③ 生长季截断", "8 月末即可接近全季精度", 11)
rows = [
    ["截点", "累计天数", "平均误差", "R²", "相关系数"],
    ["4 月末", "28", "83.76", "−3.06", "0.225"],
    ["5 月末", "56", "81.43", "−2.84", "0.122"],
    ["6 月末", "84", "66.69", "−1.57", "0.138"],
    ["7 月末", "112", "49.53", "−0.42", "0.535"],
    ["8 月末", "140", "25.54", "0.622", "0.820"],
    ["9 月末", "168", "22.63", "0.704", "0.840"],
]
table(s, ML, 1.86, 5.45, rows, [1.35, 1.05, 1.15, 1.0, 1.15], head_h=0.38,
      row_h=0.38, size=10.8, head_size=9.8, highlight=6)

tf = textbox(s, ML, 4.74, 5.45, 1.75)
para(tf, [("7 月末以前：", {"bold": True, "color": NAVY}),
          ("R² 为负，模型基本输出样本均值，县际差异几乎未被刻画。", {})],
     size=10.3, color=INK, first=True, bullet="•", line=1.24)
para(tf, [("6 月末至 8 月末：", {"bold": True, "color": NAVY}),
          ("误差由 66.69 降至 25.54，相关系数由 0.138 升至 0.820。", {})],
     size=10.3, color=INK, space_before=7, bullet="•", line=1.24)
para(tf, [("8 月末与全季：", {"bold": True, "color": NAVY}),
          ("25.54 对 22.63，仅相差 2.91（12.9%）。", {})],
     size=10.3, color=INK, space_before=7, bullet="•", line=1.24)

picture(s, os.path.join(FIG, "fig5_4_inseason.png"), 6.55, 1.90, w=6.20)
caption(s, "图 5-4　生长季内各月末截点的精度", x=6.55, y=4.52, w=6.2, size=9)
note_box(s, 6.55, 4.90, 6.20, 1.02,
         "口径：训练时使用完整生长季，截断仅发生在测试阶段；"
         "早期截点属于模型未见过的情况。", size=10.2, fill=PAPER, bar=WARN)

# ═══════════════════════════════════════════════════════ 12 结果④ 换县
s = new(prs, "04 ｜ 结果④ 空间外推", "空间外推：未参与训练的县，平均误差 17.54", 12)
rows = [
    ["方法", "平均误差", "R²", "县年"],
    ["PAF-Net", "17.54", "0.751", "4446"],
    ["PhenoYieldNet", "27.50", "0.388", "4446"],
    ["GNN-RNN", "29.25", "0.323", "2964（19—22）"],
    ["UNet-ConvLSTM", "31.39", "0.202", "4446"],
]
table(s, ML, 1.86, 6.0, rows, [2.2, 1.15, 1.0, 1.75], head_h=0.38,
      row_h=0.48, size=11.2, head_size=10, bold_col0=True, highlight=1)

tf = textbox(s, ML, 4.36, 6.0, 1.9)
para(tf, "留出县的全部县年均不参与训练，也不参与标准化。",
     size=10.5, color=INK, first=True, bullet="•", line=1.24)
para(tf, [("比 UNet 低 ", {}), ("44%", {"bold": True, "color": BLUE}),
          ("，比 PhenoYieldNet 低 ", {}), ("36%", {"bold": True, "color": BLUE}),
          ("。", {})],
     size=10.5, color=INK, space_before=7, bullet="•", line=1.24)
para(tf, "该数值低于时间外推的 22.63：同一年度其余县仍参与训练，模型可利用当年的总体水平；两个数值分别回答不同问题。",
     size=10.2, color=GRAY, space_before=7, bullet="•", line=1.24)

picture(s, os.path.join(FIG, "fig5_5_spatial.png"), 7.35, 1.92, w=5.40)
caption(s, "图 5-5　留出县的逐年平均误差", x=7.35, y=4.80, w=5.4, size=9)
note_box(s, 7.35, 5.24, 5.40, 0.92,
         "因此该结果是同一区域内的插值；跨区域外推尚未验证。",
         size=10.2, fill=PAPER)

# ═══════════════════════════════════════════════════════ 13 结论
s = new(prs, "04 ｜ 结论", "主要结论", 13)
concl = [
    ("时间外推：", "平均误差 22.63，较三个已有方法低 27%—37%。"),
    ("输入消融：", "遥感、土壤与生长度日均具有实际贡献；删除任一路，误差上升 3.7—6.9。"),
    ("生长季截断：", "同一套参数下，8 月末为 25.54，仅比全季高 12.9%。"),
    ("空间外推：", "未参与训练的县为 17.54；该结果为同一区域内的插值，跨区域外推尚未验证。"),
]
for i, (h, b) in enumerate(concl):
    y = 1.84 + i * 1.16
    band(s, ML, y + 0.10, 0.42, 0.42, BLUE, rounded=True, adj=0.2)
    tf = textbox(s, ML, y + 0.14, 0.42, 0.32)
    para(tf, str(i + 1), size=13, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         first=True, line=1.0)
    tf = textbox(s, ML + 0.62, y + 0.02, CW - 0.7, 0.36)
    para(tf, [(h, {"bold": True, "color": NAVY}), (b, {"color": NAVY})],
         size=14.5, first=True, line=1.1)
    if i < 3:
        hairline(s, ML + 0.62, y + 0.74, CW - 0.7, RULE)

band(s, ML, 6.26, CW, 0.66, NAVY, rounded=True, adj=0.14)
tf = textbox(s, ML + 0.4, 6.26, CW - 0.8, 0.66, anchor=MSO_ANCHOR.MIDDLE)
para(tf, "概括而言：PAF-Net 将县内差异保留在模型内部，由模型决定气象读取方式与县内汇总方式，最终输出县—年单产预测。",
     size=12.5, color=WHITE, first=True)

# ═══════════════════════════════════════════════════════ 14 不足
s = new(prs, "04 ｜ 讨论", "不足与后续工作", 14)
for i, (head, color, items) in enumerate([
    ("研究不足", WARN, [
        "单种子、单次运行；模型间的微小差异不作为结论。",
        "卫星仅使用 RGB 三个波段，绿度特征仍较粗。",
        "仅提供点预测，未给出预测区间。",
        "仅验证美国玉米，其他作物与地区尚未检验。"]),
    ("后续工作", BLUE, [
        "使用 2023 年及以后的数据开展前瞻检验。",
        "引入近红外波段与玉米地块掩膜，细化卫星特征。",
        "给出预测区间，并进行州级校准。",
        "将方法应用于其他作物与地区，检验通用性。"])]):
    x = ML + i * 6.02
    band(s, x, 1.86, 5.78, 3.90, PAPER, rounded=True, adj=0.045)
    band(s, x, 1.86, 5.78, 0.055, color)
    tf = textbox(s, x + 0.32, 2.02, 5.0, 0.32)
    para(tf, head, size=16, color=NAVY, bold=True, first=True)
    tf = textbox(s, x + 0.32, 2.58, 5.15, 2.9)
    for j, p in enumerate(items):
        para(tf, p, size=12, color=INK, first=(j == 0), bullet="•", line=1.38,
             space_before=0 if j == 0 else 34)

# ═══════════════════════════════════════════════════════ 15 结束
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

# ═══════════════════════════════════════════════════════ 备用 A1 数据明细
s = new_appendix(prs, "A1 ｜ 数据明细", "29 州 741 县的平衡面板（2017—2022）")
rows = [
    ["层次", "内容", "粒度与维度"],
    ["监督目标", [("USDA 县级玉米单产 Y", {}), ("cy", {"size": 8, "sub": True}),
              ("（bu/ac）", {})], "县—年"],
    ["动态气象", "11 个原始日气象变量 + 累积生长度日（CumGDD）", "12 变量 × 168 日（4—9 月每月 28 天）"],
    ["遥感", "Sentinel-2 RGB 影像，4—9 月共 6 期", "10 个可见光植被指数"],
    ["静态", "SSURGO 土壤 0—30 cm（黏土、有机质、pH 等）", "7 维，县级"],
    ["空间", "网格经纬度；县内平均 19.2 个网格（1—321）", "位置编码"],
]
table(s, ML, 1.86, CW, rows, [1.9, 5.9, 4.0], head_h=0.38, row_h=0.54,
      size=11.5, head_size=10.5,
      align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.LEFT], bold_col0=True)
note_box(s, ML, 5.52, CW, 0.95,
         "影像为 RGB 三个波段，可用的遥感特征是 10 个可见光指数；县内网格在数据层不做平均，"
         "由模型完成汇总。标准化参数仅用训练数据估计。", size=11)

# ═══════════════════════════════════════════════════════ 备用 A2 两处加权
s = new_appendix(prs, "A2 ｜ 两处加权", "两处加权：权重均由模型学习")
for i, (tag, title, formula, note, bullets, tip) in enumerate([
    ("第一处 · 网格内",
     "同一天内 12 个气象变量的权重",
     "x = Σ_{j} α_{j} x_{j}",
     "j = 1, …, 12",
     ["α 由该网格当天的气象、土壤与绿度计算，每个网格、每一天各一套",
      "非负、和为 1；花期前后与灌浆期可采用不同权重",
      "12 个变量的加权和构成该网格当天的表示 x"],
     "权重表示各变量在当天合成中的占比，可逐日变化。"),
    ("第二处 · 县内",
     "同一天内县内 G 个网格的权重",
     "v = Σ_{g} a_{g} x_{g}",
     "g = 1, …, G",
     ["a 由当天各网格的状态计算，随数据与生长阶段变化",
      "非负、和为 1；县内差异在该步骤由模型汇总",
      "G 个网格的加权和构成该县当天的状态 v"],
     "县内等权平均是其特例：所有网格权重相等时即退化为等权平均。"),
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
para(tf, "两处权重均由数据学习得到：气象读取方式与县内汇总方式由模型确定，"
         "网格与逐日气象保留至输出前。", size=12.5, color=WHITE, first=True,
     line=1.2)

# ═══════════════════════════════════════════════════════ 备用 A3 遥感条件化
s = new_appendix(prs, "A3 ｜ 绿度条件化", "绿度状态参与决定气象权重")
tf = textbox(s, ML, 1.86, 6.55, 3.9)
for j, (h, b) in enumerate([
        ("做法。", "每个网格、每一天，取最近一期绿度状态，与土壤属性组成条件向量。"),
        ("作用。", "条件进入加权计算：同一网格、同一天，绿度阶段不同，"
                  "气象变量的权重不同。"),
        ("意义。", "遥感在此作为确定气象权重的上下文变量，而非单纯增加一路输入；"
                  "花期前后与灌浆期可学习到不同权重。"),
        ("代价。", "条件只经过一个小型映射，参数不随网格数与月份数增加；"
                  "删除遥感支路后 RMSE 上升 4.63 bu/ac。")]):
    para(tf, [(h, {"bold": True, "color": NAVY}), (b, {"color": INK})],
         size=12, first=(j == 0), bullet="•", line=1.32,
         space_before=0 if j == 0 else 14)

band(s, ML, 5.36, 6.55, 1.16, BLUE_TINT, rounded=True, adj=0.07)
band(s, ML, 5.36, 0.05, 1.16, BLUE)
tf = textbox(s, ML + 0.30, 5.44, 6.0, 0.30)
para(tf, "权重计算", size=11, color=BLUE, bold=True, first=True)
tf = textbox(s, ML + 0.30, 5.74, 6.05, 0.70)
para(tf, mstr("α = softmax( GRN( 气象嵌入, c ) )", size=16),
     first=True, line=1.0)
tf = textbox(s, ML + 0.30, 6.12, 6.05, 0.30)
para(tf, "c = 条件向量（土壤 + 最近一期绿度）", size=10, color=GRAY,
     first=True)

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
para(tf, "该网格当天的表示 h", size=11, color=NAVY, bold=True, first=True,
     line=1.0)
tf = textbox(s, xc + 0.22, 5.33, 2 * half - 0.1, 0.24)
para(tf, "12 个变量按权重加权求和", size=9.5, color=GRAY, first=True, line=1.0)

# ═══════════════════════════════════════════════════════ 备用 A4 评价协议
s = new_appendix(prs, "A4 ｜ 评价协议", "四类检验及其对应问题")
rows = [
    ["设计", "训练 / 测试", "对应问题"],
    ["单折时间外推", "2017—2021 训练，2022 测试（已见县）", "能否迁移至新的年度"],
    ["生长季内截断", "同一检查点，将输入截断至各月末", "能否在收获前给出预测"],
    ["删除式输入消融", "删除支路后完整重新训练", "该类输入的作用大小"],
    ["县分组五折", "留出县 2017—2022 全部县年", "能否预测未参与训练的县"],
]
table(s, ML, 1.86, CW, rows, [2.55, 4.35, 4.85], head_h=0.42, row_h=0.88,
      size=11.5, head_size=10.5,
      align=[PP_ALIGN.LEFT] * 3, bold_col0=True)
note_box(s, ML, 5.96, CW, 0.66,
         "四个模型共用同一训练配方：AdamW、学习率 1e-5、权重衰减 0.05、10 轮预热 + 余弦退火、"
         "≤100 轮、以随机 10% 的训练县年作为早停验证集、种子 0。", size=11)

# ═══════════════════════════════════════════════════════ 备用 A5 散点图
s = new_appendix(prs, "A5 ｜ 散点图", "预测整体贴合 1:1 线，低产县的高估明显减弱")
picture(s, os.path.join(FIG, "fig5_1_scatter.png"), ML, 1.86, w=8.45)
caption(s, "图 5-1　2022 年 741 个县的观测与预测单产；(a) PAF-Net，(b) 三个已有方法中最优的 GNN-RNN。虚线为 1:1 线。",
        y=6.02, w=8.45)
xr = 9.45
for i, (h, b) in enumerate([
        ("更贴近 1:1 线", "RMSE 22.63 对 31.11，R² 0.704 对 0.440"),
        ("低产县不再被系统性高估", "GNN-RNN 将 120—150 bu/ac 的县预测在 125 附近"),
        ("该结果为已见县外推", "测试县在 2017—2021 年出现过，水平可由县际差异推断")]):
    y = 2.00 + i * 1.50
    band(s, xr, y, 3.10, 0.035, BLUE)
    tf = textbox(s, xr, y + 0.12, 3.10, 0.3)
    para(tf, h, size=12.5, color=NAVY, bold=True, first=True, line=1.05)
    tf = textbox(s, xr, y + 0.44, 3.10, 0.75)
    para(tf, b, size=10, color=GRAY, first=True, line=1.25)

NOTES = {
    1: "各位老师好。我的论文题目是《面向小样本县级面板的 PAF-Net 单产预测模型研究》。"
       "本研究的目标是利用气象、卫星与土壤数据，对美国 741 个县的玉米单产进行年度估计。"
       "主要困难并不在于模型规模，而在于标签数量有限、县际差异显著，并且需要在收获前尽早给出预测。",
    2: "汇报按四个部分展开：第一，研究背景；第二，现有方法的不足；第三，模型设计；"
       "第四，结果与结论。第三部分先介绍完整流程，再说明三项关键设计。",
    3: "首先看一个恒等式：区域总产等于收获面积与单产之积。面积可由遥感较稳定地识别；"
       "单产受气象、土壤与管理影响，是预测误差的主要来源。县级减产会沿饲料、淀粉、"
       "燃料乙醇与出口等环节传导至价格，因此农业保险、供需研判与期货套期保值均有实际需求。"
       "预测需在收获前给出，并支持生长季内按月更新。本研究估计的对象，是每个县每个年度的单产水平。",
    4: "数据覆盖 741 个县、连续六个年度，共 4446 个县年，全部具备 USDA 单产标签。"
       "每个县包含四类信息：逐日气象 12 个指标、共 168 天；卫星影像每月一期，计算为 10 个绿度指标；"
       "土壤属性 7 项，为县级静态变量；以及作为预测目标的县级单产。"
       "县内平均包含 19 个网格，数据层不对网格取平均，汇总方式由模型学习。",
    5: "三个已有方法各有侧重。GNN-RNN 先将县内网格平均为县级序列，再在县之间建立图结构；"
       "UNet-ConvLSTM 在网格上作卷积与月度记忆，最后对县内网格等权汇总；"
       "二者都在建模过程中或输出前压缩了县内差异。PhenoYieldNet 先用大规模预训练的遥感图像编码器"
       "逐网格编码影像，再以注意力聚合县内网格，最后读取月份序列；其不足在于图像编码器带来的参数代价："
       "参数量达 8336 万，并依赖大规模预训练，而本研究的实验协议中只有 2021 年具备监督标签。"
       "土壤方面，UNet 与 PhenoYieldNet 不使用土壤，GNN-RNN 仅将土壤与气象拼接，"
       "未用于调节气象权重。由此确定设计方向：县内差异不预先压缩，"
       "气象权重由土壤与绿度共同确定，网格编码保持轻量。",
    6: "这是 PAF-Net 的完整流程，共五个步骤。第一步，将县划分为网格；第二步，对每个网格的每一天，"
       "将 12 个气象指标合成为当天状态；第三步，在同一天内将县内各网格汇总为县级状态；"
       "第四步，沿 4 月至 9 月读取序列，并回溯生长季关键时段；第五步，输出县—年单产预测。"
       "需要强调：网格与逐日气象保留至最后一步，汇总方式由模型学习。",
    7: "这一页讲模型的核心。先把统计问题摆出来：单产是县内网格的加权汇总——一个县有多个网格，"
       "一个网格有 12 个气象指标。常见做法是先把网格平均、再用固定系数把气象变量加起来，"
       "这等于假设县内网格同质、变量权重不随地点和时间变化。这两个假设都偏强，三项设计分别放松它们。"
       "第一项是空间权重。我们没有先做平均，而是给每个网格算一个与县的相关性得分 s，"
       "再用 softmax 变成权重 a，最后加权汇总得到县级表示。等权平均只是 a 恒等于 1/G 的特例。"
       "统计上，这是把固定的平均算子换成由数据估计的加权算子。"
       "第二项是变量权重。每个气象指标先编码成 e；GRN 把当天 12 个指标映射成 12 个得分，"
       "softmax 得到权重 alpha，再加权成当日气象表示 h。alpha 逐网格、逐日变化，"
       "相当于一套自适应的变系数。"
       "第三项是条件权重。把县级土壤属性和最近一期绿度拼成条件向量 c，送进同一个 GRN，"
       "权重就变成 alpha = softmax(GRN(w,c))。统计上，这相当于让系数成为协变量的函数："
       "地力不同、生育阶段不同，同一个气象指标的权重不同。遥感在这里不是多加一路输入，"
       "而是作为决定权重的条件变量。"
       "三项合起来是三层权重：空间、变量、条件；人只规定 softmax 的结构，权重全部由数据估计。"
       "如果老师追问 GRN 内部：它先做线性映射和 ELU 激活，再把输出分成两半做门控，"
       "与输入残差相加后层归一化；答辩时只需说明它承担把气象和条件映射成得分这一个作用。",
    8: "评价分为四类检验，每类对应一个具体问题：时间外推考察模型迁移至新年度的能力；"
       "生长季截断考察收获前能否给出预测；输入消融考察各类输入是否具有实际贡献；"
       "空间外推考察对未参与训练的县是否仍然准确。文中 RMSE 指平均误差，"
       "单位为蒲式耳/英亩，数值越小越好；R² 表示县际差异被解释的比例。"
       "四个模型采用同一训练配方与同一目标口径，均直接预测单产水平，差异仅来自模型本身。",
    9: "首先看时间外推：以 2017—2021 年训练，2022 年测试。平均误差为 22.63，"
       "三个已有方法在 31 至 36 之间，相对降低 27% 至 37%。R² 为 0.704，即县际差异的约七成得到解释；"
       "相关系数为 0.840。需要说明的是，该结果来自单种子运行；主模型重复一次为 22.75，"
       "波动约 0.12，小于该幅度的差异不作解读。",
    10: "第二类检验是输入消融：删除某一路输入后，模型完整重新训练。生长度日的影响最大，"
        "删除后误差上升 6.86；遥感为 4.63；土壤为 3.72。29 个州中多数州的误差同向上升。"
        "值得指出的是，遥感支路仅含 5,632 个参数，删除后误差仍上升 4.63，"
        "说明其贡献来自信息本身，而非参数量。",
    11: "第三类检验是生长季截断：仅向模型提供截至某个月末的气象。7 月末以前，R² 为负，"
        "模型基本输出样本均值；6 月末至 8 月末，误差由 66.69 降至 25.54，"
        "相关系数由 0.138 升至 0.820，灌浆期信息集中进入。8 月末仅比全季高 2.91，即 12.9%。"
        "口径上需说明：训练使用完整生长季，截断仅发生在测试阶段。",
    12: "第四类检验是空间外推：留出县的全部县年均不参与训练与标准化。平均误差为 17.54，"
        "较 UNet-ConvLSTM 低 44%，较 PhenoYieldNet 低 36%。该数值低于时间外推的 22.63，"
        "原因是同一年度其余县仍参与训练，模型可利用当年的总体水平；两个数值分别回答不同问题，"
        "不宜直接比较大小。因此该结果是同一区域内的插值，跨区域外推尚未验证。",
    13: "主要结论可概括为四点：时间外推的平均误差为 22.63，较三个已有方法低 27% 至 37%；"
        "输入消融表明三类输入均具有实际贡献，删除任一路误差上升 3.7 至 6.9；"
        "生长季截断下，8 月末为 25.54，仅比全季高 12.9%；空间外推为 17.54，"
        "但属于同一区域内的插值。概括而言，PAF-Net 将县内差异保留在模型内部，"
        "由模型决定气象读取与县内汇总方式，最终输出县—年单产预测。",
    14: "本研究存在三点不足：其一，单种子、单次运行，模型间的微小差异不作为结论；"
        "其二，卫星仅使用 RGB 三个波段，绿度特征仍较粗；其三，仅提供点预测，未给出预测区间。"
        "后续工作对应三项：使用 2023 年及以后的数据开展前瞻检验；"
        "引入近红外波段与玉米地块掩膜；给出预测区间并进行州级校准。",
    15: "我的汇报到此结束，请各位老师批评指正。",
}

for i, sl in enumerate(prs.slides, 1):
    if i in NOTES:
        sl.notes_slide.notes_text_frame.text = NOTES[i]

prs.save(OUT)
print("saved:", OUT, "slides:", len(prs.slides._sldIdLst))
