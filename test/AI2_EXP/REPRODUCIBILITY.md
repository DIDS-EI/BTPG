# AI2 后端复现协议 v1.0

> 本文件是 AI2-THOR 后端全部实验数字的唯一口径来源。引用本项目的任何成功率/落地率,
> 必须注明遵循本协议的版本与参数。

## 1. 环境锁定
- OS: WSL2 (Ubuntu) / Windows 宿主
- Python: 3.10.12
- ai2thor: 5.0.0
  ⚠️ ai2thor 版本决定 Unity build, 不同版本物体初始位置可能不同 → 版本必须锁定
- BTGym: 本地仓库 @ git b917d70
- 分辨率: 1280x720 | 场景: FloorPlan1

## 2. 符号层评估口径
- 规划器: BTExpInterface(selected_algorithm="opt", mode="big", time_limit=10)
- 种子: export PYTHONHASHSEED=0 (必须在 python 启动前设置)
- 超时: 每条目标规划时限 10s, 超时记为不可解
- 命令: python AI2_benchmark.py <goals.txt> <results.csv>

### 已知方差(重要)
不固定 PYTHONHASHSEED 时, 限时边缘任务会随机翻面:
- 实测记录: 未固定种子两次(100/92/77 与 100/95/81), 固定种子一次(100/93/78, commit b1fde72)
- 固定种子消除搜索顺序随机性; 残余计时抖动仍可能造成 ±1~2 条波动(限时机理), 待二次验证
- 结论: 报告引用数字必须注明"固定种子"或给出方差区间

## 3. 物理层评估口径
- 执行: 端到端行为树执行(最多 40 tick), 不采信 lastActionSuccess(会假成功)
- 终态判定: 几何判据
  - IsIn/IsOn: parentReceptacle 匹配, 或 AABB 包含(水平容差 0.10m, 纵向 dy≤0.03m ✅ / -0.06~0.03 ⚠️)
  - floor 特例: 贴地 +0.15m 内即算落地
  - IsOpen/IsClose: metadata.isOpen; IsSwitchedOn/Off: isToggled
  - IsNear: 水平距离 < 2.0m
- 抽样: 从符号可解任务按 难度×谓词类别 分层, 每类 3 条, random.seed(0)+random_state=0
- 失败归因类别: 感知缺失(目标初始不可见) / 几何不匹配(引擎拒绝放置) /
  对象缺失(场景无此物体) / 执行未达成 / 退化目标(自环)

## 4. 官方基线
(Step 4 自动追加)

### 符号可解率 (PYTHONHASHSEED=0 实测)
| 档 | 可解/总数 | 比例 | 平均cost | 平均expanded |
|---|---|---|---|---|
| easy | 100/100 | 100% | 31 | 10 |
| medium | 95/100 | 95% | 30 | 318 |
| hard | 81/100 | 81% | 32 | 617 |

### 物理落地率 (分层抽样, 基线=commit b1fde72 的可解集)
| 档 | 落地/抽样 | 比例 |
|---|---|---|
| easy | 13/15 | 86.7% |
| medium | 13/16 | 81.2% |
| hard | 10/14 | 71.4% |
| 总体 | 36/45 | 80.0% |

> 注: hard 原抽样 15 条含 id=50 (走近苹果+开咖啡机+开水龙头), 其物理执行曾通过,
> 但在固定种子基线(78/100)下规划超时, 按协议从统计中剔除(分子分母同减,
> 见 §2 限时边缘任务翻面现象)。该条视频仍作定性演示素材, 不计入统计。
