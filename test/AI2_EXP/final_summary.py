import pandas as pd
dfs = []
for lvl in ("easy", "medium", "hard"):
    d = pd.read_csv("ai2_%s_test_100_physical_sample.csv" % lvl)
    d["level"] = lvl
    dfs.append(d)
allx = pd.concat(dfs)
ct = pd.crosstab([allx["level"], allx["cat"]], allx["verdict"])
print("=== 难度 × 类别 × 判定 交叉表 ===")
print(ct.to_string())
print("\n=== 总体分布 ===")
vc = allx["verdict"].value_counts()
for k, v in vc.items():
    print("  %-40s %2d (%.1f%%)" % (k, v, v / len(allx) * 100))
ok  = allx["verdict"].str.startswith("✅").sum()
gap = allx["verdict"].str.startswith("❌ 感知").sum()
geo = allx["verdict"].str.startswith("❌ 几何").sum()
mis = allx["verdict"].str.startswith("❌ 对象").sum()
print("\n物理落地率: %.1f%% (%d/%d)" % (ok / len(allx) * 100, ok, len(allx)))
print("gap 结构: 感知缺失=%d, 几何/语义不匹配=%d, 对象缺失=%d" % (gap, geo, mis))
print("\n=== 符号层 × 物理层 对照 ===")
sym = {"easy": 100, "medium": 92, "hard": 77}
for lvl in ("easy", "medium", "hard"):
    sub = allx[allx["level"] == lvl]
    okl = sub["verdict"].str.startswith("✅").sum()
    print("  %-6s 符号可解率 %3d%% | 物理落地率 %.1f%% (%d/%d)" %
          (lvl, sym[lvl], okl / len(sub) * 100, okl, len(sub)))
allx.to_csv("physical_final_summary.csv", index=False)
print("\n已保存: physical_final_summary.csv")
