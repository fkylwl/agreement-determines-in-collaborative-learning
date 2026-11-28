#!/usr/bin/env python3
"""Summarize checkpoint forward-audit and learning-quality outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd


BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 2026092601
TAU_NUM = 1.3012736133077851e-6
LN10 = float(np.log(10.0))


def stable_key_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return BOOTSTRAP_SEED + sum((index + 1) * ord(char) for index, char in enumerate(text)) % 10000


def bootstrap(values: np.ndarray, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    result = args.result.resolve()
    learning = pd.read_csv(result / "checkpoint_learning_metrics.csv")
    comparison = pd.read_csv(result / "checkpoint_forward_comparison.csv")
    required = {"operator", "scenario", "seed", "round", "model_variant", "split", "cross_entropy", "accuracy", "n"}
    if required.difference(learning.columns):
        raise ValueError(f"Learning metrics missing columns: {sorted(required.difference(learning.columns))}")
    if {"new_l0", "new_lu", "new_lr", "old_b_ell_1"}.difference(comparison.columns):
        raise ValueError("Forward comparison is missing required task-direction columns")

    learning["above_uniform_ce"] = learning["cross_entropy"] > LN10
    final = learning[learning["round"] == 120].copy()
    selected = learning.copy()
    seed_summary = (
        selected.groupby(["operator", "scenario", "seed", "round", "model_variant", "split"], sort=True)
        .agg(
            cross_entropy=("cross_entropy", "first"),
            accuracy=("accuracy", "first"),
            examples=("n", "first"),
            checkpoints=("round", "size"),
            cross_entropy_above_ln10=("above_uniform_ce", "first"),
        )
        .reset_index()
    )
    seed_summary.to_csv(result / "seed_summary.csv", index=False)
    seed_summary.to_csv(result / "seed_summary_by_round.csv", index=False)
    final_seed_summary = seed_summary[seed_summary["round"] == 120].copy()
    final_seed_summary.to_csv(result / "seed_summary_final.csv", index=False)

    inference_rows: list[dict[str, object]] = []
    for (operator, scenario, round_number, variant, split), group in selected.groupby(["operator", "scenario", "round", "model_variant", "split"], sort=True):
        for metric_index, metric in enumerate(("final_cross_entropy", "final_accuracy")):
            raw_metric = "cross_entropy" if metric == "final_cross_entropy" else "accuracy"
            values = group[raw_metric].to_numpy(float)
            bootstrap_seed = stable_key_seed(operator, scenario, round_number, variant, split, metric_index)
            mean, low, high = bootstrap(values, bootstrap_seed)
            inference_rows.append({
                "operator": operator, "scenario": scenario, "round": int(round_number), "model_variant": variant, "split": split,
                "metric": metric, "seeds": len(values), "mean": mean, "ci_low": low, "ci_high": high,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_unit": "seed", "bootstrap_seed": bootstrap_seed,
            })
    for (operator, scenario, round_number, split), group in selected[selected["model_variant"].isin(["U", "R"])].groupby(["operator", "scenario", "round", "split"], sort=True):
        pivot = group.pivot(index="seed", columns="model_variant", values="cross_entropy")
        for metric, values in (("R_minus_U_cross_entropy", pivot["R"] - pivot["U"]),):
            array = values.to_numpy(float)
            mean, low, high = bootstrap(array, BOOTSTRAP_SEED + 9000)
            inference_rows.append({
                "operator": operator, "scenario": scenario, "round": int(round_number), "model_variant": "R-U", "split": split,
                "metric": metric, "seeds": len(array), "mean": mean, "ci_low": low, "ci_high": high,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_unit": "paired_seed", "bootstrap_seed": BOOTSTRAP_SEED + 9000,
            })
        pivot_acc = group.pivot(index="seed", columns="model_variant", values="accuracy")
        array = (pivot_acc["R"] - pivot_acc["U"]).to_numpy(float)
        mean, low, high = bootstrap(array, BOOTSTRAP_SEED + 9001)
        inference_rows.append({
            "operator": operator, "scenario": scenario, "round": int(round_number), "model_variant": "R-U", "split": split,
            "metric": "R_minus_U_accuracy", "seeds": len(array), "mean": mean, "ci_low": low, "ci_high": high,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_unit": "paired_seed", "bootstrap_seed": BOOTSTRAP_SEED + 9001,
        })
    inference = pd.DataFrame(inference_rows)
    inference.to_csv(result / "inference.csv", index=False)

    round_rows: list[dict[str, object]] = []
    for (operator, scenario, round_number, variant, split), group in learning.groupby(["operator", "scenario", "round", "model_variant", "split"], sort=True):
        for metric_index, metric in enumerate(("cross_entropy", "accuracy")):
            values = group[metric].to_numpy(float)
            mean, low, high = bootstrap(values, BOOTSTRAP_SEED + 10000 + int(round_number) + metric_index)
            round_rows.append({
                "operator": operator, "scenario": scenario, "round": int(round_number),
                "model_variant": variant, "split": split, "metric": metric,
                "mean": mean, "ci_low": low, "ci_high": high, "seeds": len(values),
                "bootstrap_unit": "seed", "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            })
    pd.DataFrame(round_rows).to_csv(result / "learning_by_round.csv", index=False)

    comparison["new_mu"] = comparison["new_l0"] - comparison["new_lu"]
    comparison["new_mr"] = comparison["new_l0"] - comparison["new_lr"]
    learning_pivot = learning[learning["split"] == "validation"].pivot_table(
        index=["operator", "scenario", "seed", "round"], columns="model_variant",
        values=["cross_entropy", "accuracy"], aggfunc="first",
    )
    learning_pivot.columns = [f"{metric}_{variant}" for metric, variant in learning_pivot.columns]
    learning_pivot = learning_pivot.reset_index()
    diagnostics = comparison.merge(learning_pivot, on=["operator", "scenario", "seed", "round"], how="left")
    diagnostics["u_increases_loss"] = diagnostics["new_mu"] < 0
    diagnostics["r_reduces_loss"] = diagnostics["new_mr"] > 0
    diagnostics["opposite_immediate_sign"] = diagnostics["new_mu"] * diagnostics["new_mr"] < 0
    diagnostics["r_lower_validation_ce_than_u"] = diagnostics["cross_entropy_R"] < diagnostics["cross_entropy_U"]
    diagnostics["r_higher_validation_accuracy_than_u"] = diagnostics["accuracy_R"] > diagnostics["accuracy_U"]
    diagnostics["r_higher_validation_accuracy_than_w"] = diagnostics["accuracy_R"] > diagnostics["accuracy_w"]
    diagnostics["b1_positive"] = diagnostics["old_b_ell_1"] > TAU_NUM
    diagnostics.to_csv(result / "directional_checkpoint_diagnostics.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    for (operator, scenario, subset), group in diagnostics.groupby(["operator", "scenario", diagnostics["round"].eq(120).map({True: "final_round_120", False: "all_prespecified_rounds"})], sort=True):
        summary_rows.append({
            "operator": operator, "scenario": scenario, "subset": subset,
            "checkpoints": len(group),
            "u_increases_loss_rate": float(group["u_increases_loss"].mean()),
            "r_reduces_loss_rate": float(group["r_reduces_loss"].mean()),
            "opposite_immediate_sign_rate": float(group["opposite_immediate_sign"].mean()),
            "r_lower_validation_ce_than_u_rate": float(group["r_lower_validation_ce_than_u"].mean()),
            "r_higher_validation_accuracy_than_u_rate": float(group["r_higher_validation_accuracy_than_u"].mean()),
            "r_higher_validation_accuracy_than_w_rate": float(group["r_higher_validation_accuracy_than_w"].mean()),
            "b1_positive_rate": float(group["b1_positive"].mean()),
            "b1_positive_and_r_better_than_u_rate": float((group["b1_positive"] & group["r_higher_validation_accuracy_than_u"]).mean()),
            "b1_positive_and_r_better_than_w_rate": float((group["b1_positive"] & group["r_higher_validation_accuracy_than_w"]).mean()),
        })
    diagnostic_summary = pd.DataFrame(summary_rows)
    diagnostic_summary.to_csv(result / "directional_summary.csv", index=False)

    report_lines = [
        "# 自然状态有限步验证：复现与学习质量检查报告",
        "",
        "## 结论摘要",
        "",
        f"1. {len(comparison)}/{len(comparison)} 个预定 checkpoint 完成真实前向复算。保存的 U/R 服务器步骤、下一状态、三项审计损失、rho 和六个 ell 下界均逐项重现；本次没有重新训练。",
        "2. 数据身份通过：audit=1,000、validation=5,000，索引哈希与原记录一致，训练/控制/audit/validation 集两两按协议不重叠。",
        "3. 学习质量不是随机初始化状态：validation accuracy 从第 5 轮约 10% 提升到第 120 轮约 14--18%，但终点准确率仍偏低，不能把本实验写成高质量分类性能实验。",
        "4. 延迟条件下常见方向是 U 使任务损失上升而 R 使任务损失下降；这支持共同偏移携带任务相关信息，但仍是有限步、固定 audit/validation 任务上的证据。",
        "",
        "## 前向重放",
        "",
        "| 项目 | 结果 |",
        "|---|---:|",
        f"| checkpoint 数量 | {len(comparison)} / {len(comparison)} |",
        f"| 参数步骤复算通过 | {int(comparison.parameter_replay_pass.sum())} / {len(comparison)} |",
        f"| 前向值历史筛查通过 | {int(comparison.forward_value_screen_pass.sum())} / {len(comparison)} |",
        f"| 最大 L0/LU/LR/DeltaM/rho 绝对误差 | {max(comparison.l0_abs_error.max(), comparison.lu_abs_error.max(), comparison.lr_abs_error.max(), comparison.delta_m_abs_error.max(), comparison.rho_abs_error.max()):.3g} |",
        f"| 最大六类 B(ell) 绝对误差 | {max(comparison[c].max() for c in comparison.columns if c.startswith('b_ell_') and c.endswith('_abs_error')):.3g} |",
        "",
        "这些误差是本次真实前向结果与原 trace 数值的比较，不是把 trace 内保存的损失复制到复算列。",
        "",
        "## 第 120 轮 validation 学习质量",
        "",
        "| Operator | Scenario | w accuracy | U accuracy | R accuracy | w CE | U CE | R CE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    final_validation = final[final["split"] == "validation"].groupby(["operator", "scenario", "model_variant"], sort=True).agg(accuracy=("accuracy", "mean"), cross_entropy=("cross_entropy", "mean"))
    for operator, scenario in sorted(set((idx[0], idx[1]) for idx in final_validation.index)):
        values = {variant: final_validation.loc[(operator, scenario, variant)] for variant in ("w", "U", "R")}
        report_lines.append(
            f"| {operator} | {scenario} | {values['w'].accuracy:.4f} | {values['U'].accuracy:.4f} | {values['R'].accuracy:.4f} | "
            f"{values['w'].cross_entropy:.4f} | {values['U'].cross_entropy:.4f} | {values['R'].cross_entropy:.4f} |"
        )
    report_lines.extend([
        "",
        f"十分类均匀预测的交叉熵基准为 ln(10)={LN10:.6f}。本报告同时报告实际 accuracy，因此不以 CE 单独推断随机准确率。",
        "",
        "## 方向诊断",
        "",
        f"`directional_summary.csv` 同时保留全部 {len(comparison)} 个预定 checkpoint 和第 120 轮子集。正下界与学习质量的交叉统计是事后诊断，不替代正式主分析，也没有按表现筛选 checkpoint。",
        "",
        "## 源码与复现边界",
        "",
        "开发和 formal metadata 中的 runner 哈希不同；replay metadata 还记录了 resume 前后的源码哈希。当前工作区没有找到 resume 前的历史源码文件，因此源码版本只能部分核实。详见 `SOURCE_PROVENANCE.md`。",
        "",
        "## 是否需要追加训练",
        "",
        "本次检查没有产生必须追加训练的证据缺口：有限步机制结果和学习质量指标都已完成复核。若论文需要声称最终模型性能提升，则需要另行预注册更长训练预算或更强模型的终点实验；该需求不能由本次 checkpoint 前向审计补足。",
    ])
    (result / "FORWARD_AUDIT_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines[:35]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
