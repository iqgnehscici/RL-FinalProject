"""Compile the report from the saved aggregate results."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "results"
END = r"\\"


def read(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def generate(build, examples):
    section = [r"\section{MRI 实验}"]
    training, gate, retry, final = (
        read(name) for name in ("training_summary.json", "gate.json", "gate_retry.json", "final_summary.json")
    )
    if training:
        section += [r"\subsection{小模型验证}", r"\begin{center}\begin{tabular}{lrr}",
                    r"\toprule 模型 & 最佳步数 & PSNR (dB) \\", r"\midrule"]
        section.extend(f"{model} & {row['step']:,} & {row['psnr']:.2f} {END}"
                       for model, row in training.items())
        section += [r"\bottomrule\end{tabular}\end{center}"]
    if gate:
        section += [r"\subsection{逐块选择检查点}"]
        captions = {
            "fixed_vs_single": "最佳固定顺序相对最佳单网", "adaptive_vs_fixed": "监督选择器相对最佳固定顺序",
            "oracle_all_vs_last": "四步 oracle 相对只选末步的 oracle",
        }
        for key, label in captions.items():
            row = gate[key]
            lo, hi = row["relative_reduction_ci95"]
            section.append(f"{label}的 MSE 降幅为 {100 * row['relative_reduction']:.2f}\\%，"
                           f"95\\% 区间为 [{100 * lo:.2f}, {100 * hi:.2f}]\\%。")
        if retry:
            label = "继续四步方案" if retry["decision"] == "main" else "改用一步小网并学习何时停止"
            section.append(f"提高 C 的梯度损失后，检查点复测决定{label}。")
        if (RESULTS / "error_correlations.png").exists():
            section += [r"\begin{center}\includegraphics[width=.96\linewidth]{error_correlations.png}\end{center}"]
            section += [
                "逐步检查显示难度相关为 0.982 至 0.999，方向相关为 0.832 至 0.941。"
                r"同一次预测中，每对网络按真值在块上选较优者，能减少约 0.73\% 至 1.43\% 的误差。"
                "按内积恒等式计算，平均两个预测在 24 个配对与去噪步组合中的 22 个胜过较强单网。",
            ]
    offline = RESULTS / "offline_validation.csv"
    if offline.exists():
        with offline.open(encoding="utf-8", newline="") as stream:
            cached = list(csv.DictReader(stream))
        selected = [row for row in cached if float(row["price"]) == 0.25]
        section += [r"\subsection{单选策略}", r"\begin{center}\begin{tabular}{lrr}",
                    r"\toprule 方法 & MSE $\times 10^4$ & 平均成本 \\", r"\midrule"]
        methods = {"fixed": "最佳固定顺序", "supervised": "监督选择器",
                   "linucb": "LinUCB", "tabular": "表格 Q", "dqn": "Double DQN"}
        for name, label in methods.items():
            group = [row for row in selected if row["method"] == name]
            mse = mean(float(row["mse"]) for row in group)
            cost = mean(float(row["cost"]) for row in group)
            section.append(f"{label} & {mse * 1e4:.4f} & {cost:.3f} {END}")
        section += [
            r"\bottomrule\end{tabular}\end{center}",
            "表内通信单价为 0.25，平均预算上限为 5。六档通信价、五个种子下，"
            "DQN 的验证 MSE 在全部 30 次中显著高于对应的固定顺序，在 27 次中显著高于 LinUCB。"
            "当通信价为 1 或 2 时，DQN 分别有 1/5 与 3/5 个种子满足预算。",
        ]
    large = read("large_validation.json")
    if large:
        section += [r"\subsection{大模型评估}", r"\begin{center}\begin{tabular}{lrrrr}",
                    r"\toprule 模式 & 步数 & PSNR (dB) & GMAC/图 & 延迟 (ms) \\", r"\midrule"]
        for row in large:
            label = "切块" if row["mode"] == "patch" else "整图"
            section.append(f"{label} & {row['steps']} & {row['psnr']:.2f} & "
                           f"{row['macs'] / 1e9:.2f} & {row['latency_ms_median']:.2f} {END}")
        section += [r"\bottomrule\end{tabular}\end{center}"]
    if (RESULTS / "quality_cost.png").exists():
        section += [
            r"\subsection{预算与质量}",
            r"\begin{center}\includegraphics[width=.85\linewidth]{quality_cost.png}\end{center}",
            r"\begin{center}\includegraphics[width=.80\linewidth]{selection_distribution.png}\end{center}",
        ]
    if final:
        metrics = final["metrics"]
        adaptive = "adaptive" if "adaptive" in metrics else "adaptive_fusion"
        display = (
            ("lq", "LQ"), ("regression", "一步回归"), ("fixed", "固定策略"), ("dqn", "单选 DQN"),
            ("fixed_fusion", "固定融合"), (adaptive, "自适应策略"), ("large", "大网络"),
        )
        section += [
            r"\clearpage\subsection{冻结测试}", f"共 {final['participants']} 名受试者。",
            r"\begin{center}\begin{tabular}{lrrrr}",
            r"\toprule 方法 & PSNR (dB) & SSIM & 成本/图 & 延迟 (ms) \\", r"\midrule",
        ]
        for method, label in display:
            if method in metrics:
                row = metrics[method]
                latency = "--" if method == "lq" else f"{row['latency_ms_median']:.2f}"
                section.append(f"{label} & {row['psnr']:.2f} & {row['ssim']:.4f} & {row['cost']:.1f} & "
                               f"{latency} {END}")
        section += [r"\bottomrule\end{tabular}\end{center}"]
        section += [
            r"\begin{center}\begin{tabular}{lrrrr}",
            r"\toprule 方法 & 前景 PSNR & 高频 MSE $\times 10^4$ & GMAC/图 & 图/秒 \\", r"\midrule",
        ]
        for method, label in display:
            if method in metrics:
                row = metrics[method]
                rate = "--" if method == "lq" else f"{row['throughput_slices_per_s']:.2f}"
                section.append(
                    f"{label} & {row['foreground_psnr']:.2f} & {row['high_frequency_mse'] * 1e4:.4f} & "
                    f"{row['macs'] / 1e9:.2f} & {rate} {END}"
                )
        section += [r"\bottomrule\end{tabular}\end{center}"]
        section.append(
            "吞吐在同一张 Tesla V100S-PCIE-32GB 上用 8 张切片的批量计时，单图延迟在验证切片上计时。"
            "通信次数用于模拟成本，物理网络耗时没有计入。"
        )
        for names, row in final["primary_comparisons"].items():
            label = names.replace("_", r"\_")
            if row["relative_reduction_ci95"] is None:
                section.append(f"{label} 的绝对 MSE 差为 {row['mse_reduction']:.3g}。")
            else:
                lo, hi = row["relative_reduction_ci95"]
                direction = "降低" if row["relative_reduction"] >= 0 else "升高"
                if direction == "升高":
                    lo, hi = -hi, -lo
                section.append(f"{label} 的 MSE {direction} {100 * abs(row['relative_reduction']):.2f}\\%，"
                               f"95\\% 区间为 [{100 * lo:.2f}, {100 * hi:.2f}]\\%。")
        if "adaptive_fusion" in metrics:
            fraction = 100 * metrics["adaptive_fusion"]["cost"] / metrics["large"]["cost"]
            section.append(f"自适应融合使用大网 {fraction:.1f}\\% 的计算与通信成本，"
                           "但图像误差更高，单 GPU 延迟也更高。一步小回归以一次调用获得比融合更低的 MSE。")
        shared = final["joint_failures"]
        if shared:
            section += [
                r"\subsection{共同错误与失效}",
                f"在 {shared['foreground_patches']:,} 个前景块中，小模型同时落在各自误差最高一成的比例为 "
                f"{100 * shared['all_small_top_decile']:.2f}\\%。",
            ]
            if shared["large_top_decile_given_joint"] is not None:
                section.append(
                    f"这些共同失败块中，大模型也落入其最高误差一成的比例为 "
                    f"{100 * shared['large_top_decile_given_joint']:.2f}\\%。"
                )
        if "adaptive_fusion_down_1" in metrics:
            section.append(
                f"随机禁用一或两个小网时，平均 PSNR 为 "
                f"{metrics['adaptive_fusion_down_1']['psnr']:.2f}、"
                f"{metrics['adaptive_fusion_down_2']['psnr']:.2f} dB。"
            )
            adaptive_row = metrics["adaptive_fusion"]
            seam_ratio = (adaptive_row["stitch_boundary_gradient_mse"]
                          / adaptive_row["adjacent_gradient_mse"])
            section.append(
                f"大网停用并回退到 LQ 时为 {metrics['large_down']['psnr']:.2f} dB。"
                f"自适应融合的边界与邻近区梯度误差之比为 {seam_ratio:.3f}，"
                "所选图像样例的目视检查未发现明显拼接线。"
            )
        if examples:
            section += [
                r"\subsection{重建图像}",
                r"\begin{center}\includegraphics[width=.86\linewidth]{build/reconstruction_examples.png}\end{center}",
                "各行依次为自适应方案相对 LQ 的最低、典型及最高 MSE 改善，按同一强度尺度显示。",
            ]
        abstract = (f"冻结测试纳入 {final['participants']} 人，自适应方案和大网的整图 PSNR 分别为 "
                    f"{metrics[adaptive]['psnr']:.2f} 与 {metrics['large']['psnr']:.2f} dB。")
        (build / "results.tex").write_text(abstract + "\n", encoding="utf-8")
    if len(section) > 1:
        (build / "mri_results.tex").write_text("\n".join(section) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    build = REPORT / "build"
    build.mkdir(exist_ok=True)
    if args.examples:
        shutil.copyfile(args.examples, build / "reconstruction_examples.png")
    generate(build, args.examples is not None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory", str(build)]
    # Relative default TeX search paths are retained by the trailing empty entry.
    env = dict(os.environ, TEXINPUTS=str(build) + os.pathsep)
    for _ in range(2):
        subprocess.run([*command, str(REPORT / "main.tex")], cwd=REPORT, env=env, check=True)
    if args.output.resolve() != (build / "main.pdf").resolve():
        shutil.copyfile(build / "main.pdf", args.output)


if __name__ == "__main__":
    main()
