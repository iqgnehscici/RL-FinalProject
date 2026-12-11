"""Compile the report from the saved aggregate results."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "results"
END = r"\\"


def read(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def generate(build):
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
    if (RESULTS / "quality_cost.png").exists():
        section += [
            r"\subsection{预算与质量}",
            r"\begin{center}\includegraphics[width=.85\linewidth]{quality_cost.png}\end{center}",
            r"\begin{center}\includegraphics[width=.80\linewidth]{selection_distribution.png}\end{center}",
        ]
    if final:
        metrics = final["metrics"]
        adaptive = "adaptive" if "adaptive" in metrics else "adaptive_fusion"
        section += [
            r"\subsection{冻结测试}", f"共 {final['participants']} 名受试者。",
            r"\begin{center}\begin{tabular}{lrrrr}",
            r"\toprule 方法 & PSNR (dB) & SSIM & 成本/图 & 延迟 (ms) \\", r"\midrule",
        ]
        for method, label in (("lq", "LQ"), ("fixed", "固定策略"), ("dqn", "单选 DQN"),
                              (adaptive, "自适应策略"), ("large", "大网络")):
            if method in metrics:
                row = metrics[method]
                section.append(f"{label} & {row['psnr']:.2f} & {row['ssim']:.4f} & {row['cost']:.1f} & "
                               f"{row['latency_ms_median']:.2f} {END}")
        section += [r"\bottomrule\end{tabular}\end{center}"]
        for names, row in final["primary_comparisons"].items():
            label = names.replace("_", r"\_")
            if row["relative_reduction_ci95"] is None:
                section.append(f"{label} 的绝对 MSE 差为 {row['mse_reduction']:.3g}。")
            else:
                lo, hi = row["relative_reduction_ci95"]
                section.append(f"{label} 的 MSE 降幅为 {100 * row['relative_reduction']:.2f}\\%，"
                               f"95\\% 区间为 [{100 * lo:.2f}, {100 * hi:.2f}]\\%。")
        abstract = (f"冻结测试纳入 {final['participants']} 人，自适应方案和大网的整图 PSNR 分别为 "
                    f"{metrics[adaptive]['psnr']:.2f} 与 {metrics['large']['psnr']:.2f} dB。")
        (build / "results.tex").write_text(abstract + "\n", encoding="utf-8")
    if len(section) > 1:
        (build / "mri_results.tex").write_text("\n".join(section) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build = REPORT / "build"
    build.mkdir(exist_ok=True)
    generate(build)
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
