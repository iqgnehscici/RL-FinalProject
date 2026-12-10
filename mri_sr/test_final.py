"""Run the frozen final MRI evaluation and resume only under the same protocol."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mri_sr.checkpoint_gate import compare
from mri_sr.evaluate_models import baseline, evaluate_image, participant_data
from mri_sr.fallback import INPUTS as FALLBACK_INPUTS
from mri_sr.fallback import deploy
from mri_sr.freeze import digest, load
from mri_sr.fusion import INPUTS as FUSION_INPUTS
from mri_sr.fusion import deployed_policy
from mri_sr.inference import FUSION_ACTIONS, SINGLES, dqn_policy, fixed_policy, patch_batch
from mri_sr.inference import reconstruct, run_pool
from mri_sr.model_cost import measure
from mri_sr.patches import PATCH_SIZE, STARTS, extract_patches
from mri_sr.policies import q_network
from mri_sr.train import restore_model


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def initialize_run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(args.frozen)
    protocol = load(args.frozen, args.root)
    identity = {
        "protocol_sha256": fingerprint,
        "dataset_manifest_sha256": digest(args.data / "sources.sha256"),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "batch_size": args.batch_size,
    }
    run_record = args.output / "run.json"
    if run_record.exists():
        if json.loads(run_record.read_text(encoding="utf-8")) != identity:
            raise ValueError("The protocol, data manifest, GPU type or batch size changed since the first test run.")
    else:
        with run_record.open("x", encoding="utf-8") as stream:
            json.dump(identity, stream, indent=2)
    return protocol


def create_predictors(protocol, root, device):
    models = {name: restore_model(root / path, "cpu") for name, path in protocol["models"].items()}
    work_per_call = {
        name: {mode: measure(model, size) for mode, size in (("patch", 64), ("whole", 240))}
        for name, (model, _, _) in models.items()
    }
    for model, _, _ in models.values():
        model.to(device, memory_format=torch.channels_last)
    letters = "ABCD"
    pool = [models[name][0] for name in letters]
    schedule = models["D"][1]
    price = protocol["price"]
    seed = protocol["seed"]
    mac_vector = np.array([work_per_call[name]["patch"] for name in letters])
    predictors = {}
    for name, description in protocol["methods"].items():
        method = description["type"]
        if method == "lq":
            predictors[name] = lambda lq, *_: (lq, np.zeros((len(lq), 3)), None)
            continue
        if method == "single":
            item = description["model"]
            model, timing, variant = models[item]
            steps, mode = description["steps"], description["mode"]

            def single(lq, subject, indices, model=model, timing=timing,
                       variant=variant, steps=steps, mode=mode, item=item):
                output, calls = baseline(model, timing, variant, lq, subject, indices, steps, mode, device)
                costs = np.column_stack((calls, np.zeros(len(lq)), calls * work_per_call[item][mode]))
                return output, costs, None

            predictors[name] = single
            continue

        policy_path = protocol["policies"].get(description.get("policy"))
        saved = torch.load(root / policy_path, map_location=device, weights_only=True) if policy_path else None
        disabled = int(description.get("disabled", 0))
        if method in ("fallback", "fallback_fixed"):
            model = None
            if saved is not None:
                model = q_network(FALLBACK_INPUTS, 5).to(device).eval()
                model.load_state_dict(saved["state"])
            fn = partial(direct_patches, pool, model, description.get("mask", 0), mac_vector,
                         disabled, price, seed, device)
        else:
            actions = FUSION_ACTIONS if method in ("fusion", "fixed_fusion") else SINGLES
            if method in ("fixed", "fixed_fusion"):
                select = fixed_policy(tuple(description["order"]))
            else:
                size = FUSION_INPUTS if method == "fusion" else 15
                network = q_network(size, len(actions)).to(device).eval()
                network.load_state_dict(saved["state"])
                select = deployed_policy(network, price) if method == "fusion" else dqn_policy(saved, network)
            fn = partial(diffusion_patches, pool, schedule, actions, select, mac_vector, disabled,
                         price, seed, device)
        predictors[name] = fn
    return predictors


def failure_pattern(subject, seed, count):
    rng = np.random.default_rng([seed, subject, count])
    ids = rng.choice(4, count, replace=False)
    return tuple(index not in ids for index in range(4))


def diffusion_patches(models, schedule, actions, policy, macs, disabled, price, seed,
                      device, lq, subject, indices):
    source, keys, patches, selected = patch_batch(lq, subject, indices, device)
    if not len(source):
        return lq.copy(), np.zeros((len(lq), 3)), (patches, selected)
    enabled = failure_pattern(subject, seed, disabled)
    permitted = torch.tensor([all(enabled[i] for i in group) for group in actions], device=device)
    backup = int(np.argmax(enabled))

    def choose(*args):
        selected = policy(*args)
        return torch.where(permitted[selected], selected, backup)

    outputs, costs = [], []
    action_macs = np.array([macs[list(group)].sum() for group in actions])
    for start in range(0, len(keys), 96):
        end = start + 96
        out, calls, messages, history = run_pool(
            models, schedule, source[start:end], keys[start:end], choose, actions, price, seed
        )
        outputs.append(out)
        work = action_macs[history.cpu().numpy()].sum(axis=1)
        costs.append(np.column_stack((calls.cpu().numpy(), messages.cpu().numpy(), work)))
    return pack_output(lq, patches, selected, outputs, costs)


def direct_patches(models, model, mask, macs, disabled, price, seed, device, lq, subject, indices):
    source, keys, patches, selected = patch_batch(lq, subject, indices, device)
    if not len(source):
        return lq.copy(), np.zeros((len(lq), 3)), (patches, selected)
    available = failure_pattern(subject, seed, disabled)
    outputs, costs = [], []
    for start in range(0, len(keys), 96):
        out, count, messages, path = deploy(models, source[start:start + 96], model, price, mask, available)
        outputs.append(out)
        used = (path.cpu().numpy()[:, None] & (1 << np.arange(4))) > 0
        costs.append(np.column_stack((count.cpu().numpy(), messages.cpu().numpy(), used @ macs)))
    return pack_output(lq, patches, selected, outputs, costs)


def pack_output(lq, patches, selected, outputs, costs):
    whole = reconstruct(patches, selected, torch.cat(outputs))
    per_slice = np.zeros((len(lq), 3))
    np.add.at(per_slice, np.where(selected)[0], np.concatenate(costs))
    return whole, per_slice, (patches, selected)


def mean_records(records):
    return {key: float(np.mean([item[key] for item in records])) for key in records[0]}


def seam_energy(error):
    boundaries = sorted((set(STARTS[1:]) | {i + PATCH_SIZE for i in STARTS[:-1]}))
    inner = np.array(boundaries) - 1
    edge, adjacent = [], []
    for axis in (1, 2):
        gradient = np.square(np.diff(error, axis=axis))
        edge.append(gradient.take(inner, axis=axis).mean(axis=(1, 2)))
        adjacent.append((gradient.take(inner - 1, axis=axis).mean(axis=(1, 2))
                         + gradient.take(inner + 1, axis=axis).mean(axis=(1, 2))) / 2)
    return np.mean(edge, axis=0), np.mean(adjacent, axis=0)


def measure_subject(row, volume, predictors, args, protocol):
    subject, scale = row["subject"], row["k"]
    stats = {name: [] for name in predictors}
    shared, cases = [], []
    dot = np.zeros((4, 4), dtype=np.float64)
    price = protocol["price"]
    adaptive = "adaptive_fusion" if protocol["mode"] == "main" else "adaptive"
    capture = {"lq", adaptive, "large"}
    for start in range(0, volume.shape[1], args.batch_size):
        indices = np.arange(start, min(start + args.batch_size, volume.shape[1]))
        hq, lq = np.array(volume[:, indices])
        reference = extract_patches(hq)
        active = None
        patch_errors, error_vectors, rendered = {}, {}, {}
        for name, predict in predictors.items():
            if args.device == "cuda":
                torch.cuda.synchronize()
            before = perf_counter()
            image, cost, packed = predict(lq, subject, indices)
            if args.device == "cuda":
                torch.cuda.synchronize()
            seconds = perf_counter() - before
            description = protocol["methods"][name]
            estimates = image * scale
            edge, adjacent = seam_energy(estimates - hq)
            if name in capture:
                rendered[name] = estimates
            for i, (true, estimate, raw, (calls, messages, work)) in enumerate(zip(hq, estimates, lq, cost)):
                normalized_calls = work / protocol["small_mac"] if description["type"] == "single" else calls
                stats[name].append({
                    **evaluate_image(true, estimate, raw),
                    "calls": float(calls), "messages": float(messages),
                    "cost": float(normalized_calls + price * messages), "macs": float(work),
                    "batch_ms_per_image": float(1000 * seconds / len(hq)),
                    "stitch_boundary_gradient_mse": float(edge[i]),
                    "adjacent_gradient_mse": float(adjacent[i]),
                })
            if name in ("A", "B", "C", "D") and packed is not None:
                patches, active = packed
                error = patches[active] * scale - reference[active]
                patch_errors[name] = np.square(error).mean(axis=(1, 2))
                error_vectors[name] = error.reshape(-1)
            if name == "large":
                patch_errors[name] = np.square(extract_patches(image) * scale - reference).mean(axis=(2, 3))
        if active is not None and all(key in patch_errors for key in ("A", "B", "C", "D", "large")):
            small = [patch_errors[key] for key in ("A", "B", "C", "D")]
            shared.append(np.column_stack((*small, patch_errors["large"][active])))
            vector = np.stack([error_vectors[name] for name in "ABCD"]).astype(np.float64)
            dot += vector @ vector.T
        if capture.issubset(rendered):
            panels = np.stack((rendered["lq"], rendered[adaptive], rendered["large"], hq), axis=1)
            gain = np.square(panels[:, 0] - hq).mean(axis=(1, 2)) - np.square(panels[:, 1] - hq).mean(axis=(1, 2))
            cases.extend(zip(gain.tolist(), indices.tolist(), panels))
    if cases:
        cases.sort(key=lambda case: case[0])
        selected = [cases[0], cases[len(cases) // 2], cases[-1]]
        sample = args.output / f"samples-{subject:03d}.npz"
        temporary = sample.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, gains=[row[0] for row in selected],
                                indices=[row[1] for row in selected],
                                panels=np.stack([row[2] for row in selected]))
        temporary.replace(sample)
    common = np.concatenate(shared).tolist() if shared else []
    return {"subject": subject, "metrics": {name: mean_records(rows) for name, rows in stats.items()},
            "foreground_patch_errors": common, "direction_dot": dot.tolist()}


def latency(predictors, root, device):
    results = {name: [] for name in predictors}
    for row, volume in participant_data(root, "rl_validation"):
        subject = row["subject"]
        lq = np.array(volume[1, 48:49])
        for name, predict in predictors.items():
            if device.type == "cuda":
                torch.cuda.synchronize()
            before = perf_counter()
            predict(lq, subject, (48,))
            if device.type == "cuda":
                torch.cuda.synchronize()
            results[name].append(1000 * (perf_counter() - before))
    return {name: float(np.median(values)) for name, values in results.items()}


def summarize(records, protocol, output, latencies):
    metrics = {}
    for name in protocol["methods"]:
        metrics[name] = mean_records([row["metrics"][name] for row in records])
        seconds = metrics[name]["batch_ms_per_image"] / 1000
        metrics[name]["throughput_slices_per_s"] = 1 / seconds
        metrics[name]["latency_ms_median"] = latencies[name]
    subject = np.array([row["subject"] for row in records])
    comparisons = {}
    for lhs, rhs in protocol["primary_comparisons"]:
        left = np.array([row["metrics"][lhs]["mse"] for row in records])
        right = np.array([row["metrics"][rhs]["mse"] for row in records])
        comparisons[f"{lhs} vs {rhs}"] = compare(right, left, subject)
    collected = [entry["foreground_patch_errors"] for entry in records if entry["foreground_patch_errors"]]
    joint_failures = {}
    if collected:
        error = np.concatenate([np.array(chunk) for chunk in collected])
        top = error >= np.quantile(error, 0.90, axis=0)
        joint = top[:, :4].all(axis=1)
        dot = np.sum([row["direction_dot"] for row in records], axis=0)
        sizes = np.sqrt(dot.diagonal())
        direction = dot / np.maximum(sizes[:, None] * sizes[None, :], 1e-20)
        joint_failures = {
            "foreground_patches": len(error),
            "all_small_top_decile": float(joint.mean()),
            "large_top_decile_given_joint": float(top[joint, 4].mean()) if joint.any() else None,
            "difficulty_r": np.corrcoef(error[:, :4].T).tolist(),
            "direction_rho": direction.tolist(),
        }
    atomic_json(output / "summary.json", {
        "participants": len(records), "metrics": metrics, "primary_comparisons": comparisons,
        "joint_failures": joint_failures,
    })
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("method", *next(iter(metrics.values()))))
        writer.writeheader()
        writer.writerows({"method": method, **row} for method, row in metrics.items())


def render_cases(output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    examples = []
    for path in output.glob("samples-*.npz"):
        with np.load(path) as result:
            examples.extend(zip(result["gains"], result["panels"]))
    if not examples:
        return
    examples.sort(key=lambda row: row[0])
    indices = (0, len(examples) // 2, len(examples) - 1)
    fig, axes = plt.subplots(3, 4, figsize=(9, 7), layout="constrained")
    for row, label, selection in zip(axes, ("Lowest gain", "Typical gain", "Highest gain"), indices):
        for ax, image, method in zip(row, examples[selection][1], ("LQ", "Adaptive", "Large", "HQ")):
            ax.imshow(image.T, vmin=0, vmax=1, cmap="gray", origin="lower")
            ax.set_title(f"{label} · {method}", fontsize=9)
            ax.set_axis_off()
    fig.savefig(output / "reconstruction_examples.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    protocol = initialize_run(args)
    predictors = create_predictors(protocol, args.root, device)
    records = []
    for row, volume in participant_data(args.data, "test"):
        destination = args.output / f"subject-{row['subject']:03d}.json"
        if destination.exists():
            result = json.loads(destination.read_text(encoding="utf-8"))
        else:
            result = measure_subject(row, volume, predictors, args, protocol)
            atomic_json(destination, result)
        records.append(result)
        print(f"Final test saved {len(records)}/43 participants.", flush=True)
    timings = latency(predictors, args.data, device)
    summarize(records, protocol, args.output, timings)
    render_cases(args.output)


if __name__ == "__main__":
    main()
