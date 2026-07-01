#!/usr/bin/env python3
import argparse
import h5py
import numpy as np
import csv
import glob
from pathlib import Path
from tqdm import tqdm
from datasets import DATASETS, get_fn, prepare, get_h5_item


def get_all_results(dirname):
    """Yield (path, attrs, knns) for every valid result .h5 file under dirname."""
    seen = set()
    mask = dirname + "/**/*.h5"
    print(f"Searching for results matching: {mask}")
    ret = []
    for fn in glob.iglob(mask, recursive=True):
        if fn in seen:
            continue
        seen.add(fn)
        try:
            with h5py.File(fn, "r") as f:
                if "knns" not in f:
                    print(f"Ignoring {fn}")
                    continue

            ret += [fn]
        except:
            print(f"Could not load {fn}")

    return ret


def load_results(fn):
    with h5py.File(fn, "r") as f:
        return dict(f.attrs), np.array(f["knns"])


def get_recall(I, gt, k):
    """Compute Recall@k averaged over all queries."""
    assert k <= I.shape[1], f"k={k} exceeds result columns {I.shape[1]}"
    if I.shape[0] != gt.shape[0]:
        return "TODO"
    hits = np.array([
        len(np.intersect1d(I[i, :k], gt[i, :k]))
        for i in range(len(I))
    ])
    return hits.sum() / (len(I) * k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        help="directory in which results are stored",
        default="results",
    )
    parser.add_argument(
        "--dataset",
        help="the dataset to evaluate (otherwise look into the .h5 attributes)",
        default=None,
    )
    parser.add_argument(
        "--task",
        help="the task to evaluate (otherwise look into the .h5 attributes)",
        default=None,
    )
    parser.add_argument("csvfile")
    args = parser.parse_args()

    gt_cache = {}  # (dataset, task) -> gt_I array
    columns = ["dataset", "task", "algo", "buildtime", "querytime", "params", "file", "software", "ram-process-max", "ram-system-max", "cpu-process-max", "cpu-system-max", "process-wallclock", "recall"]

    with open(args.csvfile, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        for fn in tqdm(list(get_all_results(args.results))):
            attrs, knns = load_results(fn)
            dataset = attrs["dataset"] if not args.dataset else args.dataset
            task = attrs["task"] if not args.task else args.task

            if dataset not in DATASETS or task not in DATASETS[dataset]:
                print(f"Skipping {fn}: unknown dataset={dataset!r} task={task!r}")
                continue

            software_details = Path(fn).parent.parent / "execution-details.json"

            if software_details.is_file():
                import json
                software_details = json.loads(software_details.read_text())["system"]
                to_delete = ["docker_software_id", "user_image_name", "tira_image_name", "cache_behaviour", "task_id", "paper_link", "input_docker_software", "link_code", "mount_hf_model", "workflow_configuration", "forward_environment_variable", "input_docker_software_id", "input_upload_id", "ir_re_ranker", "ir_re_ranking_input", "previous_stages", "tira_image_workdir"]
                for i in to_delete:
                    del software_details[i]
                software_details = json.dumps(software_details)
            else:
                software_details = None

            ir_metadata = Path(fn).parent / ".tracking-results.yml"
            if ir_metadata.is_file():
                import yaml
                ir_metadata = yaml.safe_load(ir_metadata.read_text())
                tmp = {}
                for i in ["cpu", "ram"]:
                    for j in ["system", "process"]:
                        tmp[f"{i}-{j}-max"] = ir_metadata["resources"][i][f"used {j}"]["max"]

                tmp["process-wallclock"] = ir_metadata["resources"]["runtime"]["wallclock"]
                ir_metadata = tmp
            else:
                ir_metadata = {}

            prepare(dataset, task)

            cache_key = (dataset, task)
            if cache_key not in gt_cache:
                gt_fn = get_fn(dataset, task)
                print(f"Loading ground truth from {gt_fn}")
                with h5py.File(gt_fn) as gf:
                    gt_I = np.array(get_h5_item(gf, DATASETS[dataset][task]["gt_I"]))
                gt_cache[cache_key] = gt_I

            gt_I = gt_cache[cache_key]
            k = DATASETS[dataset][task]["k"]
            recall = get_recall(knns, gt_I, k)
            row = dict(attrs)
            row["recall"] = recall
            row["file"] = fn.split("/sisap-2025/")[1]
            row["software"] = software_details
            if ir_metadata:
                for k, v in ir_metadata.items():
                    row[k] = v

            writer.writerow(row)
