import os
import json
import subprocess
import sys

import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from anaconda_auth.client import BaseClient


class RuntClient(BaseClient):
    def __init__(self):
        super().__init__()
        self.user_id = self.account["user"]["id"]
        api_key = self.auth._token_info.api_key

        domain = "app.runt.run"
        super().__init__(domain=domain, api_key=api_key)

    def all_tags(self) -> dict[str, Any]:
        res = self.get("api/trpc/tags")
        res.raise_for_status()
        return {tag["name"]: tag for tag in res.json()["result"]["data"]}

    def set_tag(self, notebook_id: str, tag: str):
        tag_id = self.all_tags()[tag]["id"]
        payload = {
            "0": {
                "nbId": notebook_id,
                "tagId": tag_id
            }
        }
        res = self.post("api/trpc/assignTagToNotebook", params={"batch": "1"}, json=payload)
        res.raise_for_status()

    def create_notebook(self, title: str):
        payload = {
            "0": {
                "title": title
            }
        }

        res = self.post('api/trpc/createNotebook', params={'batch': "1"}, json=payload)
        res.raise_for_status()
        return res.json()


AI_PROMPT = """\
You are a data scientist. I have a data modeling task.
You must give me the predicted results as a CSV file as detailed
in the following content.  Don't ask me any questions. I provide
you with three files.  One is training data, one is test data.
There is also a sample file for submission
"""

SPEC_HEADER = {
    "metadata": {
        "title": "DSBench AI Agent modeling",
        "description": "Performs data modeling using DSBench data sets",
        "runtime": "python3",
    }
}


def runt(notebook_id: str, spec_path: Path, mount_dir: Path, output_dir: Path) -> subprocess.CompletedProcess:
    cmd = [
        "deno",
        "run",
        "--env-file=.env",
        "--allow-all",
        "--unstable-broadcast-channel",
        "--no-check",
        "--config",
        "/Users/adefusco/Development/runtimed/runt-eval/deno.dev.json",
        "/Users/adefusco/Development/runtimed/runt-eval/main.ts",
        str(spec_path),
        "--notebook-id",
        notebook_id,
        "--mount",
        f"{mount_dir}:/data/modeling",
        "--mount-readonly",
        "--index-mounted-files",
        "--output-dir",
        str(output_dir),
        "--ai-max-iterations",
        "100",
        "--cell-execution-timeout",
        "2000",
        "--runtime-timeout",
        "34"
    ]

    env = os.environ.copy()
    env["RUNT_LOG_LEVEL"] = "ERROR"
    env["LIVESTORE_SYNC_URL"]= "wss://app.runt.run/livestore"
    proc = subprocess.run(cmd, stderr=subprocess.STDOUT, env=env)
    return proc


def make_spec(description_file: Path) -> dict[str, Any]:
    spec: dict[str, Any] = deepcopy(SPEC_HEADER)

    description = description_file.read_text()

    spec["cells"] = [
        {"id": "description", "celltype": "markdown", "source": description},
        {"id": "prompt", "celltype": "ai", "source": AI_PROMPT},
    ]

    return spec


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        input_name = sys.argv[1]
        print(f"Running only {input_name}")
    else:
        input_name = None

    if len(sys.argv) >= 3:
        input_notebook_id = sys.argv[2]
    else:
        input_notebook_id = None

    runt_client = RuntClient()

    data_file = Path("data.json")
    data = [json.loads(line) for line in data_file.read_text().splitlines()]
    for data_set in data:
        name = data_set["name"]
        if input_name is not None and name != input_name:
            continue

        task_file = Path("data") / "task" / f"{name}.txt"
        spec = make_spec(task_file)
        spec_file = Path("specs") / f"{name}.yaml"
        with spec_file.open("w") as f:
            yaml.dump(spec, f)

        data_dir = Path("data") / "data_resplit" / name
        print(data_dir)

        output_dir = Path("runt-output") / name
        shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        res = runt_client.post(
            "api/notebooks",
            json={"title": name, "tags": ["dsbench"]}
        )
        res.raise_for_status()
        result = res.json()
        notebook_id = result["id"]
        # if not input_notebook_id:
        #     result = runt_client.create_notebook(name)
        #     notebook_id = result[0]["result"]["data"]["id"]
        # else:
        #     notebook_id = input_notebook_id

        proc = runt(notebook_id, spec_file, data_dir, output_dir)
        if proc.returncode != 0:
            print("runt execution failed")
            runt_client.set_tag(notebook_id, "failed")
            sys.exit(1)

        output_files = list(output_dir.glob("*.csv"))
        assert len(output_files) == 1, f"Problem: too many output files\n{output_files}"

        eval_script = Path("evaluation") / f"{name}_eval.py"
        answer_file = Path("data") / "answers" / name / "test_answer.csv"
        eval_cmd = [
            "python",
            str(eval_script),
            "--name",
            name,
            "--path",
            "./runt-output/",
            "--answer_file",
            str(answer_file),
            "--predict_file",
            str(output_files[0])
        ]
        proc = subprocess.run(eval_cmd)
        if proc.returncode != 0:
            print("evaluation script failed")
            runt_client.set_tag(notebook_id, "failed")
            sys.exit(1)

        result = Path("runt-output") / name / "result.txt"
        assert result.exists(), f"prediction evaluation result file not found: {result}"
        print(f"Prediction accuracy against {name} reserved data: {result.read_text()}")
        prediction_score = float(result.read_text())

        baseline = Path("save_performance") / "baseline" / name / "result.txt"
        assert baseline.exists(), f"baseline file not found: {baseline}"
        ground_truth = Path("save_performance") / "GT" / name / "result.txt"
        assert ground_truth.exists(), f"ground truth file not found: {ground_truth}"

        print(f"Baseline: {baseline.read_text()}")
        print(f"Winning Kaggle Score: {ground_truth.read_text()}")

        baseline_score = float(baseline.read_text())
        kaggle_winner = float(ground_truth.read_text())
        score = max(0, (prediction_score - baseline_score)/(kaggle_winner - baseline_score))
        print(f"Relative Performance Gap (prediction - baseline) / (kaggle-winner - baseline): {score}")

        result_file = Path("runt-output") / f"{name}.json"
        with result_file.open("w") as f:
            json.dump({
                "name": name,
                "prediction_score": prediction_score,
                "baseline_score": baseline_score,
                "kaggle_winner": kaggle_winner,
                "score": score
            }, f)

        runt_client.set_tag(notebook_id, "passed")
