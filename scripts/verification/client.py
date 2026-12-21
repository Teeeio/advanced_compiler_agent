"""Appended to runner.py by pilot.py when issuing a short-lived single-batch worker."""
import subprocess
from urllib.request import Request, urlopen


def work():
    def post(action, data=b"{}"):
        req = Request(endpoint.rstrip("/") + "/api/verification/" + action, data=data,
                      headers={"Authorization": "Bearer " + ticket, "Content-Type": "application/json"})
        with urlopen(req, timeout=15) as res:
            return json.load(res)

    if "--finish" not in sys.argv:
        info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
        print(info, flush=True)
        if not idle(info):
            raise RuntimeError("check NPU health and active processes before claiming")
        jobs = post("claim")["jobs"]
        if [{k: v for k, v in j.items() if k != "source"} for j in jobs] != manifest:
            raise ValueError("batch differs from trusted manifest")
        main(jobs)
    raw = Path("pilot-results.json").read_bytes()
    for r in json.loads(raw)["results"]:
        print(r["id"], r["cpu_check"], r["baseline_samples"], r["candidate_samples"], flush=True)
    print("ledger inbox", post("finish", raw), flush=True)
