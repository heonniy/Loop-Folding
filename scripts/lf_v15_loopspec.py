"""LoopSpec (official repository, pinned commit, own environment) and its own autoregressive baseline on the lf_v15 requests: same prompt ids, BF16, greedy, same token limit and stop ids, one request after the other.
Server metrics (decode seconds, acceptances) come from its own log lines. Nothing of its code is copied here.
python scripts/lf_v15_loopspec.py --model ouro14t --mode base|1|1:2 --task mathdev --role dev_a --tag dev"""
import argparse, json, os, re, signal, statistics as st, subprocess, time, urllib.request
from transformers import AutoTokenizer
from lf_v7_roll import MODELS, RAW
from lf_v15_gen import items
from loopfold.generate import stop_ids
ap = argparse.ArgumentParser()
for k, d in (("model", None), ("mode", "1"), ("task", None), ("role", "dev_a"), ("shard", "0/1"), ("tag", "dev"), ("home", os.environ.get("LF_LOOPSPEC") or os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../lf_loopspec/loopspec")))): ap.add_argument("--" + k, default=d)
for k, d in (("n", 0), ("cap", 8192), ("rep", 0), ("sample", 0)): ap.add_argument("--" + k, type=int, default=d)
a = ap.parse_args(); spec = MODELS[a.model]; path = spec.path(); tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True); ids = stop_ids(tok); port = 31000 + int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]) * 17
nm = "LS" + a.mode.replace(":", "_"); OUT = lambda t: f"{RAW}/lf_v15/gen/{a.tag}/{a.model}/{t}_{a.role}/{nm}"; sha = subprocess.run(["git", "-C", a.home, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); log = f"{RAW}/lf_v15/logs/ls_{a.model}_{nm}_{a.tag}_{port}.log"
cmd = [f"{a.home}/.venv/bin/python", "-m", "sglang_recurrent.server", "--model", path, "--host", "127.0.0.1", "--port", str(port)] + ([] if a.mode == "base" else ["--loopspec", "--first", a.mode.split(":")[0]] + (["--second", a.mode.split(":")[1]] if ":" in a.mode else []))
env = dict(os.environ, LD_LIBRARY_PATH="/opt/conda/lib:" + os.environ.get("LD_LIBRARY_PATH", ""), PATH=f"{a.home}/.venv/bin:" + (os.path.dirname(os.environ["CC"]) + ":" if os.environ.get("CC") else "") + os.environ["PATH"], CXX=os.environ.get("CC", "gcc")[:-3] + "g++", CUDA_HOME=os.environ.get("CUDA_HOME", "/opt/conda"), SGLANG_ENABLE_JIT_DEEPGEMM="0");          # no CUDA toolkit here; that package only serves FP8 kernels
env.pop("PYTHONPATH", None); t0 = time.time(); srv = subprocess.Popen(cmd, cwd=a.home, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)


def post(p, sp):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/generate", json.dumps(dict(input_ids=p, sampling_params=sp, stream=True)).encode(), {"Content-Type": "application/json"}); t = time.perf_counter(); first = None; last = None
    with urllib.request.urlopen(r, timeout=3600) as f:
        for ln in f:
            if ln.startswith(b"data:") and b"[DONE]" not in ln: first = first or time.perf_counter() - t; last = ln[5:]
    d = json.loads(last); return d, time.perf_counter() - t, first


try:
    while True:
        assert srv.poll() is None, open(log).read()[-1500:]; assert time.time() - t0 < 600, "server did not start"
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
        except OSError: time.sleep(2)
    print("server up", round(time.time() - t0), "s", nm, sha, flush=True); post(list(range(100, 200)), dict(temperature=0, max_new_tokens=64))
    for task in a.task.split(","):
        J = items(tok, spec.family, task, a.role, a.n, a.shard, a.sample); os.makedirs(OUT(task), exist_ok=True); R = []; t1 = time.perf_counter()
        for u, p in J:
            m0 = open(log).read().count("generation_metrics {"); d, sec, tt = post(p, dict(temperature=0, max_new_tokens=a.cap, stop_token_ids=[int(x) for x in ids], skip_special_tokens=False)); o = d["output_ids"]; m = re.findall(r"generation_metrics (\{.*?\})", open(log).read())
            R.append(dict(uid=u, tokens=o, reason="stop" if d["meta_info"]["finish_reason"]["type"] == "stop" else "len", n_prompt=len(p), sec=sec, ttft=tt, metrics=json.loads(m[-1]) if len(m) > m0 else None))
        k = sum(len(r["tokens"]) for r in R); w = time.perf_counter() - t1; json.dump(dict(vars(a), arm=nm, arm_id=sha[:12], loopspec_commit=sha, cmd=cmd[1:3] + cmd[5:], B=1, wall=w, rec=R, revision=spec.revision), open(f"{OUT(task)}/B1_n{a.sample or a.n}_s{a.shard.replace('/', 'of')}_r{a.rep}_{sha[:12]}.json", "w"))
        print(f"{a.model} {task} {nm} B1 n={len(R)} wall {w:.1f}s tokens {k} mean {k / len(R):.0f} trunc {sum(r['reason'] == 'len' for r in R)} ms/tok {w / k * 1e3:.3f} | {R[-1]['metrics']}", flush=True)
finally:
    if srv.poll() is None: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
print("ALLDONE")
