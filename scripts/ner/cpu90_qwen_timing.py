"""Warm per-document wall times for the local reference pipeline and two CPU NER paths."""
import argparse
from collections import Counter
import http.client
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter,sleep

import torch

import cpu90_fusion as fusion
from cpu90_external_overlap import rows, digest
from cpu90_sol_audit import PANEL, load, save
import reference_pipeline as ref


WEIGHT = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
DATA = PANEL.parent/"cpu90-22/rewrite.jsonl"


class LocalHTTP(http.client.HTTPConnection):
    def __init__(self,path):
        super().__init__("localhost",timeout=120)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(sock,path,payload=None):
    con = LocalHTTP(sock)
    try:
        if payload is None:
            con.request("GET",path)
        else:
            con.request("POST",path,json.dumps(payload).encode(),{"Content-Type":"application/json"})
        response = con.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"Local inference returned HTTP {response.status}")
        return json.loads(data)
    finally:
        con.close()


def quantiles(times):
    ordered = sorted(times)
    return dict(n=len(times),median_ms=statistics.median(times),
                p95_ms=ordered[(95*len(times)+99)//100-1],sum_s=sum(times)/1000)


def timed(fn,items):
    elapsed = []
    for text in items:
        start = perf_counter()
        fn(text)
        elapsed.append((perf_counter()-start)*1000)
    return elapsed


@torch.inference_mode()
def measure(folder,server,model,threads,size):
    source = list(rows(DATA))
    if digest(DATA) != load(DATA.parent/"rewrite-manifest.json")["sha256"]:
        raise ValueError("Dataset changed")
    if not 1 <= size < len(source)-10:
        raise ValueError(size)
    batch = [r["text"] for r in source[:size]]
    classes = ref.read_classes(ref.CLASSES_FILE)
    def count(t):
        p = ref.ReferencePipeline(classes,lambda _: '{"keep":[]}')
        p.predict(t)
        return p.stats["llm_calls"]
    calls = [count(t) for t in batch]
    if set(calls) != {0,1}:
        raise ValueError("Expected both skip and one-call documents")
    warm = next(r["text"] for r in source[size:] if count(r["text"]) == 1)
    report = dict(rows=size,first_n=True,batch_size=1,sha256=digest(DATA),
                  scripts={Path(p).name:digest(Path(p)) for p in (ref.__file__,fusion.__file__,__file__)},
                  cpu=next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                           if s.startswith("model name")),characters_median=statistics.median(list(map(len,batch))),
                  reference_calls=sum(calls),ner_threads=1,reference_threads=threads,paths={})
    def add(name,durations):
        report["paths"][name] = dict(all=quantiles(durations),
            with_reference_call=quantiles([t for t,c in zip(durations,calls) if c]),
            skipped_by_reference=quantiles([t for t,c in zip(durations,calls) if not c]))
        print(name,report["paths"][name],flush=True)

    report["micro"] = fusion.initialize()
    report["release"] = fusion.verify_release()
    def direct(t):
        return {(a,b,d["type"]) for a,b,d in fusion.MODEL.spans(t)}
    def combined(t):
        base = direct(t)
        extra = [set(fusion.micro.full.proposals(m,labels,t)) for m,labels in fusion.EXTRA]
        return fusion.combine(base,extra,1)
    for t in [r["text"] for r in source[-10:]]:
        direct(t)
        combined(t)
    for name,predict in (("11b",direct),("11b_plus_micro_union",combined)):
        add(name,timed(predict,batch))

    if digest(model) != WEIGHT:
        raise ValueError("Model hash mismatch")
    version = subprocess.run([server,"--version"],capture_output=True,check=True,text=True)
    sock = folder/"local.sock"
    cmd = [server,"--host",sock,"--no-webui","--model",model,"--device","none",
           "--gpu-layers","0","--threads",str(threads),"--threads-batch",str(threads),
           "--parallel","1","--ctx-size","2048","--cache-prompt"]
    report["llama_cpp"] = dict(version=(version.stdout+version.stderr).strip(),weight_sha256=WEIGHT,
        server_sha256=digest(server),context=2048,cache_prompt=True,max_tokens=96)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS=str(threads),OMP_THREAD_LIMIT=str(threads))
    started = perf_counter()
    with (folder/"server.log").open("w") as log:
        proc = subprocess.Popen(cmd,stdout=log,stderr=log,env=env)
        try:
            while True:
                if proc.poll() is not None or perf_counter()-started > 120:
                    raise RuntimeError((folder/"server.log").read_text()[-1500:])
                try:
                    if request(sock,"/health").get("status") == "ok":
                        break
                except (OSError,RuntimeError):
                    pass
                sleep(.1)
            report["llama_cpp"]["load_seconds"] = perf_counter()-started
            tokens = Counter()
            def verify(payload):
                answer = request(sock,"/v1/chat/completions",dict(model="local",messages=[
                    dict(role="system",content=ref.SYSTEM),dict(role="user",content=payload)],
                    max_tokens=96,temperature=0,seed=42,stream=False))
                tokens.update({k:v for k,v in answer["usage"].items() if type(v) is int})
                return answer["choices"][0]["message"]["content"]
            ref.ReferencePipeline(classes,verify).predict(warm)
            tokens.clear()
            pipeline = ref.ReferencePipeline(classes,verify)
            add("rule_hints_plus_qwen_3b_q4_k_m",timed(pipeline.predict,batch))
            if pipeline.stats["llm_calls"] != sum(calls):
                raise ValueError("Reference call count changed")
            report.update(usage=tokens,counters=pipeline.stats)
        finally:
            # Only the local, private process started above.
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=45)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("server",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--size",type=int,default=120)
    args = p.parse_args()
    with TemporaryDirectory() as work:
        result = measure(Path(work),args.server.resolve(),args.model.resolve(),args.threads,args.size)
    save(args.out,result)
