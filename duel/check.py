"""Test a running Couplet deployment with deterministic model and privacy checks."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import urllib.request
import urllib.error

PUBLIC=Path(__file__).parent/"public"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("url",nargs="?",default="http://127.0.0.1:8792")
parser.add_argument("--full",action="store_true")
args=parser.parse_args()
url=args.url.rstrip("/")


def request(path,body=None,expect=200,extra=None):
    raw=None if body is None else json.dumps(body).encode()
    headers={"Accept-Encoding":"identity"}
    if body is not None:headers["Content-Type"]="application/json"
    headers.update(extra or {})
    req=urllib.request.Request(url+path, data=raw,headers=headers)
    try:
        res=urllib.request.urlopen(req,timeout=30)
    except urllib.error.HTTPError as err:
        res=err
    data=res.read()
    assert res.status==expect,(path,res.status,data[:180])
    if expect==200:
        assert res.headers["X-Content-Type-Options"]=="nosniff"
        assert "object-src 'none'" in res.headers["Content-Security-Policy"]
    return data


assert json.loads(request("/healthz"))=={"online":True,"parameters":{"river":600000,"poet":598400}}
def check_file(name):
    got=request("/" if name=="index.html" else "/"+name)
    assert got==(PUBLIC/name).read_bytes(),name

with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(check_file,[p.name for p in PUBLIC.iterdir()]))
print("All public files and model health verified.")
for name in ["/river.pt","/poet.pt","/private/poet.pt","/astra/river.pt","/opus/poet.pt",
             "/astra/river.safetensors","/opus/poet.safetensors","/server.py","/.venv/","/eval/key.json"]:
    request(name,expect=404)
print("Private paths unavailable.")
scores=json.loads(request("/results.json"))
for m in ("river","poet"):
    assert len(scores["rounds"])==10
    assert sum(r[m]["score"] for r in scores["rounds"])/10==scores["scores"][m]
    assert [r[m]["side"] for r in scores["rounds"]].count("A")==5
def replay(r):
    response=json.loads(request("/api/compose",{"prompt":r["prompt"],"seed":r["seed"]}))
    assert response["replies"]=={m:r[m]["text"] for m in ("river","poet")}
    print("Round",r["round"],"matched")
for r in (scores["rounds"] if args.full else [scores["rounds"][0]]):
    replay(r)
custom="The road home in summer"
for m in ["river","poet"]:
    result=json.loads(request("/api/compose",{"prompt":custom,"seed":4771,"target":m,"lines":8,"warmth":1.1}))
    assert list(result["replies"])==[m]
    text=result["replies"][m]
    assert text.startswith(custom) and len(text)>len(custom) and len(list(filter(bool,text.splitlines())))<=8
print("New prompts and individual mode verified.")
if args.full:
    for body in [{"prompt":""},{"prompt":"a"*121},{"prompt":"hi","target":"none"},
                 {"prompt":"a","seed":-3},{"prompt":"Hi","lines":12},{"prompt":"Hi","warmth":-5},
                 {"prompt":"the","unexpected":"key"},{"prompt":"dog","warmth":10**500}]:
        request("/api/compose",body,400)
    request("/api/compose",{"prompt":"a"*3000},413)
    request("/api/compose",{"prompt":"Hi"},415,{"content-type":"text/plain"})
    request("/api/compose",{"prompt":"Hi"},403,{"Sec-Fetch-Site":"cross-site"})
    print("Input limits and cross-site checks passed.")
print("Passed",url)
