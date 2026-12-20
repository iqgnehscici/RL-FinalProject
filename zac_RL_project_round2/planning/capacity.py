"""Profile only: synthetic inputs, no data or weights, no training."""
import json, os, socket
from pathlib import Path
import torch, yaml
from experiments.measure import calculate
from models import Denoiser
from schedules import price, COMM_U

torch.set_num_threads(1)
torch.manual_seed(2026)
r1 = Path(os.environ["R1"])
names = ["unet_s","nafnet_t","restormer_t","srresnet_t"]
def read(path):
    return json.loads((r1/"runs"/path).read_text())
old = [read(n+"/mac_profile.json") for n in names]
big = read("d_big/mac_profile.json")
unit = old[0]["macs"]
limit = 20*big["macs"]/unit
result = dict(node=socket.gethostname(), torch=torch.__version__, unit_macs=unit, limit_u=limit,
              big_archived=big, models={}, routes={}, fusion_u=COMM_U)
for name,base,width in zip(names,old,[22,34,27,22]):
    cfg = yaml.safe_load((r1/"configs"/(name+".yaml")).read_text())
    assert cfg["shape"] == [240,240,1]
    before = cfg["model"].copy()
    cfg["model"]["width"]=width
    if name=="unet_s":
        cfg["model"]["max_width"]=8*width
    now = calculate(Denoiser(cfg).eval(),cfg["shape"],"cpu",include_thop=True)
    now["cost_u"]=now["macs"]/unit
    assert base["parameters"] < now["parameters"] <= big["parameters"]
    result["models"][name]=dict(before=before,after=cfg["model"],archived=base,proposal=now)
    print(name,base["parameters"],now["parameters"],now["macs"],now["cost_u"],now["parameters"]/base["parameters"])
costs=[v["proposal"]["cost_u"] for v in result["models"].values()]
def cost(route,u):
    return sum(price(move["members"],u) for move in route)
for mode in ("q1","q2_avg","q2_split"):
    d=read("library_"+mode+"/library.json")
    routes=d["schedules"]
    assert all(len(seq)==20 for seq in routes)
    assert all(m.startswith(n+"_") for n,m in zip(names,d["members"]))
    old_values=[cost(seq,[v["macs"]/unit for v in old]) for seq in routes]
    assert max(abs(a-b) for a,b in zip(old_values,d["cost_u"]))<1.e-6
    values=[cost(seq,costs) for seq in routes]
    stats=dict(count=len(values),original_range_u=[min(old_values),max(old_values)],
               proposed_range_u=[min(values),max(values)],max_ratio=max(values)/limit,
               over_budget=sum(v>limit+1.e-8 for v in values))
    assert stats["over_budget"]==0
    print(mode,stats)
    result["routes"][mode]=stats
print("cap",limit,"sum",sum(v["proposal"]["parameters"] for v in result["models"].values()))
Path("planning/capacity.json").write_text(json.dumps(result,indent=2)+"\n")

