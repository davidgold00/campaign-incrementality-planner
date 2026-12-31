"""Evidence-bound review agent: offline decision first, optional local LLM selection."""
import argparse
import json
import math
from pathlib import Path
from urllib.request import Request, HTTPRedirectHandler, ProxyHandler, build_opener


class NoRedirect(HTTPRedirectHandler):
    """Local review data must not be forwarded to another endpoint."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


LOCAL_OPENER = build_opener(ProxyHandler({}), NoRedirect())

def audit(report, margin, cost, source="results/benchmark.json"):
    if not all(math.isfinite(v) for v in (margin,cost)) or not 0<=margin<=1 or cost<0:
        raise ValueError("Margin must be 0..1; contact cost must be nonnegative USD")
    baseline=report["selected_baseline"]
    challenger=report["selected_challenger"]
    delta=report["paired_challenger_minus_baseline"]["dr"]
    gate=delta["mean"]>=report["target"] and delta["bootstrap_ci95"][0]>0
    if gate!=report["gate_met"]:
        raise ValueError("Inconsistent advancement gate")
    selected=challenger if gate else baseline
    uplift=report["holdout"][selected]["incremental_dr_vs_none"]
    b=report["contact_budget"]
    if type(b) not in (int,float) or not math.isfinite(b) or not 0<b<=1:
        raise ValueError("Contact budget must be a finite fraction in (0, 1]")
    low,high=uplift["ci95"]
    if not all(math.isfinite(v) for v in (uplift["mean"],low,high)) or low>high:
        raise ValueError("Invalid incremental-spend estimate or interval")
    scenario={"assumed_margin_fraction":margin,"assumed_cost_per_contact":cost,
              "estimated_net_per_eligible":margin*uplift["mean"]-b*cost,
              "interval":[margin*low-b*cost,margin*high-b*cost],
              "break_even_cost_per_contact":margin*uplift["mean"]/b}
    disposition="pilot_candidate_not_launch" if scenario["interval"][0]>0 else "withhold_pending_evidence"
    evidence={
        "E1":{"source":source+"#paired_challenger_minus_baseline/dr","value":delta},
        "E2":{"source":source+"#holdout/"+selected+"/incremental_dr_vs_none","value":uplift},
        "E3":{"source":"deterministic scenario from E2 and user assumptions","value":scenario},
        "E4":{"source":source+"#segments_challenger",
              "value":report["segments_challenger"]},
        "E5":{"source":source+"#dataset","value":report["dataset"]}
    }
    return {"policy":selected,"challenger_gate_met":gate,"disposition":disposition,
            "scenario":scenario,"evidence":evidence,
            "limitations":["Historical randomized two-week spend, not observed profit or modern retailer impact.",
                           "Segment effects are descriptive and not multiplicity-adjusted.",
                           "No email sent. Agent reviewer-time improvement unmeasured."]}

def choose_evidence(call, packet):
    """Permit only a verified selection of evidence IDs; decisions remain deterministic."""
    prompt={"task":"Select 3 to 5 supporting evidence IDs for this review. Always include E1,E2,E3. Return only JSON with citations array, no narrative.",
            "evidence":packet["evidence"]}
    try:
        result=json.loads(call(prompt))
        if type(result) is not dict or set(result)!={"citations"}:
            raise ValueError("Unexpected response fields")
        ids=result["citations"]
        if not isinstance(ids,list) or not all(isinstance(x,str) for x in ids):
            raise ValueError("Invalid citations")
        if not 3<=len(ids)<=5 or len(set(ids))!=len(ids) or not {"E1","E2","E3"}<=set(ids) or not set(ids)<=set(packet["evidence"]):
            raise ValueError("Unsupported or incomplete citations")
    except (OSError, ValueError, KeyError, TypeError):
        return {"status":"agent_abstained","citations":[]}
    return {"status":"needs_human_review","citations":ids,
            "verified_evidence":{i:packet["evidence"][i] for i in ids}}

def ollama(model, prompt):
    payload={"model":model,"stream":False,"format":"json","options":{"temperature":0},
             "messages":[{"role":"user","content":json.dumps(prompt)}]}
    req=Request("http://127.0.0.1:11434/api/chat",data=json.dumps(payload).encode(),
                headers={"Content-Type":"application/json"})
    with LOCAL_OPENER.open(req,timeout=40) as r:
        return json.load(r)["message"]["content"]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--report",default="results/benchmark.json")
    parser.add_argument("--margin",type=float,required=True)
    parser.add_argument("--cost-per-contact",type=float,required=True)
    parser.add_argument("--model",help="Optional locally installed Ollama model")
    args=parser.parse_args()
    packet=audit(json.loads(Path(args.report).read_text()),args.margin,args.cost_per_contact,source=args.report)
    if args.model:
        packet["agent"]=choose_evidence(lambda p:ollama(args.model,p),packet)
    else: packet["agent"]={"status":"manual_review"}
    print(json.dumps(packet,indent=2))

if __name__=="__main__": main()
