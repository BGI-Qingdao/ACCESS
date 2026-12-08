#!/usr/bin/env python3
"""Frozen-checkpoint attribution for the 128+128+30 pre-head fusion blocks."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_batch
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from data_loader_esmc import DistributedEvalSampler, make_esmc_dataset  # noqa: E402
from model_esmc import senior  # noqa: E402
from train_esmc_ddp import build_model, seed_everything  # noqa: E402

BLOCKS = ("gvp_mixed_128", "esmc_cls_128", "global_energy_30")
COALITIONS = {0:"none",1:"gvp_mixed",2:"esmc_cls",3:"gvp_mixed_esmc_cls",4:"global_energy",5:"gvp_mixed_global_energy",6:"esmc_cls_global_energy",7:"all"}


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True); p.add_argument("--root-dir",required=True); p.add_argument("--output-dir",required=True)
    p.add_argument("--split",default="test"); p.add_argument("--batch-size",type=int,default=32); p.add_argument("--num-workers",type=int,default=2)
    p.add_argument("--ig-steps",type=int,default=64); p.add_argument("--seed",type=int,default=42); p.add_argument("--max-samples",type=int,default=0)
    return p.parse_args()


def setup():
    world=int(os.environ.get("WORLD_SIZE","1")); rank=int(os.environ.get("RANK","0")); local=int(os.environ.get("LOCAL_RANK","0"))
    device=torch.device("cuda",local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type=="cuda": torch.cuda.set_device(local)
    if world>1: dist.init_process_group("nccl" if device.type=="cuda" else "gloo")
    return rank,world,device


def true_score(pred, labels, model):
    out=[]
    for row,text in zip(pred,labels):
        ids=[model.node_dict[x.strip()] for x in str(text).split(";") if x.strip() in model.node_dict]
        if not ids: raise KeyError(f"No checkpoint label matches {text}")
        out.append(torch.max(model.ec_embeddings[torch.tensor(ids,device=row.device)] @ row))
    return torch.stack(out)


def extract_blocks(model,data):
    node_s=data["protein"].node_s
    if model.use_structure and model.use_energy: masked=node_s
    elif model.use_structure: masked=torch.cat([node_s[:,:18],torch.zeros_like(node_s[:,18:])],-1)
    elif model.use_energy: masked=torch.cat([torch.zeros_like(node_s[:,:18]),node_s[:,18:]],-1)
    else: masked=torch.zeros_like(node_s)
    node_v=data["protein"].node_v
    nodes=(masked,node_v if model.use_structure else torch.zeros_like(node_v))
    store=data[("protein","p2p","protein")]
    edges=(store.edge_s if model.use_structure else torch.zeros_like(store.edge_s),store.edge_v if model.use_structure else torch.zeros_like(store.edge_v))
    batch=data["protein"].batch; edge_index=store.edge_index
    protein_out,cls,edge_aug=model.conv_protein(nodes,edge_index,edges,data.seq,batch,data.protein_name,data.embedding_shard,getattr(store,"pair_energy",None))
    protein_out=model.layernorm(protein_out)
    for layer in model.gat_layers:
        residual=protein_out; protein_out=layer(protein_out,edge_index,edge_aug)+residual; protein_out=model.SELU(model.layernorm(protein_out))
    protein_out=senior.global_max_pool(protein_out,batch)
    feature_count=30; feature_batch=torch.repeat_interleave(torch.unique(batch),repeats=feature_count)
    features=data.features if model.use_energy else torch.zeros_like(data.features)
    features,_=to_dense_batch(features,feature_batch); features=model.layernorm2(features)
    return protein_out.detach(),cls.detach(),features.detach()


def head(model,blocks,gates):
    batch=blocks[0].shape[0]; gates=torch.as_tensor(gates,device=blocks[0].device,dtype=blocks[0].dtype)
    if gates.ndim==1: gates=gates.reshape(1,3).expand(batch,-1)
    combined=torch.cat([block*gates[:,i:i+1] for i,block in enumerate(blocks)],dim=1)
    hidden=model.fc2(combined); pred=F.normalize(model.fc3(model.layernorm(hidden)),p=2,dim=1)
    return pred


def coalition_values(model,blocks,labels):
    vals=[]
    with torch.no_grad():
        for mask in range(8):
            gates=blocks[0].new_tensor([(mask>>i)&1 for i in range(3)])
            vals.append(true_score(head(model,blocks,gates),labels,model))
    return torch.stack(vals,1)


def shapley(values):
    ans=torch.zeros((values.shape[0],3),device=values.device,dtype=values.dtype)
    for player in range(3):
        bit=1<<player
        for coalition in range(8):
            if coalition&bit: continue
            k=coalition.bit_count(); weight=math.factorial(k)*math.factorial(2-k)/6
            ans[:,player]+=weight*(values[:,coalition|bit]-values[:,coalition])
    return ans


def integrated_gradients(model,blocks,labels,steps):
    grads=[]; batch=blocks[0].shape[0]; device=blocks[0].device
    for alpha in (torch.arange(steps,device=device)+0.5)/steps:
        gates=torch.full((batch,3),float(alpha.item()),device=device,requires_grad=True)
        score=true_score(head(model,blocks,gates),labels,model)
        grads.append(torch.nan_to_num(torch.autograd.grad(score.sum(),gates,only_inputs=True)[0].detach()))
    return torch.stack(grads).mean(0)


def bootstrap(x,seed,n=1000):
    rng=np.random.default_rng(seed); return [float(v) for v in np.quantile([rng.choice(x,len(x),replace=True).mean() for _ in range(n)],[.025,.975])]


def summarize(rows,args):
    result={"samples":len(rows),"checkpoint":str(Path(args.checkpoint).resolve()),"split":args.split,"blocks":list(BLOCKS),"target":"max cosine similarity to annotated leaf EC embedding","baseline":"all three fusion blocks zero","ig_steps":args.ig_steps,"coalition_mean_utility":{},"methods":{}}
    for name in COALITIONS.values(): result["coalition_mean_utility"][name]=float(np.mean([float(r["utility_"+name]) for r in rows]))
    delta=np.array([float(r["utility_all"])-float(r["utility_none"]) for r in rows])
    for method in ("shapley","ig"):
        arrays={b:np.array([float(r[f"{method}_{b}"]) for r in rows]) for b in BLOCKS}; denom=sum(np.mean(np.abs(x)) for x in arrays.values()); section={}
        for i,(b,x) in enumerate(arrays.items()):
            ma=float(np.mean(np.abs(x))); section[b]={"mean_signed":float(x.mean()),"mean_signed_95ci":bootstrap(x,args.seed+i),"mean_absolute":ma,"absolute_share":float(ma/denom),"positive_fraction":float(np.mean(x>0))}
        residual=np.array([sum(float(r[f"{method}_{b}"]) for b in BLOCKS) for r in rows])-delta
        section["completeness_mae"]=float(np.mean(np.abs(residual))); section["completeness_p95_abs"]=float(np.quantile(np.abs(residual),.95)); result["methods"][method]=section
    return result


def report(summary,path):
    lines=["# ACCESS v2.2 pre-head fusion-block attribution","",f"- Samples: {summary['samples']}","- Blocks: GVP mixed (128), ESMC CLS (128), global energy (30)",f"- Baseline: {summary['baseline']}","", "| Method | Block | Mean signed | 95% CI | Mean absolute | Absolute share | Positive |","|---|---|---:|---:|---:|---:|---:|"]
    for method,sec in summary["methods"].items():
        for b in BLOCKS:
            x=sec[b]; lo,hi=x["mean_signed_95ci"]; lines.append(f"| {method} | {b} | {x['mean_signed']:.6f} | [{lo:.6f}, {hi:.6f}] | {x['mean_absolute']:.6f} | {100*x['absolute_share']:.2f}% | {100*x['positive_fraction']:.2f}% |")
        lines.extend(["",f"{method} completeness MAE: {sec['completeness_mae']:.6g}; p95: {sec['completeness_p95_abs']:.6g}.",""])
    lines.extend(["## Interpretation","","The GVP block is already a mixed representation of structure, residue-level sequence, and pair energy. These values describe fusion-block reliance, not pure biological modality importance."])
    path.write_text("\n".join(lines)+"\n")


def main():
    args=parse_args(); rank,world,device=setup(); out=Path(args.output_dir).resolve()
    if rank==0: out.mkdir(parents=True,exist_ok=True)
    if world>1: dist.barrier()
    try:
        seed_everything(args.seed+rank); checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
        labels_file=out/"checkpoint_labels.csv"
        if rank==0: labels_file.write_text(checkpoint["ec_csv"])
        if world>1: dist.barrier()
        config=argparse.Namespace(**checkpoint["args"]); config.ec_file=str(labels_file); config.esmc_embedding_dir=str(Path(args.root_dir)/"esmc")
        model=build_model(config,device); model.load_state_dict(checkpoint["model_state_dict"],strict=True); model.eval()
        for p in model.parameters(): p.requires_grad_(False)
        root=Path(args.root_dir); dataset=make_esmc_dataset(str(root),args.split,str(root/"structure"),str(root/"pair_energy")); selected=list(range(len(dataset)))
        if 0<args.max_samples<len(dataset):
            selected=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(args.seed))[:args.max_samples].tolist(); dataset=torch.utils.data.Subset(dataset,selected)
        sampler=DistributedEvalSampler(dataset,world,rank); loader=DataLoader(dataset,batch_size=args.batch_size,sampler=sampler,num_workers=args.num_workers,pin_memory=device.type=="cuda",persistent_workers=args.num_workers>0)
        rows=[]
        for batch_no,data in enumerate(tqdm(loader,desc=f"Fusion blocks rank {rank}",disable=rank!=0)):
            data=data.to(device)
            with torch.no_grad(): blocks=extract_blocks(model,data); values=coalition_values(model,blocks,data.y); phi=shapley(values)
            ig=integrated_gradients(model,blocks,data.y,args.ig_steps)
            positions=list(range(rank+batch_no*args.batch_size*world,min(len(dataset),rank+(batch_no*args.batch_size+len(data.y))*world),world))
            for i,(position,name,label) in enumerate(zip(positions,data.protein_name,data.y)):
                row={"dataset_index":selected[position],"protein_name":str(name),"true_label":str(label)}
                for mask,n in COALITIONS.items(): row["utility_"+n]=float(values[i,mask])
                for j,b in enumerate(BLOCKS): row[f"shapley_{b}"]=float(phi[i,j]); row[f"ig_{b}"]=float(ig[i,j])
                row["shapley_completeness_error"]=float(phi[i].sum()-(values[i,7]-values[i,0])); row["ig_completeness_error"]=float(ig[i].sum()-(values[i,7]-values[i,0])); rows.append(row)
        shard=out/f"sample_block_attributions.rank{rank}.tsv"; fields=list(rows[0])
        with shard.open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=fields,delimiter="\t"); w.writeheader(); w.writerows(rows)
        if world>1: dist.barrier()
        if rank==0:
            combined=[]
            for r in range(world):
                with (out/f"sample_block_attributions.rank{r}.tsv").open(newline="") as f: combined.extend(csv.DictReader(f,delimiter="\t"))
            combined.sort(key=lambda x:int(x["dataset_index"])); final=out/"sample_block_attributions.tsv"
            with final.open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(combined[0]),delimiter="\t"); w.writeheader(); w.writerows(combined)
            result=summarize(combined,args); (out/"block_attribution_summary.json").write_text(json.dumps(result,indent=2)+"\n"); report(result,out/"block_attribution_report.md"); print(out/"block_attribution_report.md")
    finally:
        if world>1 and dist.is_initialized(): dist.destroy_process_group()


if __name__=="__main__": main()
