# -*- coding: utf-8 -*-
"""Domain feature-activation and BatchNorm input-statistics diagnostic (val vs venue, rgb_full_s42, no retraining)."""
import os, sys, json, argparse, random
import numpy as np, torch
from torch.utils.data import DataLoader
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from visage import data as D
from train_pilot import build_model, CLASSES
ROOT_DATA = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT, "data", "AntMoving_Dataset_Clean"))


@torch.no_grad()
def collect(model, rows, name, device, batch_size=32, max_batches=4):
    ds = D.VisageDataset(rows, ROOT_DATA, "rgb_full", train=False, R=160)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=D.collate_eval)
    bn_names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]
    conv_names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)]
    bn_acc = {n: {"z_mean_abs": 0.0, "log_var_ratio": 0.0, "n": 0} for n in bn_names}
    feat_acc = {n: {"chan_mean": None, "spatial_std": 0.0, "n": 0} for n in conv_names}
    handles = []
    def make_bn_hook(nm):
        def hook(mod, inp, out):
            x = inp[0]
            if x.ndim == 4:
                bm = x.mean(dim=(0, 2, 3)); bv = x.var(dim=(0, 2, 3), unbiased=False)
                rm = mod.running_mean; rv = mod.running_var
                z = ((bm - rm).abs() / torch.sqrt(rv + mod.eps)).mean().item()
                lr = torch.log((bv + 1e-6) / (rv + 1e-6)).abs().mean().item()
                bn_acc[nm]["z_mean_abs"] += z; bn_acc[nm]["log_var_ratio"] += lr; bn_acc[nm]["n"] += 1
        return hook
    def make_conv_hook(nm):
        def hook(mod, inp, out):
            # sample output spatial stats; channel mean vector length C
            if out.ndim == 4:
                cm = out.mean(dim=(0, 2, 3)).detach().cpu()
                if feat_acc[nm]["chan_mean"] is None:
                    feat_acc[nm]["chan_mean"] = cm.numpy().astype(np.float64)
                else:
                    feat_acc[nm]["chan_mean"] += cm.numpy().astype(np.float64)
                ss = out.std(dim=(2, 3)).mean().item()
                feat_acc[nm]["spatial_std"] += ss; feat_acc[nm]["n"] += 1
        return hook
    for n in bn_names:
        handles.append(model.get_submodule(n).register_forward_hook(make_bn_hook(n)))
    for n in conv_names:
        handles.append(model.get_submodule(n).register_forward_hook(make_conv_hook(n)))
    model.eval()
    nb = 0
    for batch in loader:
        model(batch["img"].to(device))
        nb += 1
        if nb >= max_batches: break
    for h in handles: h.remove()
    out_bn = {n: {"z_mean_abs": v["z_mean_abs"] / max(v["n"], 1), "log_var_ratio": v["log_var_ratio"] / max(v["n"], 1)} for n, v in bn_acc.items()}
    out_feat = {n: {"chan_mean": (v["chan_mean"] / max(v["n"], 1)).tolist(), "spatial_std": v["spatial_std"] / max(v["n"], 1)} for n, v in feat_acc.items()}
    return {"n_images": nb * batch_size, "bn": out_bn, "conv": out_feat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_pilot/rgb_full_s42")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default="runs/p2_pilot/diagnostics/domain_feature_bn_val_vs_venue.json")
    args = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(5).to(device)
    ck = torch.load(os.path.join(ROOT, args.run, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    rng = random.Random(42)
    splits = {}
    for sp in ["val", "venue_exploratory"]:
        rows = D.load_split_manifest(os.path.join(ROOT, "deliverables/data_manifest.csv"), os.path.join(ROOT, "deliverables/split_candidate.csv"), split_value=sp)
        rng.shuffle(rows); splits[sp] = rows[:args.n]
    stats = {sp: collect(model, rows, sp, device, batch_size=32, max_batches=max(1, args.n // 32)) for sp, rows in splits.items()}
    # compare
    bn_cmp = []
    for n in stats["val"]["bn"]:
        a = stats["val"]["bn"][n]; b = stats["venue_exploratory"]["bn"][n]
        bn_cmp.append({"layer": n, "val_z_mean_abs": a["z_mean_abs"], "venue_z_mean_abs": b["z_mean_abs"],
                       "val_log_var_ratio": a["log_var_ratio"], "venue_log_var_ratio": b["log_var_ratio"]})
    bn_cmp.sort(key=lambda r: -(r["venue_z_mean_abs"] - r["val_z_mean_abs"]))
    conv_cmp = []
    for n in stats["val"]["conv"]:
        a = np.array(stats["val"]["conv"][n]["chan_mean"]); b = np.array(stats["venue_exploratory"]["conv"][n]["chan_mean"])
        if a.shape != b.shape: continue
        denom = np.sqrt((a ** 2 + b ** 2).mean() / 2) + 1e-6
        conv_cmp.append({"layer": n, "rel_l2_chan_mean_shift": float(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-9)),
                         "val_spatial_std": stats["val"]["conv"][n]["spatial_std"], "venue_spatial_std": stats["venue_exploratory"]["conv"][n]["spatial_std"]})
    conv_cmp.sort(key=lambda r: -r["rel_l2_chan_mean_shift"])
    out = {"run": args.run, "n_per_split": args.n, "bn_top_shift": bn_cmp[:20], "conv_top_shift": conv_cmp[:20],
           "summary": {"bn_layers": len(bn_cmp), "conv_layers": len(conv_cmp),
                       "median_venue_bn_z_mean_abs": float(np.median([r["venue_z_mean_abs"] for r in bn_cmp])),
                       "median_val_bn_z_mean_abs": float(np.median([r["val_z_mean_abs"] for r in bn_cmp]))}}
    outp = os.path.join(ROOT, args.out); os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(out, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(out["summary"], indent=2))
    print("top BN shifts:", [(r["layer"], round(r["venue_z_mean_abs"], 3), round(r["val_z_mean_abs"], 3)) for r in bn_cmp[:8]])
    print("top conv shifts:", [(r["layer"], round(r["rel_l2_chan_mean_shift"], 3)) for r in conv_cmp[:8]])


if __name__ == "__main__":
    main()
