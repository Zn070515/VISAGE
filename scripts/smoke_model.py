# -*- coding: utf-8 -*-
"""P2 smoke: 1 batch forward/backward finite-loss check + stride/output shape check for YOLO11n at 160x160.
Does NOT produce scientific conclusions; uses only train split rows."""
import argparse, os, sys, json, types, time
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))
from visage import sampling as S
from visage import data as D
from train_pilot import build_model, set_seed
from visage import evaluator as EV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="rgb_full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="work/smoke")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)
    rows = D.load_split_manifest(os.path.join(ROOT_DIR, "deliverables", "data_manifest.csv"),
                                 os.path.join(ROOT_DIR, "deliverables", "split_candidate.csv"), split_value="train")[:args.batch]
    ds_root = os.environ.get("VISAGE_DATA_ROOT", os.path.join(ROOT_DIR, "data", "AntMoving_Dataset_Clean"))
    ds = D.VisageDataset(rows, ds_root, args.condition, train=False)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=D.collate_train)
    batch = next(iter(loader))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(5).to(device)
    model.train()
    imgs = batch["img"].to(device)
    # compute feature map shapes via forward hooks on Detect head input layers? simpler: print preds shape
    target = {"img": imgs, "cls": batch["cls"].to(device), "bboxes": batch["bboxes"].to(device), "batch_idx": batch["batch_idx"].to(device)}
    t0 = time.time()
    preds = model(target["img"])
    loss, items = model.loss(target, preds)
    loss = loss.sum()
    loss.backward()
    gn = sum(float(p.grad.norm()) ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    out = {"condition": args.condition, "device": str(device), "input_shape": list(imgs.shape),
           "input_min": float(imgs.min()), "input_max": float(imgs.max()),
           "loss": float(loss.detach().cpu()), "loss_finite": bool(np.isfinite(float(loss.detach().cpu()))),
           "grad_norm": gn, "grad_finite": bool(np.isfinite(gn)),
           "model_stride": [float(x) for x in torch.as_tensor(model.stride).flatten().cpu().numpy()],
           "params": int(sum(p.numel() for p in model.parameters())),
           "outputs_type": type(preds).__name__,
           "outputs_shapes": [list(x.shape) for x in preds if isinstance(x, torch.Tensor)] if isinstance(preds, (list, tuple)) else ([list(preds.shape)] if isinstance(preds, torch.Tensor) else None),
           "sec": round(time.time() - t0, 3)}
    # verify 160/stride integer grids: 20,10,5
    out["grid_160_divisible_by_stride"] = {int(s): 160.0 / int(s) for s in out["model_stride"]}
    # also check model.eval() inference shapes
    model.eval()
    with torch.no_grad():
        ev = model(imgs[:2])
    t = ev[0] if isinstance(ev, (list, tuple)) else ev
    out["eval_output_type"] = type(ev).__name__
    out["eval_output0_shape"] = list(t.shape) if isinstance(t, torch.Tensor) else str(type(t))
    with open(os.path.join(args.out, f"smoke_{args.condition}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
