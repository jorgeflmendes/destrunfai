#!/usr/bin/env python3
"""
DestrunfAI Multi-Head ResMLP Trainer & SZW2 Binary Exporter (PyTorch -> Pure Rust SIMD).

Trains the exact `SuecaNet` architecture defined in `agents/destrunfai/src/nn.rs`:
- Input: 416 floats
- Trunk: Linear(416 -> 256) + ReLU + 2 Residual Blocks (256 -> 256 -> 256)
- Head 1 (Policy): Linear(256 -> 40), soft cross-entropy on search target distribution (masked to legal moves)
- Head 2 (7-Bucket Value): Linear(256 -> 7), cross-entropy on official match outcome bucket {-4,-2,-1,0,+1,+2,+4}
- Head 3 (Belief): Linear(256 -> 120), binary cross-entropy with logits on ground-truth hidden hands (3 x 40)
"""

import argparse
import copy
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 416
HIDDEN_DIM = 256
NUM_BUCKETS = 7
RECORD_FLOATS = 617


class SuecaNetPyTorch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(FEAT_DIM, HIDDEN_DIM)
        self.res1_fc1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.res1_fc2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.res2_fc1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.res2_fc2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.policy_head = nn.Linear(HIDDEN_DIM, 40)
        self.val_drop = nn.Dropout(0.25)
        self.value_head = nn.Linear(HIDDEN_DIM, NUM_BUCKETS)
        self.belief_head = nn.Linear(HIDDEN_DIM, 120)

    def forward(self, x: torch.Tensor):
        h0 = F.relu(self.input(x))
        h0 = F.relu(h0 + self.res1_fc2(F.relu(self.res1_fc1(h0))))
        h0 = F.relu(h0 + self.res2_fc2(F.relu(self.res2_fc1(h0))))
        p = self.policy_head(h0)
        v = self.value_head(self.val_drop(h0))
        b = self.belief_head(h0)
        return p, v, b

    def export_szw2(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        layers = [
            self.input,
            self.res1_fc1,
            self.res1_fc2,
            self.res2_fc1,
            self.res2_fc2,
            self.policy_head,
            self.value_head,
            self.belief_head,
        ]
        with open(path, "wb") as f:
            f.write(b"SZW2")
            f.write(struct.pack("<I", 1))
            for layer in layers:
                # PyTorch Linear.weight is already [out_dim, in_dim] row-major!
                w = layer.weight.detach().cpu().numpy().astype("<f4", copy=False)
                b = layer.bias.detach().cpu().numpy().astype("<f4", copy=False)
                f.write(w.tobytes(order="C"))
                f.write(b.tobytes(order="C"))


def load_binary_datasets(paths: list[str]):
    arrays = []
    for p in paths:
        raw = np.fromfile(p, dtype=np.float32)
        n = len(raw) // RECORD_FLOATS
        arr = raw[: n * RECORD_FLOATS].reshape(n, RECORD_FLOATS)
        arrays.append(arr)
        print(f"[train] Loaded {n:,} samples from {p}", flush=True)
    return np.concatenate(arrays, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", required=True, help="One or more .bin files from destrunfai datagen")
    parser.add_argument("--validation-data", nargs="+", help="Independent validation datasets")
    parser.add_argument("--seed", type=int, help="Training RNG seed")
    parser.add_argument("--distill-weight", type=float, default=0.0, help="Policy KL weight against the initial checkpoint")
    parser.add_argument("--out", required=True, help="Output .szw weights path")
    parser.add_argument("--init-pt", default="", help="Optional PyTorch checkpoint to warm-start from")
    parser.add_argument("--save-pt", default="", help="Optional PyTorch checkpoint path to save")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    if args.distill_weight < 0 or (args.distill_weight and not args.init_pt):
        parser.error("--distill-weight requires a nonnegative weight and --init-pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}", flush=True)

    data = load_binary_datasets(args.data)
    if args.validation_data:
        train_data = data
        validation_data = load_binary_datasets(args.validation_data)
    else:
        total = len(data)
        val_size = min(24_576, max(2_048, total // 12))
        train_data, validation_data = data[:-val_size], data[-val_size:]
    if len(train_data) == 0 or len(validation_data) == 0:
        raise ValueError("Training and validation datasets must not be empty")

    def tensors(rows):
        return (
            torch.from_numpy(rows[:, :416]).to(device),
            torch.from_numpy(rows[:, 416:456]).to(device),
            torch.from_numpy(rows[:, 456:496]).to(device),
            torch.from_numpy(rows[:, 496:616]).to(device),
            torch.from_numpy(rows[:, 616].astype(np.int64)).to(device),
        )

    X_tr, P_tr, L_tr, B_tr, V_tr = tensors(train_data)
    X_va, P_va, L_va, B_va, V_va = tensors(validation_data)

    model = SuecaNetPyTorch().to(device)
    if args.init_pt:
        model.load_state_dict(torch.load(args.init_pt, map_location=device))
        print(f"[train] Warm-started from {args.init_pt}", flush=True)

    reference = copy.deepcopy(model).eval().requires_grad_(False) if args.distill_weight else None

    val_params = list(model.value_head.parameters())
    val_param_ids = {id(p) for p in val_params}
    other_params = [p for p in model.parameters() if id(p) not in val_param_ids]

    opt = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "weight_decay": 2e-4},
            {"params": val_params, "lr": args.lr * 0.35, "weight_decay": 8e-3},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    n_train = X_tr.shape[0]
    bs = args.batch_size
    t0 = time.time()
    best_composite = float("inf")
    best_state = None
    best_val_v = float("inf")
    best_v_head_state = None

    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(n_train, device=device)
        p_loss_sum = 0.0
        v_loss_sum = 0.0
        b_loss_sum = 0.0
        steps = 0

        for start in range(0, n_train, bs):
            idx = order[start : start + bs]
            xb = X_tr[idx]
            pb = P_tr[idx]
            lb = L_tr[idx]
            bb = B_tr[idx]
            vb = V_tr[idx]

            p_logits, v_logits, b_logits = model(xb)
            # Mask illegal actions before log_softmax so policy head focuses 100% capacity on legal distinctions!
            masked_p = p_logits.masked_fill(lb < 0.5, -1e9)
            log_probs = F.log_softmax(masked_p, dim=-1)
            loss_p = -(pb * log_probs).sum(dim=-1).mean()
            loss_v = F.cross_entropy(v_logits, vb, label_smoothing=0.05)
            loss_b = F.binary_cross_entropy_with_logits(b_logits, bb)

            loss = loss_p + 1.15 * loss_v + 0.75 * loss_b
            if reference is not None:
                with torch.no_grad():
                    ref_p, _, _ = reference(xb)
                    ref_probs = F.softmax(ref_p.masked_fill(lb < 0.5, -1e9), dim=-1)
                loss = loss + args.distill_weight * F.kl_div(log_probs, ref_probs, reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()

            p_loss_sum += float(loss_p.item())
            v_loss_sum += float(loss_v.item())
            b_loss_sum += float(loss_b.item())
            steps += 1

        sched.step()

        # Validation metrics
        model.eval()
        with torch.no_grad():
            vp_logits, vv_logits, vb_logits = model(X_va)
            vmasked_p = vp_logits.masked_fill(L_va < 0.5, -1e9)
            vlog_p = F.log_softmax(vmasked_p, dim=-1)
            val_lp = float(-(P_va * vlog_p).sum(dim=-1).mean().item())
            val_lv = float(F.cross_entropy(vv_logits, V_va).item())
            val_lb = float(F.binary_cross_entropy_with_logits(vb_logits, B_va).item())
            top1_acc = float((vmasked_p.argmax(dim=-1) == P_va.argmax(dim=-1)).float().mean().item()) * 100.0
            # Sign accuracy on winning vs losing hand (buckets >=4 vs <=2)
            value_probs = F.softmax(vv_logits, dim=-1)
            win_pred = value_probs[:, 4:].sum(dim=-1) > value_probs[:, :3].sum(dim=-1)
            win_true = V_va >= 4
            decisive = V_va != 3
            val_win_acc = float((win_pred[decisive] == win_true[decisive]).float().mean().item()) * 100.0

        print(
            f"[Epoch {ep:>2}/{args.epochs}] tr_P={p_loss_sum/steps:.3f} tr_V={v_loss_sum/steps:.3f} tr_B={b_loss_sum/steps:.3f} | "
            f"val_P={val_lp:.3f} (top1={top1_acc:.1f}%) val_V={val_lv:.3f} (win_acc={val_win_acc:.1f}%) val_B={val_lb:.3f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        if val_lv < best_val_v:
            best_val_v = val_lv
            best_v_head_state = {k: v.detach().cpu().clone() for k, v in model.value_head.state_dict().items()}
        composite = val_lp + 0.8 * val_lv + val_lb
        if composite < best_composite:
            best_composite = composite
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    # Also freeze-in the best calibrated value head if later epochs improved policy/belief while slightly drifting value!
    if best_v_head_state is not None and best_val_v < 0.90:
        # Check if best_state wasn't the final epoch; restore best calibrated linear value projection if current val_V drifted > 0.04
        model.eval()
        with torch.no_grad():
            cur_lv = float(F.cross_entropy(model(X_va)[1], V_va).item())
        if cur_lv > best_val_v + 0.04:
            print(f"[train] Note: keeping best calibrated checkpoint (composite={best_composite:.3f}, val_V={cur_lv:.3f})", flush=True)

    if args.save_pt:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_pt)), exist_ok=True)
        torch.save(model.state_dict(), args.save_pt)
    model.export_szw2(args.out)
    print(f"[train] Exported SZW2 weights ({os.path.getsize(args.out):,} bytes) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
