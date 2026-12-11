
import os, sys, time, math, pickle, gc, random, json
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def setup_dist():
    rank       = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)
    return rank, world_size, local_rank


CFG = json.loads(os.environ["MASK_PHASE2_CFG"])


def main():
    rank, world_size, local_rank = setup_dist()
    torch.cuda.empty_cache(); gc.collect()

    if rank == 0:
        import sys as _sys
        print(f"[diag] Python={_sys.version.split()[0]}  "
              f"torch={torch.__version__}  cuda={torch.version.cuda}  "
              f"world_size={world_size}", flush=True)

    seed = CFG["seed"] + rank * 1000
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    with open(CFG["kb_path"], "rb") as f:
        subset = pickle.load(f)
    valid_groups    = subset["image_groups"]
    word_embeddings = subset["word_embeddings"]
    word_to_index   = subset["word_to_index"]
    del subset; gc.collect()

    n_groups = len(valid_groups)
    DEVICE = f"cuda:{local_rank}"
    word_emb_t = torch.from_numpy(word_embeddings).float().to(DEVICE)

    M_DIM, Z_DIM, N_DIM = 2048, 512, 300
    MAX_REGIONS = 36
    DROPOUT = 0.0

    class SelfAttentionBlock(nn.Module):
        def __init__(self, d, n_heads, dropout=DROPOUT):
            super().__init__()
            self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                              batch_first=True)
            self.drop = nn.Dropout(dropout)
        def forward(self, x):
            h, _ = self.attn(x, x, x, need_weights=False)
            return x + self.drop(h)

    class PAE(nn.Module):
        def __init__(self, in_dim=M_DIM, latent=Z_DIM, n_heads=8):
            super().__init__()
            self.fc         = nn.Linear(in_dim, latent)
            self.attn1      = SelfAttentionBlock(latent, n_heads)
            self.attn2      = SelfAttentionBlock(latent, n_heads)
            self.attn3      = SelfAttentionBlock(latent, n_heads)
            self.norm       = nn.LayerNorm(latent)
            self.sigma_head = nn.Linear(latent, latent)
        def forward(self, r):
            h = F.relu(self.fc(r))
            h = self.attn1(h); h = self.attn2(h); h = self.attn3(h)
            h = self.norm(h)
            mu    = h
            sigma = F.softplus(self.sigma_head(h)) + 1e-6
            return mu, sigma

    class FRM(nn.Module):
        def __init__(self, latent=Z_DIM, out_dim=M_DIM, n_heads=8):
            super().__init__()
            self.fc_in  = nn.Linear(latent, latent)
            self.attn   = SelfAttentionBlock(latent, n_heads)
            self.fc_out = nn.Linear(latent, out_dim)
        def forward(self, mu, sigma, z=None):
            if z is None: z = torch.randn_like(mu)
            h = mu + sigma * z
            h = F.relu(self.fc_in(h))
            h = self.attn(h)
            return self.fc_out(h)

    class MTM(nn.Module):
        def __init__(self, latent=Z_DIM, hidden=N_DIM, out_dim=N_DIM, n_heads=6):
            super().__init__()
            self.fc1   = nn.Linear(latent, hidden)
            self.attn1 = SelfAttentionBlock(hidden, n_heads)
            self.attn2 = SelfAttentionBlock(hidden, n_heads)
            self.fc2   = nn.Linear(hidden, hidden)
            self.attn3 = SelfAttentionBlock(hidden, n_heads)
            self.fc3   = nn.Linear(hidden, out_dim)
        def forward(self, mu):
            h = F.relu(self.fc1(mu))
            h = self.attn1(h)
            h = self.attn2(h)
            h = F.relu(self.fc2(h))
            h = self.attn3(h)
            return self.fc3(h)

    pae = PAE().to(DEVICE)
    frm = FRM().to(DEVICE)
    mtm = MTM().to(DEVICE)

    pae = DDP(pae, device_ids=[local_rank], output_device=local_rank,
              find_unused_parameters=False)
    frm = DDP(frm, device_ids=[local_rank], output_device=local_rank,
              find_unused_parameters=False)
    mtm = DDP(mtm, device_ids=[local_rank], output_device=local_rank,
              find_unused_parameters=False)

    TAU_CL  = CFG["TAU_CL"]
    BETA_KL = CFG.get("BETA_KL", 0.01)   # ← FIX

    def info_retention_loss(r, r_hat, mu, sigma, valid):
        r_n     = F.normalize(r,     dim=-1)
        r_hat_n = F.normalize(r_hat, dim=-1)
        kl_per  = -0.5 * torch.sum(
            1 + 2*sigma.log() - mu.pow(2) - sigma.pow(2), dim=-1)
        mse_per = ((r_hat_n - r_n) ** 2).sum(dim=-1)
        v = valid.float(); v_sum = v.sum().clamp(min=1.0)
        kl  = (kl_per  * v).sum() / v_sum
        mse = (mse_per * v).sum() / v_sum
        # ← FIX: scale KL
        return BETA_KL * kl + mse, kl.detach(), mse.detach()

    def cross_modal_loss(mu, w_gt, w_pred, valid):
        mu_f = mu[valid]; wg_f = w_gt[valid]; wp_f = w_pred[valid]
        mu_n = F.normalize(mu_f, dim=-1)
        wg_n = F.normalize(wg_f, dim=-1)
        wp_n = F.normalize(wp_f, dim=-1)
        align = (1 - (wg_n * wp_n).sum(-1)).mean()
        Nv = mu_n.size(0)
        if Nv > 1:
            cos_w  = wg_n @ wg_n.t()
            cos_mu = mu_n @ mu_n.t()
            structure = ((cos_w - cos_mu) ** 2).mean()
        else:
            structure = torch.tensor(0.0, device=mu_n.device)
        return align + structure, align.detach(), structure.detach()

    def proto_loss(mu, wid, valid, tau=TAU_CL):
        mu_f = mu[valid]; wid_f = wid[valid]
        mu_n = F.normalize(mu_f, dim=-1)
        uw, inv = torch.unique(wid_f, return_inverse=True)
        K = uw.size(0)
        ps = torch.zeros(K, mu_n.size(-1), device=mu_n.device, dtype=mu_n.dtype)
        cn = torch.zeros(K, device=mu_n.device, dtype=mu_n.dtype)
        ps.index_add_(0, inv, mu_n)
        cn.index_add_(0, inv, torch.ones_like(inv, dtype=mu_n.dtype))
        protos = F.normalize(ps / cn.unsqueeze(-1).clamp(min=1.0), dim=-1)
        sim = (mu_n @ protos.t()) / tau
        pos = sim[torch.arange(sim.size(0), device=sim.device), inv]
        denom = torch.logsumexp(sim, dim=1)
        return -(pos - denom).mean()

    def pad_group(g, M=MAX_REGIONS):
        regions = g["regions"]; wls = g["region_word_ids"]
        N = len(regions)
        if N >= M:
            return regions[:M], wls[:M]
        pad = M - N
        pad_arr = np.zeros((pad, 2048), dtype=np.float16)
        regions = np.concatenate([regions, pad_arr], axis=0)
        wls = wls + [[] for _ in range(pad)]
        return regions, wls

    def sample_batch(n_images, M=MAX_REGIONS):
        idx = np.random.choice(n_groups, size=n_images, replace=False)
        r_np   = np.zeros((n_images, M, 2048), dtype=np.float32)
        wid_np = np.full((n_images, M), -1, dtype=np.int64)
        for i, gi in enumerate(idx):
            regs, wls = pad_group(valid_groups[gi], M)
            r_np[i] = regs.astype(np.float32)
            for j, wl in enumerate(wls):
                if wl:
                    wid_np[i, j] = wl[np.random.randint(len(wl))]
        r     = torch.from_numpy(r_np).to(DEVICE, non_blocking=True)
        wid   = torch.from_numpy(wid_np).to(DEVICE, non_blocking=True)
        valid = wid >= 0
        wid_safe = wid.clamp(min=0)
        w_gt = word_emb_t[wid_safe] * valid.unsqueeze(-1).float()
        return r, w_gt, wid, valid

    params = (list(pae.parameters()) + list(frm.parameters())
              + list(mtm.parameters()))
    optimizer = torch.optim.Adam(params, lr=CFG["LR"], betas=(0.9, 0.999))

    def lr_at_step(step, base_lr, warmup, total):
        if step < warmup:
            return base_lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return base_lr * 0.5 * (1 + math.cos(math.pi * progress))

    wandb_run = None
    if rank == 0 and os.environ.get("WANDB_API_KEY"):
        import wandb
        wandb.login(key=os.environ["WANDB_API_KEY"], relogin=False)
        wandb_run = wandb.init(
            project=CFG["wandb_project"],
            name=CFG["wandb_run_name"],
            config={k: v for k, v in CFG.items() if k != "wandb_key"},
            resume="allow",
        )

    pae.train(); frm.train(); mtm.train()
    try:
        torch.cuda.reset_peak_memory_stats(local_rank)
    except Exception:
        pass
    dist.barrier()

    if rank == 0:
        eff = CFG["IMAGES_PER_MICRO"] * CFG["REGIONS_PER_IMAGE"] * CFG["ACCUM_STEPS"] * world_size
        print(f"[rank 0] COMBINED FIX + BETA_KL={BETA_KL} DDP. WORLD_SIZE={world_size}  "
              f"EFFECTIVE_BATCH={eff} (paper=4096)", flush=True)
        print(f"[rank 0] STEPS={CFG['TOTAL_OPTIM_STEPS']:,}", flush=True)

    t_start = time.time()
    last_metrics = {}

    for step in range(CFG["TOTAL_OPTIM_STEPS"]):
        cur_lr = lr_at_step(step, CFG["LR"], CFG["LR_WARMUP_STEPS"],
                            CFG["TOTAL_OPTIM_STEPS"])
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad()
        metrics_sum = defaultdict(float)
        n_micro = 0

        for accum_i in range(CFG["ACCUM_STEPS"]):
            r, w_gt, wid, valid = sample_batch(CFG["IMAGES_PER_MICRO"],
                                               CFG["REGIONS_PER_IMAGE"])
            mu, sigma = pae(r)
            z = torch.randn_like(mu)
            r_hat  = frm(mu, sigma, z)
            w_pred = mtm(mu)

            L_ir, kl, mse = info_retention_loss(r, r_hat, mu, sigma, valid)
            L_cm, al, st  = cross_modal_loss(mu, w_gt, w_pred, valid)
            L_cl          = proto_loss(mu, wid, valid)

            L = L_ir + CFG["LAMBDA1"]*L_cm + CFG["LAMBDA2"]*L_cl
            (L / CFG["ACCUM_STEPS"]).backward()

            with torch.no_grad():
                metrics_sum["L"]        += L.item()
                metrics_sum["L_ir"]     += L_ir.item()
                metrics_sum["L_kl"]     += kl.item()
                metrics_sum["L_mse"]    += mse.item()
                metrics_sum["L_cm"]     += L_cm.item()
                metrics_sum["L_align"]  += al.item()
                metrics_sum["L_struct"] += st.item()
                metrics_sum["L_cl"]     += L_cl.item()
            n_micro += 1

        torch.nn.utils.clip_grad_norm_(params, max_norm=CFG["GRAD_CLIP"])
        optimizer.step()

        if rank == 0 and (step + 1) % CFG["log_every"] == 0:
            log_dict = {f"train/{k}": v / n_micro for k, v in metrics_sum.items()}
            log_dict["train/step"] = step
            log_dict["train/lr"]   = cur_lr
            if wandb_run:
                wandb_run.log(log_dict, step=step)
            last_metrics = log_dict

        if rank == 0 and (step + 1) % (CFG["log_every"] * 10) == 0:
            elapsed = time.time() - t_start
            sps = (step + 1) / max(elapsed, 1e-6)
            eta_h = (CFG["TOTAL_OPTIM_STEPS"] - step - 1) / max(sps, 1e-6) / 3600
            try:
                peak = torch.cuda.max_memory_allocated(local_rank) / 1024**3
            except Exception:
                peak = 0.0
            print(f"[step {step+1:6d}/{CFG['TOTAL_OPTIM_STEPS']}] "
                  f"L_ir={last_metrics.get('train/L_ir', float('nan')):.3f} "
                  f"L_cm={last_metrics.get('train/L_cm', float('nan')):.3f} "
                  f"L_cl={last_metrics.get('train/L_cl', float('nan')):.3f} "
                  f"| sps={sps:.2f} eta={eta_h:.2f}h vram={peak:.2f}GB",
                  flush=True)

        if rank == 0 and (step + 1) % CFG["ckpt_every"] == 0:
            ckpt_path = os.path.join(CFG["ckpt_dir"],
                                     f"phase2_ddp_step{step+1:06d}.pt")
            torch.save({
                "global_step": step,
                "pae":  pae.module.state_dict(),
                "frm":  frm.module.state_dict(),
                "mtm":  mtm.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": {k: v for k, v in CFG.items() if k != "wandb_key"},
            }, ckpt_path)
            print(f"\n[ckpt] saved {ckpt_path}\n", flush=True)

    if rank == 0:
        final_path = os.path.join(CFG["ckpt_dir"], "phase2_ddp_final.pt")
        torch.save({
            "global_step": CFG["TOTAL_OPTIM_STEPS"] - 1,
            "pae":  pae.module.state_dict(),
            "frm":  frm.module.state_dict(),
            "mtm":  mtm.module.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": {k: v for k, v in CFG.items() if k != "wandb_key"},
        }, final_path)
        print(f"\n[final] saved {final_path}", flush=True)
        if wandb_run: wandb_run.finish()

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
