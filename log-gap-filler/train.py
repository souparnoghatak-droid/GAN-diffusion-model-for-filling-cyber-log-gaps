"""Train a model and save it as model.pt.

Demo (synthetic logs):   python train.py
Real CICIDS2017 logs:    python train.py --csv Tuesday-WorkingHours.pcap_ISCX.csv
Add --gan to also train the GAN refiner.
"""
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from imputer import L, T, Codec, parse_time, Denoiser, Refiner, Discriminator, schedule, sample, save_model

NUMS = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets"]


def synthetic(n, seed=0):
    rng = np.random.default_rng(seed)
    types = ["LOGIN_OK", "LOGIN_FAIL", "FILE_ACCESS", "DNS_QUERY", "HTTP_REQ", "LOGOUT"]
    protos = ["TCP", "UDP", "ICMP"]
    P = rng.dirichlet(np.ones(6) * 0.3, size=6)
    PP = rng.dirichlet(np.ones(3) * 0.3, size=6)
    mu_b, mu_dt = rng.uniform(4, 12, 6), rng.uniform(-1, 3, 6)
    rows, cur = [], int(rng.integers(6))
    while len(rows) < n:
        if rng.random() < 0.004:  # attack burst: failed logins, success, large file access
            for _ in range(int(rng.integers(8, 21))):
                rows.append((1, 0, rng.normal(5, .2), rng.normal(-2, .2)))
            rows.append((0, 0, rng.normal(6, .3), rng.normal(-1, .3)))
            rows.append((2, 0, rng.normal(14, .3), rng.normal(-1, .3)))
            cur = 0
            continue
        cur = int(rng.choice(6, p=P[cur]))
        rows.append((cur, int(rng.choice(3, p=PP[cur])), rng.normal(mu_b[cur], .4), rng.normal(mu_dt[cur], .5)))
    et, pr, lb, dt = zip(*rows[:n])
    return pd.DataFrame({"event_type": [types[i] for i in et], "protocol": [protos[i] for i in pr],
                         "log_bytes": np.round(lb, 3), "log_dt": np.round(dt, 3)})


def masks(B, rng):
    out = np.zeros((B, L), np.float32)
    for m in out:
        if rng.random() < 0.6:
            for _ in range(int(rng.integers(1, 4))):
                g = int(rng.integers(1, 13))
                s = int(rng.integers(0, L - g + 1))
                m[s:s + g] = 1
        else:
            m[rng.random(L) < rng.uniform(0.05, 0.4)] = 1
        if m.sum() == 0:
            m[int(rng.integers(L))] = 1
    return torch.from_numpy(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--gan", action="store_true")
    ap.add_argument("--out", default="model.pt")
    a = ap.parse_args()
    torch.manual_seed(42)
    rng = np.random.default_rng(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if a.csv:
        df = pd.read_csv(a.csv, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        df = df.dropna(subset=["Timestamp", "Protocol"])
        t = parse_time(df["Timestamp"])
        # CICIDS2017 uses a 12-hour clock without AM/PM; capture ran 9 am to 5 pm, so hours 1-7 are afternoon
        t = t + pd.to_timedelta(np.where(t.dt.hour.between(1, 7), 12, 0), unit="h")
        df = df.assign(Timestamp=t).dropna(subset=["Timestamp"]).sort_values("Timestamp", kind="stable")
        cats, nums, logs, tcol = ["Protocol"], NUMS + ["log_dt"], NUMS, "Timestamp"
    else:
        df = synthetic(200_000)
        cats, nums, logs, tcol = ["event_type", "protocol"], ["log_bytes", "log_dt"], [], None

    cut = int(0.8 * len(df))
    codec = Codec.fit(df.iloc[:cut], cats, nums, logs, tcol)
    X = torch.from_numpy(codec.encode(df))
    Xtr, Xte = X[:cut], X[cut:]

    def batch(data, B):
        s = torch.from_numpy(rng.integers(0, len(data) - L, B))
        return data[s[:, None] + torch.arange(L)].to(dev)

    den = Denoiser(codec.D).to(dev)
    abar = schedule(dev)[2]
    opt = torch.optim.AdamW(den.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=max(0.05, 2 / a.steps))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x0 = batch(Xtr, a.batch)
        m = masks(a.batch, rng).to(dev)
        mm = m[..., None]
        t = torch.randint(0, T, (a.batch,), device=dev)
        eps = torch.randn_like(x0)
        ab = abar[t][:, None, None]
        xt = (ab.sqrt() * x0 + (1 - ab).sqrt() * eps) * mm
        loss = (((den(xt, x0 * (1 - mm), m, t) - eps) ** 2) * mm).sum() / (m.sum() * codec.D)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(den.parameters(), 1.0)
        opt.step()
        sch.step()
        if step % max(1, a.steps // 20) == 0:
            print(f"step {step}/{a.steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)

    ref = None
    if a.gan:
        ref, dis = Refiner(codec.D).to(dev), Discriminator(codec.D).to(dev)
        oG = torch.optim.AdamW(ref.parameters(), lr=1e-4, betas=(0.5, 0.99))
        oD = torch.optim.AdamW(dis.parameters(), lr=1e-4, betas=(0.5, 0.99))
        bce = nn.functional.binary_cross_entropy_with_logits
        pool = []
        for _ in range(32):
            x0, m = batch(Xtr, 256), masks(256, rng).to(dev)
            pool.append((sample(den, x0, m), x0, m))
        for step in range(4000):
            x_in, x0, m = pool[step % len(pool)]
            x_ref = ref(x_in, m)
            w = m / m.sum()
            real, fake = dis(x0, m), dis(x_ref.detach(), m)
            lossD = (w * (bce(real, torch.ones_like(real), reduction="none")
                          + bce(fake, torch.zeros_like(fake), reduction="none"))).sum()
            oD.zero_grad()
            lossD.backward()
            oD.step()
            score = dis(x_ref, m)
            lossG = (w * ((x_ref - x0).abs().mean(-1)
                          + 0.5 * bce(score, torch.ones_like(score), reduction="none"))).sum()
            oG.zero_grad()
            lossG.backward()
            oG.step()

    save_model(a.out, codec, den.cpu(), ref.cpu() if ref else None)
    print("saved", a.out)

    # test on the last 20%, which was not used for training
    den.to(dev)
    s = torch.arange(0, len(Xte) - L, L)[:256]
    x = Xte[s[:, None] + torch.arange(L)].to(dev)
    m = masks(len(s), np.random.default_rng(123)).to(dev)
    y = sample(den, x, m, 5)
    if ref:
        with torch.no_grad():
            y = ref.to(dev).eval()(y, m)
    n = len(codec.cats[cats[0]])
    ff = x.clone()
    for i in range(len(x)):
        last = None
        for l in range(L):
            if m[i, l] == 0:
                last = l
            else:
                ff[i, l] = x[i, last] if last is not None else 0
    gap = m.bool()
    num_at = sum(len(codec.cats[c]) for c in cats)
    for name, p in [("model", y), ("forward fill", ff)]:
        acc = (p[gap][:, :n].argmax(1) == x[gap][:, :n].argmax(1)).float().mean().item()
        rmse = ((p[gap][:, num_at:] - x[gap][:, num_at:]) ** 2).mean().sqrt().item()
        print(f"TEST {name}: {cats[0]} accuracy {acc:.3f} | numeric rmse {rmse:.3f}")


if __name__ == "__main__":
    main()
