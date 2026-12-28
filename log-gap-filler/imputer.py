"""Model, data encoding and gap filling. Used by both train.py and app.py."""
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

L = 64   # events per window
T = 200  # diffusion steps


class SinEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], -1)


def encoder(d, layers):
    layer = nn.TransformerEncoderLayer(d, 4, d * 4, dropout=0.0, batch_first=True,
                                       norm_first=True, activation="gelu")
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def local_conv(d):
    return nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.GELU(),
                         nn.Conv1d(d, d, 5, padding=6, dilation=3))


class Net(nn.Module):
    """Shared body: per-event input, neighbour convolution, transformer."""
    def __init__(self, n_in, n_out, d, layers):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.conv = local_conv(d)
        self.pos = nn.Parameter(torch.randn(1, L, d) * 0.02)
        self.enc = encoder(d, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_out))

    def body(self, x, extra=0):
        h = self.inp(x)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        return self.out(self.enc(h + self.pos + extra))


class Denoiser(Net):
    def __init__(self, D, d=128, layers=4):
        super().__init__(2 * D + 1, D, d, layers)
        self.temb = nn.Sequential(SinEmb(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, xt, cond, mask, t):
        return self.body(torch.cat([xt, cond, mask[..., None]], -1), self.temb(t)[:, None, :])


class Refiner(Net):
    """GAN generator: corrects the diffusion output at the gaps only."""
    def __init__(self, D, d=96):
        super().__init__(D + 1, D, d, 2)
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x, mask):
        return x + self.body(torch.cat([x, mask[..., None]], -1)) * mask[..., None]


class Discriminator(Net):
    def __init__(self, D, d=96):
        super().__init__(D + 1, 1, d, 2)

    def forward(self, x, mask):
        return self.body(torch.cat([x, mask[..., None]], -1)).squeeze(-1)


def schedule(device="cpu"):
    betas = torch.linspace(1e-4, 0.04, T, device=device)
    alphas = 1 - betas
    return betas, alphas, torch.cumprod(alphas, 0)


@torch.no_grad()
def sample(den, x_true, m, n_samples=1):
    """x_true: (B, L, D) encoded events, m: (B, L) with 1 = missing."""
    betas, alphas, abar = schedule(x_true.device)
    den.eval()
    mm = m[..., None]
    cond = x_true * (1 - mm)
    total = 0
    for _ in range(n_samples):
        x = torch.randn_like(x_true) * mm
        for i in reversed(range(T)):
            t = torch.full((x.size(0),), i, device=x.device, dtype=torch.long)
            eps = den(x, cond, m, t)
            x = (x - betas[i] / (1 - abar[i]).sqrt() * eps) / alphas[i].sqrt()
            if i > 0:
                x = x + betas[i].sqrt() * torch.randn_like(x)
            x = x.clamp(-6, 6) * mm
        total = total + x
    return total / n_samples + cond


def cat_value(v):
    """Make 6, 6.0 and '6' the same category (pandas reads blanks as floats)."""
    s = str(v).strip()
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else s
    except (ValueError, OverflowError):
        return s


def parse_time(col):
    """Read timestamps; 4/7/2017 means 4 July (day first), ISO dates are read as written."""
    text = col.where(col.isna(), col.astype(str).str.strip())
    dayfirst = bool(text.dropna().astype(str).str.match(r"\d{1,2}/").any())
    return pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=dayfirst)


class Codec:
    """Turns log rows into numbers and back. Stored as a plain dict (no pickle)."""
    def __init__(self, cfg):
        self.__dict__.update(cfg)
        self.D = sum(len(self.cats[c]) for c in self.cat_cols) + len(self.num_cols)

    @classmethod
    def fit(cls, df, cat_cols, num_cols, log_cols=(), time_col=None):
        cats = {c: sorted({cat_value(v) for v in df[c].dropna()}) for c in cat_cols}
        codec = cls(dict(cat_cols=list(cat_cols), num_cols=list(num_cols), log_cols=list(log_cols),
                         time_col=time_col, cats=cats, mu=[0.0] * len(num_cols), sd=[1.0] * len(num_cols)))
        nums = codec.numbers(df)
        codec.mu = [float(v) for v in np.nanmean(nums, 0)]
        codec.sd = [float(v) + 1e-6 for v in np.nanstd(nums, 0)]
        return codec

    def config(self):
        return {k: v for k, v in self.__dict__.items() if k != "D"}

    def required_columns(self):
        cols = self.cat_cols + [c for c in self.num_cols if c != "log_dt" or not self.time_col]
        return cols + ([self.time_col] if self.time_col else [])

    def numbers(self, df):
        """Numeric features before normalisation (NaN = unknown)."""
        out = []
        for c in self.num_cols:
            if c == "log_dt" and self.time_col:
                t = parse_time(df[self.time_col])
                v = np.log1p(t.diff().dt.total_seconds().clip(lower=0))
            else:
                v = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if c in self.log_cols:
                    v = np.log1p(v.clip(lower=0))
            out.append(v.to_numpy(dtype=np.float64))
        return np.stack(out, 1)

    def encode(self, df):
        parts = []
        for c in self.cat_cols:
            index = {v: i for i, v in enumerate(self.cats[c])}
            idx = np.array([index.get(cat_value(v), 0) for v in df[c]])
            parts.append(2 * np.eye(len(index), dtype=np.float32)[idx] - 1)
        nums = (self.numbers(df) - self.mu) / self.sd
        parts.append(np.nan_to_num(nums).astype(np.float32))
        return np.concatenate(parts, 1).astype(np.float32)


def save_model(path, codec, den, ref=None):
    torch.save({"codec": codec.config(), "den": den.state_dict(),
                "ref": ref.state_dict() if ref is not None else None}, path)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    codec = Codec(ck["codec"])
    den = Denoiser(codec.D)
    den.load_state_dict(ck["den"])
    ref = None
    if ck["ref"] is not None:
        ref = Refiner(codec.D)
        ref.load_state_dict(ck["ref"])
        ref.eval()
    return codec, den.eval(), ref


def fill_gaps(df, codec, den, ref=None, n_samples=5, progress=None):
    """Return a copy of df with blank values filled and a 'synthetic' column."""
    df = df.reset_index(drop=True).copy()
    df.columns = [str(c).strip() for c in df.columns]
    need = codec.required_columns()
    absent = [c for c in need if c not in df.columns]
    if absent:
        raise ValueError(f"Missing columns: {absent}. This model needs: {need}")
    if len(df) < L:
        raise ValueError(f"Need at least {L} rows, got {len(df)}.")

    fields = codec.cat_cols + [c for c in codec.num_cols if c in need]
    blank = df[fields].isna()
    missing = blank.any(axis=1).to_numpy()
    for c in codec.cat_cols:
        unknown = sorted({cat_value(v) for v in df[c].dropna()} - set(codec.cats[c]))
        if unknown:
            raise ValueError(f"Column '{c}' has values the model never saw: {unknown[:5]}")
    if missing.sum() == 0:
        raise ValueError("No gaps found. Leave the cells of each missing event blank.")
    if missing.mean() > 0.6:
        raise ValueError("More than 60% of rows are blank. That is too little context to fill them.")

    X = codec.encode(df)
    starts = list(range(0, len(df) - L + 1, L))
    if starts[-1] != len(df) - L:
        starts.append(len(df) - L)
    starts = [s for s in starts if missing[s:s + L].any()]
    out, done = X.copy(), np.zeros(len(df), bool)
    for k in range(0, len(starts), 16):
        batch = starts[k:k + 16]
        x = torch.from_numpy(np.stack([X[s:s + L] for s in batch]))
        m = torch.from_numpy(np.stack([missing[s:s + L] for s in batch])).float()
        y = sample(den, x, m, n_samples)
        if ref is not None:
            with torch.no_grad():
                y = ref(y, m)
        for s, window in zip(batch, y.numpy()):
            take = missing[s:s + L] & ~done[s:s + L]
            out[s:s + L][take] = window[take]
            done[s:s + L] |= take
        if progress:
            progress(min(1.0, (k + len(batch)) / len(starts)))

    # decode only the blank cells; observed values are never changed
    offset = 0
    for c in codec.cat_cols:
        n = len(codec.cats[c])
        values = np.array(codec.cats[c], dtype=object)[out[:, offset:offset + n].argmax(1)]
        df[c] = df[c].astype(object)
        df.loc[blank[c], c] = values[blank[c].to_numpy()]
        df[c] = df[c].map(cat_value)  # 6.0 -> 6
        offset += n
    nums = out[:, offset:] * np.array(codec.sd) + np.array(codec.mu)
    for j, c in enumerate(codec.num_cols):
        if c not in fields:
            continue
        v = nums[:, j]
        if c in codec.log_cols:
            v = np.round(np.expm1(v).clip(0))
        df[c] = df[c].astype("float64")
        df.loc[blank[c], c] = v[blank[c].to_numpy()]
        if c in codec.log_cols and (df[c].dropna() % 1 == 0).all():
            df[c] = df[c].astype("Int64")  # whole numbers without .0
    if codec.time_col:
        t = parse_time(df[codec.time_col])
        j = codec.num_cols.index("log_dt")
        text = df[codec.time_col].astype(object)
        for i in np.where(t.isna())[0]:
            if i > 0 and pd.notna(t[i - 1]):
                t[i] = t[i - 1] + pd.Timedelta(seconds=float(np.expm1(nums[i, j]).clip(0)))
                text[i] = t[i].strftime("%Y-%m-%d %H:%M:%S")
        df[codec.time_col] = text  # observed timestamps are kept exactly as written
    df["synthetic"] = missing
    return df
