
"""Model, data encoding and memory-efficient gap filling.
Used by both train.py and app.py.
"""

import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


L = 64
T = 200
WINDOW_BATCH_SIZE = 16


# --------------------------------------------------
# 1. MODEL ARCHITECTURE
# --------------------------------------------------

class SinEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device)
            / half
        )
        a = t.float()[:, None] * f[None]

        return torch.cat([a.sin(), a.cos()], -1)


def encoder(d, layers):
    layer = nn.TransformerEncoderLayer(
        d,
        4,
        d * 4,
        dropout=0.0,
        batch_first=True,
        norm_first=True,
        activation="gelu"
    )

    return nn.TransformerEncoder(
        layer,
        layers,
        enable_nested_tensor=False
    )


def local_conv(d):
    return nn.Sequential(
        nn.Conv1d(d, d, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(d, d, 5, padding=6, dilation=3)
    )


class Net(nn.Module):
    """Shared body: per-event input, neighbour convolution, transformer."""

    def __init__(self, n_in, n_out, d, layers):
        super().__init__()

        self.inp = nn.Linear(n_in, d)
        self.conv = local_conv(d)
        self.pos = nn.Parameter(
            torch.randn(1, L, d) * 0.02
        )
        self.enc = encoder(d, layers)
        self.out = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, n_out)
        )

    def body(self, x, extra=0):
        h = self.inp(x)

        h = h + self.conv(
            h.transpose(1, 2)
        ).transpose(1, 2)

        return self.out(
            self.enc(h + self.pos + extra)
        )


class Denoiser(Net):
    def __init__(self, D, d=128, layers=4):
        super().__init__(2 * D + 1, D, d, layers)

        self.temb = nn.Sequential(
            SinEmb(d),
            nn.Linear(d, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d)
        )

    def forward(self, xt, cond, mask, t):
        return self.body(
            torch.cat(
                [xt, cond, mask[..., None]],
                -1
            ),
            self.temb(t)[:, None, :]
        )


class Refiner(Net):
    """GAN generator: corrects diffusion output at gaps only."""

    def __init__(self, D, d=96):
        super().__init__(D + 1, D, d, 2)

        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x, mask):
        return (
            x
            + self.body(
                torch.cat([x, mask[..., None]], -1)
            ) * mask[..., None]
        )


class Discriminator(Net):
    def __init__(self, D, d=96):
        super().__init__(D + 1, 1, d, 2)

    def forward(self, x, mask):
        return self.body(
            torch.cat([x, mask[..., None]], -1)
        ).squeeze(-1)


# --------------------------------------------------
# 2. DIFFUSION
# --------------------------------------------------

def schedule(device="cpu"):
    betas = torch.linspace(
        1e-4,
        0.04,
        T,
        device=device
    )

    alphas = 1 - betas

    return (
        betas,
        alphas,
        torch.cumprod(alphas, 0)
    )


@torch.no_grad()
def sample(den, x_true, m, n_samples=1):
    """Generate reconstructed values for missing positions."""

    betas, alphas, abar = schedule(x_true.device)

    den.eval()

    mm = m[..., None]
    cond = x_true * (1 - mm)

    total = 0

    for _ in range(n_samples):
        x = torch.randn_like(x_true) * mm

        for i in reversed(range(T)):
            t = torch.full(
                (x.size(0),),
                i,
                device=x.device,
                dtype=torch.long
            )

            eps = den(x, cond, m, t)

            x = (
                x
                - betas[i] / (1 - abar[i]).sqrt() * eps
            ) / alphas[i].sqrt()

            if i > 0:
                x = (
                    x
                    + betas[i].sqrt()
                    * torch.randn_like(x)
                )

            x = x.clamp(-6, 6) * mm

        total = total + x

    return total / n_samples + cond


# --------------------------------------------------
# 3. DATA ENCODING
# --------------------------------------------------

def cat_value(v):
    """Make 6, 6.0 and '6' the same category."""

    s = str(v).strip()

    try:
        f = float(s)

        return str(int(f)) if f == int(f) else s

    except (ValueError, OverflowError):
        return s


def parse_time(col):
    """Parse timestamps, supporting day-first date formats."""

    text = col.where(
        col.isna(),
        col.astype(str).str.strip()
    )

    dayfirst = bool(
        text.dropna()
        .astype(str)
        .str.match(r"\d{1,2}/")
        .any()
    )

    return pd.to_datetime(
        text,
        errors="coerce",
        format="mixed",
        dayfirst=dayfirst
    )


class Codec:
    """Turns log rows into numbers and back."""

    def __init__(self, cfg):
        self.__dict__.update(cfg)

        self.D = (
            sum(len(self.cats[c]) for c in self.cat_cols)
            + len(self.num_cols)
        )

    @classmethod
    def fit(
        cls,
        df,
        cat_cols,
        num_cols,
        log_cols=(),
        time_col=None
    ):
        cats = {
            c: sorted({
                cat_value(v)
                for v in df[c].dropna()
            })
            for c in cat_cols
        }

        codec = cls({
            "cat_cols": list(cat_cols),
            "num_cols": list(num_cols),
            "log_cols": list(log_cols),
            "time_col": time_col,
            "cats": cats,
            "mu": [0.0] * len(num_cols),
            "sd": [1.0] * len(num_cols)
        })

        nums = codec.numbers(df)

        codec.mu = [
            float(v)
            for v in np.nanmean(nums, 0)
        ]

        codec.sd = [
            float(v) + 1e-6
            for v in np.nanstd(nums, 0)
        ]

        return codec

    def config(self):
        return {
            k: v
            for k, v in self.__dict__.items()
            if k != "D"
        }

    def required_columns(self):
        cols = (
            self.cat_cols
            + [
                c for c in self.num_cols
                if c != "log_dt" or not self.time_col
            ]
        )

        return cols + (
            [self.time_col]
            if self.time_col
            else []
        )

    def numbers(self, df):
        """Numeric features before normalization."""

        out = []

        for c in self.num_cols:

            if c == "log_dt" and self.time_col:
                t = parse_time(df[self.time_col])

                v = np.log1p(
                    t.diff()
                    .dt.total_seconds()
                    .clip(lower=0)
                )

            else:
                v = pd.to_numeric(
                    df[c],
                    errors="coerce"
                ).replace(
                    [np.inf, -np.inf],
                    np.nan
                )

                if c in self.log_cols:
                    v = np.log1p(
                        v.clip(lower=0)
                    )

            out.append(
                v.to_numpy(dtype=np.float64)
            )

        return np.stack(out, 1)

    def encode(self, df):
        parts = []

        for c in self.cat_cols:
            index = {
                v: i
                for i, v in enumerate(self.cats[c])
            }

            idx = np.array([
                index.get(cat_value(v), 0)
                for v in df[c]
            ])

            parts.append(
                2 * np.eye(
                    len(index),
                    dtype=np.float32
                )[idx] - 1
            )

        nums = (
            self.numbers(df) - self.mu
        ) / self.sd

        parts.append(
            np.nan_to_num(nums).astype(np.float32)
        )

        return np.concatenate(
            parts,
            1
        ).astype(np.float32)


# --------------------------------------------------
# 4. MODEL SAVE AND LOAD
# --------------------------------------------------

def save_model(path, codec, den, ref=None):
    torch.save(
        {
            "codec": codec.config(),
            "den": den.state_dict(),
            "ref": (
                ref.state_dict()
                if ref is not None
                else None
            )
        },
        path
    )


def load_model(path):
    ck = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    codec = Codec(ck["codec"])

    den = Denoiser(codec.D)
    den.load_state_dict(ck["den"])

    ref = None

    if ck["ref"] is not None:
        ref = Refiner(codec.D)
        ref.load_state_dict(ck["ref"])
        ref.eval()

    return codec, den.eval(), ref


# --------------------------------------------------
# 5. MEMORY-EFFICIENT WINDOW GENERATOR
# --------------------------------------------------

def iter_window_starts(total_rows):
    """
    Generate 64-row window positions without storing
    the complete list of window positions.

    The final window is included even when the dataset
    length is not an exact multiple of 64.
    """

    last_start = total_rows - L

    if last_start < 0:
        return

    last_regular = (
        (last_start // L) * L
    )

    for start in range(0, last_regular + 1, L):
        yield start

    if last_regular != last_start:
        yield last_start


def count_active_windows(missing, total_rows):
    """Count windows containing at least one missing row."""

    count = 0

    for start in iter_window_starts(total_rows):
        if missing[start:start + L].any():
            count += 1

    return count


# --------------------------------------------------
# 6. GAP FILLING
# --------------------------------------------------

def fill_gaps(
    df,
    codec,
    den,
    ref=None,
    n_samples=5,
    progress=None
):
    """
    Fill blank values while preserving observed values
    and original row order.

    Windows are processed incrementally in batches.
    """

    # ----------------------------------------------
    # A. Prepare dataset
    # ----------------------------------------------

    df = df.reset_index(drop=True).copy()

    df.columns = [
        str(c).strip()
        for c in df.columns
    ]

    need = codec.required_columns()

    absent = [
        c for c in need
        if c not in df.columns
    ]

    if absent:
        raise ValueError(
            f"Missing columns: {absent}. "
            f"This model needs: {need}"
        )

    total_rows = len(df)

    if total_rows < L:
        raise ValueError(
            f"Need at least {L} rows, got {total_rows}."
        )

    # ----------------------------------------------
    # B. Identify missing rows
    # ----------------------------------------------

    fields = (
        codec.cat_cols
        + [
            c for c in codec.num_cols
            if c in need
        ]
    )

    blank = df[fields].isna()

    missing = blank.any(axis=1).to_numpy()

    for c in codec.cat_cols:

        unknown = sorted(
            {
                cat_value(v)
                for v in df[c].dropna()
            }
            - set(codec.cats[c])
        )

        if unknown:
            raise ValueError(
                f"Column '{c}' has values the model "
                f"never saw: {unknown[:5]}"
            )

    missing_count = int(missing.sum())

    if missing_count == 0:
        raise ValueError(
            "No gaps found. Leave the cells of each "
            "missing event blank."
        )

    if missing.mean() > 0.6:
        raise ValueError(
            "More than 60% of rows are blank. "
            "That is too little context to fill them."
        )

    # ----------------------------------------------
    # C. Encode dataset once
    # ----------------------------------------------

    X = codec.encode(df)

    # Reuse X as the reconstruction output.
    # This avoids creating a second full-size matrix.
    out = X

    # ----------------------------------------------
    # D. Count active windows
    # ----------------------------------------------

    active_windows = count_active_windows(
        missing,
        total_rows
    )

    if active_windows == 0:
        raise ValueError(
            "No reconstruction windows were found."
        )

    # ----------------------------------------------
    # E. Process windows incrementally
    # ----------------------------------------------

    batch_starts = []
    completed_windows = 0

    den.eval()

    if ref is not None:
        ref.eval()

    for start in iter_window_starts(total_rows):

        if not missing[start:start + L].any():
            continue

        batch_starts.append(start)

        if len(batch_starts) < WINDOW_BATCH_SIZE:
            continue

        # Process current batch
        batch = batch_starts

        x = torch.from_numpy(
            np.stack([
                X[s:s + L]
                for s in batch
            ])
        )

        m = torch.from_numpy(
            np.stack([
                missing[s:s + L]
                for s in batch
            ]).astype(np.float32)
        )

        y = sample(
            den,
            x,
            m,
            n_samples
        )

        if ref is not None:
            with torch.no_grad():
                y = ref(y, m)

        generated = y.cpu().numpy()

        # Write only missing positions.
        # Existing observed values remain unchanged.
        for s, window in zip(batch, generated):

            local_missing = missing[s:s + L]

            out[s:s + L][local_missing] = (
                window[local_missing]
            )

        completed_windows += len(batch)

        if progress:
            progress(
                min(
                    1.0,
                    completed_windows / active_windows
                )
            )

        batch_starts = []

    # ----------------------------------------------
    # F. Process final incomplete batch
    # ----------------------------------------------

    if batch_starts:

        batch = batch_starts

        x = torch.from_numpy(
            np.stack([
                X[s:s + L]
                for s in batch
            ])
        )

        m = torch.from_numpy(
            np.stack([
                missing[s:s + L]
                for s in batch
            ]).astype(np.float32)
        )

        y = sample(
            den,
            x,
            m,
            n_samples
        )

        if ref is not None:
            with torch.no_grad():
                y = ref(y, m)

        generated = y.cpu().numpy()

        for s, window in zip(batch, generated):

            local_missing = missing[s:s + L]

            out[s:s + L][local_missing] = (
                window[local_missing]
            )

        completed_windows += len(batch)

        if progress:
            progress(
                min(
                    1.0,
                    completed_windows / active_windows
                )
            )

    # ----------------------------------------------
    # G. Decode categorical features
    # ----------------------------------------------

    offset = 0

    for c in codec.cat_cols:

        n = len(codec.cats[c])

        values = np.array(
            codec.cats[c],
            dtype=object
        )[
            out[:, offset:offset + n].argmax(1)
        ]

        df[c] = df[c].astype(object)

        df.loc[blank[c], c] = (
            values[blank[c].to_numpy()]
        )

        df[c] = df[c].map(cat_value)

        offset += n

    # ----------------------------------------------
    # H. Decode numerical features
    # ----------------------------------------------

    nums = (
        out[:, offset:]
        * np.array(codec.sd)
        + np.array(codec.mu)
    )

    for j, c in enumerate(codec.num_cols):

        if c not in fields:
            continue

        v = nums[:, j]

        if c in codec.log_cols:
            v = np.round(
                np.expm1(v).clip(0)
            )

        df[c] = df[c].astype("float64")

        df.loc[blank[c], c] = (
            v[blank[c].to_numpy()]
        )

        if (
            c in codec.log_cols
            and (df[c].dropna() % 1 == 0).all()
        ):
            df[c] = df[c].astype("Int64")

    # ----------------------------------------------
    # I. Restore missing timestamps
    # ----------------------------------------------

    if codec.time_col:

        t = parse_time(
            df[codec.time_col]
        )

        j = codec.num_cols.index("log_dt")

        text = df[codec.time_col].astype(object)

        for i in np.where(t.isna())[0]:

            if i > 0 and pd.notna(t.iloc[i - 1]):

                seconds = float(
                    np.expm1(nums[i, j]).clip(0)
                )

                t.iloc[i] = (
                    t.iloc[i - 1]
                    + pd.Timedelta(seconds=seconds)
                )

                text.iloc[i] = (
                    t.iloc[i].strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                )

        df[codec.time_col] = text

    # ----------------------------------------------
    # J. Mark reconstructed rows
    # ----------------------------------------------

    df["synthetic"] = missing

    return df
