# Cyber Log Gap Filler

Upload a log CSV with missing events (blank rows) and download it with the gaps filled.
A diffusion model (transformer + neighbour convolution) estimates each missing event from the events around it.

## Run on your computer
    pip install -r requirements.txt
    streamlit run app.py

## Deploy free on Streamlit Community Cloud
1. Create a public GitHub repository and upload all these files to its top level.
2. Go to share.streamlit.io and sign in with GitHub.
3. Create app -> choose the repository, branch `main`, main file `app.py`.
4. Advanced settings -> Python 3.12 -> Deploy.

## Included model
`model.pt` is a DEMO model trained on **synthetic** logs (6000 steps). Test on 256 held-out windows:

| Method | event type accuracy | numeric RMSE (normalised, lower is better) |
|---|---|---|
| This model (5 samples) | 0.421 | 0.955 |
| Forward fill | 0.221 | 1.259 |

## Use real CICIDS2017 logs
In Colab (GPU), upload `train.py`, `imputer.py` and the Tuesday CSV, then run:

    !python train.py --csv Tuesday-WorkingHours.pcap_ISCX.csv

Download the new `model.pt` and replace the one in the repository. The app then expects
Timestamp, Protocol, Flow Duration, Total Fwd Packets, Total Backward Packets.
To try it, take up to 5000 rows of the CSV and clear every cell in a few rows.

Add `--gan` to train the GAN refiner after the diffusion model. In earlier Colab experiments it gave
no reliable improvement, so it is optional.

## Input rules
- At least 64 and at most 5000 rows. Keep a row for each missing event and leave its cells blank.
- The model cannot tell how many events are missing from a time gap alone.

## Limits
Filled rows are estimates, not forensic evidence; they are marked `synthetic=True`.
Do not upload confidential logs to a public deployment.
