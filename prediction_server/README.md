# EEG-fMRI prediction server

Vendored from [OpenNFT/EEG-fMRI-NFT](https://github.com/OpenNFT/EEG-fMRI-NFT)
(see `LICENSE` and `README.upstream.md`). A FastAPI server that receives
processed EEG data from an LSL stream in real time and returns fMRI
neurofeedback predictions on request using a scikit-learn estimator.
pyOpenNFT queries `GET /get_prediction` at the interval set by
`PredictionRESTTimeInterval` in the NFT ini file.

## Running

The launcher (`launcher/run.py`) starts the server automatically. To run it
manually:

```
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

File paths are resolved relative to this directory, so the server can be
started from any working directory.

## Running on a dedicated machine

The server can run on a different computer than the rest of the chain:

1. Install the requirements on the server machine
   (`requirements-server.txt`).
2. Start the server with `--host 0.0.0.0` (uvicorn binds to `127.0.0.1` by
   default and is unreachable from other machines); the launcher does this
   via `server.host` in `launcher/config.yaml`.
3. The EEG LSL stream must be reachable from the server: liblsl discovers
   streams over the local network, which requires multicast to be allowed
   between the two machines.
4. Point `PredictionRESTReq` in the NFT ini file at the server machine, e.g.
   `http://<server-ip>:8000/get_prediction`, and set `paths.server_repo` to
   `null` in `launcher/config.yaml` so the launcher does not start a local
   server instance.

## Endpoints

- `GET /` - health check
- `GET /get_prediction` - current NF prediction (HTTP 425 while the LSL
  buffer is still filling up)
- `GET /get_prediction_time` - wall time of a single inference call
- `PUT /set_stream_name` - switch the LSL stream to listen to

Predictions are computed in a background thread and served from a cache, and
the endpoints are plain `def` (executed in the thread pool), so request
handling does not block the event loop.

## Configuration

The settings specific to your model live in the `model` directory:

- `model/estimator.joblib` - trained sklearn estimator (use the same
  scikit-learn version as during training)
- `model/bands_info.json` - normalization statistics and band boundaries
  generated during training
- `model/channel.txt` - EEG channel used for inference (e.g. `Cz`)
- `model/stream_name.txt` - LSL stream name to listen to (e.g. `EEG_Stream`,
  the outlet stream of the NFB signal processing)

The EEG signal must be in **microvolts**: the estimator was trained on EEG
data in µV, while MNE reads BrainVision `.vhdr` files in volts. The pipeline
scales the data accordingly when streaming a file, and the built-in NFB
generator (`paths.eeg_file: null` in the launcher config) simulates EEG in
µV as well.

## Training

Training code is kept upstream - refer to the `training` directory of
[OpenNFT/EEG-fMRI-NFT](https://github.com/OpenNFT/EEG-fMRI-NFT).
