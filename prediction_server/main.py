from fastapi import FastAPI, HTTPException
from model.model import get_model
from LSL_listener import LSLStreamListener
from contextlib import asynccontextmanager
from pydantic import BaseModel
import threading
import time
from pathlib import Path

from model.data_ingestion import DataCruncher

MODEL_DIR = Path(__file__).resolve().parent / 'model'

# how often the background thread recomputes the prediction, seconds
PREDICTION_INTERVAL = 0.5

initialised_model = get_model(MODEL_DIR / 'estimator.joblib')
channel = (MODEL_DIR / 'channel.txt').read_text().replace('\n', '')
stream_name = (MODEL_DIR / 'stream_name.txt').read_text().replace('\n', '')

latest_prediction = None


def predict():
    buffer = lsl_listener.get_buffer()
    if buffer is None:
        return None
    return initialised_model(buffer)


def update_predictions():
    # the endpoint serves the latest cached value, so request handling
    # does not depend on the inference time
    global latest_prediction
    while True:
        try:
            prediction = predict()
            if prediction is not None:
                latest_prediction = prediction
        except Exception as e:
            # transient errors (e.g. a failed large allocation under memory
            # pressure) must not stop the prediction stream
            print(f'prediction failed: {e!r}')
        time.sleep(PREDICTION_INTERVAL)


lsl_listener = LSLStreamListener(
    buffer_duration_seconds=12,
    selected_channels=(channel,),  # This depends on the model you trained. Ordered.
    stream_name=stream_name,  # Match your LSL stream name
    data_cruncher=DataCruncher(n_processes=1),  # Ideally one per channel, if using multiple channels
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start LSL listener when app starts
    lsl_listener.start()
    threading.Thread(target=update_predictions, daemon=True).start()
    yield
    # Cleanup when app stops
    lsl_listener.stop()


app = FastAPI(lifespan=lifespan)


class StreamNameUpdate(BaseModel):
    name: str


@app.get("/")
async def root():
    return {'status': 'ok'}


@app.put("/set_stream_name")
async def set_stream_name(update: StreamNameUpdate):
    """
    Update the LSL stream name.
    """
    try:
        lsl_listener.set_stream_name(update.name)
        return {"message": f"Stream name set to: {update.name}"}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/get_prediction")
def get_prediction():
    # plain def: runs in the thread pool and does not block the event loop
    if latest_prediction is None:
        raise HTTPException(status_code=425, detail="Too Early: LSL still buffering")
    return latest_prediction


@app.get("/get_prediction_time")
def get_prediction_time():
    start = time.time()
    _ = predict()
    return time.time() - start
