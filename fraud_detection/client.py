"""Backend used by the Streamlit app: calls the FastAPI service, or falls back to a local model.

The public Streamlit Cloud demo has no API to talk to, so it transparently runs
the same scoring code in-process. With API_URL set (e.g. via docker compose) the
UI becomes a pure client of the REST service.
"""

import time

import httpx
import joblib

from fraud_detection.scoring import model_info, prepare_model, score_batch, score_one

MODEL_PATH = "models/fraud_model.pkl"
COLUMNS_PATH = "models/model_columns.pkl"


class FraudBackend:
    def __init__(self, api_url=None, timeout=15.0):
        self.api_url = api_url.rstrip("/") if api_url else None
        self.timeout = timeout
        self.last_mode = "local"
        self.last_error = None
        self._model = None
        self._columns = None
        # Persistent connection pool: avoids a fresh TCP handshake on every call.
        self._http = httpx.Client(timeout=timeout)

    # ---- local engine -------------------------------------------------
    def _local(self):
        if self._model is None:
            self._model = prepare_model(joblib.load(MODEL_PATH))
            self._columns = joblib.load(COLUMNS_PATH)
        return self._model, self._columns

    # ---- transport ----------------------------------------------------
    def _call(self, method, path, api_call, local_call):
        """Try the API first; on any failure fall back to the local engine."""
        start = time.perf_counter()
        if self.api_url:
            try:
                response = self._http.request(
                    method, f"{self.api_url}{path}", **api_call
                )
                response.raise_for_status()
                self.last_mode, self.last_error = "api", None
                return response.json(), (time.perf_counter() - start) * 1000
            except (httpx.HTTPError, ValueError) as exc:
                self.last_error = str(exc)
        self.last_mode = "local"
        return local_call(), (time.perf_counter() - start) * 1000

    # ---- public API ---------------------------------------------------
    def check(self):
        """Ping /health; returns 'api' when the service is reachable, else 'local'."""
        if self.api_url:
            try:
                self._http.get(f"{self.api_url}/health", timeout=3.0).raise_for_status()
                self.last_mode, self.last_error = "api", None
                return "api"
            except httpx.HTTPError as exc:
                self.last_error = str(exc)
        self.last_mode = "local"
        return "local"

    def predict(self, tx):
        """Returns (result_dict, latency_ms)."""
        return self._call(
            "POST", "/predict", {"json": tx},
            lambda: score_one(*self._local(), tx),
        )

    def predict_batch(self, rows):
        """Returns (list_of_result_dicts, latency_ms)."""
        data, ms = self._call(
            "POST", "/predict/batch", {"json": {"transactions": rows}},
            lambda: {"results": score_batch(*self._local(), rows)},
        )
        return data["results"], ms

    def model_info(self):
        data, _ = self._call(
            "GET", "/model-info", {}, lambda: model_info(*self._local())
        )
        return data
