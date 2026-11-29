from PyQt6.QtCore import QThread, pyqtSignal
import requests
import time

from loguru import logger

#


class RestWorker(QThread):
    finished = pyqtSignal(object)  # Signal to emit the result

    _failures = 0

    def __init__(self, url):
        super().__init__()
        self.url = url

    def run(self):
        try:
            start = time.time()
            response = requests.get(self.url, timeout=5)
            end = time.time()
            if response.status_code == 200:
                RestWorker._failures = 0
                self.finished.emit((response.json(), start, end))
            else:
                self._log_failure(f'HTTP status {response.status_code}')
                self.finished.emit(None)
        except Exception as e:
            self._log_failure(repr(e))
            self.finished.emit(None)

    def _log_failure(self, reason):
        # a new worker is spawned per request, so log the first failure
        # and then every 20th one only
        RestWorker._failures += 1
        if RestWorker._failures == 1 or RestWorker._failures % 20 == 0:
            logger.warning('REST request to {} failed ({})', self.url, reason)
