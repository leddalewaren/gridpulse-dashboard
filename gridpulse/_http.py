import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type


class RetryClient:
    def __init__(self, timeout: int = 30, **kwargs):
        self._client = httpx.Client(timeout=timeout, follow_redirects=True, **kwargs)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
    )
    def get(self, url: str, **kwargs) -> httpx.Response:
        resp = self._client.get(url, **kwargs)
        resp.raise_for_status()
        return resp

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
