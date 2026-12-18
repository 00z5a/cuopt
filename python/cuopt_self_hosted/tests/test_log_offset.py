# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import uuid

from cuopt_sh_client import CuOptServiceSelfHostClient
from cuopt_sh_client import cuopt_self_host_client as client_module


class _FakeResponse:
    def __init__(self, body, status_code=200):
        self._body = body
        self.status_code = status_code
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._body

    def raise_for_status(self):
        pass


class _FakeServer:
    """Serves /cuopt/log like the server: bytes from `frombyte` on."""

    def __init__(self, logs):
        self.logs = list(logs)
        self.req_logs = {}
        self.polls = []

    def post(self, url, **kwargs):
        req_id = str(uuid.uuid4())
        self.req_logs[req_id] = self.logs.pop(0)
        return _FakeResponse({"reqId": req_id})

    def get(self, url, params=None, **kwargs):
        req_id = url.rsplit("/", 1)[-1]
        if "/cuopt/log/" in url:
            log = self.req_logs[req_id]
            frombyte = params["frombyte"]
            self.polls.append((req_id, frombyte))
            nbytes = max(frombyte, len(log))
            return _FakeResponse(
                {"log": log[frombyte:].split("\n"), "nbytes": nbytes}
            )
        return _FakeResponse({"response": {"solver_response": {}}})

    def delete(self, url, **kwargs):
        return _FakeResponse({})


def test_log_callback_gets_full_log_of_each_request(monkeypatch):
    server = _FakeServer(["first job line\nsecond line\n", "job 2\n"])
    monkeypatch.setattr(client_module.requests, "post", server.post)
    monkeypatch.setattr(client_module.requests, "get", server.get)
    monkeypatch.setattr(client_module.requests, "delete", server.delete)

    client = CuOptServiceSelfHostClient(
        polling_interval=0, result_type=client_module.mime_type.JSON
    )
    for expected in (["first job line", "second line"], ["job 2"]):
        lines = []
        client.get_LP_solve(
            {"maximize": False},
            response_type="dict",
            logging_callback=lines.extend,
        )
        assert [line for line in lines if line] == expected

    # Every request reads its own log from the start.
    for req_id in server.req_logs:
        first = next(fb for rid, fb in server.polls if rid == req_id)
        assert first == 0
