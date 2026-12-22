# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Losses are averaged across ranks correctly if a stream has no data on some of them."""

import datetime
import math
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from weathergen.utils.train_logger import prepare_losses_for_logging


def _worker(rank: int, port: int, results):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=datetime.timedelta(seconds=30))
    try:
        value = torch.tensor(1.0 + 2 * rank)
        # stream A has no data on rank 1 in the first step
        first = {"B": {"mse": value.clone()}}
        if rank == 0:
            first = {"A": {"mse": value.clone()}} | first
        second = {"A": {"mse": value.clone()}, "B": {"mse": float(value)}}
        results[rank] = prepare_losses_for_logging(
            [value, value.clone()], [first, second], [{}, {}]
        )
    finally:
        dist.destroy_process_group()


def test_losses_with_stream_missing_on_one_rank():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    results = mp.Manager().dict()
    mp.spawn(_worker, args=(port, results), nprocs=2)
    for rank in range(2):
        loss, losses_all, _ = results[rank]
        assert loss == [2.0, 2.0]
        a, b = (next(v for k, v in losses_all.items() if s in k) for s in ("A", "B"))
        assert math.isnan(a[0]) and a[1] == 2.0
        assert b == [2.0, 2.0]
