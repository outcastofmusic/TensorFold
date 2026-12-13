"""TENSORFOLD_FILL_GATHER_MS: an idle worker holds its first request so a burst's prompts start in one pass."""

import threading
import time

import pytest

from tensorfold.cuda.scheduler import Scheduler
from tensorfold.families.qwen4_exp.cuda.prompt_plan import fill_gather_s


class Recorder:
    """A decoder that ends every admitted request in the next round and records how many each round started."""

    def __init__(self):
        self.pending, self.starts = [], []

    def live(self):
        return len(self.pending)

    def admit(self, stream):
        self.pending.append(stream)

    def round(self):
        started, self.pending = self.pending, []
        self.starts.append(len(started))
        for s in started:
            s.done = True
        return started

    def finish(self, done):
        pass

    def drop(self):
        return []


def burst(scheduler, count, gap_s):
    """``count`` requests, ``gap_s`` apart, each from its own thread as the HTTP server submits them."""

    threads = [threading.Thread(target=scheduler.submit, args=([1, 2, 3], 1, None, False, lambda new: None))
               for _ in range(count)]
    for t in threads:
        t.start()
        time.sleep(gap_s)
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()


def test_without_a_gather_the_first_request_of_a_burst_starts_alone():
    decoder = Recorder()
    scheduler = Scheduler(decoder, max_streams=8)
    try:
        burst(scheduler, 4, 0.02)
    finally:
        scheduler.close()
    assert decoder.starts[0] == 1 and sum(decoder.starts) == 4


def test_a_gather_window_starts_the_whole_burst_in_one_round():
    decoder = Recorder()
    scheduler = Scheduler(decoder, max_streams=8, gather_s=0.5)
    try:
        burst(scheduler, 4, 0.02)
    finally:
        scheduler.close()
    assert decoder.starts == [4]


def test_the_gather_ends_once_every_lane_has_a_request():
    decoder = Recorder()
    scheduler = Scheduler(decoder, max_streams=4, gather_s=30.0)
    t0 = time.monotonic()
    try:
        burst(scheduler, 4, 0.0)
    finally:
        scheduler.close()
    assert decoder.starts == [4] and time.monotonic() - t0 < 10


def test_a_lone_request_waits_the_window_and_no_longer():
    decoder = Recorder()
    scheduler = Scheduler(decoder, max_streams=8, gather_s=0.2)
    try:
        t0 = time.monotonic()
        burst(scheduler, 1, 0.0)
        spent = time.monotonic() - t0
    finally:
        scheduler.close()
    assert decoder.starts == [1] and 0.2 <= spent < 2.0


@pytest.mark.parametrize("value,seconds", [("", 0.0), ("0", 0.0), ("10", 0.01), ("100", 0.1)])
def test_the_window_reads_milliseconds(value, seconds, monkeypatch):
    monkeypatch.setenv("TENSORFOLD_FILL_GATHER_MS", value)
    assert fill_gather_s() == seconds


@pytest.mark.parametrize("value", ["101", "-1", "5ms", "0.5"])
def test_a_bad_window_stops_the_start(value, monkeypatch):
    monkeypatch.setenv("TENSORFOLD_FILL_GATHER_MS", value)
    with pytest.raises(ValueError, match="TENSORFOLD_FILL_GATHER_MS"):
        fill_gather_s()
