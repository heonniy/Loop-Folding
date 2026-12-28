"""median GPU time of a graph of n repeats, us per repeat"""
import statistics as st
import torch


def ev(f, n=20):
    f(); G = torch.cuda.CUDAGraph()
    with torch.cuda.graph(G):
        for _ in range(n): f()
    for _ in range(5): G.replay()
    x, y, t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), []
    for _ in range(11): x.record(); G.replay(); y.record(); y.synchronize(); t.append(x.elapsed_time(y) / n * 1e3)
    return st.median(t)
