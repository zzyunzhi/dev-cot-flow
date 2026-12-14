"""Measure CPU tensor allocation peaks for the archived actors and samplers.

Run with python3.12 -B profile_space.py /path/to/color /path/to/sat
where the arguments are the extracted search-behavior and construction-refinement
archives, respectively. Uses CPU PyTorch 2.9.1 and one thread. The first dense
40-variable input, seed 11, final GRPO checkpoints and one board per batch are
fixed. Each child Python process loads one domain's identically named modules.

new_peak_B is the maximum cumulative signed byte count in CPU Kineto [memory]
events during one function call. It includes live outputs and transient tensors,
excludes pre-existing parameters and inputs, and is not RSS or reserved memory.
new_at_return_B is the final count with returned tensors still alive. For an actor
call, input_B includes relation IDs, board, clock and any explicit allowed mask.
For a rollout, input_B contains only raw edges or clauses. The standard coloring
sampler measure.trial retains draws and clocks, but no trajectory. score.trace
and evaluate.sample both save board history. Their optional probe additionally
captures per-site probabilities for learned order. Offline analysis is excluded.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve()
N, SEED, STEP = 40, 11, 2400
KEY = 70000000 + 1900000 * SEED + 30000 * N
POLICIES = {"fixed": "fixed-grpo", "order": "order-grpo", "refinement": "group2"}


def profile(domain):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(Path.cwd()))
    import train
    if domain == "color":
        import measure
        import score
        e = torch.tensor([json.loads(Path("forty.json").read_text())["dense"][0][2]])
        load = score.load
    else:
        import evaluate
        e = torch.tensor([json.loads(Path("formulas.json").read_text())[str(N)]["dense"][0]])
        load = evaluate.get
    relation = train.inputs(e, N)
    clock = torch.full((1,), 1 / N)
    assert relation.shape == (1, N, N)

    def measure_peak(f):
        with torch.autograd.profiler.profile(
            use_kineto=True, profile_memory=True, record_shapes=False
        ) as p:
            result = f()
        events = sorted(
            (event for event in p.kineto_results.events() if event.name() == "[memory]"),
            key=lambda event: event.start_ns(),
        )
        live = peak = 0
        for event in events:
            live += event.nbytes()
            peak = max(live, peak)
        assert peak >= live > 0, "Check CPU Kineto support and profiling events"
        return peak, live, result

    rows = []
    for policy, arm in POLICIES.items():
        net = load(arm, SEED, STEP)
        assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in net.parameters())
        weights = sum(p.nbytes for p in net.parameters())
        k = 3 if domain == "color" else 2
        board = torch.full((1, N), k, dtype=torch.long)
        if policy == "refinement":
            board.random_(k, generator=torch.Generator().manual_seed(KEY))
        board[:, 0] = 0
        inputs = [relation, board, clock]
        kwargs = {}
        if policy == "order":
            inputs.append(board == k)
        if policy == "fixed":
            kwargs["vertex"] = 1

        @torch.inference_mode()
        def forward():
            return net(*inputs, **kwargs)

        def record(name, calls, probe, supplied, run):
            peak, end, result = measure_peak(run)
            rows.append(dict(domain=domain, policy=policy, arm=arm, seed=SEED,
                             checkpoint=STEP, n=N, batch=1, function=name, calls=calls,
                             probe=probe, actor_weights_B=weights, input_B=supplied,
                             new_peak_B=peak, new_at_return_B=end,
                             torch_version=str(torch.__version__)))
            return result

        forward()  # Warm the CPU kernels before profiling.
        record("actor", 1, "", sum(x.nbytes for x in inputs), forward)
        expected = None
        if domain == "color":
            mode = score.mode(arm)
            for calls in ([N - 1, 8 * (N - 1), 320] if mode == "flow" else [N - 1]):
                outcome = record("measure.trial", calls, "", e.nbytes,
                                 lambda: measure.trial(net, mode, e, N, calls, KEY, "random"))
                if calls == N - 1:
                    expected = outcome
            trace = score.trace
            name = "score.trace"
        else:
            mode = evaluate.MODE[arm]
            trace = evaluate.sample
            name = "evaluate.sample"
        for probe in (False, True):
            run = record(name, N - 1, int(probe), e.nbytes,
                         lambda: trace(net, mode, e, N, KEY, probe))
            if expected is not None:
                assert torch.equal(expected, run[0])
            expected = run[0]
            assert run[1].shape == (1, N, N)
            assert bool(run[3]) == (probe and policy == "order")
    return rows


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python profile_space.py COLOR_DIR SAT_DIR")
    if sys.argv[1] == "--domain":
        print(json.dumps(profile(sys.argv[2])))
        return
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = []
    for domain, folder in zip(("color", "sat"), sys.argv[1:]):
        result = subprocess.check_output(
            [sys.executable, "-B", str(SCRIPT), "--domain", domain],
            cwd=Path(folder).resolve(), env=env, text=True,
        )
        rows.extend(json.loads(result))
    with SCRIPT.with_name("memory.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
