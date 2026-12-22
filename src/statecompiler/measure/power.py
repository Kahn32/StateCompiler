"""Parse CPU/GPU rail estimates from the locally probed powermetrics text format."""

import math
import re
import subprocess
import tempfile


def parse_samples(text):
    records = []
    elapsed = None
    cpu = gpu = None
    end = 0.0
    for line in text.splitlines():
        match = re.search(r"([\d.]+)\s*ms elapsed", line)
        if match:
            if elapsed is not None:
                if cpu is None or gpu is None:
                    raise ValueError("Power sample is missing a CPU or GPU rail")
                records.append({"start": end, "end": end + elapsed, "watts": cpu + gpu})
                end += elapsed
            elapsed, cpu, gpu = float(match[1]) / 1000, None, None
        power = re.match(r"\s*(CPU|GPU) Power:\s*([\d.]+)\s*(mW|W)\s*$", line)
        if power:
            value = float(power[2]) / (1000 if power[3] == "mW" else 1)
            if power[1] == "CPU":
                cpu = value
            else:
                gpu = value
    if elapsed is not None:
        if cpu is None or gpu is None:
            raise ValueError("Power sample is missing a CPU or GPU rail")
        records.append({"start": end, "end": end + elapsed, "watts": cpu + gpu})
    if not records or any(
        r["end"] <= r["start"] or not math.isfinite(r["watts"]) for r in records
    ):
        raise ValueError(
            "Unsupported or empty power output. Inspect the saved raw probe before using energy values."
        )
    return records


def integrate(samples, start, end):
    if not 0 <= start < end:
        raise ValueError("Invalid integration interval")
    covered, joules = 0.0, 0.0
    for sample in samples:
        overlap = max(0, min(end, sample["end"]) - max(start, sample["start"]))
        joules += overlap * sample["watts"]
        covered += overlap
    if covered < (end - start) * 0.99:
        raise ValueError("Power samples do not cover the workload window")
    return joules


def start_sampler(seconds):
    # A finite sample count guarantees the privileged subprocess exits itself.
    count = math.ceil(seconds * 10)
    output = tempfile.TemporaryFile()
    process = subprocess.Popen(
        [
            "sudo",
            "-n",
            "/usr/bin/powermetrics",
            "--samplers",
            "cpu_power,gpu_power",
            "-i",
            "100",
            "-n",
            str(count),
            "-b",
            "0",
        ],
        stdout=output,
        stderr=subprocess.PIPE,
    )
    process.power_output = output
    return process


def finish_sampler(process, seconds, raw_path=None):
    _, stderr = process.communicate(timeout=seconds + 60)
    process.power_output.seek(0)
    stdout = process.power_output.read()
    process.power_output.close()
    if process.returncode:
        raise RuntimeError(stderr.decode(errors="replace").strip())
    text = stdout.decode(errors="replace")
    if raw_path is not None:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(text)
    return text, parse_samples(text)
