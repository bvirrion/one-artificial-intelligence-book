"""Every number in the worked answers of Book 21, chapter 20 (Designing Multimodal Products): transcription capacity,
on-device and cloud latency for a voice assistant, telephone lines by the Erlang B formula, image and video
generation compute, visual search index sizes, document extraction cost and video indexing cost. The prompts'
assumptions are the defaults of each function."""
import math

PEAK = 1e15
HOUR_PRICE = 2.0


def accel_hours(flops, mfu=0.4):
    return flops / (mfu * PEAK) / 3600


# 1. A transcription service.
def transcription(hours=1e6, rtf=0.01, peak=3, window=30.0, overlap=5.0, kbps=32):
    per_hour = hours / (30 * 24)
    stretch = window / (window - overlap)
    busy = per_hour * rtf * stretch
    month_accel_h = hours * rtf * stretch
    return {"audio_per_hour": per_hour, "stretch": stretch, "busy": busy, "peak": busy * peak,
            "cost": month_accel_h * HOUR_PRICE, "per_audio_hour": month_accel_h * HOUR_PRICE / hours,
            "storage_tb": hours * kbps * 1e3 / 8 * 3600 / 1e12}


# 2. A voice assistant in a car.
def car_paths(endpoint_ms=300, asr_ms=100, prompt=500, device_params=3e9, device_flops=10e12, device_mfu=0.3,
              device_bw=60e9, rtt_ms=150, rtt_bad_ms=1000, cloud_prefill_ms=50, cloud_token_ms=20, tts_ms=100):
    device_prefill = 2 * device_params * prompt / (device_flops * device_mfu) * 1e3
    device_token = 0.5 * device_params / device_bw * 1e3  # 4-bit weights read once per token
    device = endpoint_ms + asr_ms + device_prefill + device_token + tts_ms
    cloud = endpoint_ms + asr_ms + rtt_ms + cloud_prefill_ms + cloud_token_ms + tts_ms
    cloud_bad = cloud - rtt_ms + rtt_bad_ms
    return {"device_prefill": device_prefill, "device_token": device_token, "device_tps": 1e3 / device_token,
            "device": device, "cloud": cloud, "cloud_bad": cloud_bad, "weights_gb": 0.5 * device_params / 1e9}


# 3. A voice agent on the telephone.
def erlang_b(lines, load):
    """Chance a call finds every line busy."""
    b = 1.0
    for k in range(1, lines + 1):
        b = load * b / (k + load * b)
    return b


def phone(calls=2000, minutes=3.0, peak_share=0.15, blocking=0.01):
    load = calls * peak_share * minutes / 60
    n = 1
    while erlang_b(n, load) > blocking:
        n += 1
    return load, n, erlang_b(n, load)


def success_se(rate=0.85, scenarios=500):
    return math.sqrt(rate * (1 - rate) / scenarios)


# 4. A text-to-image service.
def text_to_image(images=5e6, steps=30, guidance=2, step_tflops=4.0, peak=2, fast_steps=4):
    per = steps * guidance * step_tflops * 1e12
    seconds = per / (0.4 * PEAK)
    accel_h = images * seconds / 3600
    fast = fast_steps * step_tflops * 1e12
    return {"tflops": per / 1e12, "seconds": seconds, "accel_h": accel_h, "busy": accel_h / 24,
            "peak": accel_h / 24 * peak, "cents": seconds * HOUR_PRICE / 3600 * 100, "speedup": per / fast,
            "month": accel_h * 30 * HOUR_PRICE}


# 5. Visual search over a catalogue.
def visual_index(items=50e6, dim=512, pq_bytes=64, new=5e5, encoder_gflops=17.5):
    return {"fp16_gb": items * dim * 2 / 1e9, "pq_gb": items * pq_bytes / 1e9,
            "new_accel_s": new * encoder_gflops * 1e9 / (0.4 * PEAK),
            "full_accel_h": accel_hours(items * encoder_gflops * 1e9)}


def recall_se(recall=0.8, queries=1000):
    return math.sqrt(recall * (1 - recall) / queries)


# 6. Document understanding: invoices.
def invoices(pages=3e6, tokens_in=1500, tokens_out=300, p_in=1.0, p_out=4.0, lines=8, line_acc=0.98):
    page = (tokens_in * p_in + tokens_out * p_out) / 1e6
    return {"page_cents": page * 100, "month": page * pages, "all_lines": line_acc**lines}


# 7. Video understanding.
def video_index(hours=1e6, fps=1.0, shot_fps=0.3, encoder_gflops=17.5, dim=512, rtf=0.002, daily=1e4, shot_s=4.0,
                vlm=7e9, caption_in=1000, caption_out=60):
    frames = hours * 3600 * fps
    full = accel_hours(frames * encoder_gflops * 1e9)
    shots = accel_hours(hours * 3600 * shot_fps * encoder_gflops * 1e9)
    asr = hours * rtf
    return {"frames": frames, "full_h": full, "full_cost": full * HOUR_PRICE, "shot_h": shots,
            "asr_h": asr, "emb_tb": frames * dim * 2 / 1e12, "shot_emb_tb": hours * 3600 * shot_fps * dim * 2 / 1e12,
            "daily_h": (shots + asr) * daily / hours, "shots": hours * 3600 / shot_s,
            "caption_h": accel_hours(hours * 3600 / shot_s * 2 * vlm * (caption_in + caption_out))}


# 8. Short-clip generation.
def clip_tokens(seconds=5, fps=24, height=720, width=1280, t_down=4, s_down=8, patch=2):
    frames = seconds * fps // t_down
    per_frame = (height // s_down // patch) * (width // s_down // patch)
    return frames, per_frame, frames * per_frame


def dit_step(tokens=108_000, params=2e9, layers=30, width=2048):
    """FLOPs of one forward pass of a diffusion transformer with full attention: the linear layers, 2 N n, and the
    attention scores and their weighted sum, 4 n^2 d per layer."""
    linear = 2 * params * tokens
    attention = 4 * tokens**2 * width * layers
    return linear, attention, linear + attention


def clip_service(clips=2e5, steps=50, guidance=2, step_pflops=None, group=8, fast_steps=8):
    if step_pflops is None:
        step_pflops = dit_step()[2] / 1e15
    per = steps * guidance * step_pflops * 1e15
    accel_s = per / (0.4 * PEAK)
    accel_h = clips * accel_s / 3600
    fast = fast_steps * step_pflops * 1e15
    return {"accel_s": accel_s, "group_s": accel_s / group, "accel_h": accel_h, "busy": accel_h / 24,
            "per_clip": accel_s * HOUR_PRICE / 3600, "speedup": per / fast}


# Rounds 4 and 5: the bottleneck and the failures, prompt by prompt.
def r1_diarise(longest_h=3.0, rtf=0.005, window_s=30.0, step_s=25.0):
    return {"windows": longest_h * 3600 / step_s, "diarise_s": longest_h * 3600 * rtf}


def r2_cached_prefill(user_tokens=30, device_params=3e9, device_flops=10e12, device_mfu=0.3):
    r = car_paths()
    prefill = 2 * device_params * user_tokens / (device_flops * device_mfu) * 1e3
    return {"prefill_ms": prefill, "device_ms": r["device"] - r["device_prefill"] + prefill}


def wake_hours(rate_per_h=0.1, events=100):
    return events / rate_per_h


def r3_turn(endpoint_ms=300, asr_ms=100, line_ms=100, first_token_ms=200, tts_ms=100):
    return endpoint_ms + asr_ms + line_ms + first_token_ms + tts_ms


def erlang_c(agents, load):
    """Chance a call must wait, with `agents` staff and `load` erlangs."""
    b = erlang_b(agents, load)
    return agents * b / (agents - load * (1 - b))


def r3_staff(calls=2000, handover=0.2, minutes=4.0, peak_share=0.15, wait=0.2):
    load = calls * handover * peak_share * minutes / 60
    n = math.ceil(load) + 1
    while erlang_c(n, load) > wait:
        n += 1
    return {"load": load, "staff": n, "p_wait": erlang_c(n, load), "day_h": calls * handover * minutes / 60}


def r4_queue(images=5e6, peak=2, batch=8, batch_s=4.8, utilisation=0.8):
    rate = images / 86_400 * peak
    per_accel = batch / batch_s
    return {"peak_rate": rate, "per_accel": per_accel, "at_capacity": rate / per_accel,
            "fleet": rate / per_accel / utilisation}


def r5_search(queries=2e6, peak=3, items=50e6, pq_bytes=64, gb_s=10.0, probe=0.01, encoder_gflops=17.5):
    qps = queries / 86_400 * peak
    scan_s = items * pq_bytes / (gb_s * 1e9)
    return {"qps": qps, "scan_ms": scan_s * 1e3, "probe_ms": probe * scan_s * 1e3,
            "encoder_accel": qps * encoder_gflops * 1e9 / (0.4 * PEAK)}


def r6_queue(pages=3e6, fail=0.15, seconds=60, month_h=160):
    queued = pages * fail
    hours = queued * seconds / 3600
    return {"queued": queued, "hours": hours, "people": hours / month_h}


def r7_index(hours=1e6, shot_fps=0.3, pq_bytes=64, shards=4):
    vectors = hours * 3600 * shot_fps
    return {"vectors": vectors, "pq_gb": vectors * pq_bytes / 1e9, "shard_gb": vectors * pq_bytes / 1e9 / shards}


def r8_queue(clips=2e5, peak=2, peak_h=4, group=8):
    s = clip_service()
    rate = clips / 86_400
    groups_avg = rate * s["group_s"]
    backlog = (peak - 1) * rate * peak_h * 3600
    return {"rate": rate, "peak_rate": rate * peak, "groups_avg": groups_avg, "groups_peak": groups_avg * peak,
            "accel_peak": groups_avg * peak * group, "backlog": backlog}


def r8_variants():
    ten = dit_step(tokens=216_000)[2] / dit_step()[2]
    quarter = dit_step(tokens=27_000)[2]
    return {"ten_ratio": ten, "preview_pf": quarter / 1e15, "preview_ratio": dit_step()[2] / quarter,
            "preview_s": 8 * quarter / (8 * 0.4 * PEAK)}
