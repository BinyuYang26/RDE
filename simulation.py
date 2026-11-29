import heapq
import math

import numpy as np


HOUR_S = 3600.0


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(name + " must be an integer")
    if value < minimum:
        raise ValueError(name + " must be at least " + str(minimum))
    return int(value)


def _stationary_distribution(lambda_h, mu_h, capacity):
    log_weights = np.arange(capacity + 1) * (math.log(lambda_h) - math.log(mu_h))
    weights = np.exp(log_weights - log_weights.max())
    return weights / weights.sum()


def _rng(seed, scenario_index, replication, day_id, stream_id):
    entropy = [seed, 20261026, 1, scenario_index, replication, 2, day_id, stream_id]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


class PriorityReservoir:
    def __init__(self, capacity):
        self.capacity = capacity
        self.heap = []

    def update(self, rows):
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
        if not len(rows):
            return
        if len(self.heap) == self.capacity:
            rows = rows[rows[:, 4] <= -self.heap[0][0]]
        for day, arrival_id, arrival, departure, priority in rows:
            entry = (-float(priority), -int(day), -int(arrival_id),
                     float(arrival), float(departure))
            if len(self.heap) < self.capacity:
                heapq.heappush(self.heap, entry)
            elif entry > self.heap[0]:
                heapq.heapreplace(self.heap, entry)

    def samples(self):
        rows = np.array([
            [-day, -arrival_id, arrival, departure, -priority]
            for priority, day, arrival_id, arrival, departure in self.heap
        ], dtype=np.float64).reshape(-1, 5)
        if len(rows):
            rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
        return rows


def _process_hour(times_s, is_return, initial_inventory, capacity, priorities, day_id):
    inventory = initial_inventory
    placeholders = initial_inventory
    arrival_times = []
    arrival_ids = []
    departure_times = []
    pickups = 0
    for event_id, (time_s, returning) in enumerate(zip(times_s, is_return)):
        if time_s >= HOUR_S:
            break
        if returning:
            if inventory < capacity:
                inventory += 1
                arrival_times.append(time_s)
                arrival_ids.append(event_id)
        else:
            if inventory:
                inventory -= 1
                pickups += 1
                if placeholders:
                    placeholders -= 1
                else:
                    departure_times.append(time_s)
    completed = len(departure_times)
    rows = np.empty((completed, 5), dtype=np.float64)
    rows[:, 0] = day_id
    rows[:, 1] = arrival_ids[:completed]
    rows[:, 2] = arrival_times[:completed]
    rows[:, 3] = departure_times
    rows[:, 4] = priorities[arrival_ids[:completed]]
    return rows, len(arrival_times), pickups


def simulate_dataset(scenario_index, replication, seed=42, target_samples=5000,
                     max_hours=100000):
    scenario_index = _integer(scenario_index, "scenario_index")
    if scenario_index > 9:
        raise ValueError("scenario_index must be between 0 and 9")
    replication = _integer(replication, "replication")
    seed = _integer(seed, "seed")
    target_samples = _integer(target_samples, "target_samples", 1)
    max_hours = _integer(max_hours, "max_hours", 1)
    lambda_h, mu_h, capacity = 100.0, float(105 + 10 * scenario_index), 20
    cdf = np.cumsum(_stationary_distribution(lambda_h, mu_h, capacity))
    cdf[-1] = 1.0
    reservoir = PriorityReservoir(target_samples)
    raw_dropoffs = raw_pickups = 0
    for day in range(1, max_hours + 1):
        initial_rng = _rng(seed, scenario_index, replication, day, 0)
        event_rng = _rng(seed, scenario_index, replication, day, 1)
        initial_inventory = int(np.searchsorted(cdf, initial_rng.random(), side="right"))
        event_count = int(event_rng.poisson(lambda_h + mu_h))
        times_s = event_rng.random(event_count) * HOUR_S
        times_s.sort()
        is_return = event_rng.random(event_count) < lambda_h / (lambda_h + mu_h)
        priorities = _rng(seed, scenario_index, replication, day, 3).random(event_count)
        rows, dropoffs, pickups = _process_hour(
            times_s, is_return, initial_inventory, capacity, priorities, day
        )
        raw_dropoffs += dropoffs
        raw_pickups += pickups
        reservoir.update(rows)
        if len(reservoir.heap) == target_samples:
            break
    if len(reservoir.heap) < target_samples:
        raise RuntimeError("Insufficient complete GVST observations within max_hours")
    tie_adjusted = bool(raw_dropoffs == raw_pickups)
    adjusted_pickups = raw_pickups + int(tie_adjusted)
    exposure_s = day * HOUR_S
    samples = reservoir.samples()
    stats = {
        "observed_lambda_s": float(raw_dropoffs / exposure_s),
        "observed_mu_s": float(adjusted_pickups / exposure_s),
    }
    return {
        "y_s": samples[:, 3] - samples[:, 2],
        "stats": stats,
    }
