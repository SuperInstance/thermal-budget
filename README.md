# thermal-budget

> **Device-aware agent slot allocation. Thread-safe. stdlib-only.**

`thermal-budget` manages compute budgets across GPU, CPU, iGPU, and NPU devices for agent swarms. It tracks per-device utilization, supports graceful parent-to-child slot handoff, and never exceeds thermal limits.

## Installation

```bash
pip install thermal-budget
```

Or from source:

```bash
git clone https://github.com/SuperInstance/thermal-budget.git
cd thermal-budget
pip install -e .
```

## Quickstart

```python
from thermal_budget import ThermalBudget, DeviceType

# Create budget with defaults (GPU=9, CPU=36, iGPU=14, NPU=6)
tb = ThermalBudget()

# Allocate an agent to GPU
tb.allocate("agent-1", DeviceType.GPU)

# Check if there's room for one more
tb.can_spawn(DeviceType.GPU)  # True (8/9 left)

# Spawn with automatic fallback to CPU if GPU is full
ok, device = tb.spawn_with_thermal_check("agent-2", DeviceType.GPU)
# → (True, DeviceType.GPU) or (True, DeviceType.CPU)

# Parent sacrifice: free parent's slot for a child
ok = tb.parent_sacrifice_before_spawn("parent-1", DeviceType.GPU)

# Check fleet-wide headroom
tb.thermal_headroom()  # 0.0 (empty) → 1.0 (full)
tb.can_breed(threshold=0.8)  # True if below 80% utilization

# Release when done
tb.release("agent-1")
```

## API Reference

### `DeviceType`

Enum of supported compute devices:

- `DeviceType.GPU`
- `DeviceType.CPU`
- `DeviceType.IGPU`
- `DeviceType.NPU`

### `ThermalBudget(budgets=None)`

| Method | Returns | Description |
|--------|---------|-------------|
| `allocate(agent_id, device)` | `bool` | Assign agent to device. Raises `ValueError` if already allocated. |
| `release(agent_id)` | `bool` | Free agent's slot. Returns `False` if not found. |
| `can_spawn(device)` | `bool` | Check if device has an open slot. |
| `spawn_with_thermal_check(agent_id, preferred, fallbacks=None)` | `(bool, DeviceType\|None)` | Try preferred device, then fallbacks. |
| `parent_sacrifice_before_spawn(parent_id, child_device)` | `bool` | Release parent to make room for child. Undo-safe. |
| `get_device(agent_id)` | `DeviceType\|None` | Query which device an agent occupies. |
| `thermal_headroom()` | `float` | Fleet-wide utilization [0, 1]. |
| `can_breed(threshold=0.8)` | `bool` | Whether headroom is below threshold. |
| `reset()` | `None` | Release all agents and clear state. |
| `device_budget(device)` | `DeviceBudget` | Get per-device stats. |

### `DeviceBudget`

| Property | Type | Description |
|----------|------|-------------|
| `device_type` | `DeviceType` | Which device. |
| `max_agents` | `int` | Slot ceiling. |
| `current_agents` | `int` | Live agents on this device. |
| `available` | `int` | Slots remaining. |
| `utilization` | `float` | `current / max` [0, 1]. |

## Default Budgets

| Device | Slots |
|--------|-------|
| GPU    | 9     |
| CPU    | 36    |
| iGPU   | 14    |
| NPU    | 6     |
| **Total** | **65** |

Override at initialization:

```python
from thermal_budget import ThermalBudget, DeviceType

tb = ThermalBudget(budgets={
    DeviceType.GPU: 4,
    DeviceType.CPU: 12,
})
```

## Thread Safety

All state mutations are protected by an internal `threading.Lock`. Safe to use from multiple threads or async worker pools.

## Development

```bash
pytest tests/ -v
```

## License

MIT
