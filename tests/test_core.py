"""Tests for thermal_budget.core."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from thermal_budget import DeviceType, ThermalBudget


class TestDeviceBudget:
    def test_utilization_empty(self):
        tb = ThermalBudget()
        db = tb.device_budget(DeviceType.GPU)
        assert db.utilization == 0.0
        assert db.available == 9

    def test_utilization_half(self):
        tb = ThermalBudget()
        tb.allocate("a1", DeviceType.GPU)
        tb.allocate("a2", DeviceType.GPU)
        db = tb.device_budget(DeviceType.GPU)
        assert db.utilization == 2 / 9
        assert db.available == 7

    def test_utilization_full(self):
        tb = ThermalBudget()
        for i in range(9):
            tb.allocate(f"a{i}", DeviceType.GPU)
        db = tb.device_budget(DeviceType.GPU)
        assert db.utilization == 1.0
        assert db.available == 0

    def test_repr(self):
        tb = ThermalBudget()
        db = tb.device_budget(DeviceType.CPU)
        assert "cpu" in repr(db).lower()
        assert "36" in repr(db)


class TestAllocation:
    def test_allocate_success(self):
        tb = ThermalBudget()
        assert tb.allocate("agent-1", DeviceType.GPU) is True
        assert tb.total_current == 1
        assert tb.get_device("agent-1") == DeviceType.GPU

    def test_allocate_duplicate_raises(self):
        tb = ThermalBudget()
        tb.allocate("agent-1", DeviceType.GPU)
        with pytest.raises(ValueError, match="already allocated"):
            tb.allocate("agent-1", DeviceType.CPU)

    def test_allocate_exhausted(self):
        tb = ThermalBudget()
        for i in range(9):
            tb.allocate(f"a{i}", DeviceType.GPU)
        assert tb.allocate("overflow", DeviceType.GPU) is False

    def test_release(self):
        tb = ThermalBudget()
        tb.allocate("a1", DeviceType.GPU)
        assert tb.release("a1") is True
        assert tb.total_current == 0
        assert tb.get_device("a1") is None

    def test_release_unknown(self):
        tb = ThermalBudget()
        assert tb.release("nobody") is False

    def test_can_spawn(self):
        tb = ThermalBudget()
        assert tb.can_spawn(DeviceType.GPU) is True
        for i in range(9):
            tb.allocate(f"a{i}", DeviceType.GPU)
        assert tb.can_spawn(DeviceType.GPU) is False


class TestFallback:
    def test_spawn_preferred(self):
        tb = ThermalBudget()
        ok, device = tb.spawn_with_thermal_check("a1", DeviceType.GPU)
        assert ok is True
        assert device == DeviceType.GPU

    def test_spawn_fallback(self):
        tb = ThermalBudget()
        for i in range(9):
            tb.allocate(f"fill-g{i}", DeviceType.GPU)
        ok, device = tb.spawn_with_thermal_check("new-agent", DeviceType.GPU)
        assert ok is True
        assert device == DeviceType.CPU  # falls back

    def test_spawn_all_full(self):
        tb = ThermalBudget()
        # Fill everything
        for i in range(9):
            tb.allocate(f"g{i}", DeviceType.GPU)
        for i in range(36):
            tb.allocate(f"c{i}", DeviceType.CPU)
        for i in range(14):
            tb.allocate(f"i{i}", DeviceType.IGPU)
        for i in range(6):
            tb.allocate(f"n{i}", DeviceType.NPU)
        ok, device = tb.spawn_with_thermal_check("overflow", DeviceType.GPU)
        assert ok is False
        assert device is None


class TestParentSacrifice:
    def test_sacrifice_makes_room(self):
        tb = ThermalBudget()
        tb.allocate("parent", DeviceType.GPU)
        for i in range(8):
            tb.allocate(f"g{i}", DeviceType.GPU)
        # GPU full at 9/9
        assert tb.can_spawn(DeviceType.GPU) is False
        # Sacrifice parent (on GPU) → slot opens on GPU
        assert tb.parent_sacrifice_before_spawn("parent", DeviceType.GPU) is True
        assert tb.get_device("parent") is None
        # Now child can be allocated
        assert tb.allocate("child", DeviceType.GPU) is True
        assert tb.get_device("child") == DeviceType.GPU

    def test_sacrifice_undo_if_still_full(self):
        tb = ThermalBudget()
        tb.allocate("parent", DeviceType.CPU)
        for i in range(9):
            tb.allocate(f"g{i}", DeviceType.GPU)
        # Fill CPU too
        for i in range(36):
            tb.allocate(f"c{i}", DeviceType.CPU)
        # Child wants GPU, parent is on CPU — both full
        assert tb.parent_sacrifice_before_spawn("parent", DeviceType.GPU) is False
        # Parent should be restored
        assert tb.get_device("parent") == DeviceType.CPU

    def test_sacrifice_parent_not_allocated(self):
        tb = ThermalBudget()
        for i in range(9):
            tb.allocate(f"g{i}", DeviceType.GPU)
        assert tb.parent_sacrifice_before_spawn("nobody", DeviceType.GPU) is False


class TestThermalHeadroom:
    def test_empty(self):
        tb = ThermalBudget()
        assert tb.thermal_headroom() == 0.0

    def test_half_full(self):
        tb = ThermalBudget()
        for i in range(32):  # 32 / 65 ≈ 0.49
            tb.allocate(f"a{i}", DeviceType.CPU)
        assert tb.thermal_headroom() == pytest.approx(32 / 65, abs=0.01)

    def test_can_breed(self):
        tb = ThermalBudget()
        assert tb.can_breed() is True
        # Fill GPU + CPU to get close to threshold
        # 9 GPU + 36 CPU = 45 / 65 = 0.69
        for i in range(9):
            tb.allocate(f"g{i}", DeviceType.GPU)
        for i in range(36):
            tb.allocate(f"c{i}", DeviceType.CPU)
        assert tb.can_breed(threshold=0.8) is True
        # Fill iGPU (14) → total 59 / 65 = 0.907
        for i in range(14):
            tb.allocate(f"i{i}", DeviceType.IGPU)
        assert tb.can_breed(threshold=0.8) is False
        assert tb.can_breed(threshold=0.95) is True


class TestThreadSafety:
    def test_concurrent_allocations(self):
        tb = ThermalBudget()

        def worker(n):
            tb.allocate(f"a{n}", DeviceType.CPU)

        with ThreadPoolExecutor(max_workers=50) as exe:
            list(exe.map(worker, range(50)))

        assert tb.total_current == 36  # capped by CPU max
        # Only 36 should have succeeded, rest are on other devices or rejected
        cpu_db = tb.device_budget(DeviceType.CPU)
        assert cpu_db.current_agents == 36

    def test_concurrent_alloc_and_release(self):
        tb = ThermalBudget()
        # Pre-fill
        for i in range(20):
            tb.allocate(f"a{i}", DeviceType.CPU)

        def flip(n):
            if n % 2 == 0:
                tb.release(f"a{n}")
            else:
                tb.allocate(f"b{n}", DeviceType.CPU)

        with ThreadPoolExecutor(max_workers=20) as exe:
            list(exe.map(flip, range(20)))

        assert tb.total_current <= 36
        cpu_db = tb.device_budget(DeviceType.CPU)
        assert cpu_db.current_agents <= 36

    def test_spawn_with_thermal_check_race(self):
        tb = ThermalBudget()
        results = []
        lock = threading.Lock()

        def worker(n):
            ok, device = tb.spawn_with_thermal_check(f"a{n}", DeviceType.GPU)
            with lock:
                results.append((ok, device))

        with ThreadPoolExecutor(max_workers=20) as exe:
            list(exe.map(worker, range(20)))

        successes = [r for r in results if r[0]]
        gpu_successes = [r for r in results if r[1] == DeviceType.GPU]
        cpu_successes = [r for r in results if r[1] == DeviceType.CPU]
        assert len(successes) == 20  # all unique agents succeed
        assert len(gpu_successes) == 9  # GPU max
        assert len(cpu_successes) == 11  # remainder fall back
        gpu_db = tb.device_budget(DeviceType.GPU)
        assert gpu_db.current_agents == 9
        cpu_db = tb.device_budget(DeviceType.CPU)
        assert cpu_db.current_agents == 11


class TestReset:
    def test_reset(self):
        tb = ThermalBudget()
        tb.allocate("a1", DeviceType.GPU)
        tb.allocate("a2", DeviceType.CPU)
        tb.reset()
        assert tb.total_current == 0
        assert tb.get_device("a1") is None


class TestCustomBudgets:
    def test_custom_budgets(self):
        custom = {
            DeviceType.GPU: 2,
            DeviceType.CPU: 4,
        }
        tb = ThermalBudget(budgets=custom)
        assert tb.total_max == 6
        assert tb.device_budget(DeviceType.GPU).max_agents == 2
