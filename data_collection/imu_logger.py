"""
Receive BMI160 accelerometer + gyroscope data from the Portenta H7 over Bluetooth and save it as CSV.
Requires: pip install bleak

Usage:
    python imu_logger.py walking          # record until Ctrl+C
    python imu_logger.py running 60       # record for 60 s, then stop

Output file: <activity>_<date>_<time>.csv
Columns: t_ms, ax, ay, az (m/s^2), gx, gy, gz (rad/s), label
"""

import asyncio
import csv
import math
import struct
import sys
from datetime import datetime

from bleak import BleakClient, BleakScanner

DEVICE_NAME = "IMU-Logger"
SERVICE_UUID = "12345678-1234-1234-1234-123456789ac0"
IMU_CHAR_UUID = "12345678-1234-1234-1234-123456789ac1"

# Must match the ranges set in the firmware
ACC_SCALE = 9.80665 / 4096.0                    # ±8g -> m/s^2
GYR_SCALE = (1.0 / 16.4) * math.pi / 180.0      # ±2000°/s -> rad/s

PACKET_FORMAT = "<I6h"   # uint32 timestamp (ms) + 6 x int16
PACKET_SIZE = struct.calcsize(PACKET_FORMAT)
SAMPLE_PERIOD_MS = 50    # 20 Hz


def is_target(device, adv):
    uuids = [u.lower() for u in (adv.service_uuids or [])]
    return SERVICE_UUID in uuids or adv.local_name == DEVICE_NAME


async def record(label, duration):
    print(f"Scanning for {DEVICE_NAME} (up to 20 s)...")
    device = await BleakScanner.find_device_by_filter(is_target, timeout=20)
    if device is None:
        print("Device not found. Check that the board is powered, the LED is green, and no other program is connected to it.")
        return

    filename = f"{label}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    stats = {"rows": 0, "first_t": None, "last_t": None, "gaps": 0}

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_ms", "ax", "ay", "az", "gx", "gy", "gz", "label"])

        def on_packet(_, data):
            if len(data) < PACKET_SIZE:
                return
            t, ax, ay, az, gx, gy, gz = struct.unpack(PACKET_FORMAT, bytes(data[:PACKET_SIZE]))
            if stats["last_t"] is not None and t - stats["last_t"] > SAMPLE_PERIOD_MS * 1.5:
                stats["gaps"] += 1
            if stats["first_t"] is None:
                stats["first_t"] = t
            stats["last_t"] = t
            stats["rows"] += 1
            writer.writerow([
                t,
                f"{ax * ACC_SCALE:.3f}", f"{ay * ACC_SCALE:.3f}", f"{az * ACC_SCALE:.3f}",
                f"{gx * GYR_SCALE:.4f}", f"{gy * GYR_SCALE:.4f}", f"{gz * GYR_SCALE:.4f}",
                label,
            ])

        try:
            async with BleakClient(device) as client:
                await client.start_notify(IMU_CHAR_UUID, on_packet)
                if duration:
                    print(f"Connected. Recording '{label}' for {duration} s.")
                else:
                    print(f"Connected. Recording '{label}', press Ctrl+C to stop.")

                elapsed = 0
                while client.is_connected and (not duration or elapsed < duration):
                    await asyncio.sleep(1)
                    elapsed += 1
                    print(f"\rRecorded {elapsed} s, {stats['rows']} rows", end="", flush=True)

                if not client.is_connected:
                    print("\nBluetooth connection lost.")
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            f.flush()

    print()
    rows = stats["rows"]
    if rows > 1:
        seconds = (stats["last_t"] - stats["first_t"]) / 1000.0
        rate = (rows - 1) / seconds if seconds > 0 else 0
        print(f"Saved {filename}")
        print(f"{rows} rows, {seconds:.1f} s, actual sample rate {rate:.1f} Hz, {stats['gaps']} gaps (dropped packets)")
    else:
        print(f"No data received ({filename} contains only the header).")


def main():
    if len(sys.argv) < 2:
        print("Usage: python imu_logger.py <activity> [seconds]")
        print("Example: python imu_logger.py walking 60")
        return
    label = sys.argv[1]
    duration = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    try:
        asyncio.run(record(label, duration))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
