// IMU data logger: streams BMI160 accelerometer + gyroscope data over Bluetooth at 20 Hz.
// This is the firmware that was used to record the training data (the CSV files).
// On the Mac, run imu_logger.py to receive the data and save it as CSV, e.g.:
//     python imu_logger.py walking 120
//
// Wiring (Portenta pins counted from the USB end): pin 3 = 3V3, pin 4 = GND, pin 8 = SCL (D12), pin 9 = SDA (D11)
// Bluetooth device name: IMU-Logger
// Each notification is 16 bytes: uint32 timestamp (ms) + 6 x int16 raw values (ax, ay, az, gx, gy, gz).
// The scaling to m/s^2 and rad/s is done in imu_logger.py and must match the ranges set below.
//
// On-board LED: red = starting / IMU not found, green = waiting for a connection, blue = connected (streaming)
#include <Wire.h>
#include <ArduinoBLE.h>

BLEService imuService("12345678-1234-1234-1234-123456789ac0");
BLECharacteristic imuChar("12345678-1234-1234-1234-123456789ac1", BLERead | BLENotify, 16);

byte addr = 0x69;
unsigned long nextSample = 0;

void writeReg(byte reg, byte val) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

bool readRegs(byte reg, byte *buf, byte n) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  Wire.requestFrom((uint8_t)addr, (size_t)n);
  if (Wire.available() < n) return false;
  for (byte i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

bool findSensor() {
  byte id;
  addr = 0x69;
  if (readRegs(0x00, &id, 1) && id == 0xD1) return true;
  addr = 0x68;
  if (readRegs(0x00, &id, 1) && id == 0xD1) return true;
  return false;
}

void setLed(bool red, bool green, bool blue) {   // on-board LED is active low
  digitalWrite(LEDR, red ? LOW : HIGH);
  digitalWrite(LEDG, green ? LOW : HIGH);
  digitalWrite(LEDB, blue ? LOW : HIGH);
}

void setup() {
  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setLed(true, false, false);          // red: starting or error

  Serial.begin(115200);                // don't wait for the serial monitor, so it also runs on a power bank
  Wire.begin();

  while (!findSensor()) {
    Serial.println("BMI160 not found, retrying in 1 s");
    delay(1000);
  }
  writeReg(0x7E, 0xB6);   // soft reset
  delay(100);
  writeReg(0x7E, 0x11);   // accelerometer: normal mode
  delay(50);
  writeReg(0x7E, 0x15);   // gyroscope: normal mode
  delay(100);
  writeReg(0x41, 0x08);   // accelerometer range ±8 g
  writeReg(0x43, 0x00);   // gyroscope range ±2000 °/s
  delay(10);

  if (!BLE.begin()) {
    Serial.println("BLE failed to start");
    while (1);
  }
  BLE.setLocalName("IMU-Logger");
  BLE.setDeviceName("IMU-Logger");
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(imuChar);
  BLE.addService(imuService);
  BLE.advertise();
  Serial.println("BLE advertising as IMU-Logger");
}

void loop() {
  BLE.poll();
  bool connected = BLE.connected();
  setLed(false, !connected, connected);   // green: waiting, blue: connected

  unsigned long now = millis();
  if ((long)(now - nextSample) < 0) return;
  nextSample += 50;                       // 20 Hz with a fixed schedule (no drift)
  if ((long)(now - nextSample) > 0) nextSample = now + 50;

  if (!connected) return;

  byte raw[12];                           // gyro XYZ + accelerometer XYZ
  if (!readRegs(0x0C, raw, 12)) return;

  byte packet[16];
  uint32_t t = now;
  memcpy(packet, &t, 4);                  // timestamp (ms)
  memcpy(packet + 4, raw + 6, 6);         // ax, ay, az
  memcpy(packet + 10, raw, 6);            // gx, gy, gz
  imuChar.writeValue(packet, 16);
}
