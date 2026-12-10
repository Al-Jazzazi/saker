// SAKER motor receiver: same ESP-NOW receiver as SAKER_Receiver, but it drives the
// CubeMars AK10-9 (V3 driver, UART) instead of the bench servo.
// The sender (SAKER_Sender: 2 IMUs + gait FSM) sends ASSIST at each heel strike in
// RUN mode; this board moves the motor out along a smooth (minimum-jerk) path,
// brings it back, and returns to 0 deg then releases the motor if the link drops.
// ESP32 Dev Module / Arduino-ESP32 core 3.3.x.
//
// WIRING (same as AK10_9_ESP32_Swing.ino)
//   ESP32 D12 -> motor driver RX (serial pin 3)
//   ESP32 D13 <- motor driver TX (serial pin 2)
//   ESP32 GND -- motor driver GND (serial pin 1)
//
// Angles: the sender speaks the old servo frame (rest = 90). Here
// motor deg = (angle - 90) * MOTOR_SIGN, so the default assist (60) is -30 deg.
// The shaft position at power-up is 0 deg.
//
// Serial monitor (115200):  s = stop and release the motor,  g = hold 0 deg again.
// Bench measurement keys (both OFF after every reset; see laptop/bench_log.py):
//   m = toggle MOT lines: polls the driver (COMM_GET_VALUES) at 50 Hz, halfway
//       between position commands, and prints commanded vs measured angle,
//       velocity and current.   (m1 / m0 = on / off)
//   f = toggle fast start: a new ASSIST is sent to the motor at once instead of at
//       the next 20 ms motion tick.   (f1 / f0 = on / off)
// Every COMMAND received prints one "RXLAT,..." timing line (see printRxLat).
//
// Wi-Fi: joins the same phone hotspot as the sender (secrets.h = copy of the sender's),
// so both boards sit on the hotspot's channel. If the hotspot is not found it falls
// back to hopping channels until it hears the sender.
//
// Tabs: Protocol.h (packet format, identical copy in SAKER_Sender), secrets.h,
//       MotorFeedback.h (driver frame CRC + reply parser)
#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>
#include <string.h>
#include "Protocol.h"
#include "MotorFeedback.h"
#include "secrets.h"   // same phone-hotspot login as SAKER_Sender (not in git)

// ---- Motor (AK10-9, V3 driver serial protocol) ----
constexpr int MOTOR_RX_PIN = 13;                  // D13: wire to the driver's TX
constexpr int MOTOR_TX_PIN = 12;                  // D12: wire to the driver's RX
constexpr int LED_PIN = 2;
constexpr int MOTOR_SIGN = 1;                     // flip to -1 if the assist goes the wrong way
constexpr float DEG_MULTIPLIER = 1.0f;            // set to 9 if a 30 deg move gives ~3 deg
// Speed/accel caps for following the smooth path. Output deg/s = ERPM / 21 / 9 * 6.
constexpr int32_t TRACK_ERPM = 8000;              // ~250 deg/s cap
constexpr int32_t TRACK_ACCEL = 60000;            // ERPM/s
// Slow approach used when the motor is (re)armed, so it never snaps to 0.
constexpr int32_t ARM_ERPM = 1000;                // ~32 deg/s
constexpr int32_t ARM_ACCEL = 5000;
constexpr uint32_t ARM_SLOW_MS = 2500;
constexpr uint32_t MOTOR_SEND_MS = 20;            // resend the target so the driver keeps holding
const uint32_t BAUD_LIST[] = {921600, 115200, 460800, 230400, 1000000, 9600};
constexpr uint32_t FALLBACK_BAUD = 921600;

// ---- Motion (sender's frame: rest 90, every command clamped to 45..135 = +-45 deg) ----
constexpr float REST_ANGLE = 90;
constexpr float MIN_ANGLE = 45, MAX_ANGLE = 135;
constexpr uint32_t MOTION_UPDATE_MS = 20;
constexpr uint32_t ASSIST_HOLD_MS = 0;            // pause at the target before returning
constexpr uint16_t MIN_MOVE_MS = 200, MAX_MOVE_MS = 3000;
constexpr uint32_t STOP_RETURN_MS = 800;          // smooth return used by STOP and link loss

// ---- Link ----
constexpr uint32_t LINK_TIMEOUT_MS = 1250;        // no packet for this long: return to 0, release
constexpr uint32_t SCAN_DWELL_MS = 250;           // sender says HELLO every 100 ms while searching
constexpr uint8_t MAX_CHANNEL = 11;

struct RxItem {
  Packet packet;
  uint8_t mac[6];
  uint32_t us;  // micros() in the receive callback
};

// Motion: MOVING_OUT -> HOLDING -> RETURNING -> AT_REST (angles in the sender's frame).
// Declared up here so the Arduino builder's auto-generated prototypes can see it.
enum MotionState : uint8_t { AT_REST, MOVING_OUT, HOLDING, RETURNING };

struct Motion {
  MotionState state = AT_REST;
  float angle = REST_ANGLE;
  float fromAngle = REST_ANGLE, toAngle = REST_ANGLE;
  uint32_t startMs = 0, durationMs = 1;
  uint32_t holdUntilMs = 0;
  uint32_t returnMs = STOP_RETURN_MS;
};
Motion motion;

// ---------------------------------------------------------------------------
// AK10-9 driver: frame = 0xAA | len | cmd + data | CRC hi | CRC lo | 0xBB

enum : uint8_t {
  COMM_GET_VALUES = 0x45,
  COMM_SET_CURRENT = 0x47,   // current loop, A x1000
  COMM_SET_POS_SPD = 0x3C,   // position-speed loop
  COMM_SET_ORIGIN = 0x40,
};

HardwareSerial MotorSerial(2);
uint32_t motorBaud = FALLBACK_BAUD;
bool motorFound = false;

// Motor output state
bool motorOn = true;             // false = released (zero current)
bool releaseWhenAtRest = false;  // STOP / link loss: ease back to 0, then release
bool userReleased = false;       // 's' typed: stay released until 'g'
uint32_t armSlowUntilMs = 0;     // after (re)arming, approach 0 slowly
float motorTargetDeg = 0;
uint32_t lastMotorSendMs = 0;

void sendFrame(const uint8_t *payload, uint8_t len) {
  uint8_t frame[64];
  uint8_t i = 0;
  const uint16_t crc = crc16(payload, len);
  frame[i++] = 0xAA;
  frame[i++] = len;
  memcpy(&frame[i], payload, len);
  i += len;
  frame[i++] = crc >> 8;
  frame[i++] = crc & 0xFF;
  frame[i++] = 0xBB;
  MotorSerial.write(frame, i);
}

void putInt32(uint8_t *p, int32_t v) {
  p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v;
}

void setCurrent(float amps) {
  uint8_t p[5] = {COMM_SET_CURRENT};
  putInt32(&p[1], (int32_t)(amps * 1000.0f));
  sendFrame(p, 5);
}

void setPosSpd(float deg, int32_t erpm, int32_t accel) {
  uint8_t p[13] = {COMM_SET_POS_SPD};
  putInt32(&p[1], (int32_t)(deg * DEG_MULTIPLIER * 1000.0f));
  putInt32(&p[5], erpm);
  putInt32(&p[9], accel);
  sendFrame(p, 13);
}

void setOriginHere() {  // current shaft position = 0 deg (temporary, not saved)
  uint8_t p[2] = {COMM_SET_ORIGIN, 0};
  sendFrame(p, 2);
}

bool scanBaud() {
  Serial.println("Searching for the motor...");
  for (uint32_t b : BAUD_LIST) {
    MotorSerial.end();
    MotorSerial.begin(b, SERIAL_8N1, MOTOR_RX_PIN, MOTOR_TX_PIN);
    delay(30);
    while (MotorSerial.available()) MotorSerial.read();
    bool ok = false;
    for (int tries = 0; tries < 3 && !ok; tries++) {
      uint8_t p[1] = {COMM_GET_VALUES};
      sendFrame(p, 1);
      const uint32_t t0 = millis();
      while (millis() - t0 < 150) {
        if (MotorSerial.available() && MotorSerial.read() == 0xAA) { ok = true; break; }
      }
    }
    Serial.printf("  %7lu baud: %s\n", (unsigned long)b, ok ? "REPLY!" : "no reply");
    if (ok) { motorBaud = b; return true; }
  }
  motorBaud = FALLBACK_BAUD;
  MotorSerial.end();
  MotorSerial.begin(motorBaud, SERIAL_8N1, MOTOR_RX_PIN, MOTOR_TX_PIN);
  return false;
}

void armMotor(const char *why) {
  motorOn = true;
  releaseWhenAtRest = false;
  armSlowUntilMs = millis() + ARM_SLOW_MS;
  digitalWrite(LED_PIN, HIGH);
  Serial.printf("Motor ON (%s): moving slowly to 0 deg\n", why);
}

void releaseMotor(const char *why) {
  motorOn = false;
  releaseWhenAtRest = false;
  digitalWrite(LED_PIN, LOW);
  Serial.printf("Motor RELEASED (%s)\n", why);
}

// ---------------------------------------------------------------------------
// Bench measurements: driver feedback (MOT lines) and command timing (RXLAT lines)

bool motLog = false;     // 'm': poll the driver and print MOT lines
bool fastStart = false;  // 'f': start a new ASSIST without waiting for the 20 ms tick
bool polledThisCycle = true;
uint32_t motRequests = 0;
MotorFrameParser motorParser;
float lastSentDeg = 0;   // target in the latest position frame (NAN when released)

// Timing of the latest ASSIST that started a move, printed once its first motor frame is out.
struct RxTiming {
  uint32_t seq = 0, rxUs = 0, handleUs = 0, replyUs = 0, frameUs = 0;
  float frameDeg = 0;
  bool waitMotion = false;  // move begun, motion tick not yet run
  bool waitFrame = false;   // motion tick ran, frame not yet sent
  bool replied = false;     // ACK sent (fast start can send the frame before the ACK)
} rxLat;

// RXLAT,seq,code,dup,result,rx_us,handle_us,reply_us,frame_us,frame_deg,fast
//   rx_us     ESP-NOW receive callback     handle_us  loop picked the packet up
//   reply_us  just before the ACK is sent  frame_us   first motor UART frame computed
//   from the new trajectory (0 if the command did not start a move). Minimum jerk
//   starts from zero displacement, so frame_deg is still ~0 deg.
void printRxLat(uint32_t seq, uint16_t code, bool dup, uint16_t result, uint32_t rxUs,
                uint32_t handleUs, uint32_t replyUs, uint32_t frameUs, float frameDeg) {
  Serial.printf("RXLAT,%lu,%u,%d,%u,%lu,%lu,%lu,%lu,%.3f,%d\n", (unsigned long)seq, code, dup ? 1 : 0,
                result, (unsigned long)rxUs, (unsigned long)handleUs, (unsigned long)replyUs,
                (unsigned long)frameUs, frameDeg, fastStart ? 1 : 0);
}

void requestMotorValues() {
  const uint8_t p[1] = {COMM_GET_VALUES};
  sendFrame(p, 1);
  motRequests++;
}

// MOT,t_us,cmd_deg,pos_deg,vel_dps,current_A,iq_A,status
// t_us = reply received. cmd_deg = target of the latest position frame (nan = released).
void readMotorReplies() {
  // A frame not finished within twice the time of a values reply (78 bytes) + 1 ms
  // is dropped: 2.7 ms at 921600 baud, 14.5 ms at 115200 (polls are 20 ms apart).
  const uint32_t timeoutUs = 1000 + (uint32_t)(2ULL * 80 * 10 * 1000000 / motorBaud);
  while (MotorSerial.available()) {
    const uint8_t b = MotorSerial.read();
    const uint32_t us = micros();
    MotorValues v;
    if (!motorParser.feed(b, us, timeoutUs)) continue;
    if (!decodeValues(motorParser.payload(), motorParser.payloadLen(), v)) continue;
    Serial.printf("MOT,%lu,%.2f,%.2f,%.1f,%.2f,%.2f,%u\n", (unsigned long)us, lastSentDeg,
                  v.posDeg / DEG_MULTIPLIER, v.erpm / 21.0f / 9.0f * 6.0f, v.currentA, v.iqA, v.status);
  }
}

void setMotLog(bool on) {
  if (on && !motLog) {
    while (MotorSerial.available()) MotorSerial.read();
    motorParser.reset();
    motorParser.good = motorParser.bad = 0;
    motRequests = 0;
  }
  const bool wasOn = motLog;
  motLog = on;
  Serial.printf("CFG,mot,%d\n", on ? 1 : 0);
  if (wasOn && !on) {  // once per on -> off, so bench_log can add the windows up
    Serial.printf("MOTSTAT,%lu,%lu,%lu\n", (unsigned long)motRequests,
                  (unsigned long)motorParser.good, (unsigned long)motorParser.bad);
  }
}

// force = send now even if the 20 ms tick has not come (fast start only).
void updateMotorOutput(uint32_t now, bool force = false) {
  if (motLog && !force && !polledThisCycle && now - lastMotorSendMs >= MOTOR_SEND_MS / 2) {
    requestMotorValues();  // halfway between position frames
    polledThisCycle = true;
  }
  if (!force && now - lastMotorSendMs < MOTOR_SEND_MS) return;
  lastMotorSendMs = now;
  if (!motorOn) {
    setCurrent(0.0f);
    lastSentDeg = NAN;
  } else if ((int32_t)(now - armSlowUntilMs) < 0) {
    setPosSpd(motorTargetDeg, ARM_ERPM, ARM_ACCEL);
    lastSentDeg = motorTargetDeg;
  } else {
    setPosSpd(motorTargetDeg, TRACK_ERPM, TRACK_ACCEL);
    lastSentDeg = motorTargetDeg;
  }
  polledThisCycle = false;
  if (rxLat.waitFrame) {
    rxLat.waitFrame = false;
    rxLat.frameUs = micros();
    rxLat.frameDeg = lastSentDeg;
    if (rxLat.replied) {
      printRxLat(rxLat.seq, CMD_ASSIST, false, ACK_OK, rxLat.rxUs, rxLat.handleUs, rxLat.replyUs,
                 rxLat.frameUs, rxLat.frameDeg);
    }
  }
  if (!motLog) {
    while (MotorSerial.available()) MotorSerial.read();  // replies not used
  }
}

// ---------------------------------------------------------------------------

float minimumJerk(float t) {
  t = constrain(t, 0.0f, 1.0f);
  return t * t * t * (10 + t * (6 * t - 15));
}

void writeAngle(float angle) {
  angle = constrain(angle, MIN_ANGLE, MAX_ANGLE);
  motion.angle = angle;
  motorTargetDeg = (angle - REST_ANGLE) * MOTOR_SIGN;
}

void beginMove(MotionState state, float target, uint32_t durationMs) {
  motion.state = state;
  motion.fromAngle = motion.angle;
  motion.toAngle = constrain(target, MIN_ANGLE, MAX_ANGLE);
  motion.startMs = millis();
  motion.durationMs = max(durationMs, (uint32_t)1);
}

void returnToRest() {
  if (motion.state == AT_REST || motion.state == RETURNING) return;
  beginMove(RETURNING, REST_ANGLE, STOP_RETURN_MS);
}

// Ease back to 0, then release the motor.
void stopAndRelease(const char *why) {
  if (!motorOn) return;
  returnToRest();
  releaseWhenAtRest = true;
  Serial.printf("%s: easing back to 0 deg, then releasing\n", why);
}

// force = update now even if the 20 ms tick has not come (fast start only).
void updateMotion(uint32_t now, bool force = false) {
  static uint32_t lastUpdateMs = 0;
  if (!force && now - lastUpdateMs < MOTION_UPDATE_MS) return;
  lastUpdateMs = now;

  switch (motion.state) {
    case AT_REST:
      break;
    case HOLDING:
      if ((int32_t)(now - motion.holdUntilMs) >= 0) beginMove(RETURNING, REST_ANGLE, motion.returnMs);
      break;
    case MOVING_OUT:
    case RETURNING: {
      // now can be a little older than startMs (taken at the top of loop()), so
      // clamp: a negative elapsed time must not wrap to a huge t and jump to the target.
      const int32_t elapsedMs = (int32_t)(now - motion.startMs);
      const float t = float(max(elapsedMs, (int32_t)0)) / motion.durationMs;
      writeAngle(motion.fromAngle + (motion.toAngle - motion.fromAngle) * minimumJerk(t));
      if (rxLat.waitMotion && motion.state == MOVING_OUT) {
        rxLat.waitMotion = false;
        rxLat.waitFrame = true;
      }
      if (t < 1) break;
      if (motion.state == MOVING_OUT) {
        motion.state = HOLDING;
        motion.holdUntilMs = now + ASSIST_HOLD_MS;
      } else {
        motion.state = AT_REST;
        Serial.println("Back at 0 deg");
      }
      break;
    }
  }
  if (releaseWhenAtRest && motion.state == AT_REST) releaseMotor("stopped");
}

// ---------------------------------------------------------------------------
// ESP-NOW (unchanged from SAKER_Receiver)

QueueHandle_t rxQueue = nullptr;
volatile bool versionMismatch = false;

bool paired = false;
uint8_t senderMac[6] = {};
uint8_t channel = 1;
uint32_t lastScanMs = 0, lastReceivedMs = 0, lastMismatchLogMs = 0;
bool seenCommand = false;
uint32_t lastCommandSeq = 0;
uint16_t lastCommandResult = ACK_OK;

void onReceive(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (!info || !info->src_addr || len != (int)sizeof(Packet)) return;
  RxItem item;
  memcpy(&item.packet, data, sizeof(Packet));
  if (item.packet.magic != PROTOCOL_MAGIC) return;
  if (item.packet.version != PROTOCOL_VERSION) {
    versionMismatch = true;
    return;
  }
  memcpy(item.mac, info->src_addr, 6);
  item.us = micros();
  xQueueSend(rxQueue, &item, 0);
}

void addPeer(const uint8_t *mac) {
  if (esp_now_is_peer_exist(mac)) return;
  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, mac, 6);
  peer.channel = 0;
  peer.ifidx = WIFI_IF_STA;
  peer.encrypt = false;
  if (esp_now_add_peer(&peer) != ESP_OK) Serial.println("Add ESP-NOW peer failed");
}

void reply(uint8_t type, uint32_t seq = 0, uint16_t code = ACK_OK) {
  if (!paired) return;
  const Packet p = makePacket(type, code, seq, (uint16_t)lroundf(motion.angle));
  esp_now_send(senderMac, (const uint8_t *)&p, sizeof(p));
}

uint16_t runCommand(const Packet &p) {
  if (p.code == CMD_STOP) {
    returnToRest();
    Serial.println("STOP from sender: easing back to 0 deg");
    return ACK_OK;
  }
  if (p.code != CMD_ASSIST) return ACK_REJECTED;
  if (!motorOn || releaseWhenAtRest) return ACK_REJECTED;  // released: type g
  if (p.angle < MIN_ANGLE || p.angle > MAX_ANGLE || p.durationMs < MIN_MOVE_MS ||
      p.durationMs > MAX_MOVE_MS) {
    return ACK_REJECTED;
  }
  if (motion.state != AT_REST) return ACK_BUSY;
  motion.returnMs = p.durationMs;
  beginMove(MOVING_OUT, p.angle, p.durationMs);
  Serial.printf("ASSIST: to %.0f deg over %u ms, then back\n",
                (p.angle - REST_ANGLE) * MOTOR_SIGN, p.durationMs);
  return ACK_OK;
}

void handlePacket(const RxItem &in, uint32_t now) {
  const Packet &p = in.packet;
  if (p.type == HELLO) {
    if (!paired || memcmp(senderMac, in.mac, 6) != 0) {
      memcpy(senderMac, in.mac, 6);
      addPeer(senderMac);
      paired = esp_now_is_peer_exist(senderMac);
      if (paired) {
        Serial.printf("Sender paired on channel %u\n", channel);
        seenCommand = false;
        if (!motorOn && !userReleased) armMotor("sender paired");
      }
    }
    lastReceivedMs = now;
    reply(HELLO_ACK);
    return;
  }
  if (!paired || memcmp(senderMac, in.mac, 6) != 0) return;
  lastReceivedMs = now;

  if (p.type == HEARTBEAT) {
    reply(ACK, p.seq);
  } else if (p.type == COMMAND) {
    const uint32_t handleUs = micros();
    const bool dup = seenCommand && p.seq == lastCommandSeq;  // resend after a lost ACK
    bool started = false;
    if (!dup) {
      lastCommandResult = runCommand(p);
      lastCommandSeq = p.seq;
      seenCommand = true;
      started = p.code == CMD_ASSIST && lastCommandResult == ACK_OK;
      if (started) {
        rxLat = RxTiming();
        rxLat.seq = p.seq;
        rxLat.rxUs = in.us;
        rxLat.handleUs = handleUs;
        rxLat.waitMotion = true;
        if (fastStart) {  // off by default: compute and send the first frame right now
          updateMotion(now, true);  // now may precede startMs by 1 ms: updateMotion clamps it
          updateMotorOutput(now, true);
        }
      }
    }
    const uint32_t replyUs = micros();
    reply(ACK, p.seq, lastCommandResult);
    if (started) {
      rxLat.replyUs = replyUs;
      rxLat.replied = true;
      if (rxLat.frameUs) {  // fast start has already sent the first frame
        printRxLat(rxLat.seq, CMD_ASSIST, false, ACK_OK, rxLat.rxUs, rxLat.handleUs, rxLat.replyUs,
                   rxLat.frameUs, rxLat.frameDeg);
      }
    } else {
      printRxLat(p.seq, p.code, dup, lastCommandResult, in.us, handleUs, replyUs, 0, 0);
    }
  }
}

// ---- Phone hotspot ----
constexpr uint32_t WIFI_RETRY_MS = 12000;
String scannedSsid;
int hotspotChannel = 0;  // 0 = hotspot not seen
uint8_t ssidIndex = 0;
uint32_t lastWiFiTryMs = 0;

String simplifySsid(const String &ssid) {  // "Yousef’s iPhone" == "Yousef's iPhone"
  String out;
  for (unsigned int i = 0; i < ssid.length(); i++) {
    const unsigned char c = ssid[i];
    if (c < 128 && isalnum(c)) out += (char)tolower(c);
  }
  return out;
}

void scanForHotspot() {
  const int n = WiFi.scanNetworks();
  const String wanted = simplifySsid(WIFI_SSIDS[0]);
  for (int i = 0; i < n; i++) {
    if (simplifySsid(WiFi.SSID(i)) == wanted) {
      scannedSsid = WiFi.SSID(i);
      hotspotChannel = WiFi.channel(i);
    }
  }
  WiFi.scanDelete();
  if (hotspotChannel) Serial.printf("Hotspot \"%s\" seen on channel %d\n", scannedSsid.c_str(), hotspotChannel);
  else Serial.println("Hotspot not seen: will hop channels to find the sender");
}

void beginWiFi() {
  const char *ssid = scannedSsid.length() ? scannedSsid.c_str() : WIFI_SSIDS[ssidIndex];
  Serial.printf("Connecting to hotspot \"%s\"...\n", ssid);
  WiFi.begin(ssid, WIFI_PASSWORD);
}

void maintainWiFi(uint32_t now) {
  static bool wasConnected = false;
  const bool connected = WiFi.status() == WL_CONNECTED;
  if (connected && !wasConnected) {
    esp_wifi_set_ps(WIFI_PS_NONE);
    hotspotChannel = WiFi.channel();
    channel = hotspotChannel;
    Serial.printf("Connected to \"%s\", IP %s, channel %d\n", WiFi.SSID().c_str(),
                  WiFi.localIP().toString().c_str(), hotspotChannel);
  }
  if (!connected && wasConnected) Serial.println("Hotspot connection lost");
  wasConnected = connected;
  // A scan leaves the channel for ~2 s and would drop the ESP-NOW link, so only
  // retry while no sender is paired.
  if (connected || paired || now - lastWiFiTryMs < WIFI_RETRY_MS) return;
  lastWiFiTryMs = now;
  WiFi.disconnect(false, false);
  ssidIndex = (ssidIndex + 1) % (sizeof(WIFI_SSIDS) / sizeof(WIFI_SSIDS[0]));
  scanForHotspot();
  if (hotspotChannel) {
    channel = hotspotChannel;
    esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE);
  }
  beginWiFi();
}

void scanIfNeeded(uint32_t now) {
  if (paired && now - lastReceivedMs > LINK_TIMEOUT_MS) {
    paired = false;
    seenCommand = false;
    stopAndRelease("Link lost");
    Serial.println("Rescanning channels");
  }
  // On the hotspot (or hotspot seen): stay on its channel, the sender is there too.
  if (paired || WiFi.status() == WL_CONNECTED || hotspotChannel) return;
  if (now - lastScanMs < SCAN_DWELL_MS) return;
  lastScanMs = now;
  channel = (channel >= MAX_CHANNEL) ? 1 : channel + 1;
  const esp_err_t err = esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE);
  if (err != ESP_OK) Serial.printf("Channel %u set error %d\n", channel, (int)err);
}

// ---------------------------------------------------------------------------

void handleSerialCommands() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;
  const char c = tolower(line[0]);
  if (c == 's') {
    userReleased = true;
    if (motion.state == AT_REST) releaseMotor("typed s");
    else stopAndRelease("Typed s");
  } else if (c == 'g') {
    userReleased = false;
    motion = Motion();  // treat the shaft as at 0; approach it slowly
    writeAngle(REST_ANGLE);
    armMotor("typed g");
  } else if (c == 'm' || c == 'f') {  // m / f toggle; m1 f1 = on, m0 f0 = off
    const bool on = line.length() > 1 ? line[1] == '1' : (c == 'm' ? !motLog : !fastStart);
    if (c == 'm') {
      setMotLog(on);
    } else {
      fastStart = on;
      Serial.printf("CFG,fast,%d\n", on ? 1 : 0);
    }
  }
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  Serial.setTxBufferSize(1024);  // bench log lines (MOT at 50 Hz) must never block the loop
  Serial.begin(115200);
  Serial.setTimeout(10);  // a key typed without a line ending must not stall the 20 ms motor stream
  delay(1500);
  Serial.println("\n=== SAKER motor receiver (AK10-9) ===");

  motorFound = scanBaud();
  if (motorFound) Serial.printf("Motor found at %lu baud\n", (unsigned long)motorBaud);
  else Serial.printf("No motor reply: using %lu baud anyway, check wiring\n", (unsigned long)motorBaud);
  setOriginHere();  // shaft position now = 0 deg
  delay(200);
  writeAngle(REST_ANGLE);
  armMotor("power-up");

  WiFi.mode(WIFI_STA);
  WiFi.disconnect(false, false);
  WiFi.setSleep(false);
  scanForHotspot();
  if (hotspotChannel) channel = hotspotChannel;
  if (esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE) != ESP_OK) {
    Serial.println("Initial channel set failed");
  }
  rxQueue = xQueueCreate(8, sizeof(RxItem));
  if (!rxQueue || esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW initialization failed");
    releaseMotor("ESP-NOW failed");
    while (true) { setCurrent(0.0f); delay(20); }
  }
  esp_now_register_recv_cb(onReceive);
  beginWiFi();
  lastWiFiTryMs = millis();
  Serial.println("Receiver MAC: " + WiFi.macAddress());
  Serial.println("Waiting for the sender.  s = release motor, g = hold 0 again");
  Serial.println("Bench: m = motor feedback lines on/off, f = fast start on/off");
}

void loop() {
  const uint32_t now = millis();
  handleSerialCommands();
  RxItem item;
  while (xQueueReceive(rxQueue, &item, 0) == pdTRUE) handlePacket(item, now);
  if (versionMismatch && now - lastMismatchLogMs > 5000) {
    versionMismatch = false;
    lastMismatchLogMs = now;
    Serial.println("Sender runs different code: upload SAKER_Sender again");
  }
  maintainWiFi(now);
  scanIfNeeded(now);
  updateMotion(now);
  updateMotorOutput(now);
  if (motLog) readMotorReplies();
  delay(1);
}
