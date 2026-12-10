#pragma once
// CubeMars AK V3 driver serial link: frame CRC, a parser for the driver's replies,
// and the COMM_GET_VALUES (0x45) decoder. Plain C++ with no Arduino calls, so it
// can be tested on the laptop.
//
// Frame (both directions): 0xAA | len | payload (len bytes, first = command) |
//                          CRC16-XMODEM hi | lo (over the payload) | 0xBB
#include <stdint.h>
#include <stddef.h>

inline uint16_t crc16(const uint8_t *data, size_t len) {
  uint16_t crc = 0;
  for (size_t i = 0; i < len; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; b++) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : (crc << 1);
  }
  return crc;
}

// COMM_GET_VALUES reply payload, from the CubeMars "AKA Series Module Product
// Manual V3.0.0", section 4.3.2.1 (its example reply AA 49 45 ... 86 D5 BB decodes
// to 29.5 C MOS, 24.2 V and passes the CRC). Byte offsets count from the 0x45
// command byte; all values are big-endian.
namespace akvalues {
constexpr uint8_t CMD = 0x45;
constexpr uint8_t LEN = 73;               // payload length incl. the command byte
constexpr uint8_t OFF_OUT_CURRENT = 5;    // int32 / 100  -> A
constexpr uint8_t OFF_IQ_CURRENT = 17;    // int32 / 100  -> A
constexpr uint8_t OFF_SPEED = 23;         // int32        -> electrical RPM
constexpr uint8_t OFF_VOLTAGE = 27;       // int16 / 10   -> V
constexpr uint8_t OFF_STATUS = 53;        // uint8 fault code (0 = none)
constexpr uint8_t OFF_POSITION = 54;      // int32 / 1000 -> deg (same scale as COMM_SET_POS_SPD)
}  // namespace akvalues

struct MotorValues {
  float posDeg = 0, erpm = 0, currentA = 0, iqA = 0, volts = 0;
  uint8_t status = 0;
};

inline int32_t getInt32(const uint8_t *p) {
  return (int32_t)((uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]);
}
inline int16_t getInt16(const uint8_t *p) { return (int16_t)((uint16_t)p[0] << 8 | p[1]); }

// payload = the len bytes after the length byte. Returns false if it is not a values reply.
inline bool decodeValues(const uint8_t *payload, uint8_t len, MotorValues &v) {
  using namespace akvalues;
  if (len < LEN || payload[0] != CMD) return false;
  v.currentA = getInt32(payload + OFF_OUT_CURRENT) / 100.0f;
  v.iqA = getInt32(payload + OFF_IQ_CURRENT) / 100.0f;
  v.erpm = (float)getInt32(payload + OFF_SPEED);
  v.volts = getInt16(payload + OFF_VOLTAGE) / 10.0f;
  v.status = payload[OFF_STATUS];
  v.posDeg = getInt32(payload + OFF_POSITION) / 1000.0f;
  return true;
}

// Byte-by-byte parser. A frame that is broken (bad length, tail or CRC) or that
// stalls for longer than timeoutUs is dropped and counted; the parser then waits
// for the next 0xAA.
class MotorFrameParser {
 public:
  uint32_t good = 0, bad = 0;

  // Returns true when a complete, valid frame has arrived; read it with
  // payload() / payloadLen() before the next feed().
  bool feed(uint8_t b, uint32_t nowUs, uint32_t timeoutUs) {
    if (len_ && nowUs - startUs_ > timeoutUs) {
      bad++;
      len_ = 0;
    }
    if (len_ == 0) {
      if (b != 0xAA) return false;
      startUs_ = nowUs;
    }
    buf_[len_++] = b;
    if (len_ < 2) return false;
    const uint8_t n = buf_[1];
    if (n == 0 || n + 5 > (int)sizeof(buf_)) {
      bad++;
      len_ = 0;
      return false;
    }
    if (len_ < n + 5) return false;
    len_ = 0;  // complete: the next byte starts a new frame
    const uint16_t crc = (uint16_t)(buf_[n + 2] << 8 | buf_[n + 3]);
    if (buf_[n + 4] == 0xBB && crc == crc16(buf_ + 2, n)) {
      good++;
      return true;
    }
    bad++;
    return false;
  }

  void reset() { len_ = 0; }
  const uint8_t *payload() const { return buf_ + 2; }
  uint8_t payloadLen() const { return buf_[1]; }

 private:
  uint8_t buf_[128];
  uint8_t len_ = 0;
  uint32_t startUs_ = 0;
};
