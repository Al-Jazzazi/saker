#pragma once
// ESP-NOW link to the receiver. Until a receiver answers, the sender broadcasts
// HELLO; after pairing it sends heartbeats, and commands are resent until the
// receiver acknowledges them.
//
// Bench timing: every command prints one "LAT,..." line on Serial when it is done
// (ACKed, given up or replaced); see radioFinishCommand and laptop/bench_log.py.
#include <Arduino.h>
#include <WiFi.h>
#include <esp_now.h>
#include <string.h>
#include "Protocol.h"
#include "Log.h"

constexpr uint32_t HELLO_INTERVAL_MS = 100;      // while searching
constexpr uint32_t HEARTBEAT_INTERVAL_MS = 300;
constexpr uint32_t PEER_TIMEOUT_MS = 1500;       // no reply for this long = receiver lost
constexpr uint32_t COMMAND_RETRY_MS = 150;
constexpr uint8_t COMMAND_MAX_TRIES = 6;

const uint8_t BROADCAST_MAC[6] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

struct RxItem {
  Packet packet;
  uint8_t mac[6];
  uint32_t us;  // micros() in the receive callback
};

// micros() timestamps of the command in flight. try index 0 = first send.
struct CommandTiming {
  uint32_t sampleUs = 0, eventUs = 0;  // IMU read start / FSM event (0 for TEST and STOP)
  uint32_t sendUs[COMMAND_MAX_TRIES] = {};     // esp_now_send called (or dropped on purpose)
  uint32_t sendIndex[COMMAND_MAX_TRIES] = {};  // which send callback belongs to this try
  volatile uint32_t cbUs[COMMAND_MAX_TRIES] = {};
  volatile int8_t cbOk[COMMAND_MAX_TRIES] = {};  // 1 MAC-delivered, 0 failed, -1 no callback yet
};

struct Radio {
  bool ready = false;   // ESP-NOW started
  bool paired = false;
  uint8_t peerMac[6] = {};
  uint32_t nextSeq = 1;
  uint32_t lastPeerSeenMs = 0, lastHelloMs = 0, lastHeartbeatMs = 0, lastMismatchLogMs = 0;
  // Command waiting for its ACK.
  bool commandPending = false;
  Packet command = {};
  uint32_t commandSentMs = 0;
  uint8_t commandTries = 0;
  QueueHandle_t rxQueue = nullptr;
  volatile bool versionMismatch = false;
  // Bench timing (see CommandTiming). Counters run for the whole session.
  CommandTiming timing;
  uint32_t sendCount = 0;           // esp_now_send calls accepted (all packet types)
  volatile uint32_t sentCbCount = 0, sendFails = 0;  // send callbacks / MAC-level failures
  uint32_t commandRetries = 0;      // app-level resends after 150 ms without an ACK
  bool dropFirstTry = false;        // DROP command: skip the first send of each ASSIST
};
Radio radio;

// Runs in the Wi-Fi task: only validate and queue. Never touch Serial, web or I2C here.
void radioOnReceive(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (!info || !info->src_addr || len != (int)sizeof(Packet)) return;
  RxItem item;
  memcpy(&item.packet, data, sizeof(Packet));
  if (item.packet.magic != PROTOCOL_MAGIC) return;
  if (item.packet.version != PROTOCOL_VERSION) {
    radio.versionMismatch = true;
    return;
  }
  memcpy(item.mac, info->src_addr, 6);
  item.us = micros();
  xQueueSend(radio.rxQueue, &item, 0);  // if the queue is full, drop rather than block Wi-Fi
}

// Runs in the Wi-Fi task once per accepted esp_now_send, in send order.
void radioOnSent(const esp_now_send_info_t *, esp_now_send_status_t status) {
  const uint32_t us = micros();
  const uint32_t n = radio.sentCbCount + 1;
  radio.sentCbCount = n;
  const bool ok = status == ESP_NOW_SEND_SUCCESS;
  if (!ok) radio.sendFails = radio.sendFails + 1;
  for (uint8_t i = 0; i < COMMAND_MAX_TRIES; i++) {
    if (radio.timing.sendIndex[i] == n) {
      radio.timing.cbUs[i] = us;
      radio.timing.cbOk[i] = ok ? 1 : 0;
    }
  }
}

void radioAddPeer(const uint8_t *mac) {
  if (esp_now_is_peer_exist(mac)) return;
  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, mac, 6);
  peer.channel = 0;  // follow whatever channel the hotspot uses
  peer.ifidx = WIFI_IF_STA;
  peer.encrypt = false;
  if (esp_now_add_peer(&peer) != ESP_OK) logMsg("ESP-NOW add peer failed");
}

bool radioSend(const Packet &p, const uint8_t *mac) {
  if (!radio.ready || esp_now_send(mac, (const uint8_t *)&p, sizeof(p)) != ESP_OK) return false;
  radio.sendCount++;
  return true;
}

// Call after WiFi.mode(WIFI_STA).
bool radioBegin() {
  radio.rxQueue = xQueueCreate(8, sizeof(RxItem));
  if (!radio.rxQueue || esp_now_init() != ESP_OK) return false;
  esp_now_register_recv_cb(radioOnReceive);
  esp_now_register_send_cb(radioOnSent);
  radioAddPeer(BROADCAST_MAC);
  radio.ready = true;
  return true;
}

// LAT,seq,code,tries,ack,sample_us,event_us,send1_us,cb1_us,cb1_ok,dlv_try,dlv_send_us,
//     dlv_cb_us,ack_us,sends,send_fails,retries,drop
// ack: AckCode, -1 = never ACKed, -2 = replaced by a newer command. cbN_ok: 1 delivered at
// MAC level, 0 MAC failure, -1 no callback (or dropped on purpose). dlv_* = first try the
// MAC delivered. sends / send_fails / retries are session totals.
void radioFinishCommand(int ack, uint32_t ackUs) {
  const CommandTiming &t = radio.timing;
  uint8_t dlv = 0;
  while (dlv < radio.commandTries && t.cbOk[dlv] != 1) dlv++;
  const bool delivered = dlv < radio.commandTries;
  Serial.printf("LAT,%lu,%u,%u,%d,%lu,%lu,%lu,%lu,%d,%u,%lu,%lu,%lu,%lu,%lu,%lu,%d\n",
                (unsigned long)radio.command.seq, radio.command.code, radio.commandTries, ack,
                (unsigned long)t.sampleUs, (unsigned long)t.eventUs, (unsigned long)t.sendUs[0],
                (unsigned long)t.cbUs[0], t.cbOk[0], delivered ? dlv + 1 : 0,
                (unsigned long)(delivered ? t.sendUs[dlv] : 0), (unsigned long)(delivered ? t.cbUs[dlv] : 0),
                (unsigned long)ackUs, (unsigned long)radio.sendCount, (unsigned long)radio.sendFails,
                (unsigned long)radio.commandRetries, radio.dropFirstTry ? 1 : 0);
  radio.commandPending = false;
}

// One (re)send of the pending command.
void radioSendTry() {
  const uint8_t i = radio.commandTries++;
  CommandTiming &t = radio.timing;
  t.sendUs[i] = micros();
  // Bench only (DROP): pretend the first send of an ASSIST was lost on the air.
  if (i == 0 && radio.dropFirstTry && radio.command.code == CMD_ASSIST) return;
  t.sendIndex[i] = radio.sendCount + 1;  // set before sending: the callback may come quickly
  if (!radioSend(radio.command, radio.peerMac)) t.sendIndex[i] = 0;
}

// Sends now and keeps resending until ACKed. A new command replaces an unanswered one.
// sampleUs / eventUs: when the IMU sample behind it was read and the FSM event fired.
bool radioSendCommand(uint16_t code, uint16_t angle = 0, uint16_t durationMs = 0,
                      uint32_t sampleUs = 0, uint32_t eventUs = 0) {
  if (!radio.paired) return false;
  if (radio.commandPending) radioFinishCommand(-2, 0);
  radio.command = makePacket(COMMAND, code, radio.nextSeq++, angle, durationMs);
  radio.timing = CommandTiming();
  for (uint8_t i = 0; i < COMMAND_MAX_TRIES; i++) radio.timing.cbOk[i] = -1;
  radio.timing.sampleUs = sampleUs;
  radio.timing.eventUs = eventUs;
  radio.commandPending = true;
  radio.commandTries = 0;
  radio.commandSentMs = millis();
  radioSendTry();
  return true;
}

void radioHandlePacket(const RxItem &in, uint32_t now) {
  const Packet &p = in.packet;
  if (p.type == HELLO_ACK) {
    if (!radio.paired || memcmp(in.mac, radio.peerMac, 6) != 0) {
      memcpy(radio.peerMac, in.mac, 6);
      radioAddPeer(radio.peerMac);
      radio.paired = esp_now_is_peer_exist(radio.peerMac);
      if (radio.paired) logMsg("Receiver paired");
    }
    radio.lastPeerSeenMs = now;
    return;
  }
  if (!radio.paired || memcmp(in.mac, radio.peerMac, 6) != 0 || p.type != ACK) return;
  radio.lastPeerSeenMs = now;
  if (!radio.commandPending || p.seq != radio.command.seq) return;  // heartbeat ACK
  radioFinishCommand(p.code, in.us);
  if (p.code == ACK_BUSY) logMsg("Receiver still moving: assist skipped");
  else if (p.code != ACK_OK) logMsg("Receiver rejected the command");
}

void radioUpdate(uint32_t now) {
  if (!radio.ready) return;

  RxItem item;
  while (xQueueReceive(radio.rxQueue, &item, 0) == pdTRUE) radioHandlePacket(item, now);

  if (radio.versionMismatch && now - radio.lastMismatchLogMs > 5000) {
    radio.versionMismatch = false;
    radio.lastMismatchLogMs = now;
    logMsg("Receiver runs older code: upload SAKER_Receiver again");
  }

  if (radio.paired && now - radio.lastPeerSeenMs > PEER_TIMEOUT_MS) {
    radio.paired = false;
    if (radio.commandPending) radioFinishCommand(-1, 0);
    logMsg("Receiver lost: searching");
  }

  if (!radio.paired && now - radio.lastHelloMs >= HELLO_INTERVAL_MS) {
    radio.lastHelloMs = now;
    radioSend(makePacket(HELLO), BROADCAST_MAC);
  }

  if (radio.paired && now - radio.lastHeartbeatMs >= HEARTBEAT_INTERVAL_MS) {
    radio.lastHeartbeatMs = now;
    radioSend(makePacket(HEARTBEAT, 0, radio.nextSeq++), radio.peerMac);
  }

  if (radio.commandPending && radio.paired && now - radio.commandSentMs >= COMMAND_RETRY_MS) {
    if (radio.commandTries >= COMMAND_MAX_TRIES) {
      radioFinishCommand(-1, 0);
      logMsg("Receiver did not acknowledge the command");
    } else {
      radioSendTry();
      radio.commandRetries++;
      radio.commandSentMs = now;
    }
  }
}
