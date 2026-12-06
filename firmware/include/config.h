// =====================================================================
//  UCU Shield — acoustic TDOA node. Усі налаштування вузла в одному місці.
//  NODE_ID задається в platformio.ini (env:node1 .. env:node4).
//  Будь-який параметр нижче можна перевизначити через build_flags (-DNAME=...).
// =====================================================================
#pragma once

#ifndef NODE_ID
#error "NODE_ID is not defined. Build one of the envs: node1 .. node5"
#endif

// ---------------- Wi-Fi ----------------
#ifndef WIFI_SSID
#define WIFI_SSID "Device_S24+"
#endif
#ifndef WIFI_PASS
#define WIFI_PASS "12121212"
#endif

// IP Raspberry Pi. Порожній рядок = автопошук (Pi розсилає beacon, вузли
// також шлють broadcast "hello", і Pi відповідає). Якщо автопошук не працює
// на хотспоті телефону — впишіть сюди IP Pi, напр. "192.168.43.100".
#ifndef SERVER_IP
#define SERVER_IP ""
#endif
#ifndef DATA_PORT
#define DATA_PORT 5005        // Pi слухає аудіо-пакети тут
#endif
#ifndef DISCOVERY_PORT
#define DISCOVERY_PORT 5006   // вузол слухає beacon від Pi тут
#endif

// ---------------- I2S мікрофон (INMP441-сумісний, маркування CU21) ----------------
// Підключення: VDD->3V3, GND->GND, L/R->GND (лівий канал), SCK, WS, SD -> піни нижче.
// Піни за замовчуванням залежать від чипа (визначається автоматично за board у platformio.ini):
//   ESP32 (класичний, DevKit / WROOM):  SCK=26  WS=25  SD=33   LED=2  (активний HIGH)
//   ESP32-C3 Super Mini:                SCK=4   WS=5   SD=6    LED=8  (активний LOW, синій)
//   ESP32-S3 (DevKitC-1 / SuperMini / S3-Zero): SCK=4 WS=5 SD=6  LED=48 (RGB WS2812)
//       RGB-світлодіод: GPIO48 — DevKitC-1 v1.0 і S3 SuperMini, GPIO38 — DevKitC-1 v1.1,
//       GPIO21 — Waveshare S3-Zero. Інший пін: build_flags = ... -DLED_PIN=38
//       (до 2026-12-06 S3 мав SCK=12 WS=11 SD=10 — стара розпайка запасної плати)
//   ESP32-C6 (Waveshare ESP32-C6-Zero): SCK=18  WS=19  SD=20   LED=8  (RGB WS2812)
#include "sdkconfig.h"
#if defined(CONFIG_IDF_TARGET_ESP32C6)
  #define DEF_SCK 18
  #define DEF_WS  19
  #define DEF_SD  20
  #define DEF_LED 8
  #define DEF_LED_ACTIVE_LOW 0
  #define DEF_LED_RGB 1
#elif defined(CONFIG_IDF_TARGET_ESP32C3)
  #define DEF_SCK 4
  #define DEF_WS  5
  #define DEF_SD  6
  #define DEF_LED 8
  #define DEF_LED_ACTIVE_LOW 1
  #define DEF_LED_RGB 0
#elif defined(CONFIG_IDF_TARGET_ESP32S3)
  #define DEF_SCK 4
  #define DEF_WS  5
  #define DEF_SD  6
  #define DEF_LED 48
  #define DEF_LED_ACTIVE_LOW 0
  #define DEF_LED_RGB 1
#elif defined(CONFIG_IDF_TARGET_ESP32)
  #define DEF_SCK 26
  #define DEF_WS  25
  #define DEF_SD  33
  #define DEF_LED 2
  #define DEF_LED_ACTIVE_LOW 0
  #define DEF_LED_RGB 0
#else
  #error "Unsupported chip: add pin defaults for it in config.h"
#endif

#ifndef PIN_I2S_SCK
#define PIN_I2S_SCK DEF_SCK
#endif
#ifndef PIN_I2S_WS
#define PIN_I2S_WS DEF_WS
#endif
#ifndef PIN_I2S_SD
#define PIN_I2S_SD DEF_SD
#endif
// I2S читається в стерео (обидва слоти), а потрібний канал вибирається програмно.
// Так не страшна відома плутанина лівого/правого слоту на класичному ESP32.
// MIC_CHANNEL_LEFT: 1 = L/R мікрофона на GND (лівий слот), 0 = L/R на VDD (правий слот).
#ifndef MIC_CHANNEL_LEFT
#define MIC_CHANNEL_LEFT 1
#endif
// MIC_SLOT_AUTO: 1 = у першу секунду після старту виміряти обидва слоти й узяти той,
// де є живий сигнал (на випадок, якщо слоти переставлені). 0 = завжди MIC_CHANNEL_LEFT.
#ifndef MIC_SLOT_AUTO
#define MIC_SLOT_AUTO 1
#endif

// ---------------- Аудіо ----------------
#ifndef SAMPLE_RATE
#define SAMPLE_RATE 48000
#endif
// Семплів у блоці = один UDP-пакет = один DMA-буфер (480 @ 48 кГц = 10 мс).
// Стерео 32 біт: BLOCK_SAMPLES*8 має бути <= 4092 (обмеження DMA-дескриптора).
// На ESP32-C3 (одне ядро 160 МГц) 48 кГц тягне без проблем; якщо все ж будуть
// втрати drop_pool, можна знизити частоту: build_flags = ... -DSAMPLE_RATE=32000
#ifndef BLOCK_SAMPLES
#define BLOCK_SAMPLES 480
#endif
#ifndef DMA_BUF_COUNT
#define DMA_BUF_COUNT 8
#endif
// 24-бітний семпл -> int16: беремо старші біти, зсунуті на MIC_GAIN_SHIFT
// (кожна одиниця = +6 дБ цифрового підсилення). 2 = +12 дБ.
#ifndef MIC_GAIN_SHIFT
#define MIC_GAIN_SHIFT 2
#endif

// ---------------- Індикація ----------------
// LED_PIN: пін світлодіода (-1 = вимкнено). LED_RGB: 1 = адресний RGB (S3 DevKitC, GPIO48,
// на деяких ревізіях GPIO38), 0 = звичайний світлодіод. LED_ACTIVE_LOW: 1 = світиться при LOW.
// Звичайний світлодіод: швидко блимає = немає Wi-Fi, повільно = шукає Pi,
// світиться з короткими згасаннями = йде стрім.
#ifndef LED_PIN
#define LED_PIN DEF_LED
#endif
#ifndef LED_RGB
#define LED_RGB DEF_LED_RGB
#endif
#ifndef LED_ACTIVE_LOW
#define LED_ACTIVE_LOW DEF_LED_ACTIVE_LOW
#endif

// ---------------- Потужність Wi-Fi ----------------
// Частина плат ESP32-C3 Super Mini має слабку/погано узгоджену антену і не може
// підключитися на повній потужності. Відомий обхід: обмежити TX до 8.5 dBm.
// 0 = стандартна потужність (за замовчуванням), 1 = WiFi.setTxPower(WIFI_POWER_8_5dBm).
// Вмикати тільки якщо C3 не підключається / постійно перепідключається:
//   build_flags = ... -DWIFI_TX_POWER_8_5DBM=1
#ifndef WIFI_TX_POWER_8_5DBM
#define WIFI_TX_POWER_8_5DBM 0
#endif

// Потужність передавача, у чвертях дБм (8..84; 78 = 19.5 дБм — максимум; 0 = як у драйвера).
// Дешеві плати ESP32 DevKit часто передають ГІРШЕ на повній потужності (просідає LDO / погано
// узгоджена антена): приймають добре (RSSI -30..-50), а точка доступу їх майже не чує -> купа
// повторів, ENOMEM, секунди затримки. Підбирається без перепрошивки: python set_wifi.py --node 1 --dbm 11
#ifndef WIFI_TX_POWER_QDBM
#define WIFI_TX_POWER_QDBM 0
#endif

// Блок, що пролежав у черзі відправки довше, викидається (для реального часу він марний,
// а черга лише росте, коли Wi-Fi не встигає). Втрату ПК бачить з розриву sample_index.
#ifndef MAX_SEND_AGE_MS
#define MAX_SEND_AGE_MS 150
#endif

// 1 = заборонити повільний 802.11b (лише g/n). Менше часу в ефірі на пакет,
// менше переповнень буферів передачі. 0 = дозволити b (якщо хотспот не підключається).
#ifndef WIFI_NO_11B
#define WIFI_NO_11B 1
#endif
// Скільки разів (по ~1 мс) повторювати sendto, коли буфери Wi-Fi зайняті.
#ifndef SEND_RETRIES
#define SEND_RETRIES 8
#endif

// ---------------- Читання TSF ----------------
// Скільки разів пробувати прочитати TSF за блок. Читання вважається добрим, якщо його
// тривалість <= мінімальна для цього чипа + TSF_BRACKET_MARGIN_US (але не більше CAP).
// Інакше на цей блок береться попередній зсув TSF-local (див. main.cpp).
#ifndef TSF_READ_TRIES
#define TSF_READ_TRIES 4
#endif
#ifndef TSF_BRACKET_MARGIN_US
#define TSF_BRACKET_MARGIN_US 10
#endif
#ifndef TSF_BRACKET_CAP_US
#define TSF_BRACKET_CAP_US 150
#endif
// Після стількох поганих блоків підряд (100 = 1 с) приймаємо читання як є.
#ifndef TSF_MAX_HOLD
#define TSF_MAX_HOLD 100
#endif
