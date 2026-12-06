// Формат UDP-пакетів вузол -> Raspberry Pi. Має збігатися з pi/tdoa_common.py.
#pragma once
#include <stdint.h>

#define PKT_MAGIC_DATA   0x414F4454u  // "TDOA" у пам'яті (little-endian)
#define PKT_MAGIC_STATUS 0x54534454u  // "TDST" + JSON-текст
#define PKT_VERSION      1

#define SAMPLE_FMT_INT16 1

// flags
#define FLAG_TSF_VALID  0x01  // Wi-Fi підключено, TSF має сенс
#define FLAG_ISR_TS     0x02  // tsf_dma_us взято з переривання DMA (точніше)
#define FLAG_DISCONT    0x04  // розрив: переповнення DMA / ресинхронізація / старт
#define FLAG_OVERFLOW   0x08  // було переповнення черги I2S DMA

struct __attribute__((packed)) PktHeader {
  uint32_t magic;         // PKT_MAGIC_DATA
  uint8_t  version;       // PKT_VERSION
  uint8_t  node_id;
  uint8_t  sample_fmt;    // SAMPLE_FMT_INT16
  uint8_t  flags;
  uint32_t seq;           // лічильник пакетів
  uint32_t sample_rate;   // номінальна частота
  uint64_t sample_index;  // індекс першого семплу блоку з моменту старту I2S
  int64_t  tsf_dma_us;    // Wi-Fi TSF (мкс) у момент завершення DMA-буфера (кінець блоку)
  int64_t  tsf_read_us;   // Wi-Fi TSF (мкс) у момент читання блоку задачею
  int64_t  local_us;      // esp_timer (мкс) у момент завершення DMA-буфера
  uint16_t n_samples;
  int8_t   rssi;
  uint8_t  reserved;
};

static_assert(sizeof(PktHeader) == 52, "PktHeader must be 52 bytes");
