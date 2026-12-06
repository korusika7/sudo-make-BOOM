// =====================================================================
//  UCU Shield — acoustic TDOA node firmware (ESP32 / ESP32-C3 / ESP32-S3 + I2S MEMS mic)
//
//  * читає мікрофон по I2S (48 кГц, стерео 32-біт, потрібний слот -> int16)
//  * кожен блок (10 мс) позначає часом Wi-Fi TSF — спільним для всіх станцій
//    однієї точки доступу (~мкс), + лічильником семплів (для корекції дрейфу)
//  * шле блоки по UDP на Raspberry Pi (автопошук Pi або фіксований IP)
//
//  Задачі:  audio_task (core 1, високий пріоритет) -> черга -> net_task (core 0)
//  (на одноядерному ESP32-C3 обидві задачі на одному ядрі, пріоритети ті самі)
// =====================================================================
#include <Arduino.h>
#include <WiFi.h>
#include "esp_wifi.h"
#include "esp_timer.h"
#include "driver/i2s_std.h"
#include "lwip/sockets.h"
#include <errno.h>
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

#include "config.h"
#include "packet.h"

static_assert(BLOCK_SAMPLES * 8 <= 4092, "BLOCK_SAMPLES too large for one DMA descriptor");

// ---------------------------------------------------------------------
// Стан
// ---------------------------------------------------------------------
static i2s_chan_handle_t rx_chan = nullptr;

static volatile bool    g_wifi_ok = false;
static volatile int8_t  g_rssi = 0;
static volatile bool    g_server_known = false;
static struct sockaddr_in g_server_addr;

// статистика
static volatile uint32_t st_blocks = 0, st_drop_pool = 0, st_drop_net = 0,
                         st_send_err = 0, st_sent = 0, st_resync = 0;
// діагностика відправки: ENOMEM/EAGAIN = буфери Wi-Fi/lwIP переповнені, інше = інші помилки
static volatile uint32_t st_err_nomem = 0, st_err_other = 0, st_retry = 0, st_ps_fix = 0, st_tsf_bad = 0, st_tsf_bmin = 0;
static volatile int      st_last_errno = 0;
static volatile uint32_t st_drop_age = 0;     // блоки, викинуті як застарілі (> MAX_SEND_AGE_MS у черзі)
static volatile int8_t   g_txp_req = 0;        // запит зміни потужності TX з ПК (0.25 дБм), 0 = немає
static volatile int32_t  st_peak = 0;         // для рядка [stat] у Serial (скид кожні 2 с)
static volatile int32_t  st_peak_status = 0;  // для статус-пакета (скид після кожного надсилання)
static volatile int      g_slot = MIC_CHANNEL_LEFT ? 0 : 1;  // 0 = лівий, 1 = правий слот

// ---------------------------------------------------------------------
// Позначки часу з переривання DMA (точніші, ніж час читання задачею)
// ---------------------------------------------------------------------
#define TS_RING 64
static volatile uint32_t isr_count = 0;
static volatile uint32_t isr_ovf = 0;
static volatile int64_t  isr_ts[TS_RING];

static bool IRAM_ATTR on_recv_cb(i2s_chan_handle_t, i2s_event_data_t *, void *) {
  uint32_t n = isr_count;
  isr_ts[n % TS_RING] = esp_timer_get_time();
  isr_count = n + 1;
  return false;
}

static bool IRAM_ATTR on_ovf_cb(i2s_chan_handle_t, i2s_event_data_t *, void *) {
  isr_ovf = isr_ovf + 1;
  return false;
}

// ---------------------------------------------------------------------
// Пул пакетів
// ---------------------------------------------------------------------
struct __attribute__((packed)) Packet {
  PktHeader h;
  int16_t s[BLOCK_SAMPLES];
};
#define POOL_N 48
static Packet pool[POOL_N];
static QueueHandle_t freeQ, sendQ;

// ---------------------------------------------------------------------
// I2S
// ---------------------------------------------------------------------
static void i2s_init() {
  i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chan_cfg.dma_desc_num  = DMA_BUF_COUNT;
  chan_cfg.dma_frame_num = BLOCK_SAMPLES;  // 1 DMA-буфер = 1 блок
  ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, NULL, &rx_chan));

  i2s_std_clk_config_t clk = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE);
  i2s_std_slot_config_t slot =
      I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO);
  slot.slot_mask = I2S_STD_SLOT_BOTH;   // обидва слоти; канал мікрофона вибираємо програмно

  i2s_std_config_t std_cfg;
  memset(&std_cfg, 0, sizeof(std_cfg));
  std_cfg.clk_cfg  = clk;
  std_cfg.slot_cfg = slot;
  std_cfg.gpio_cfg.mclk = I2S_GPIO_UNUSED;
  std_cfg.gpio_cfg.bclk = (gpio_num_t)PIN_I2S_SCK;
  std_cfg.gpio_cfg.ws   = (gpio_num_t)PIN_I2S_WS;
  std_cfg.gpio_cfg.dout = I2S_GPIO_UNUSED;
  std_cfg.gpio_cfg.din  = (gpio_num_t)PIN_I2S_SD;
  ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx_chan, &std_cfg));

  i2s_event_callbacks_t cbs;
  memset(&cbs, 0, sizeof(cbs));
  cbs.on_recv = on_recv_cb;
  cbs.on_recv_q_ovf = on_ovf_cb;
  ESP_ERROR_CHECK(i2s_channel_register_event_callback(rx_chan, &cbs, NULL));

  ESP_ERROR_CHECK(i2s_channel_enable(rx_chan));
}

// ---------------------------------------------------------------------
// Аудіо-задача
// ---------------------------------------------------------------------
static void audio_task(void *) {
  static int32_t raw[BLOCK_SAMPLES * 2];          // стерео: L, R, L, R ...
  const size_t BLOCK_BYTES = sizeof(raw);         // 1 DMA-буфер = 1 блок = BLOCK_SAMPLES кадрів
  const size_t FRAME_BYTES = 8;

#if MIC_SLOT_AUTO
  // автовибір слоту: сумарна "активність" (|різниця сусідніх семплів|) кожного слоту
  const uint32_t AUTO_BLOCKS = SAMPLE_RATE / BLOCK_SAMPLES;   // ~1 с
  uint32_t auto_n = 0;
  int64_t  act[2] = {0, 0};
  int32_t  prev[2] = {0, 0};
#endif

  uint64_t sample_index = 0;   // індекс першого семплу наступного блоку
  uint32_t blocks_read = 0;    // скільки блоків прочитано
  int32_t  ev_delta = 0;       // номер події ISR = blocks_read + ev_delta
  bool     synced = false;
  uint32_t last_ovf = isr_ovf;
  uint32_t seq = 0;
  uint8_t  pending = FLAG_DISCONT;
  int64_t  last_tml = 0;        // останній надійний зсув TSF - local, мкс
  bool     have_tml = false;
  int64_t  tsf_bmin16 = 0;      // повзучий мінімум тривалості читання TSF, 1/16 мкс
  uint32_t tsf_hold = 0;        // скільки блоків підряд тримаємо попередній зсув

  for (;;) {
    size_t got = 0;
    esp_err_t r;

    if (!synced) {
      // Вичерпати чергу DMA, потім дочекатися свіжого блоку: він відповідає
      // останній події ISR. Так зв'язуємо номер блоку з номером події.
      while (i2s_channel_read(rx_chan, raw, BLOCK_BYTES, &got, 0) == ESP_OK && got == BLOCK_BYTES) {
        sample_index += BLOCK_SAMPLES;
        blocks_read++;
      }
      if (got != 0 && got != BLOCK_BYTES) {   // часткове читання -> вирівнятися
        sample_index += got / FRAME_BYTES;
      }
      r = i2s_channel_read(rx_chan, raw, BLOCK_BYTES, &got, pdMS_TO_TICKS(200));
      uint32_t ic = isr_count;
      if (r != ESP_OK || got != BLOCK_BYTES) { sample_index += got / FRAME_BYTES; continue; }
      ev_delta = (int32_t)(ic - 1) - (int32_t)blocks_read;
      synced = true;
      last_ovf = isr_ovf;
      pending |= FLAG_DISCONT;
      st_resync = st_resync + 1;
    } else {
      r = i2s_channel_read(rx_chan, raw, BLOCK_BYTES, &got, pdMS_TO_TICKS(500));
      if (r != ESP_OK || got != BLOCK_BYTES) {
        sample_index += got / FRAME_BYTES;
        synced = false;
        continue;
      }
    }

    // --- час ---
    // Читання TSF іноді затримується (переривання/блокування драйвера Wi-Fi між a і b):
    // на класичному ESP32 ~4 % блоків мали викид +150..+300 мкс. Тривалість самого виклику
    // різна на різних чипах (на C3 вона завжди > 40 мкс), тому поріг адаптивний:
    //  * читаємо до TSF_READ_TRIES разів і беремо спробу з найкоротшим вікном [a, b];
    //  * ведемо «повзучий мінімум» тривалості виклику tsf_bmin (повільно росте, миттєво падає);
    //  * читання добре, якщо вікно <= min(tsf_bmin + TSF_BRACKET_MARGIN_US, TSF_BRACKET_CAP_US);
    //  * погане -> беремо попередній зсув TSF-local (він змінюється на ppm, тобто повільно);
    //    після TSF_MAX_HOLD поганих підряд приймаємо як є, щоб не «застигнути».
    bool wifi = g_wifi_ok;
    int64_t tsf = 0, tsf_minus_local = 0, t1 = esp_timer_get_time();
    if (wifi) {
      int64_t best_w = INT64_MAX;
      for (int k = 0; k < TSF_READ_TRIES; k++) {
        int64_t a = esp_timer_get_time();
        int64_t v = esp_wifi_get_tsf_time(WIFI_IF_STA);
        int64_t b = esp_timer_get_time();
        if (b - a < best_w) { best_w = b - a; tsf = v; tsf_minus_local = v - (a + b) / 2; }
        if (have_tml && best_w * 16 <= tsf_bmin16) break;     // не гірше за мінімум — досить
      }
      int64_t w16 = best_w * 16;
      if (!have_tml || w16 < tsf_bmin16) tsf_bmin16 = w16;      // мінімум падає миттєво
      else tsf_bmin16 += 1;                                       // і росте на 1/16 мкс за блок
      int64_t lim = tsf_bmin16 / 16 + TSF_BRACKET_MARGIN_US;
      if (lim > TSF_BRACKET_CAP_US) lim = TSF_BRACKET_CAP_US;
      if (have_tml && best_w > lim && tsf_hold < TSF_MAX_HOLD) {
        tsf_minus_local = last_tml;          // повільне читання — тримаємо попередній зсув
        tsf_hold++;
        st_tsf_bad = st_tsf_bad + 1;
      } else {
        last_tml = tsf_minus_local;          // стрибок TSF (перепідключення / корекція AP) теж приймаємо
        have_tml = true;
        tsf_hold = 0;
      }
      st_tsf_bmin = (uint32_t)(tsf_bmin16 / 16);
    } else {
      have_tml = false;
    }

    uint32_t ev = blocks_read + ev_delta;
    uint32_t ic = isr_count;
    bool ts_ok = ((int32_t)(ic - 1 - ev) >= 0) && ((int32_t)(ic - ev) <= DMA_BUF_COUNT + 1);
    int64_t t_dma_local = ts_ok ? isr_ts[ev % TS_RING] : t1;

    if (isr_ovf != last_ovf) {      // втратили DMA-буфери -> перевизначити зв'язок
      last_ovf = isr_ovf;
      pending |= FLAG_OVERFLOW | FLAG_DISCONT;
      synced = false;
      ts_ok = false;
    }
    if (!ts_ok) synced = false;

    // --- пакет ---
    uint8_t idx;
    if (xQueueReceive(freeQ, &idx, 0) == pdTRUE) {
      Packet &p = pool[idx];
      p.h.magic = PKT_MAGIC_DATA;
      p.h.version = PKT_VERSION;
      p.h.node_id = NODE_ID;
      p.h.sample_fmt = SAMPLE_FMT_INT16;
      p.h.flags = pending | (wifi ? FLAG_TSF_VALID : 0) | (ts_ok ? FLAG_ISR_TS : 0);
      p.h.seq = seq++;
      p.h.sample_rate = SAMPLE_RATE;
      p.h.sample_index = sample_index;
      p.h.tsf_dma_us = t_dma_local + tsf_minus_local;
      p.h.tsf_read_us = tsf;
      p.h.local_us = t_dma_local;
      p.h.n_samples = BLOCK_SAMPLES;
      p.h.rssi = g_rssi;
      p.h.reserved = 0;
      pending = 0;

      int32_t peak = 0;
      const int slot = g_slot;
      for (int i = 0; i < BLOCK_SAMPLES; i++) {
        int32_t v = raw[2 * i + slot] >> (16 - MIC_GAIN_SHIFT);
        if (v > 32767) v = 32767;
        if (v < -32768) v = -32768;
        p.s[i] = (int16_t)v;
        int32_t a = v < 0 ? -v : v;
        if (a > peak) peak = a;
      }
      if (peak > st_peak) st_peak = peak;
      if (peak > st_peak_status) st_peak_status = peak;
      if (xQueueSend(sendQ, &idx, 0) != pdTRUE) {
        xQueueSend(freeQ, &idx, 0);
        st_drop_pool = st_drop_pool + 1;
      }
    } else {
      st_drop_pool = st_drop_pool + 1;  // мережа не встигає; індекс семплів все одно росте
    }

#if MIC_SLOT_AUTO
    if (auto_n < AUTO_BLOCKS) {
      for (int i = 0; i < BLOCK_SAMPLES; i++) {
        for (int c = 0; c < 2; c++) {
          int32_t v = raw[2 * i + c] >> 8;
          int32_t d = v - prev[c];
          act[c] += d < 0 ? -d : d;
          prev[c] = v;
        }
      }
      if (++auto_n == AUTO_BLOCKS) {
        int def = MIC_CHANNEL_LEFT ? 0 : 1, other = 1 - def;
        // інший слот беремо тільки якщо в ньому явно є сигнал, а в заданому майже нічого
        if (act[other] > 4 * act[def] + 1000) g_slot = other;
        Serial.printf("[mic] slot activity L=%lld R=%lld -> using %s slot%s\n",
                      (long long)act[0], (long long)act[1], g_slot ? "RIGHT" : "LEFT",
                      (act[0] + act[1] == 0) ? " (NO SIGNAL: check SD/SCK/WS wiring)" : "");
      }
    }
#endif

    sample_index += BLOCK_SAMPLES;
    blocks_read++;
    st_blocks = st_blocks + 1;
  }
}

// ---------------------------------------------------------------------
// Мережева задача
// ---------------------------------------------------------------------
static void net_task(void *) {
  int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  int yes = 1;
  setsockopt(sock, SOL_SOCKET, SO_BROADCAST, &yes, sizeof(yes));
  struct sockaddr_in local = {};
  local.sin_family = AF_INET;
  local.sin_port = htons(DISCOVERY_PORT);
  local.sin_addr.s_addr = htonl(INADDR_ANY);
  bind(sock, (struct sockaddr *)&local, sizeof(local));
  int fl = fcntl(sock, F_GETFL, 0);
  fcntl(sock, F_SETFL, fl | O_NONBLOCK);

  if (strlen(SERVER_IP) > 0) {
    memset(&g_server_addr, 0, sizeof(g_server_addr));
    g_server_addr.sin_family = AF_INET;
    g_server_addr.sin_port = htons(DATA_PORT);
    g_server_addr.sin_addr.s_addr = inet_addr(SERVER_IP);
    g_server_known = true;
  }

  uint32_t last_status = 0;
  char rx[128];

  for (;;) {
    uint8_t idx;
    if (xQueueReceive(sendQ, &idx, pdMS_TO_TICKS(20)) == pdTRUE) {
      // застарілий блок не шлемо: для карти в реальному часі він уже марний, а лише
      // подовжує чергу (на ПК втрату видно з розриву sample_index)
      bool stale = (esp_timer_get_time() - pool[idx].h.local_us) > (int64_t)MAX_SEND_AGE_MS * 1000;
      if (stale) {
        st_drop_age = st_drop_age + 1;
      } else if (g_wifi_ok && g_server_known) {
        // Сокет неблокуючий: якщо буфери Wi-Fi/lwIP зайняті, sendto одразу повертає
        // ENOMEM/EAGAIN. Даємо драйверу до SEND_RETRIES мс звільнити буфери.
        int n = -1;
        for (int attempt = 0; attempt <= SEND_RETRIES; attempt++) {
          n = sendto(sock, &pool[idx], sizeof(Packet), 0,
                     (struct sockaddr *)&g_server_addr, sizeof(g_server_addr));
          if (n >= 0) break;
          int e = errno;
          st_last_errno = e;
          if (e != ENOMEM && e != EAGAIN && e != EWOULDBLOCK) break;   // не тимчасова помилка
          st_retry = st_retry + 1;
          vTaskDelay(1);
        }
        if (n < 0) {
          st_send_err = st_send_err + 1;
          int e = st_last_errno;
          if (e == ENOMEM || e == EAGAIN || e == EWOULDBLOCK) st_err_nomem = st_err_nomem + 1;
          else st_err_other = st_err_other + 1;
        } else {
          st_sent = st_sent + 1;
        }
      } else {
        st_drop_net = st_drop_net + 1;
      }
      xQueueSend(freeQ, &idx, 0);
    }

    // beacon від Pi: "TDOA-SRV <port>"
    struct sockaddr_in from;
    socklen_t fl2 = sizeof(from);
    int n = recvfrom(sock, rx, sizeof(rx) - 1, 0, (struct sockaddr *)&from, &fl2);
    if (n > 0) {
      rx[n] = 0;
      if (strncmp(rx, "TDOA-SRV", 8) == 0 && strlen(SERVER_IP) == 0) {
        int port = atoi(rx + 8);
        if (port <= 0) port = DATA_PORT;
        bool changed = !g_server_known || g_server_addr.sin_addr.s_addr != from.sin_addr.s_addr;
        g_server_addr.sin_family = AF_INET;
        g_server_addr.sin_addr = from.sin_addr;
        g_server_addr.sin_port = htons(port);
        g_server_known = true;
        if (changed) Serial.printf("[net] server found: %s:%d\n", inet_ntoa(from.sin_addr), port);
      } else if (strncmp(rx, "TDOA-SET", 8) == 0) {
        // "TDOA-SET <node|0> txp=<0.25 дБм>" — налаштування з ПК без перепрошивки (set_wifi.py)
        int node = atoi(rx + 8), q = 0;
        const char *pt = strstr(rx, "txp=");
        if (pt) q = atoi(pt + 4);
        if ((node == 0 || node == NODE_ID) && q >= 8 && q <= 84) g_txp_req = (int8_t)q;
      }
    }

    // статус раз на секунду (broadcast, поки Pi не знайдено)
    uint32_t now = millis();
    if (g_wifi_ok && now - last_status >= 1000) {
      last_status = now;
      char js[448];
      wifi_ps_type_t ps = WIFI_PS_NONE;
      esp_wifi_get_ps(&ps);
      int8_t txp = 0;
      esp_wifi_get_max_tx_power(&txp);
      uint32_t magic = PKT_MAGIC_STATUS;
      memcpy(js, &magic, 4);
      int len = snprintf(js + 4, sizeof(js) - 4,
                         "{\"node\":%d,\"up\":%lu,\"rssi\":%d,\"blocks\":%lu,\"drop_pool\":%lu,"
                         "\"drop_net\":%lu,\"send_err\":%lu,\"ovf\":%lu,\"resync\":%lu,\"peak\":%ld,\"slot\":%d,"
                         "\"err_nomem\":%lu,\"err_other\":%lu,\"errno\":%d,\"retry\":%lu,\"ps\":%d,\"ps_fix\":%lu,\"tsf_bad\":%lu,\"tsf_bmin\":%lu,"
                         "\"drop_age\":%lu,\"txp\":%d,\"sent\":%lu}",
                         NODE_ID, (unsigned long)(now / 1000), (int)g_rssi, (unsigned long)st_blocks,
                         (unsigned long)st_drop_pool, (unsigned long)st_drop_net,
                         (unsigned long)st_send_err, (unsigned long)isr_ovf,
                         (unsigned long)st_resync, (long)st_peak_status, (int)g_slot,
                         (unsigned long)st_err_nomem, (unsigned long)st_err_other, (int)st_last_errno,
                         (unsigned long)st_retry, (int)ps, (unsigned long)st_ps_fix, (unsigned long)st_tsf_bad, (unsigned long)st_tsf_bmin,
                         (unsigned long)st_drop_age, (int)txp, (unsigned long)st_sent);
      st_peak_status = 0;
      struct sockaddr_in dst;
      if (g_server_known) {
        dst = g_server_addr;
      } else {
        memset(&dst, 0, sizeof(dst));
        dst.sin_family = AF_INET;
        dst.sin_port = htons(DATA_PORT);
        dst.sin_addr.s_addr = htonl(INADDR_BROADCAST);
      }
      sendto(sock, js, 4 + len, 0, (struct sockaddr *)&dst, sizeof(dst));
    }
  }
}

// ---------------------------------------------------------------------
// LED
// ---------------------------------------------------------------------
// Стан індикації: 0 = немає Wi-Fi, 1 = шукаємо Pi, 2 = стрімимо
static void led_state(int state, uint32_t now) {
#if LED_PIN >= 0
#if LED_RGB
  uint8_t r = 0, g = 0, b = 0;
  if (state == 0) r = 16;                                  // червоний
  else if (state == 1) { r = 16; g = 10; }                 // жовтий
  else g = (now / 500) % 2 ? 16 : 2;                       // зелений, блимає
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  rgbLedWrite(LED_PIN, r, g, b);
#else
  neopixelWrite(LED_PIN, r, g, b);
#endif
#else
  bool on;
  if (state == 0) on = (now / 100) % 2;                    // швидко блимає (5 Гц)
  else if (state == 1) on = (now / 500) % 2;               // повільно блимає (1 Гц)
  else on = (now % 2000) >= 150;                           // світиться, коротко гасне раз на 2 с
  digitalWrite(LED_PIN, (on != (LED_ACTIVE_LOW != 0)) ? HIGH : LOW);
#endif
#endif
}

// ---------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.printf("\n=== UCU Shield TDOA node %d ===\n", NODE_ID);
  Serial.printf("I2S: SCK=%d WS=%d SD=%d, %d Hz, block %d\n", PIN_I2S_SCK, PIN_I2S_WS,
                PIN_I2S_SD, SAMPLE_RATE, BLOCK_SAMPLES);
#if LED_PIN >= 0 && !LED_RGB
  pinMode(LED_PIN, OUTPUT);
#endif
  led_state(0, millis());

  char host[24];
  snprintf(host, sizeof(host), "tdoa-node%d", NODE_ID);
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(host);
  esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20);   // 20 МГц: надійніше за 40 МГц
#if WIFI_NO_11B
  // без 802.11b: лише OFDM-швидкості (g/n). Повільні 1–11 Мбіт/с b-швидкості займають
  // ефір у рази довше й переповнюють буфери передачі.
  esp_wifi_set_protocol(WIFI_IF_STA, WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N);
#endif
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  WiFi.setSleep(false);                // без power-save: стабільна затримка та TSF
#if WIFI_TX_POWER_8_5DBM
  WiFi.setTxPower(WIFI_POWER_8_5dBm);  // обхід для C3 Super Mini зі слабкою антеною
#endif

  freeQ = xQueueCreate(POOL_N, sizeof(uint8_t));
  sendQ = xQueueCreate(POOL_N, sizeof(uint8_t));
  for (uint8_t i = 0; i < POOL_N; i++) xQueueSend(freeQ, &i, 0);

  i2s_init();

#if portNUM_PROCESSORS > 1
  xTaskCreatePinnedToCore(audio_task, "audio", 8192, NULL, 20, NULL, 1);
  xTaskCreatePinnedToCore(net_task, "net", 6144, NULL, 10, NULL, 0);
#else
  // ESP32-C3: одне ядро; аудіо все одно має вищий пріоритет за мережу
  xTaskCreate(audio_task, "audio", 8192, NULL, 20, NULL);
  xTaskCreate(net_task, "net", 6144, NULL, 10, NULL);
#endif
}

void loop() {
  static uint32_t last_print = 0, disc_since = 0;
  uint32_t now = millis();

  bool ok = WiFi.status() == WL_CONNECTED;
  if (ok && !g_wifi_ok) {
    Serial.printf("[wifi] connected, IP %s, RSSI %d, ch %d\n",
                  WiFi.localIP().toString().c_str(), WiFi.RSSI(), WiFi.channel());
    WiFi.setSleep(false);
    esp_wifi_set_ps(WIFI_PS_NONE);       // явно: на класичному ESP32 setSleep() до з'єднання може не втриматися
#if WIFI_TX_POWER_QDBM > 0
    esp_wifi_set_max_tx_power(WIFI_TX_POWER_QDBM);
#endif
    wifi_ps_type_t ps = WIFI_PS_MIN_MODEM;
    esp_wifi_get_ps(&ps);
    int8_t txq = 0;
    esp_wifi_get_max_tx_power(&txq);
    Serial.printf("[wifi] power save = %d (0 = off), tx power = %.2f dBm\n", (int)ps, txq / 4.0f);
  }
  if (g_txp_req) {                       // команда з ПК (set_wifi.py)
    int8_t q = g_txp_req;
    g_txp_req = 0;
    esp_err_t e = esp_wifi_set_max_tx_power(q);
    int8_t txq = 0;
    esp_wifi_get_max_tx_power(&txq);
    Serial.printf("[wifi] tx power request %.2f dBm -> %s, now %.2f dBm\n", q / 4.0f, esp_err_to_name(e), txq / 4.0f);
  }
  g_wifi_ok = ok;
  if (ok) {
    g_rssi = (int8_t)WiFi.RSSI();
    disc_since = 0;
  } else {
    if (!disc_since) disc_since = now;
    if (now - disc_since > 15000) {       // підстраховка до auto-reconnect
      Serial.println("[wifi] reconnecting...");
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASS);
      disc_since = now;
    }
  }

  led_state(!ok ? 0 : (!g_server_known ? 1 : 2), now);

  if (now - last_print >= 2000) {
    last_print = now;
    if (ok) {                              // power save не має вмикатися знову; якщо ввімкнувся — вимикаємо
      wifi_ps_type_t ps = WIFI_PS_NONE;
      if (esp_wifi_get_ps(&ps) == ESP_OK && ps != WIFI_PS_NONE) {
        esp_wifi_set_ps(WIFI_PS_NONE);
        st_ps_fix = st_ps_fix + 1;
      }
    }
    Serial.printf("[stat] wifi=%d rssi=%d server=%d blocks=%lu sent=%lu drop_pool=%lu "
                  "drop_net=%lu err=%lu (nomem=%lu other=%lu errno=%d retry=%lu) ovf=%lu resync=%lu peak=%ld slot=%s\n",
                  ok, (int)g_rssi, (int)g_server_known, (unsigned long)st_blocks,
                  (unsigned long)st_sent, (unsigned long)st_drop_pool,
                  (unsigned long)st_drop_net, (unsigned long)st_send_err,
                  (unsigned long)st_err_nomem, (unsigned long)st_err_other, (int)st_last_errno,
                  (unsigned long)st_retry, (unsigned long)isr_ovf, (unsigned long)st_resync, (long)st_peak,
                  g_slot ? "R" : "L");
    st_peak = 0;
  }
  delay(50);
}
