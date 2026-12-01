/*
  ========================================================================
  PROYECTO: Monitor de Calidad del Aire & Alarma de Fuego (IoT + ML)
  CURSO   : Machine Learning - UPAO Ciclo 8
  MODO    : ESP32 MODO ESTACIÓN (Se conecta a tu red Wi-Fi)
  ========================================================================

  CONEXIONES FÍSICAS EN ESP32 (REVISAR CUIDADOSAMENTE):
  1. Sensor Calidad de Aire (MP503 / Gas Analógico):
     - VCC  -> 3V3 del ESP32
     - GND  -> GND del ESP32
     - AOUT -> GPIO 34 (Pin D34)
     - DOUT -> (Sin conectar)

  2. Sensor DHT11 (Azul):
     - VCC / (+)      -> 3V3 del ESP32
     - GND / (-)      -> GND del ESP32
     - OUT / DATA / S -> GPIO 27 (Pin D27)

  3. Actuadores:
     - LED Verde (Seguro) : Pata LARGA (+) -> resistencia 220Ω -> Pin D5 (GPIO 5)
                            Pata CORTA (-) -> GND del ESP32
     - LED Rojo (Alarma)  : Pata LARGA (+) -> resistencia 220Ω -> Pin D4 (GPIO 4)
                            Pata CORTA (-) -> GND del ESP32
     - Buzzer             : Pin D18 (GPIO 18) al positivo (+), negativo (-) a GND
*/

#include <DHT.h>
#include <HTTPClient.h>
#include <WebServer.h>
#include <WiFi.h>

// ========================================================================
// 1. CONFIGURACIÓN DE TU RED WI-FI (MODO ESTACIÓN - CONECTAR A TU ROUTER)
// ========================================================================
// Escribe aquí el nombre exacto (SSID) y la contraseña de tu red Wi-Fi:
const char *wifi_ssid     = "LAB11IOT";
const char *wifi_password = "12345678";

// Dirección IP local de la PC donde corre el servidor (iniciar_dashboard.bat):
// (IP actual detectada en tu PC: 10.85.89.240)
const char *server_ip     = "10.85.89.240";
const int   server_port   = 8000;

// Clave de seguridad de la API (sincronizada con el .env):
const char *API_KEY       = "c45ae948e676f03d5c12044634f705de";

WebServer server(80);

// ========================================================================
// 2. DEFINICIÓN DE PINES
// ========================================================================
#define PIN_SENSOR_AIRE 34 // Pin D34 (ADC1)
#define PIN_DHT         27 // Pin D27 (DATA)
#define DHTTYPE         DHT11

const int PIN_LED_NORMAL = 5;  // Pin D5 (LED Verde)
const int PIN_LED_ALARM  = 4;  // Pin D4 (LED Rojo)
const int PIN_BUZZER     = 18; // Pin D18 (Buzzer)

DHT dht(PIN_DHT, DHTTYPE);

// Variables de sensores
float temp = 24.0;
float hum  = 50.0;
int rawAire = 380;
float factorHumo = 0.0;
float tvoc = 10.0;
float pm25 = 0.05;
float pm10 = 0.04;
float eco2 = 400.0;

int estadoAlarma = 0; // 0 = Seguro, 1 = Fuego
unsigned long ultimaOrdenServidor = 0;

// Función para activar el buzzer (compatible con buzzers activos Y pasivos)
void sonarAlarmaBuzzer(bool encender) {
  if (encender) {
    tone(PIN_BUZZER, 2400);
    digitalWrite(PIN_BUZZER, HIGH);
  } else {
    noTone(PIN_BUZZER);
    digitalWrite(PIN_BUZZER, LOW);
  }
}

void aplicarActuadores(int alarma) {
  estadoAlarma = alarma;
  if (alarma == 1) {
    digitalWrite(PIN_LED_NORMAL, LOW);  // Apagar verde
    digitalWrite(PIN_LED_ALARM, HIGH);  // Encender rojo
    sonarAlarmaBuzzer(true);            // Sonar buzzer
  } else {
    digitalWrite(PIN_LED_NORMAL, HIGH); // Encender verde
    digitalWrite(PIN_LED_ALARM, LOW);   // Apagar rojo
    sonarAlarmaBuzzer(false);           // Silenciar buzzer
  }
}

// ========================================================================
// 3. RUTAS WEB EN EL ESP32
// ========================================================================
void handleRoot() {
  String html = "<!DOCTYPE html><html><head><meta charset='UTF-8'><title>ESP32 ML Sensor</title>";
  html += "<style>body{font-family:sans-serif;background:#f8fafc;color:#0f172a;padding:24px;text-align:center;}";
  html += ".box{background:#fff;border-radius:12px;padding:20px;max-width:380px;margin:20px auto;border:1px solid #e2e8f0;box-shadow:0 2px 8px rgba(0,0,0,0.05);}";
  html += "</style></head><body>";
  html += "<h2>Monitor de Calidad de Aire - UPAO</h2>";
  html += "<div class='box'>";
  html += "<p><strong>Temperatura:</strong> " + String(temp, 1) + " °C</p>";
  html += "<p><strong>Humedad:</strong> " + String(hum, 1) + " %</p>";
  html += "<p><strong>Sensor Aire (AOUT):</strong> " + String(rawAire) + "</p>";
  html += "<p><strong>Estado:</strong> " +
          String(estadoAlarma == 1
                     ? "<span style='color:#dc2626;font-weight:bold;'>PELIGRO HUMO</span>"
                     : "<span style='color:#059669;font-weight:bold;'>AIRE NORMAL</span>") +
          "</p>";
  html += "</div>";
  html += "<p>Dashboard en PC: <strong>http://" + String(server_ip) + ":" + String(server_port) + "</strong></p>";
  html += "</body></html>";
  server.send(200, "text/html", html);
}

void handleSensors() {
  String json = "{";
  json += "\"temperature\":" + String(temp, 2) + ",";
  json += "\"humidity\":" + String(hum, 2) + ",";
  json += "\"tvoc\":" + String(tvoc, 1) + ",";
  json += "\"eco2\":" + String(eco2, 1) + ",";
  json += "\"raw_h2\":" + String(12400.0 + (factorHumo * 800.0), 1) + ",";
  json += "\"raw_ethanol\":" + String(18600.0 + (factorHumo * 1200.0), 1) + ",";
  json += "\"pressure\":939.5,";
  json += "\"pm1_0\":" + String(pm10, 3) + ",";
  json += "\"pm2_5\":" + String(pm25, 3) + ",";
  json += "\"nc0_5\":" + String(0.1 + (factorHumo * 25.0), 3) + ",";
  json += "\"nc1_0\":" + String(0.02 + (factorHumo * 4.0), 3) + ",";
  json += "\"nc2_5\":" + String(0.005 + (factorHumo * 0.1), 3) + ",";
  json += "\"raw_aire\":" + String(rawAire) + ",";
  json += "\"device_id\":\"ESP32_WIFI_ML\"";
  json += "}";
  server.send(200, "application/json", json);
}

void handleSetAlarm() {
  if (server.hasArg("fire")) {
    int alarma = server.arg("fire").toInt();
    ultimaOrdenServidor = millis();
    if (alarma == 1) {
      Serial.println(">>> ALERTA DE FUEGO (Servidor): Activando LED Rojo y Buzzer <<<");
    }
    aplicarActuadores(alarma);
  }
  server.send(200, "text/plain", "OK");
}

// ========================================================================
// 4. SETUP
// ========================================================================
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println("\n========================================================");
  Serial.println("   ESP32 INICIANDO MODO ESTACIÓN (CONEXIÓN A RED WI-FI)");
  Serial.println("========================================================");

  pinMode(PIN_LED_NORMAL, OUTPUT);
  pinMode(PIN_LED_ALARM, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);

  // Secuencia de prueba física secuencial para verificar cada actuador:
  Serial.println("[TEST 1/3] Encendiendo LED VERDE (Pin D5 / GPIO 5)...");
  digitalWrite(PIN_LED_NORMAL, HIGH);
  digitalWrite(PIN_LED_ALARM, LOW);
  delay(800);

  Serial.println("[TEST 2/3] Encendiendo LED ROJO (Pin D4 / GPIO 4)...");
  digitalWrite(PIN_LED_NORMAL, LOW);
  digitalWrite(PIN_LED_ALARM, HIGH);
  delay(800);

  Serial.println("[TEST 3/3] Probando BUZZER (Pin D18 / GPIO 18)...");
  sonarAlarmaBuzzer(true);
  delay(250);
  sonarAlarmaBuzzer(false);

  // Estado inicial seguro: solo LED Verde encendido
  aplicarActuadores(0);
  Serial.println("[OK] Estado Seguro inicial: LED Verde ON (D5), LED Rojo OFF (D4).");

  analogReadResolution(12);
  dht.begin();

  // Conectar a la red Wi-Fi configurada
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(wifi_ssid, wifi_password);

  Serial.print("\n[*] Conectando a la red Wi-Fi: ");
  Serial.println(wifi_ssid);

  int intentos = 0;
  while (WiFi.status() != WL_CONNECTED && intentos < 30) {
    delay(500);
    Serial.print(".");
    intentos++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[OK] Conectado exitosamente a la red Wi-Fi!");
    Serial.print("[*] IP asignada al ESP32: ");
    Serial.println(WiFi.localIP());
    Serial.print("[*] Servidor destino: http://");
    Serial.print(server_ip);
    Serial.print(":");
    Serial.println(server_port);
  } else {
    Serial.println("\n[!] No se pudo conectar al Wi-Fi. Revisa wifi_ssid y wifi_password.");
  }

  server.on("/", handleRoot);
  server.on("/api/sensors", handleSensors);
  server.on("/set_alarm", handleSetAlarm);
  server.begin();
}

unsigned long ultimaLectura = 0;

void loop() {
  server.handleClient();

  if (millis() - ultimaLectura > 1000) {
    ultimaLectura = millis();

    // 1. Leer DHT11
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    bool dhtOk = (!isnan(t) && !isnan(h));
    if (dhtOk) {
      temp = t;
      hum  = h;
    } else {
      Serial.println("[AVISO HARDWARE] DHT11 no responde en Pin D27 (revisar 3V3, GND y DATA).");
    }

    // 2. Leer Sensor de Aire (AOUT)
    rawAire = analogRead(PIN_SENSOR_AIRE);
    if (rawAire == 0) {
      Serial.println("[AVISO HARDWARE] Aire AOUT = 0 en Pin D34 (revisar cable AOUT, 3V3 y GND).");
    }

    // 3. Calibración del umbral de humo:
    factorHumo = constrain((float)(rawAire - 1500) / 1600.0, 0.0, 1.0);
    tvoc = 10.0 + (factorHumo * 1400.0);
    pm25 = 0.05 + (factorHumo * 4.2);
    pm10 = 0.04 + (factorHumo * 3.8);
    eco2 = 400.0 + (factorHumo * 450.0);

    Serial.printf("[SENSOR] Temp: %.1f C | Hum: %.1f %% | Aire AOUT: %d | FactorHumo: %.2f\n",
                  temp, hum, rawAire, factorHumo);

    // 4. Enviar a la PC por HTTP POST
    if (WiFi.status() == WL_CONNECTED) {
      HTTPClient http;
      String serverUrl = "http://" + String(server_ip) + ":" + String(server_port) + "/api/predict";
      http.begin(serverUrl);
      http.addHeader("Content-Type", "application/json");
      http.addHeader("X-API-Key", API_KEY);
      http.setTimeout(1000);

      String jsonPayload = "{";
      jsonPayload += "\"temperature\":" + String(temp, 2) + ",";
      jsonPayload += "\"humidity\":" + String(hum, 2) + ",";
      jsonPayload += "\"tvoc\":" + String(tvoc, 1) + ",";
      jsonPayload += "\"eco2\":" + String(eco2, 1) + ",";
      jsonPayload += "\"raw_h2\":" + String(12400.0 + (factorHumo * 800.0), 1) + ",";
      jsonPayload += "\"raw_ethanol\":" + String(18600.0 + (factorHumo * 1200.0), 1) + ",";
      jsonPayload += "\"pressure\":939.5,";
      jsonPayload += "\"pm1_0\":" + String(pm10, 3) + ",";
      jsonPayload += "\"pm2_5\":" + String(pm25, 3) + ",";
      jsonPayload += "\"nc0_5\":" + String(0.1 + (factorHumo * 25.0), 3) + ",";
      jsonPayload += "\"nc1_0\":" + String(0.02 + (factorHumo * 4.0), 3) + ",";
      jsonPayload += "\"nc2_5\":" + String(0.005 + (factorHumo * 0.1), 3) + ",";
      jsonPayload += "\"raw_aire\":" + String(rawAire) + ",";
      jsonPayload += "\"device_id\":\"ESP32_WIFI_ML\"";
      jsonPayload += "}";

      int httpCode = http.POST(jsonPayload);
      if (httpCode > 0) {
        String response = http.getString();
        ultimaOrdenServidor = millis();
        Serial.printf("[HTTP %d] Inferencia recibida del servidor.\n", httpCode);
        if (response.indexOf("\"fire_alarm\":1") != -1 ||
            response.indexOf("\"fire_alarm\": 1") != -1) {
          aplicarActuadores(1);
        } else {
          aplicarActuadores(0);
        }
      } else {
        Serial.printf("[HTTP] Error enviando a %s: %s\n",
                      serverUrl.c_str(), http.errorToString(httpCode).c_str());
      }
      http.end();
    } else {
      Serial.println("[WIFI] Esperando reconexion a la red Wi-Fi...");
    }

    // 5. Respaldo local automático si pasaron >3s sin orden del servidor PC:
    if (millis() - ultimaOrdenServidor > 3000) {
      aplicarActuadores(rawAire >= 1725 ? 1 : 0);
    }
  }
}
