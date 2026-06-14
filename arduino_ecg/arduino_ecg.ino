#include <Wire.h>

#define OV7670_ADDR 0x21

// Camera pins - UPDATED for your ESP32 board
#define VSYNC 25   // Changed from 10
#define HREF 26    // Changed from 9
#define PCLK 27    // Changed from 8

// 8-bit data pins
#define D0 2
#define D1 4      // Changed from 3 (avoiding conflict)
#define D2 5      // Changed from 4
#define D3 12     // Changed from 5
#define D4 13     // Changed from 6
#define D5 14     // Changed from 7
#define D6 15     // Changed from 14
#define D7 18     // Changed from 15

// Buzzer
#define BUZZER 19  // Changed from 17

void ov7670WriteReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(OV7670_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
  delay(1);
}

void setup() {
  Wire.begin(21, 22);  // SDA=21, SCL=22
  Serial.begin(115200);
  
  // Setup buzzer
  pinMode(BUZZER, OUTPUT);
  ledcSetup(0, 2000, 8);
  ledcAttachPin(BUZZER, 0);
  
  // Reset camera
  ov7670WriteReg(0x12, 0x80);
  delay(100);
  
  // Configure for RGB565 QQVGA
  ov7670WriteReg(0x12, 0x14);
  ov7670WriteReg(0x11, 0x01);
  ov7670WriteReg(0x0C, 0x04);
  ov7670WriteReg(0x3E, 0x1A);
  ov7670WriteReg(0x70, 0x3A);
  ov7670WriteReg(0x71, 0x35);
  ov7670WriteReg(0x72, 0x11);
  ov7670WriteReg(0x73, 0xF1);
  ov7670WriteReg(0xA2, 0x02);
  
  // Camera control pins
  pinMode(VSYNC, INPUT);
  pinMode(HREF, INPUT);
  pinMode(PCLK, INPUT);
  
  // Data pins
  pinMode(D0, INPUT);
  pinMode(D1, INPUT);
  pinMode(D2, INPUT);
  pinMode(D3, INPUT);
  pinMode(D4, INPUT);
  pinMode(D5, INPUT);
  pinMode(D6, INPUT);
  pinMode(D7, INPUT);
  
  Serial.println("Hand Detection Ready!");
}

void alarmSiren() {
  Serial.println("🚨 HAND DETECTED! 🚨");
  
  for(int cycle = 0; cycle < 3; cycle++) {
    for(int freq = 1000; freq <= 2000; freq += 100) {
      ledcWriteTone(0, freq);
      delay(20);
    }
    for(int freq = 2000; freq >= 1000; freq -= 100) {
      ledcWriteTone(0, freq);
      delay(20);
    }
  }
  ledcWriteTone(0, 0);
}

uint8_t readPixelByte() {
  while(digitalRead(PCLK) == LOW);
  while(digitalRead(PCLK) == HIGH);
  
  uint8_t data = 0;
  data |= digitalRead(D0) << 0;
  data |= digitalRead(D1) << 1;
  data |= digitalRead(D2) << 2;
  data |= digitalRead(D3) << 3;
  data |= digitalRead(D4) << 4;
  data |= digitalRead(D5) << 5;
  data |= digitalRead(D6) << 6;
  data |= digitalRead(D7) << 7;
  
  return data;
}

bool isSkinColor(uint8_t r, uint8_t g, uint8_t b) {
  if(r > 95 && g > 40 && b > 20) {
    if(r > g && r > b && (r - g) > 15) {
      return true;
    }
  }
  return false;
}

void loop() {
  while(digitalRead(VSYNC) == LOW);
  
  int skinPixels = 0;
  int totalPixels = 0;
  
  while(digitalRead(VSYNC) == HIGH) {
    if(digitalRead(HREF) == HIGH) {
      uint8_t byte1 = readPixelByte();
      uint8_t byte2 = readPixelByte();
      
      if(totalPixels % 20 == 0) {
        uint8_t r = (byte1 & 0xF8);
        uint8_t g = ((byte1 & 0x07) << 5) | ((byte2 & 0xE0) >> 3);
        uint8_t b = (byte2 & 0x1F) << 3;
        
        if(isSkinColor(r, g, b)) {
          skinPixels++;
        }
      }
      totalPixels++;
    }
  }
  
  float skinPercent = (totalPixels > 0) ? ((float)skinPixels / (totalPixels/20) * 100.0) : 0;
  
  Serial.print("Skin: ");
  Serial.print(skinPercent);
  Serial.println("%");
  
  if(skinPercent > 8.0) {
    alarmSiren();
  }
  
  delay(200);
}