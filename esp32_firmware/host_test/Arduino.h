// Minimal Arduino/ESP32 stand-in: runs the real sketch on a PC against simulated time and pins.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdarg>
#include <string>
#include <algorithm>
using std::min; using std::max; using std::isfinite;
#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define CHANGE 3
#define IRAM_ATTR
#define ESP_ARDUINO_VERSION 30000
#define ESP_ARDUINO_VERSION_VAL(a,b,c) ((a)*10000+(b)*100+(c))
#define constrain(x,a,b) ((x)<(a)?(a):((x)>(b)?(b):(x)))
extern uint64_t simUs; extern int trigPin; extern uint8_t duty[64]; extern std::string rxq, txq;
inline uint32_t millis(){return simUs/1000;} inline uint32_t micros(){return simUs;}
inline void delayMicroseconds(int){}
void digitalWrite(int p,int v); inline void pinMode(int,int){}
inline int digitalPinToInterrupt(int p){return p;} void attachInterrupt(int,void(*)(),int);
inline bool ledcAttach(int,int,int){return true;} inline void ledcWrite(int p,int d){duty[p]=d;}
inline void btStop(){}
struct Ser{void begin(int){} int available(){return rxq.size();} int read(){int c=rxq[0];rxq.erase(0,1);return c;}
 void printf(const char*f,...){char b[256];va_list a;va_start(a,f);vsnprintf(b,256,f,a);va_end(a);txq+=b;}};
extern Ser Serial;
typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
#define portENTER_CRITICAL_ISR(x)
#define portEXIT_CRITICAL_ISR(x)
#define portENTER_CRITICAL(x)
#define portEXIT_CRITICAL(x)
