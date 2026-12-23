// Runs the real esp32_slave.ino on a PC: interlocks, watchdog, bypass, <CFG>, lost echoes.
//   g++ -std=c++17 -O1 -w -I. test_firmware.cpp -o /tmp/fw_test && /tmp/fw_test
// test_system.py does this automatically when a C++ compiler is available.
#include "Arduino.h"
#include "driver/gpio.h"
uint64_t simUs=0; int trigPin=-1; uint8_t duty[64]; std::string rxq,txq; Ser Serial;
int lvl[64]; void(*isr[64])();
int gpio_get_level(gpio_num_t p){return lvl[p];}
void attachInterrupt(int p,void(*f)(),int){isr[p]=f;}
void updateMotors(); void updateNextSensor(); void sendTelemetry(); void sendInfo(); void pollSerialInput(); bool isClearConfirmed(uint8_t);
#include "../esp32_slave/esp32_slave.ino"
// world: distance per sensor in cm (0 = no obstacle -> echo longer than timeout), miss probability
double dist[4]={150,150,150,150}, pmiss=0; bool dead[4]={0,0,0,0};
struct Ev{uint64_t t;int pin;int l;}; Ev ev[16]; int nev=0;
void digitalWrite(int p,int v){ if(v!=HIGH) return; for(int i=0;i<4;i++) if(TRIG_PINS[i]==p&&!dead[i]){
  bool miss=dist[i]<=0||(rand()/(double)RAND_MAX)<pmiss; uint64_t d=miss?23000:(uint64_t)(dist[i]*58.31);
  ev[nev++]={simUs+400,ECHO_PINS[i],1}; ev[nev++]={simUs+400+d,ECHO_PINS[i],0}; }}
void run(double ms){ uint64_t end=simUs+ms*1000; while(simUs<end){ simUs+=100;
  for(int i=0;i<nev;){ if(ev[i].t<=simUs){int p=ev[i].pin; lvl[p]=ev[i].l; uint64_t s=simUs; simUs=ev[i].t; isr[p](); simUs=s; ev[i]=ev[--nev];} else i++; }
  loop(); } }
int bad=0;
#define CHECK(c,...) do{ if(!(c)){bad++; printf("FAIL %s | ",#c);} else printf("ok   "); printf(__VA_ARGS__); printf("\n"); }while(0)
// forward outputs are on LPWM pins because INVERT_*_MOTOR = true
int fwdL(){return duty[PIN_L_LPWM]-duty[PIN_L_RPWM];} int fwdR(){return duty[PIN_R_LPWM]-duty[PIN_R_RPWM];}
void cmd(int l,int r,double ms,const char*suf=""){ double t=0; while(t<ms){ char b[64]; snprintf(b,64,"<CMD,%d,%d%s>\n",l,r,suf); rxq+=b; run(40); t+=40; } }
int main(){
  setup(); CHECK(txq.find("<INFO,FW=2.0.1,STOP=35")!=std::string::npos,"boot INFO %s",txq.c_str());
  run(1000); CHECK(fwdL()==0&&fwdR()==0,"no command -> no motion");
  cmd(200,200,800); CHECK(fwdL()==200&&fwdR()==200,"clear road L=%d",fwdL());
  run(340); CHECK(fwdL()==200,"watchdog not yet (~380 ms) L=%d",fwdL()); run(120); CHECK(fwdL()==0,"watchdog stopped by 515 ms L=%d",fwdL());
  dist[0]=30; cmd(200,200,600); CHECK(fwdL()==0,"front 30 cm blocks forward"); cmd(-200,-200,600); CHECK(fwdL()==-200,"reverse still allowed %d",fwdL());
  dist[0]=150; dist[1]=20; cmd(-200,-200,800); CHECK(fwdL()==0,"rear 20 cm blocks reverse"); cmd(200,200,800); CHECK(fwdL()==200,"forward allowed again %d",fwdL());
  cmd(200,200,120,",1"); dist[0]=10; cmd(200,200,600,",1"); CHECK(fwdL()==200,"bypass drives"); cmd(200,200,300); CHECK(fwdL()==0,"bypass off -> blocked");
  dist[1]=150;
  // noise tests: person at 100 cm; report range of D1 while 10/30 % of echoes are lost
  for(double p: {0.1,0.3}){ pmiss=0; dist[0]=100; cmd(0,0,1500); pmiss=p; int lo=999,hi=0,far=0,n=0; for(int i=0;i<1500;i++){run(20); rxq+="<CMD,0,0>\n"; int d=distancesCm[0]; lo=min(lo,d);hi=max(hi,d); n++; far+=d>130;} printf("     100 cm, miss %.0f%%: D1 %d..%d, >130 cm in %.2f%% of time\n",p*100,lo,hi,100.0*far/n); }
  for(double p: {0.1,0.3}){ pmiss=0; dist[0]=20; cmd(0,0,1500); pmiss=p; int on=0,n=0; for(int i=0;i<1500;i++){run(20); rxq+="<CMD,200,200>\n"; n++; on+=fwdL()>0;} printf("     wall 20 cm, miss %.0f%%: motors on %.2f%% of 30 s\n",p*100,100.0*on/n); CHECK(on*100.0/n<(p<0.2?0.1:1.0),"interlock holds"); }
  pmiss=0; dist[0]=0; cmd(200,200,1500); CHECK(distancesCm[0]==400&&fwdL()==200,"open space -> 400, drives (%d, %d)",distancesCm[0],fwdL());
  dead[0]=true; cmd(200,200,1500); CHECK(fwdL()==0&&sensorFault,"dead front sensor blocks forward"); dead[0]=false; dist[0]=150; cmd(200,200,1200); CHECK(fwdL()==200,"sensor back");
  txq=""; rxq+="<CFG,9,42,38,6,39,45,400>\n"; run(100); CHECK(txq.find("CFGACK")==std::string::npos&&cfgStopCm==35,"stop 9 cm rejected");
  rxq+="<CFG,35,42,38,6,39,45,400>\n"; run(100); CHECK(txq.find("<CFGACK,35,42,38,6.0,39.0,45.0,400>")!=std::string::npos,"CFG accepted");
  // approach at 0.65 m/s: where does the output reach 0?
  for(double p:{0.0,0.1,0.3}){ double worst=99; for(int k=0;k<60;k++){ pmiss=0; dist[0]=150; cmd(200,200,1000); pmiss=p; double d=150; int g=0; while(d>0&&(fwdL()>0||d>35)){ rxq+="<CMD,200,200>\n"; for(int i=0;i<4;i++){run(5); d-=0.325; dist[0]=d>2?d:2;} if(++g>400)break;} worst=min(worst,d);} printf("     approach 0.65 m/s, miss %.0f%%: motors off with >= %.1f cm left (worst of 60)\n",p*100,worst); CHECK(worst>(p>0.2?0:12),"stop margin"); }
  // thresholds: 34 and 35 cm block, 36 cm drives when nothing was latched before, a latched stop needs 42 cm
  pmiss=0; dist[0]=dist[1]=150; for(int cm: {34,35}){ dist[0]=150; cmd(200,200,1200); dist[0]=cm+0.5; cmd(200,200,600); CHECK(fwdL()==0&&fwdR()==0,"front %d cm blocks",cm); }
  dist[0]=36.5; cmd(200,200,1200); CHECK(fwdL()==0,"36 cm does not release a latched stop"); dist[0]=150; cmd(200,200,1200); dist[0]=36.5; cmd(200,200,1200); CHECK(fwdL()==200,"36 cm from the free side drives %d",fwdL());
  // turning on the spot: one blocked side stops one direction, both blocked sides stop both wheels
  dist[0]=30; dist[1]=150; for(int s: {1,-1}){ cmd(200*s,-200*s,800); CHECK(fwdL()<=0&&fwdR()<=0,"turn %d, front blocked: %d/%d",s,fwdL(),fwdR()); }
  dist[1]=30; for(int s: {1,-1}){ cmd(200*s,-200*s,800); CHECK(fwdL()==0&&fwdR()==0,"turn %d, both blocked: %d/%d",s,fwdL(),fwdR()); }
  printf(bad?"FIRMWARE: %d FAILED\n":"FIRMWARE: all passed\n",bad); return bad; }
