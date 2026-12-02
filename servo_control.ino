#include <Servo.h>

Servo myServo1;
Servo myServo2;
int angle1;
int angle2;
bool flag;

//fali paljenje lasera

void setup() {
  myServo1.attach(10);
  myServo2.attach(9);
  flag = true;
  Serial.begin(9600);
}

void loop() {
  if (flag) {
    angle1 = 90;
    angle2 = 90;
    flag = false;
  }
  if (Serial.available() > 0) {
    String data = Serial.readStringUntil('\n');
    int commaIndex = data.indexOf(',');
    if (commaIndex > 0) {
      angle1 = data.substring(0, commaIndex).toInt();
      angle2 = data.substring(commaIndex + 1).toInt();
    }
  }
  myServo1.write(angle1);
  myServo2.write(angle2);
  delay(10);
}
