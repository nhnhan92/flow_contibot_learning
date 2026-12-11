
#define VALVE1_PIN 9  // Arduino digital pin 9 (PWM)
#define VALVE2_PIN 10  // Arduino digital pin 9 (PWM)
#define VALVE3_PIN 3  // Arduino digital pin 9 (PWM)
#define SUCTION_RELEASE 12  
#define SUCTION_FORCE 7  
void serialEvent();
const int FLOW_SENSOR_MODULE1   = A0;  // PF2M711-C8 analog output (1–5 V)
const int FLOW_SENSOR_MODULE2   = A1;  // PF2M711-C8 analog output (1–5 V)
const int FLOW_SENSOR_MODULE3   = A2;  // PF2M711-C8 analog output (1–5 V)
const int PRESS_PIN  = A3;  // ISE20A analog output   (1–5 V)

// ADC reference (default 5.0 V). If you measure 4.98 V, you can put that here.
const float VREF = 4.72f;

// ---- Flow sensor PF2M711-C8 parameters ----
const float FLOW_MIN_LPM = 0.0f;   // L/min at 1.0 V
const float FLOW_MAX_LPM = 10.0f;  // L/min at 5.0 V
// Per-module zero offset: run with valves closed, read the resting L/min value,
// set each constant to that value so processed flow reads 0 at rest.
const float FLOW_ZERO1_LPM = 1.0f;
const float FLOW_ZERO2_LPM = 1.0f;
const float FLOW_ZERO3_LPM = 1.0f;

// ---- Pressure sensor ISE20A parameters ----
const float P_MIN_MPA    = 0.0f;   // MPa at 1.0 V
const float P_MAX_MPA    = 1.0f;   // MPa at 5.0 V
const float P_ZERO_MPA   = 0.0f;   // MPa at rest (run with valves closed, set to resting value)
const float PRESS_ALPHA  = 0.15f;  // IIR smoothing — same as FLOW_ALPHA

const float P_V_LOW = 1.0f, P_V_HIGH = 5.0f;            // sensor output span (V) -- datasheet
const float P_KPA_AT_V_LOW = 0.0f;                       // e.g. atmosphere      -- datasheet
const float P_KPA_AT_V_HIGH = -101.3f;                   // e.g. full vacuum     -- datasheet
const float P_ZERO_KPA = -0.05f;                           // reading at atmosphere, recalibrate
static bool press_init = false;  static float filt_press_kpa = 0.0f;
// Sampling period
const unsigned long SAMPLE_PERIOD_MS = 50;  // 100 Hz
const unsigned long RAMP_PERIOD_MS   = 100;   // PWM ramp update (100 Hz)

unsigned long lastSampleMs = 0;
unsigned long lastRampMs   = 0;

const float PWM_STEP = 1; 
const float PWM_STEP_FAST = 2; 

const unsigned MAX_PWM = 28;
// ADC averaging: take N samples and return the mean raw count
const int ADC_AVG_N = 10;
int readADCAvg(int pin) {
  long sum = 0;
  for (int i = 0; i < ADC_AVG_N; i++) sum += analogRead(pin);
  return (int)(sum / ADC_AVG_N);
}

float adcToVoltage(int raw) {
  return (raw * VREF) / 1023.0f;
}

// Map a 1–5 V signal to [minVal, maxVal]
float voltToLinear(float v, float minVal, float maxVal) {
  if (v < 1.0f) v = 1.0f;
  if (v > 5.0f) v = 5.0f;
  return minVal + (v - 1.0f) * (maxVal - minVal) / 4.0f;
}

// IIR low-pass filter state (initialised on first sample, -1 = uninitialised)
const float FLOW_ALPHA = 0.15f;  // 0 = max smoothing, 1 = no filter
static float filt_flow1 = -1.0f;
static float filt_flow2 = -1.0f;
static float filt_flow3 = -1.0f;
static float filt_press = -1.0f;

float iirFlow(float &state, float newVal) {
  if (state < 0.0f) state = newVal;  // seed on first call
  state = FLOW_ALPHA * newVal + (1.0f - FLOW_ALPHA) * state;
  return state;
}
// Current and target PWM values (0..255)
int pwm1_cur = 0, pwm2_cur = 0, pwm3_cur = 0;
int pwm1_target = 0, pwm2_target = 0, pwm3_target = 0;
int pwm_init_extra = 0;
int base1 = 149;
int base2 = 151;
int base3 = 149;
int pww_init1 = base1 + pwm_init_extra;
int pww_init2 = base2 + pwm_init_extra;
int pww_init3 = base3 + pwm_init_extra;
int init_min = 140;

// True once the ramp has stopped changing for the current command (see
// updatePwmRamps). Starts true (nothing commanded yet, already "reached"
// at rest) so no spurious DONE fires before the first real command;
// parsePwmCommand resets it to false on every new command so the ramp's
// completion gets signalled exactly once per command, even one that
// resolves in a single tick (e.g. snapping straight to 0).
bool pwmReached = true;

void applyPwm() {
  analogWrite(VALVE1_PIN, pwm1_cur);
  analogWrite(VALVE2_PIN, pwm2_cur);
  analogWrite(VALVE3_PIN, pwm3_cur);
}
// Ramp one PWM value toward its target. Steps by PWM_STEP_FAST while the
// target is still more than one count away ("far"); once within one count,
// snaps straight to it (equivalent to a final PWM_STEP=1 step).
float rampPwm(int current, int target, int init) {
  if (target <= init) {
    return 0;
  }
  if (current < target) {
    if (current < init_min) {
      return init_min;  // jump past the pre-open deadband in one step
    }
    if (target - current > 1) {
      return current + PWM_STEP;  // still far -- fast step
    }
    return target;  // within one step -- close the gap directly
  }
  if (current > target) {
    if (current - target > 1) {
      return current - PWM_STEP;  // still far -- fast step
    }
    return target;  // within one step -- close the gap directly
  }
  return current;  // already at target
}

void updatePwmRamps() {

  int old1 = pwm1_cur;
  int old2 = pwm2_cur;
  int old3 = pwm3_cur;

  pwm1_cur = rampPwm(pwm1_cur, pwm1_target,pww_init1);
  pwm2_cur = rampPwm(pwm2_cur, pwm2_target,pww_init2);
  pwm3_cur = rampPwm(pwm3_cur, pwm3_target,pww_init3);

  bool changed = (pwm1_cur != old1) || (pwm2_cur != old2) || (pwm3_cur != old3);
  if (changed) {
    applyPwm();
  }

  // Signal ramp completion once per command: fires the first tick nothing
  // moved. Deliberately NOT "pwm*_cur == pwm*_target" -- rampPwm's low-end
  // special case (target <= init) snaps cur to 0 while target stays at
  // init+a, so cur never equals target there; "stopped changing" is the
  // signal that actually generalizes to every rampPwm branch.
  if (!changed && !pwmReached) {
    Serial.println("DONE");
    pwmReached = true;
  }

  digitalWrite(SUCTION_RELEASE, LOW);
}

void parsePwmCommand(const String &line) {
  // Expect "A B C"
  int a, b, c;
  if (sscanf(line.c_str(), "%d %d %d", &a, &b, &c) == 3) {
    // Clamp incoming command to the flowbot's valid PWM range (0-26,
    // see hardware/flowbot.py's pwm_max) before applying the init offset below.
    if (a > MAX_PWM) a = MAX_PWM;
    if (b > MAX_PWM) b = MAX_PWM;
    if (c > MAX_PWM) c = MAX_PWM;

    if (a + pww_init1 < 0)   a = 0;
    if (a + pww_init1> 255) a = 255;
    if (b + pww_init2 < 0)   b = 0;
    if (b + pww_init2> 255) b = 255;
    if (c + pww_init3< 0)   c = 0;
    if (c + pww_init3> 255) c = 255;

    pwm1_target = a + pww_init1;
    pwm2_target = b + pww_init2;
    pwm3_target = c + pww_init3;
    pwmReached = false;  // a new target is live -- updatePwmRamps will signal DONE once reached

    // ACK echoes the original requested values (a, b, c) so Python can verify receipt.
    // Format matches what _serial_reader_thread expects: "ACK p1 p2 p3\n"
    Serial.print("ACK ");
    Serial.print(a); Serial.print(" ");
    Serial.print(b); Serial.print(" ");
    Serial.println(c);
  } else {
    Serial.print("# Invalid command: ");
    Serial.println(line);
  }
}


void setup() {
  
  pinMode(VALVE1_PIN, OUTPUT);
  pinMode(VALVE2_PIN, OUTPUT);
  pinMode(VALVE3_PIN, OUTPUT);
  pinMode(SUCTION_RELEASE, OUTPUT);
  pinMode(SUCTION_FORCE, OUTPUT);

  Serial.begin(115200);
  Serial.setTimeout(50);  // for readStringUntil
  // Start with all valves off
  // pwm1_cur = pww_init1;
  // pwm2_cur = pww_init2;
  // pwm3_cur = pww_init3;
  // pwm1_target = pww_init1;
  // pwm2_target = pww_init2;
  // pwm3_target = pww_init3;
  applyPwm();
  digitalWrite(SUCTION_RELEASE, LOW);
  digitalWrite(SUCTION_FORCE, LOW);
  lastSampleMs = millis();
  lastRampMs   = millis();
}

void loop() {
  unsigned long now = millis();
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() > 0 && line.charAt(0) != '#') {

      if (line.equalsIgnoreCase("r")|| line.equalsIgnoreCase("release")){
        Serial.println("SUCTION: OFF");
        digitalWrite(SUCTION_RELEASE, HIGH);
        digitalWrite(SUCTION_FORCE, LOW);
        delay(100);
      } else if (line.equalsIgnoreCase("sf")|| line.equalsIgnoreCase("suction_force_on")){
        Serial.println("SUCTION: ON - FORCED");
        digitalWrite(SUCTION_FORCE, HIGH);
      } else if (line.equalsIgnoreCase("q")|| line.equalsIgnoreCase("quit")){
        Serial.println("RESETTING");
        pwm1_target = 0;
        pwm2_target = 0;
        pwm3_target = 0;
        pwmReached = false;
        updatePwmRamps();
        digitalWrite(SUCTION_RELEASE, HIGH);
        delay(1000);
      } else if (line.charAt(0) == 'e' || line.charAt(0) == 'E') {
        // "e N" command to set pwm_init_extra
        int extra;
        // skip the first character ('e') and parse the rest
        if (sscanf(line.c_str() + 1, "%d", &extra) == 1) {
          pwm_init_extra = extra;
          Serial.print("# pwm_init_extra updated to ");
          Serial.println(pwm_init_extra);
          pww_init1 = base1 + pwm_init_extra;
          pww_init2 = base2 + pwm_init_extra;
          pww_init3 = base3 + pwm_init_extra;

          pwm1_target = constrain(pww_init1, 0, 255);
          pwm2_target = constrain(pww_init2, 0, 255);
          pwm3_target = constrain(pww_init3, 0, 255);
          pwmReached = false;
          }
      } else if (line.charAt(0) == 'i' || line.charAt(0) == 'I') {
        int init_1, init_2, init_3;
        if (sscanf(line.c_str() + 1, "%d %d %d", &init_1, &init_2, &init_3) == 3) {

          base1 = init_1;
          base2 = init_2;
          base3 = init_3;
          pww_init1 = base1 + pwm_init_extra;
          pww_init2 = base2 + pwm_init_extra;
          pww_init3 = base3 + pwm_init_extra;
          pwm1_target = constrain(base1, 0, 255);
          pwm2_target = constrain(base2, 0, 255);
          pwm3_target = constrain(base3, 0, 255);
          pwmReached = false;
          }
      } else {
        parsePwmCommand(line);
      }
    }
        }
  // ---- 2) Ramp PWM toward target each loop ----
  if (now - lastRampMs >= RAMP_PERIOD_MS) {
    lastRampMs = now;
    updatePwmRamps();
  }

  // ---- 3) Periodic sensor sampling and CSV output ----
  
  if (now - lastSampleMs >= SAMPLE_PERIOD_MS) {
      lastSampleMs += SAMPLE_PERIOD_MS;

      // Read sensors — averaged then IIR-filtered
      int rawFlow1 = readADCAvg(FLOW_SENSOR_MODULE1);
      int rawFlow2 = readADCAvg(FLOW_SENSOR_MODULE2);
      int rawFlow3 = readADCAvg(FLOW_SENSOR_MODULE3);
      int rawPress = readADCAvg(PRESS_PIN);

      // int rawFlow1 = analogRead(FLOW_SENSOR_MODULE1);
      // int rawFlow2 = analogRead(FLOW_SENSOR_MODULE2);
      // int rawFlow3 = analogRead(FLOW_SENSOR_MODULE3);
      // int rawPress = analogRead(PRESS_PIN);

      float vFlow1 = adcToVoltage(rawFlow1);
      float vFlow2 = adcToVoltage(rawFlow2);
      float vFlow3 = adcToVoltage(rawFlow3);
      float vPress = adcToVoltage(rawPress);

      float raw1_lpm = voltToLinear(vFlow1, FLOW_MIN_LPM, FLOW_MAX_LPM);
      float raw2_lpm = voltToLinear(vFlow2, FLOW_MIN_LPM, FLOW_MAX_LPM);
      float raw3_lpm = voltToLinear(vFlow3, FLOW_MIN_LPM, FLOW_MAX_LPM);

      float processed_flow1 = max(0.0f, iirFlow(filt_flow1, raw1_lpm) - FLOW_ZERO1_LPM);
      float processed_flow2 = max(0.0f, iirFlow(filt_flow2, raw2_lpm) - FLOW_ZERO2_LPM);
      float processed_flow3 = max(0.0f, iirFlow(filt_flow3, raw3_lpm) - FLOW_ZERO3_LPM);

      float rawPressMPa     = voltToLinear(vPress, P_MIN_MPA, P_MAX_MPA);
      float processed_press_MPa = max(0.0f, iirFlow(filt_press, rawPressMPa) - P_ZERO_MPA);

      float v = constrain(vPress, P_V_LOW, P_V_HIGH);
      float rawPressKPa = P_KPA_AT_V_LOW + (v - P_V_LOW) * (P_KPA_AT_V_HIGH - P_KPA_AT_V_LOW) / (P_V_HIGH - P_V_LOW);
      if (!press_init) { filt_press_kpa = rawPressKPa; press_init = true; }
      filt_press_kpa = PRESS_ALPHA * rawPressKPa + (1.0f - PRESS_ALPHA) * filt_press_kpa;
      float processed_press_kPa = filt_press_kpa - P_ZERO_KPA;   // no clamp: negative = vacuum
      // Print CSV line (note: we log CURRENT PWM values)
      Serial.print(now);         Serial.print(",");
      Serial.print(raw1_lpm);     Serial.print(",");
      Serial.print(processed_flow1, 3);  Serial.print(",");
      Serial.print(raw2_lpm);     Serial.print(",");
      Serial.print(processed_flow2, 3);  Serial.print(",");
      Serial.print(raw3_lpm);     Serial.print(",");
      Serial.print(processed_flow3, 3);  Serial.print(",");
      Serial.print(vPress);           Serial.print(",");
      Serial.print(processed_press_kPa, 5); Serial.print(",");
      Serial.print(pwm1_cur);    Serial.print(",");
      Serial.print(pwm2_cur);    Serial.print(",");
      Serial.println(pwm3_cur);
    }

    // delay(100);
  } 
  