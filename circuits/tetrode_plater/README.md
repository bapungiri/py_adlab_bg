# Tetrode plater: 64-channel automatic gold plating through the EIB

Status: paper design. The analog loop is simulated; nothing is built yet.

The plater plugs into the Hirose connector of the 64-channel rat EIB in place of
the headstage. All 16 tetrodes sit in one gold bath. One wire is selected at a
time, its impedance is measured, and it is plated in short pulses until it
reaches the target.

## Circuit

```
 DAC +/-3V --Rset--+-- N --[A1 buffer]--R1--+--(-)A2 out--+--Riso--+-- B (bath)
                   |                        +----Cc-------+        |
                   |                         A2(+) = AGND          |
                   +---------------- Rf || Cf ---------------------+
                   |                                               |
                   +-- 4 x 16:1 mux -- EIB -- wire ~~ gold bath ~~ Au/Pt wire
                   +-- calibration mux -- known loads -------------+
 ADC: ch0 = B, ch1 = B x20 (AC-coupled), ch2 = A1 output
```

- A2 drives the bath so that node N stays at 0 V. The set current Vdac/Rset must
  then flow through the selected wire.
- Negative DAC voltage: the wire is the cathode and gold deposits. Positive: cleaning.
- During plating, I_wire = I_set - V_bath/Rf. Firmware applies this correction.

| Part | Value | Purpose |
|---|---|---|
| A1, A2 | OPA2192 (dual) | buffer and integrator, +/-5 V |
| Rset | 10 M (default), 1 M (high range) | up to 0.3 uA or 3 uA |
| R1, Cc | 10 k, 1 nF C0G | slow the loop so it does not oscillate |
| Riso | 470 R | isolates A2 from the bath capacitance |
| Rf, Cf | 100 M, 10 pF C0G | stop DC drift; keep the loop closed when open |
| MUX1-4 | ADG1206 | one wire at a time, +/-5 V |
| Cal mux | ADG1408 | short, 5k+560p, 5k+100p, open |
| DAC, ADC | AD5761R, ADS8688 | 16-bit, bipolar |
| Controller | Teensy 4.1 | isolated USB to the PC |

## Connections

- 64 wires: see `channel_map.csv`. Tetrodes 1-4 go to MUX1, 5-8 to MUX2,
  9-12 to MUX3, 13-16 to MUX4. The four mux outputs join at N.
- Mux address lines are shared. A decoder drives the enables, so two muxes can
  never be on together.
- Pin 35 (EIB GND plane): to AGND through a jumper. Closed, it shields the wires.
  Open it if any EIB ground wire or the drive shield touches the bath.
- Pins 1 (REF), 36 (cathode0), 37 (cathode1), 69 (anode), 70 (ESTIM): not connected.
- The bath is driven. Never connect it to earth or AGND.

## Files

- `make_channel_map.py`: checks the pin map against the EIB board file, writes `channel_map.csv`.
- `simulate_front_end.py`: loop stability and impedance accuracy.

## Open points

- Connector: the EIB footprint and the headstage protocol both say DF40C-70DP.
  Two mating halves cannot be the same part. Check the physical EIB, and check
  whether pin 1 mates with pin 1, before drawing the plater footprint.
- Op-amp output impedance, mux on-resistance and all stray capacitances are estimates.
- Part pinouts and supply limits need checking against the datasheets.
