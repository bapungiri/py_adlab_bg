# Tetrode plater: automatic gold plating through the 64-channel rat EIB

Status: v0.1 board, routed and DRC-clean. Not yet built or bench-tested.

The plater plugs into the EIB in place of the headstage. All 16 tetrodes sit in
one gold bath. The plater selects one wire at a time, measures its impedance at
1005 Hz, and plates it in short current pulses until it reaches the target.

![top](images/plater_top.png)

## Circuit

```
DAC80501 -> bipolar stage (+/-2.5 V) -> range mux -> Rset 10M or 1M --+
                                                                     |
EIB wire -- 9 x ADG1408 (70 positions) ----------------------------- N
                                                                     |
N -> buffer (OPA2192 A) -> R1 10k -> integrator (OPA2192 B, Cc 1n) -> Riso 470 -> BATH
BATH -> Rf 100M || Cf 10p -> N          calibration mux: short, 5k+560p, 5k+100p, zero
ADS8688 reads: BATH, BATH x21, N (buffered), DAC output, +5VA, -5VA
```

- The integrator drives the bath so that node N stays at 0 V. The set current
  (DAC voltage / Rset) must then flow through the selected wire.
- The buffer and slowed integrator are needed: without them the loop oscillates
  (see `simulate_front_end.py`).
- Current range: +/-250 nA (10M) or +/-2.5 uA (1M). DAC_BIP = 2.5 V - DAC_OUT.
- During plating, I_wire = I_set - V_bath/Rf. Firmware applies this correction.

## The connector

- The EIB carries the DF40C-70DP header, so the plater uses the
  **DF40JC-70DS-0.4V(53)** inspection receptacle (3,000 matings). It is on the
  **bottom** of the board, so the board lies over the drive like a headstage.
- The DF40 is **not polarised**. The plater therefore muxes all 70 positions, so
  either orientation works: `channel_map.csv` lists the mux and input for every
  wire in both the 'normal' and the 'rotated' orientation.
- Pin 1 to pin 1 mating is assumed. **Check with a multimeter before first use**
  (EIB pin to mux input), and choose 'normal' or 'rotated' in the firmware. Because
  every position is muxed, any other mapping the check reveals is also only a
  firmware table, not a board change.

## Teensy 4.1 pins

| Function | Teensy pins |
|---|---|
| SPI (ADC and DAC) | 11 MOSI, 12 MISO, 13 SCK; CS: 10 ADC, 9 DAC; 8 ADC reset |
| Mux address (all 9) | 2, 3, 4 |
| Mux select (decoders) | 5, 6, 7; enables 14 (U1-U8), 15 (U9) |
| Calibration mux | 16 enable; 17, 18, 19 address |
| Range mux | 20 enable; 21 address (low = 10M, high = 1M) |

All mux enables have pull-downs, so every switch is off at power-up.
Never set pins 14 and 15 high together: two muxes would connect at once.

## Power and grounding

- 5 V from the Teensy's USB (VIN) -> NMA0509SC -> +/-9 V -> 78L05 / 79L05 -> +/-5 V.
- Use a USB isolator between the PC and the Teensy. The bath is driven: never
  connect it to earth or to the board ground.
- In1 is a solid ground plane.

## Files

| Path | What |
|---|---|
| `kicad/design.py` | the netlist: edit this, then rebuild |
| `kicad/build_schematic.py` | design.py -> `tetrode_plater.kicad_sch` |
| `kicad/build_pcb.py` | netlist -> placed board (placement is in this file) |
| `kicad/route.py`, `reroute_net.py` | Freerouting export/import; rip up one net |
| `kicad/make_hirose_fp.py`, `tetrode_plater.kicad_sym` | custom footprint and DAC symbol |
| `fab/` | Gerbers (zip), drill, BOM, pick-and-place, schematic PDF |
| `channel_map.csv` | tetrode/wire -> EIB pin -> mux input, both orientations |
| `simulate_front_end.py` | loop stability and impedance accuracy |

Rebuild (KiCad 9 Python; Freerouting 2.6 needs Java 25):

```
python make_project.py && python build_schematic.py
kicad-cli sch export netlist tetrode_plater.kicad_sch -o tetrode_plater.net
python build_pcb.py && python route.py export
java -jar freerouting.jar -de tetrode_plater.dsn -do tetrode_plater.ses -mp 40 --gui.enabled=false
python route.py import
```

## Before ordering

- [ ] Fab rules: 0.1 mm track/space and 0.45/0.2 mm vias (Hirose fan-out). JLCPCB
      4-layer meets this; confirm with PCBpower if you use them.
- [ ] ADG1408 logic threshold at +/-5 V supplies with 3.3 V logic (datasheet
      could not be downloaded here; ADG14xx parts usually need 2.0 V).
- [ ] DAC80501 VREFIO capacitor value (150 nF used).
- [ ] Assembly: the Hirose is the only bottom-side part. Order assembly from the
      fab, or reflow the bottom first and hand/hot-air solder the top.
- [ ] Mechanical: check the EIB holder clears the board and the M2.5 holes suit a stand.
- [ ] Silkscreen: some reference labels overlap (48 cosmetic DRC warnings).

## Bring-up

1. Power only: check +/-9 V, +/-5 V, 3.3 V.
2. Calibration mux only (no EIB): short, 5k+560p, 5k+100p and open must read as expected.
3. Map: EIB on, tetrodes dry; continuity from each EIB pin to its mux input.
4. Plate one scrap tetrode and compare impedances with a trusted meter.
