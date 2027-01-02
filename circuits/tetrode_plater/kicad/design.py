"""Tetrode plater netlist: every part, its value, footprint and pin -> net.

Pin numbers follow the KiCad library symbols (checked with kicad_lib.py) and the
TI datasheets for parts not in the library. 'None' marks an unconnected pin.
"""
R0603, R0805 = "Resistor_SMD:R_0603_1608Metric", "Resistor_SMD:R_0805_2012Metric"
C0603, C0805 = "Capacitor_SMD:C_0603_1608Metric", "Capacitor_SMD:C_0805_2012Metric"

parts = []  # dicts: ref, lib, value, fp, pins {number: net}, mpn, group


def add(ref, lib, value, pins, fp=None, mpn="", group=""):
    parts.append(dict(ref=ref, lib=lib, value=value, pins=pins, fp=fp, mpn=mpn, group=group))


def R(ref, value, a, b, fp=R0603, group="", mpn=""):
    add(ref, "Device:R", value, {"1": a, "2": b}, fp, mpn, group)


def C(ref, value, a, b, fp=C0603, group="", mpn=""):
    add(ref, "Device:C", value, {"1": a, "2": b}, fp, mpn, group)


_n = {"R": 0, "C": 0}


def nr(kind):
    _n[kind] += 1
    return f"{kind}{_n[kind]}"


def decouple(net, group, value="100n", fp=C0603):
    C(nr("C"), value, net, "GND", fp, group)


# ---------------------------------------------------------------- EIB connector
add("J1", "Connector_Generic:Conn_02x35_Counter_Clockwise", "DF40JC-70DS-0.4V(53)",
    {str(p): f"EIB_P{p:02d}" for p in range(1, 71)},
    "tetrode_plater:Hirose_DF40C-70DS-0.4V", "DF40JC-70DS-0.4V(53)", "eib")

# ---------------------------------------------------------------- 9 channel muxes
S_PINS = {1: "4", 2: "5", 3: "6", 4: "7", 5: "12", 6: "11", 7: "10", 8: "9"}
for k in range(1, 10):
    pins = {"1": "MA0", "16": "MA1", "15": "MA2", "2": f"MUXEN{k}", "3": "-5VA",
            "13": "+5VA", "14": "GND", "8": "NODE_N"}
    for j, pin in S_PINS.items():
        pos = 8 * (k - 1) + j
        pins[pin] = f"EIB_P{pos:02d}" if pos <= 70 else "GND"
    add(f"U{k}", "Analog_Switch:ADG1408YRUZ", "ADG1408YRUZ", pins, mpn="ADG1408YRUZ",
        group=f"mux{k}")
    decouple("+5VA", f"mux{k}")
    decouple("-5VA", f"mux{k}")

# ---------------------------------------------------------------- decoders
for ref, en, outs in (("U20", "DEC0_EN", [f"MUXEN{i}" for i in range(1, 9)]),
                      ("U21", "DEC1_EN", ["MUXEN9"] + [None] * 7)):
    pins = {"1": "DA", "2": "DB", "3": "DC", "4": "GND", "5": "GND", "6": en,
            "8": "GND", "16": "+3V3"}
    for i, pin in enumerate(["15", "14", "13", "12", "11", "10", "9", "7"]):
        pins[pin] = outs[i]
    add(ref, "74xx:74HC238", "74HC238PW", pins, "Package_SO:TSSOP-16_4.4x5mm_P0.65mm",
        "74HC238PW", "dec")
    decouple("+3V3", "dec")
for net in ("DEC0_EN", "DEC1_EN", "CAL_EN", "RNG_EN"):  # all muxes off at power-up
    R(nr("R"), "100k", net, "GND", group="dec")

# ---------------------------------------------------------------- calibration mux
add("U10", "Analog_Switch:ADG1408YRUZ", "ADG1408YRUZ",
    {"1": "CAL_A0", "16": "CAL_A1", "15": "CAL_A2", "2": "CAL_EN", "3": "-5VA",
     "13": "+5VA", "14": "GND", "8": "NODE_N", "4": "BATH", "5": "CAL2", "6": "CAL3",
     "7": "GND", "12": None, "11": None, "10": None, "9": None},
    mpn="ADG1408YRUZ", group="cal")
decouple("+5VA", "cal")
decouple("-5VA", "cal")
R(nr("R"), "4.99k", "CAL2", "CAL2C", group="cal")
C(nr("C"), "560p C0G", "CAL2C", "BATH", group="cal")
R(nr("R"), "4.99k", "CAL3", "CAL3C", group="cal")
C(nr("C"), "100p C0G", "CAL3C", "BATH", group="cal")

# ---------------------------------------------------------------- current range mux
add("U11", "Analog_Switch:ADG1408YRUZ", "ADG1408YRUZ",
    {"1": "RNG_A0", "16": "GND", "15": "GND", "2": "RNG_EN", "3": "-5VA",
     "13": "+5VA", "14": "GND", "8": "DAC_BIP", "4": "RSET10M", "5": "RSET1M",
     "6": None, "7": None, "12": None, "11": None, "10": None, "9": None},
    mpn="ADG1408YRUZ", group="rng")
decouple("+5VA", "rng")
decouple("-5VA", "rng")
R(nr("R"), "10M 0.1%", "RSET10M", "NODE_N", R0805, "rng")
R(nr("R"), "1M 0.1%", "RSET1M", "NODE_N", R0805, "rng")

# ---------------------------------------------------------------- front end
OPA = "Amplifier_Operational:OPA2196xD"
add("U12", OPA, "OPA2192ID", {"3": "NODE_N", "2": "VN_BUF", "1": "VN_BUF",
                              "5": "GND", "6": "INT_M", "7": "INT_OUT",
                              "4": "-5VA", "8": "+5VA"}, mpn="OPA2192IDR", group="fe")
decouple("+5VA", "fe")
decouple("-5VA", "fe")
R(nr("R"), "10k", "VN_BUF", "INT_M", group="fe")          # R1
C(nr("C"), "1n C0G", "INT_M", "INT_OUT", group="fe")       # Cc
R(nr("R"), "470", "INT_OUT", "BATH", group="fe")           # Riso
R(nr("R"), "100M", "BATH", "NODE_N", R0805, "fe")          # Rf
C(nr("C"), "10p C0G", "BATH", "NODE_N", group="fe")        # Cf
add("J4", "Connector_Generic:Conn_01x01", "BATH", {"1": "BATH"},
    "Connector_PinHeader_2.54mm:PinHeader_1x01_P2.54mm_Vertical", group="fe")

# ---------------------------------------------------------------- DAC + bipolar stage, x21 gain
add("U15", "tetrode_plater:DAC80501", "DAC80501ZDGS",
    {"1": "+5VA", "2": "DAC_OUT", "3": None, "4": "GND", "5": "GND", "6": "SCK",
     "7": "CS_DAC", "8": "MOSI", "9": None, "10": "VREF"}, mpn="DAC80501ZDGSR", group="dac")
decouple("+5VA", "dac")
decouple("+5VA", "dac", "1u")
decouple("VREF", "dac", "150n")
R(nr("R"), "10k 0.1%", "VREF", "VMID", group="dac")
R(nr("R"), "10k 0.1%", "VMID", "GND", group="dac")
decouple("VMID", "dac")
add("U13", OPA, "OPA2192ID", {"3": "VMID", "2": "BIP_M", "1": "DAC_BIP",
                              "5": "X21_P", "6": "X21_M", "7": "BATH_X21",
                              "4": "-5VA", "8": "+5VA"}, mpn="OPA2192IDR", group="dac")
decouple("+5VA", "dac")
decouple("-5VA", "dac")
R(nr("R"), "10k 0.1%", "DAC_OUT", "BIP_M", group="dac")   # DAC_BIP = 2.5 V - DAC_OUT
R(nr("R"), "10k 0.1%", "DAC_BIP", "BIP_M", group="dac")
C(nr("C"), "1u", "BATH", "X21_P", group="adc")
R(nr("R"), "100k", "X21_P", "GND", group="adc")
R(nr("R"), "20k", "BATH_X21", "X21_M", group="adc")
R(nr("R"), "1k", "X21_M", "GND", group="adc")

# ---------------------------------------------------------------- ADC
adc = {"1": "MOSI", "2": "ADC_RST", "3": "GND", "4": "GND", "5": "ADC_REFIO",
       "6": "GND", "7": "ADC_REFCAP", "8": "GND", "9": "+5VA", "10": "GND",
       "11": "GND", "16": "BATH", "18": "BATH_X21", "21": "VN_BUF", "23": "DAC_BIP",
       "25": "+5VA", "27": "-5VA", "12": "GND", "14": "GND", "28": "GND", "29": "GND",
       "30": "+5VA", "31": "GND", "32": "GND", "33": "GND", "34": "+3V3", "35": None,
       "36": "MISO", "37": "SCK", "38": "CS_ADC"}
for p in ("13", "15", "17", "19", "20", "22", "24", "26"):
    adc[p] = "GND"
add("U14", "Analog_ADC:ADS8688", "ADS8688IDBT", adc, mpn="ADS8688IDBTR", group="adc")
decouple("ADC_REFIO", "adc", "10u", C0805)
decouple("ADC_REFCAP", "adc", "22u", C0805)
decouple("+5VA", "adc", "10u", C0805)
decouple("+5VA", "adc")
decouple("+5VA", "adc")
decouple("+3V3", "adc")
R(nr("R"), "10k", "ADC_RST", "+3V3", group="adc")

# ---------------------------------------------------------------- power
add("PS1", "Regulator_Switching:NMA0509SC", "NMA0509SC",
    {"1": "+5V", "2": "GND", "6": "+9V", "5": "GND", "4": "-9V"}, mpn="NMA0509SC", group="pwr")
decouple("+5V", "pwr", "4.7u", C0805)
decouple("+9V", "pwr", "10u", C0805)
decouple("-9V", "pwr", "10u", C0805)
add("U16", "Regulator_Linear:L78L05_SOT89", "L78L05ACUTR", {"3": "+9V", "1": "+5VA", "2": "GND"},
    mpn="L78L05ACUTR", group="pwr")
add("U17", "Regulator_Linear:L79L05_SOT89", "L79L05ACUTR", {"2": "-9V", "3": "-5VA", "1": "GND"},
    mpn="L79L05ACUTR", group="pwr")
decouple("+5VA", "pwr", "10u", C0805)
decouple("-5VA", "pwr", "10u", C0805)
decouple("+9V", "pwr", "330n")
decouple("-9V", "pwr", "330n")

# ---------------------------------------------------------------- Teensy 4.1 (USB end = pin 1)
TL = ["GND", None, None, "MA0", "MA1", "MA2", "DA", "DB", "DC", "ADC_RST", "CS_DAC",
      "CS_ADC", "MOSI", "MISO", "+3V3"] + [None] * 9          # GND,0..12,3.3V,24..32
TR = ["+5V", "GND", "+3V3", None, None, "RNG_A0", "RNG_EN", "CAL_A2", "CAL_A1", "CAL_A0",
      "CAL_EN", "DEC1_EN", "DEC0_EN", "SCK", "GND"] + [None] * 9  # VIN,GND,3.3V,23..13,GND,41..33
PS = "Connector_PinSocket_2.54mm:PinSocket_1x24_P2.54mm_Vertical"
add("J2", "Connector_Generic:Conn_01x24", "Teensy 4.1 left",
    {str(i + 1): n for i, n in enumerate(TL)}, PS, "Teensy 4.1 + 2x 1x24 header", "mcu")
add("J3", "Connector_Generic:Conn_01x24", "Teensy 4.1 right",
    {str(i + 1): n for i, n in enumerate(TR)}, PS, "", "mcu")

for i in range(1, 5):
    add(f"H{i}", "Mechanical:MountingHole", "M2.5", {}, "MountingHole:MountingHole_2.7mm_M2.5",
        group="mech")
for net in ("+5V", "+3V3"):  # rails fed from the Teensy connector
    add(f"#FLG_{net}", "power:PWR_FLAG", "PWR_FLAG", {"1": net}, group="flag")
