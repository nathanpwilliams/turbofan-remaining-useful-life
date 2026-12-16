"""Real names for the C-MAPSS columns.

The data files only number the sensors S1 to S21. The symbols and meanings
here come from the sensor table in Saxena et al. (2008), in file order.
"""

# code: (NASA symbol, plain-English name, engine section it is measured in)
SENSORS = {
    "S1": ("T2", "Fan inlet temperature", "Fan"),
    "S2": ("T24", "LPC outlet temperature", "LPC"),
    "S3": ("T30", "HPC outlet temperature", "HPC"),
    "S4": ("T50", "LPT outlet temperature", "LPT"),
    "S5": ("P2", "Fan inlet pressure", "Fan"),
    "S6": ("P15", "Bypass duct pressure", "Bypass"),
    "S7": ("P30", "HPC outlet total pressure", "HPC"),
    "S8": ("Nf", "Physical fan speed", "Fan shaft"),
    "S9": ("Nc", "Physical core speed", "Core shaft"),
    "S10": ("epr", "Engine pressure ratio", "Whole engine"),
    "S11": ("Ps30", "HPC outlet static pressure", "HPC"),
    "S12": ("phi", "Fuel flow / Ps30 ratio", "Combustor"),
    "S13": ("NRf", "Corrected fan speed", "Fan shaft"),
    "S14": ("NRc", "Corrected core speed", "Core shaft"),
    "S15": ("BPR", "Bypass ratio", "Bypass"),
    "S16": ("farB", "Burner fuel-air ratio", "Combustor"),
    "S17": ("htBleed", "Bleed enthalpy", "Bleed air"),
    "S18": ("Nf_dmd", "Demanded fan speed", "Fan shaft"),
    "S19": ("PCNfR_dmd", "Demanded corrected fan speed", "Fan shaft"),
    "S20": ("W31", "HPT coolant bleed", "HPT"),
    "S21": ("W32", "LPT coolant bleed", "LPT"),
    "Op S1": ("alt", "Altitude setting", "Operating setting"),
    "Op S2": ("Mach", "Mach number setting", "Operating setting"),
    "Op S3": ("TRA", "Throttle setting", "Operating setting"),
}


def symbol(code):
    """NASA symbol for a column: S11 -> Ps30."""
    return SENSORS[code][0]


def name(code):
    """Plain-English name for a column: S11 -> HPC outlet static pressure."""
    return SENSORS[code][1]


def section(code):
    """Engine section a column belongs to: S11 -> HPC."""
    return SENSORS[code][2]


def label(code):
    """Chart label: S11 -> 'HPC outlet static pressure (S11)'."""
    return f"{name(code)} ({code})"
