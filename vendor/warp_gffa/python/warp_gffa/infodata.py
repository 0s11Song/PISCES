from pathlib import Path


class InfoData:
    def __init__(self, filename: str):
        self.filename = str(filename)
        self.basenm = ""
        self.telescope = ""
        self.instrument = ""
        self.object = ""
        self.raj = ""
        self.decj = ""
        self.observer = ""
        self.mjd = 0.0
        self.barycentered = 0
        self.N = 0
        self.dt = 0.0
        self.breaks = 0
        self.band = "Radio"
        self.fov_arcsec = 0.0
        self.DM = 0.0
        self.fbot = 0.0
        self.bandwidth = 0.0
        self.numchan = 0
        self.chan_width = 0.0
        self.analyst = ""

        self._parse()

    def _parse(self):
        with open(self.filename, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "=" not in line:
                    continue
                # Split on the LAST '=' in the line, because lines like
                # 'Barycentered? (1=yes, 0=no) = 0' contain '=' in the label
                key, val = [part.strip() for part in line.rsplit("=", 1)]
                val_clean = val.split()[0] if val else ""

                if "Data file name without suffix" in key:
                    self.basenm = val
                elif "Telescope used" in key:
                    self.telescope = val
                elif "Instrument used" in key:
                    self.instrument = val
                elif "Object being observed" in key:
                    self.object = val
                elif "J2000 Right Ascension" in key:
                    self.raj = val
                elif "J2000 Declination" in key:
                    self.decj = val
                elif "Data observed by" in key:
                    self.observer = val
                elif "Epoch of observation (MJD)" in key:
                    self.mjd = float(val_clean)
                elif "Barycentered?" in key:
                    self.barycentered = int(val_clean)
                elif "Number of bins in the time series" in key:
                    self.N = int(val_clean)
                elif "Width of each time series bin (sec)" in key:
                    self.dt = float(val_clean)
                elif "Any breaks in the data?" in key:
                    self.breaks = int(val_clean)
                elif "Type of observation (EM band)" in key:
                    self.band = val
                elif "Beam diameter (arcsec)" in key:
                    self.fov_arcsec = float(val_clean)
                elif "Dispersion measure (cm-3 pc)" in key:
                    self.DM = float(val_clean)
                elif "Central freq of low channel (Mhz)" in key:
                    self.fbot = float(val_clean)
                elif "Total bandwidth (Mhz)" in key:
                    self.bandwidth = float(val_clean)
                elif "Number of channels" in key:
                    self.numchan = int(val_clean)
                elif "Channel bandwidth (Mhz)" in key:
                    self.chan_width = float(val_clean)
                elif "Data analyzed by" in key:
                    self.analyst = val

    @property
    def tobs(self) -> float:
        return self.N * self.dt


def read_inf(path: str) -> InfoData:
    return InfoData(path)
