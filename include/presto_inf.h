#pragma once

#include "header.h"

// Telescope beam diameter (arcsec) mapping
double get_telescope_beam_diameter(const std::string& telescope);

// Write standard PRESTO format .inf file
// bary: if true, mark the time series as barycentered in the .inf header.
//       Use for data that has been coherently dedispersed (and therefore
//       typically barycentered) before the incoherent search.
bool write_presto_inf(const ObsHeader& header, double dm, int downfact, const std::string& outfile, size_t override_nsamples = 0, bool bary = false);

