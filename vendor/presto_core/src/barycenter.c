#include <presto.h>
#include <erfa.h>
#include <erfam.h>

double doppler(double freq_observed, double voverc)
/* This routine returns the frequency emitted by a pulsar */
/* (in MHz) given that we observe the pulsar at frequency */
/* freq_observed (MHz) while moving with radial velocity  */
/* (in units of v/c) of voverc wrt the pulsar.            */
{
    return freq_observed * (1.0 + voverc);
}


static double bary_delay(double mjd_tt, double mjd_ut1, double nhat[3],
                         double rc2i[3][3], double sp, int geocentric,
                         double elong, double phi, double hm,
                         double u_km, double v_km)
/* Return the total delay (in seconds) between a topocentric TT MJD and
 * the corresponding infinite-frequency barycentric TDB MJD.
 */
{
    double pvh[2][3], pvb[2][3], pvc[2][3], pvg[2][3];
    double robs_au[3], rsun_au[3], rsun;
    double era, dtdb, roemer, shapiro;
    int ii;

    eraEpv00(ERFA_DJM0, mjd_tt, pvh, pvb);

    if (geocentric) {
        for (ii = 0; ii < 3; ii++)
            pvg[0][ii] = 0.0;
    } else {
        era = eraEra00(ERFA_DJM0, mjd_ut1);
        eraPvtob(elong, phi, hm, 0.0, 0.0, sp, era, pvc);
        eraTrxpv(rc2i, pvc, pvg);
    }

    for (ii = 0; ii < 3; ii++) {
        robs_au[ii] = pvb[0][ii] + pvg[0][ii] / ERFA_DAU;
        rsun_au[ii] = pvh[0][ii] + pvg[0][ii] / ERFA_DAU;
    }

    dtdb = eraDtdb(ERFA_DJM0, mjd_tt, fmod(mjd_ut1, 1.0), elong, u_km, v_km);
    roemer = eraPdp(nhat, robs_au) * ERFA_AULT;

    rsun = eraPm(rsun_au);
    shapiro = ERFA_SRS * ERFA_AULT * log(rsun + eraPdp(nhat, rsun_au));

    return dtdb + roemer + shapiro;
}


void barycenter(double *topotimes, double *barytimes,
                double *voverc, long N, char *ra, char *dec, char *obs, char *ephem)
/* This routine uses ERFA to correct a vector of topocentric UTC MJDs to
 * barycentric TDB MJDs.  The ephemeris argument is accepted for backwards
 * compatibility but is ignored by ERFA.
 */
{
    long ii;
    int h_or_d, m, geocentric, status;
    double s, rar, decr, nhat[3], obs_xyz[3];
    double elong = 0.0, phi = 0.0, hm = 0.0, u_km = 0.0, v_km = 0.0;
    char obsname[32], radec[40];
    static int firsttime = 1;
    const double dt = 60.0;

    snprintf(radec, 40, "%s", ra);
    ra_dec_from_string(radec, &h_or_d, &m, &s, 0);
    rar = hms2rad(h_or_d, m, s);
    snprintf(radec, 40, "%s", dec);
    ra_dec_from_string(radec, &h_or_d, &m, &s, 1);
    decr = dms2rad(h_or_d, m, s);
    eraS2c(rar, decr, nhat);

    if (!obs_coords(obs, obs_xyz, obsname)) {
        fprintf(stderr,
                "\nError:  unrecognized observatory code '%s' in barycenter().\n"
                "        Please add your observatory to src/observatories.c.\n",
                obs);
        exit(1);
    }
    geocentric = (obs_xyz[0] == 0.0 && obs_xyz[1] == 0.0 && obs_xyz[2] == 0.0);
    if (!geocentric) {
        eraGc2gd(ERFA_WGS84, obs_xyz, &elong, &phi, &hm);
        u_km = sqrt(obs_xyz[0] * obs_xyz[0] + obs_xyz[1] * obs_xyz[1]) / 1000.0;
        v_km = obs_xyz[2] / 1000.0;
    }

    if (firsttime && ephem != NULL && ephem[0] != '\0') {
        printf("Barycentering in-process using ERFA "
               "(the '%s' ephemeris request is ignored).\n", ephem);
        fflush(stdout);
        firsttime = 0;
    }

    for (ii = 0; ii < N; ii++) {
        double fd, dat, mjd_tt, mjd_ut1, d0, dp, dm;
        double ddt = dt / SECPERDAY;
        double rc2i[3][3], sp;
        int iy, im, id;

        status = eraJd2cal(ERFA_DJM0, topotimes[ii], &iy, &im, &id, &fd);
        if (status) {
            fprintf(stderr,
                    "\nError:  MJD %.12f is not a valid UTC in barycenter().\n",
                    topotimes[ii]);
            exit(1);
        }
        status = eraDat(iy, im, id, fd, &dat);
        if (status < 0) {
            fprintf(stderr,
                    "\nError:  cannot get TAI-UTC for MJD %.12f in barycenter().\n",
                    topotimes[ii]);
            exit(1);
        }
        mjd_tt = topotimes[ii] + (dat + 32.184) / SECPERDAY;
        mjd_ut1 = topotimes[ii];

        eraC2i06a(ERFA_DJM0, mjd_tt, rc2i);
        sp = eraSp00(ERFA_DJM0, mjd_tt);

        d0 = bary_delay(mjd_tt, mjd_ut1, nhat, rc2i, sp, geocentric,
                        elong, phi, hm, u_km, v_km);
        barytimes[ii] = mjd_tt + d0 / SECPERDAY;

        dp = bary_delay(mjd_tt + ddt, mjd_ut1 + ddt, nhat, rc2i, sp,
                        geocentric, elong, phi, hm, u_km, v_km);
        dm = bary_delay(mjd_tt - ddt, mjd_ut1 - ddt, nhat, rc2i, sp,
                        geocentric, elong, phi, hm, u_km, v_km);
        voverc[ii] = (dm - dp) / (2.0 * dt);
    }
}
