/*
 * Section 19.3: Full 3D Staggered-MAC FSI Calibration Kernel for the Neckless
 * 10 um n-Pentane Short Guide Pair (L = 20 um, W = H = 17.72 um, C_w = 4.0,
 * 2 x 32 x 14 x 14 = 12,544 fluid voxels).
 *
 * Resolves all 6 no-slip viscous + thermal boundary layers + bulk attenuation
 * directly on the 3D voxel faces, with Strang symplectic splitting, exact
 * implicit-midpoint septum coupling (continuous across all 32 axial slices),
 * and live dynamic 3:1 <-> 3:2 ramp at velocity peak (switching at rest).
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NX 32
#define NY 14
#define NZ 14

static inline int ip(int r, int x, int y, int z)  { return (((r * NX + x) * NY + y) * NZ + z); }
static inline int iux(int r, int x, int y, int z) { return (((r * (NX - 1) + x) * NY + y) * NZ + z); }
static inline int iuy(int r, int x, int y, int z) { return (((r * NX + x) * (NY - 1) + y) * NZ + z); }
static inline int iuz(int r, int x, int y, int z) { return (((r * NX + x) * NY + y) * (NZ - 1) + z); }

static double tot_E_fn(
    const double *p, const double *ux, const double *uy, const double *uz,
    const double *xs, const double *vs, double Vc, double K_eff, double rho0,
    double m_sl, double k_now
) {
    double ep = 0.0, ek = 0.0, es = 0.0;
    for (int i = 0; i < 2 * NX * NY * NZ; ++i) ep += p[i] * p[i];
    for (int i = 0; i < 2 * (NX - 1) * NY * NZ; ++i) ek += ux[i] * ux[i];
    for (int i = 0; i < 2 * NX * (NY - 1) * NZ; ++i) ek += uy[i] * uy[i];
    for (int i = 0; i < 2 * NX * NY * (NZ - 1); ++i) ek += uz[i] * uz[i];
    for (int x = 0; x < NX; ++x) es += 0.5 * m_sl * vs[x] * vs[x] + 0.5 * k_now * xs[x] * xs[x];
    return ep * (0.5 * Vc / K_eff) + ek * (0.5 * rho0 * Vc) + es;
}

static double k_at_fn(double t_val, double duration_s, double t_ramp_s,
                      double k_open, double k_hold, int mode_open, int do_ramp) {
    if (!mode_open) return k_hold;
    if (!do_ramp || t_ramp_s <= 0.0) return k_open;
    double sv = 1.0;
    if (t_val < t_ramp_s) sv = sin(0.5 * M_PI * t_val / t_ramp_s);
    else if (t_val > duration_s - t_ramp_s) sv = sin(0.5 * M_PI * fmax(0.0, duration_s - t_val) / t_ramp_s);
    else return k_open;
    return k_open / (6.4 - 5.4 * sv * sv);
}

void run_micro_cell_3d(
    int n_steps, double dt, double duration_s,
    double rho0, double K_eff, double dx_x, double dx_y, double dx_z,
    double A_sl, double C_eff_slice, double k_open, double k_hold, double m_sl,
    int mode_open, int do_ramp, double t_ramp_s,
    int init_mode, /* 0=railA_v, 1=sym_v, 2=anti_v, 3=railA_p */
    int damped,
    const double *bp1, const double *bu1,
    const double *dux_fac, const double *duy_fac, const double *duz_fac,
    const double *d_th_p, double d_bulk_p,
    double E_0_J,
    double *out_stats, /* [E0, Ef, W_param, cpA, cuA, cpB, cuB] */
    double *trace_out  /* NULL or length n_steps */
) {
    const double Vc = dx_x * dx_y * dx_z;
    const double Vs = NY * NZ * Vc;
    const double k_fl_sep = 2.0 * A_sl * A_sl / C_eff_slice;
    const double c_p_dx = A_sl / C_eff_slice;
    const double hc_ux = 0.5 * dt / (rho0 * dx_x);
    const double hc_uy = 0.5 * dt / (rho0 * dx_y);
    const double hc_uz = 0.5 * dt / (rho0 * dx_z);
    const double hc_px = 0.5 * K_eff * dt / dx_x;
    const double hc_py = 0.5 * K_eff * dt / dx_y;
    const double hc_pz = 0.5 * K_eff * dt / dx_z;

    double *p  = (double *)calloc(2 * NX * NY * NZ, sizeof(double));
    double *ux = (double *)calloc(2 * (NX - 1) * NY * NZ, sizeof(double));
    double *uy = (double *)calloc(2 * NX * (NY - 1) * NZ, sizeof(double));
    double *uz = (double *)calloc(2 * NX * NY * (NZ - 1), sizeof(double));
    double xs[NX], vs[NX];
    memset(xs, 0, sizeof(xs));
    memset(vs, 0, sizeof(vs));

    double k0 = (mode_open && !do_ramp) ? k_open : k_hold;
    if (init_mode == 0 || init_mode == 1 || init_mode == 2) {
        double amp_u = sqrt(2.0 * E_0_J / (rho0 * Vs));
        double sA = (init_mode == 0) ? amp_u : (amp_u / sqrt(2.0));
        double sB = (init_mode == 0) ? 0.0 : ((init_mode == 1) ? (amp_u / sqrt(2.0)) : (-amp_u / sqrt(2.0)));
        for (int x = 0; x < NX - 1; ++x)
            for (int y = 0; y < NY; ++y)
                for (int z = 0; z < NZ; ++z) {
                    ux[iux(0, x, y, z)] = sA * bu1[x];
                    ux[iux(1, x, y, z)] = sB * bu1[x];
                }
    } else {
        double amp_p = sqrt(2.0 * E_0_J / C_eff_slice);
        for (int x = 0; x < NX; ++x) {
            double pv = amp_p * bp1[x];
            for (int y = 0; y < NY; ++y)
                for (int z = 0; z < NZ; ++z)
                    p[ip(0, x, y, z)] = pv;
            xs[x] = (A_sl / k0) * pv;
        }
    }

    double E0 = tot_E_fn(p, ux, uy, uz, xs, vs, Vc, K_eff, rho0, m_sl,
                         k_at_fn(0.0, duration_s, t_ramp_s, k_open, k_hold, mode_open, do_ramp));
    double W_param = 0.0;

    for (int st = 0; st < n_steps; ++st) {
        double t_a = st * dt;
        double t_b = (st + 1) * dt;
        double ka = k_at_fn(t_a, duration_s, t_ramp_s, k_open, k_hold, mode_open, do_ramp);
        double kb = k_at_fn(t_b, duration_s, t_ramp_s, k_open, k_hold, mode_open, do_ramp);
        double km = 0.5 * (ka + kb);
        double keff = km + k_fl_sep;
        double fac = (dt * dt) / (4.0 * m_sl);
        double invl = 1.0 / (1.0 + fac * keff);
        double cv = (1.0 - fac * keff) * invl;
        double cdp = (dt * A_sl / m_sl) * invl;
        double cx = (dt * km / m_sl) * invl;

        /* Half-step u + half-step p */
        for (int r = 0; r < 2; ++r) {
            for (int x = 0; x < NX; ++x)
                for (int y = 0; y < NY; ++y)
                    for (int z = 0; z < NZ; ++z) {
                        double pv = p[ip(r, x, y, z)];
                        if (x < NX - 1) ux[iux(r, x, y, z)] -= hc_ux * (p[ip(r, x + 1, y, z)] - pv);
                        if (y < NY - 1) uy[iuy(r, x, y, z)] -= hc_uy * (p[ip(r, x, y + 1, z)] - pv);
                        if (z < NZ - 1) uz[iuz(r, x, y, z)] -= hc_uz * (p[ip(r, x, y, z + 1)] - pv);
                    }
            for (int x = 0; x < NX; ++x)
                for (int y = 0; y < NY; ++y)
                    for (int z = 0; z < NZ; ++z) {
                        double dv = 0.0;
                        if (x < NX - 1) dv += hc_px * ux[iux(r, x, y, z)];
                        if (x > 0)      dv -= hc_px * ux[iux(r, x - 1, y, z)];
                        if (y < NY - 1) dv += hc_py * uy[iuy(r, x, y, z)];
                        if (y > 0)      dv -= hc_py * uy[iuy(r, x, y - 1, z)];
                        if (z < NZ - 1) dv += hc_pz * uz[iuz(r, x, y, z)];
                        if (z > 0)      dv -= hc_pz * uz[iuz(r, x, y, z - 1)];
                        p[ip(r, x, y, z)] -= dv;
                    }
        }

        /* Coupled implicit-midpoint septum step across all NX slices */
        double inv_nyz = 1.0 / (double)(NY * NZ);
        for (int x = 0; x < NX; ++x) {
            double dp = 0.0;
            for (int y = 0; y < NY; ++y)
                for (int z = 0; z < NZ; ++z)
                    dp += p[ip(0, x, y, z)] - p[ip(1, x, y, z)];
            dp *= inv_nyz;
            double vnew = cv * vs[x] + cdp * dp - cx * xs[x];
            double dxs = 0.5 * dt * (vs[x] + vnew);
            double xnew = xs[x] + dxs;
            if (kb != ka) W_param += 0.25 * (kb - ka) * (xs[x] * xs[x] + xnew * xnew);
            xs[x] = xnew;
            vs[x] = vnew;
            double dpc = c_p_dx * dxs;
            for (int y = 0; y < NY; ++y)
                for (int z = 0; z < NZ; ++z) {
                    p[ip(0, x, y, z)] -= dpc;
                    p[ip(1, x, y, z)] += dpc;
                }
        }

        /* Second half-step p + second half-step u */
        for (int r = 0; r < 2; ++r) {
            for (int x = 0; x < NX; ++x)
                for (int y = 0; y < NY; ++y)
                    for (int z = 0; z < NZ; ++z) {
                        double dv = 0.0;
                        if (x < NX - 1) dv += hc_px * ux[iux(r, x, y, z)];
                        if (x > 0)      dv -= hc_px * ux[iux(r, x - 1, y, z)];
                        if (y < NY - 1) dv += hc_py * uy[iuy(r, x, y, z)];
                        if (y > 0)      dv -= hc_py * uy[iuy(r, x, y - 1, z)];
                        if (z < NZ - 1) dv += hc_pz * uz[iuz(r, x, y, z)];
                        if (z > 0)      dv -= hc_pz * uz[iuz(r, x, y, z - 1)];
                        p[ip(r, x, y, z)] -= dv;
                    }
            for (int x = 0; x < NX; ++x)
                for (int y = 0; y < NY; ++y)
                    for (int z = 0; z < NZ; ++z) {
                        double pv = p[ip(r, x, y, z)];
                        if (x < NX - 1) ux[iux(r, x, y, z)] -= hc_ux * (p[ip(r, x + 1, y, z)] - pv);
                        if (y < NY - 1) uy[iuy(r, x, y, z)] -= hc_uy * (p[ip(r, x, y + 1, z)] - pv);
                        if (z < NZ - 1) uz[iuz(r, x, y, z)] -= hc_uz * (p[ip(r, x, y, z + 1)] - pv);
                    }
        }

        if (damped) {
            for (int i = 0; i < 2 * (NX - 1) * NY * NZ; ++i) ux[i] *= dux_fac[i];
            for (int i = 0; i < 2 * NX * (NY - 1) * NZ; ++i) uy[i] *= duy_fac[i];
            for (int i = 0; i < 2 * NX * NY * (NZ - 1); ++i) uz[i] *= duz_fac[i];
            for (int i = 0; i < 2 * NX * NY * NZ; ++i) p[i] *= d_th_p[i] * d_bulk_p;
        }

        if (trace_out != NULL) {
            double s = 0.0;
            for (int x = 0; x < NX - 1; ++x) {
                double u0 = 0.0, u1 = 0.0;
                for (int y = 0; y < NY; ++y)
                    for (int z = 0; z < NZ; ++z) {
                        u0 += ux[iux(0, x, y, z)];
                        u1 += ux[iux(1, x, y, z)];
                    }
                double sig = (init_mode == 1) ? (u0 + u1) : (u0 - u1);
                s += (sig * inv_nyz) * bu1[x];
            }
            trace_out[st] = s;
        }
    }

    double Ef = tot_E_fn(p, ux, uy, uz, xs, vs, Vc, K_eff, rho0, m_sl,
                         k_at_fn(duration_s, duration_s, t_ramp_s, k_open, k_hold, mode_open, do_ramp));
    double inv_nyz = 1.0 / (double)(NY * NZ);
    double cpA = 0.0, cpB = 0.0, cuA = 0.0, cuB = 0.0;
    for (int x = 0; x < NX; ++x) {
        double p0 = 0.0, p1 = 0.0;
        for (int y = 0; y < NY; ++y)
            for (int z = 0; z < NZ; ++z) {
                p0 += p[ip(0, x, y, z)];
                p1 += p[ip(1, x, y, z)];
            }
        cpA += (p0 * inv_nyz) * bp1[x];
        cpB += (p1 * inv_nyz) * bp1[x];
    }
    for (int x = 0; x < NX - 1; ++x) {
        double u0 = 0.0, u1 = 0.0;
        for (int y = 0; y < NY; ++y)
            for (int z = 0; z < NZ; ++z) {
                u0 += ux[iux(0, x, y, z)];
                u1 += ux[iux(1, x, y, z)];
            }
        cuA += (u0 * inv_nyz) * bu1[x];
        cuB += (u1 * inv_nyz) * bu1[x];
    }
    out_stats[0] = E0;
    out_stats[1] = Ef;
    out_stats[2] = W_param;
    out_stats[3] = cpA;
    out_stats[4] = cuA;
    out_stats[5] = cpB;
    out_stats[6] = cuB;

    free(p); free(ux); free(uy); free(uz);
}
