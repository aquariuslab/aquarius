/*
 * Section 19.1: High-Performance Double-Precision 3D Staggered-MAC FSI Kernel
 * for the 24-Chamber Commensurate Theorem A9 Dual Ring with M_seg = Nx * Ny = 144
 * (>= 128) Continuous Local Septum Segments per Septum.
 *
 * Implements exact time-reversible Strang symplectic splitting + unconditionally
 * stable implicit-midpoint coupled fluid-face / 144-segment membrane integration,
 * live dynamic 3:1 <-> 3:2 ramp with exact W_param accounting, and pthreads
 * batch parallelism across CPU cores.
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N_RINGS 2
#define N_NODES 12
#define NX 12
#define NY 12
#define NZ 3
#define M_SEG (NX * NY) /* 144 >= 128 continuous segments per septum */
#define N_CELLS (NX * NY * NZ)

static inline int idx_p(int r, int i, int x, int y, int z) {
    return ((((r * N_NODES + i) * NX + x) * NY + y) * NZ + z);
}
static inline int idx_ux(int r, int i, int x, int y, int z) {
    return ((((r * N_NODES + i) * (NX - 1) + x) * NY + y) * NZ + z);
}
static inline int idx_uy(int r, int i, int x, int y, int z) {
    return ((((r * N_NODES + i) * NX + x) * (NY - 1) + y) * NZ + z);
}
static inline int idx_uz(int r, int i, int x, int y, int z) {
    return ((((r * N_NODES + i) * NX + x) * NY + y) * (NZ - 1) + z);
}
static inline int idx_vw(int r, int i, int m) {
    return ((r * N_NODES + i) * M_SEG + m);
}
static inline int idx_vs(int i, int m) {
    return (i * M_SEG + m);
}

/* Invert a 12x12 double matrix via Gauss-Jordan with partial pivoting */
static void inv12(const double A[12][12], double Ainv[12][12]) {
    double M[12][24];
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            M[i][j] = A[i][j];
            M[i][12 + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 12; ++col) {
        int piv = col;
        double maxv = fabs(M[col][col]);
        for (int r = col + 1; r < 12; ++r) {
            double v = fabs(M[r][col]);
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (piv != col) {
            for (int c = 0; c < 24; ++c) {
                double tmp = M[col][c]; M[col][c] = M[piv][c]; M[piv][c] = tmp;
            }
        }
        double invd = 1.0 / M[col][col];
        for (int c = 0; c < 24; ++c) M[col][c] *= invd;
        for (int r = 0; r < 12; ++r) {
            if (r == col) continue;
            double f = M[r][col];
            if (f == 0.0) continue;
            for (int c = 0; c < 24; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            Ainv[i][j] = M[i][12 + j];
}

static void matmul12(const double A[12][12], const double B[12][12], double C[12][12]) {
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            double s = 0.0;
            for (int k = 0; k < 12; ++k) s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
    }
}

static void build_sep_ops(
    const double K_sep[12][12], double K_face, double m_sep, double dt,
    double Ms_Q[12][12], double Ms_f[12][12], double Ms_V[12][12]
) {
    double A[12][12], Ainv[12][12], B[12][12];
    double fac = (dt * dt) / (4.0 * m_sep);
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            double Keff = K_sep[i][j] + ((i == j) ? 2.0 * K_face : 0.0);
            A[i][j] = ((i == j) ? 1.0 : 0.0) + fac * Keff;
            B[i][j] = ((i == j) ? 1.0 : 0.0) - fac * Keff;
        }
    }
    inv12(A, Ainv);
    matmul12(Ainv, B, Ms_Q);
    matmul12(Ainv, K_sep, Ms_V);
    double s_dt = dt / m_sep;
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            Ms_f[i][j] = s_dt * Ainv[i][j];
            Ms_V[i][j] *= s_dt;
        }
    }
}

typedef struct {
    int B;
    int n_steps;
    double dt;
    double rho, K_fl, dx, dy, dz, V_cell;
    double m_wall_seg, m_sep_seg;
    int n_hops;
    int hops[7];
    double M_neck[7];
    double G_neck[7];
    const double *K_wall_seg;      /* 12*12 */
    const double *W_port;          /* NX*NY*NZ */
    const double *D_neck;          /* 12*12 or NULL if lossless */
    int lossless;
    int init_velocity_peak;
    int record_trace;
    int trace_every;
    int n_trace_max;
    double duration_s;
    double t_ramp_s;
    const double *init_A;          /* B*12 */
    const double *init_B;          /* B*12 */
    const double *K_sep_open_seg;  /* B*12*12 */
    const int *ramp_mask;          /* B */
    /* Outputs */
    double *E_init_out;            /* B */
    double *E_final_out;           /* B */
    double *W_param_out;           /* B */
    double *p_mean_end_out;        /* B*2*12 */
    double *Vw_tot_end_out;        /* B*2*12 */
    double *Vs_tot_end_out;        /* B*12 */
    double *q_necks_end_out;       /* B*7*2*12 */
    double *u3d_mode_E_out;        /* B*2*12 */
    const double *U12_col;         /* 12*12 row-major U12[node][mode] */
    double *trace_t_out;           /* n_trace_max */
    double *trace_q_out;           /* B*n_trace_max*2*12 */
    int *n_trace_out;
    int next_b;
    pthread_mutex_t mtx;
} BatchJob;

static double compute_energy(
    const BatchJob *job,
    const double *p, const double *ux, const double *uy, const double *uz,
    double q_necks[7][2][12], const double *Vw, const double *Qw,
    const double *Vs, const double *Qs, const double K_sep_now[12][12]
) {
    double e_p = 0.0, e_u = 0.0, e_neck = 0.0, e_w = 0.0, e_s = 0.0;
    int np = N_RINGS * N_NODES * N_CELLS;
    for (int i = 0; i < np; ++i) e_p += p[i] * p[i];
    e_p *= 0.5 * job->V_cell / job->K_fl;

    int nux = N_RINGS * N_NODES * (NX - 1) * NY * NZ;
    int nuy = N_RINGS * N_NODES * NX * (NY - 1) * NZ;
    int nuz = N_RINGS * N_NODES * NX * NY * (NZ - 1);
    for (int i = 0; i < nux; ++i) e_u += ux[i] * ux[i];
    for (int i = 0; i < nuy; ++i) e_u += uy[i] * uy[i];
    for (int i = 0; i < nuz; ++i) e_u += uz[i] * uz[i];
    e_u *= 0.5 * job->rho * job->V_cell;

    for (int hi = 0; hi < job->n_hops; ++hi) {
        int j = job->hops[hi];
        int len = (j == 6) ? 6 : 12;
        double sumq = 0.0;
        for (int r = 0; r < 2; ++r)
            for (int i = 0; i < len; ++i)
                sumq += q_necks[hi][r][i] * q_necks[hi][r][i];
        e_neck += 0.5 * job->M_neck[hi] * sumq;
    }

    for (int r = 0; r < 2; ++r) {
        for (int m = 0; m < M_SEG; ++m) {
            for (int i = 0; i < 12; ++i) {
                double vi = Vw[idx_vw(r, i, m)];
                double qi = Qw[idx_vw(r, i, m)];
                double kv = 0.0;
                for (int j = 0; j < 12; ++j) kv += job->K_wall_seg[i * 12 + j] * Vw[idx_vw(r, j, m)];
                e_w += 0.5 * vi * kv + 0.5 * job->m_wall_seg * qi * qi;
            }
        }
    }

    for (int m = 0; m < M_SEG; ++m) {
        for (int i = 0; i < 12; ++i) {
            double vi = Vs[idx_vs(i, m)];
            double qi = Qs[idx_vs(i, m)];
            double kv = 0.0;
            for (int j = 0; j < 12; ++j) kv += K_sep_now[i][j] * Vs[idx_vs(j, m)];
            e_s += 0.5 * vi * kv + 0.5 * job->m_sep_seg * qi * qi;
        }
    }
    return e_p + e_u + e_neck + e_w + e_s;
}

static void run_single_case(BatchJob *job, int b) {
    const double dt = job->dt;
    const double K_face = job->K_fl / job->V_cell;
    const int do_ramp = (job->ramp_mask[b] != 0) && (job->t_ramp_s > 0.0);

    double K_wall[12][12], K_sep_open[12][12];
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            K_wall[i][j] = job->K_wall_seg[i * 12 + j];
            K_sep_open[i][j] = job->K_sep_open_seg[b * 144 + i * 12 + j];
        }
    }

    /* Precompute outer-wall implicit-midpoint operators */
    double Aw[12][12], Aw_inv[12][12], Bw[12][12], Mw_Q[12][12], Mw_f[12][12], Mw_V[12][12];
    double fac_w = (dt * dt) / (4.0 * job->m_wall_seg);
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            double Keff = K_wall[i][j] + ((i == j) ? K_face : 0.0);
            Aw[i][j] = ((i == j) ? 1.0 : 0.0) + fac_w * Keff;
            Bw[i][j] = ((i == j) ? 1.0 : 0.0) - fac_w * Keff;
        }
    }
    inv12(Aw, Aw_inv);
    matmul12(Aw_inv, Bw, Mw_Q);
    matmul12(Aw_inv, K_wall, Mw_V);
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            Mw_f[i][j] = (dt / job->m_wall_seg) * Aw_inv[i][j];
            Mw_V[i][j] *= (dt / job->m_wall_seg);
        }
    }

    double Ms_Q_c[12][12], Ms_f_c[12][12], Ms_V_c[12][12];
    build_sep_ops(K_sep_open, K_face, job->m_sep_seg, dt, Ms_Q_c, Ms_f_c, Ms_V_c);

    /* Allocate case-local arrays (entirely in L2 cache: ~320 KB!) */
    double *p = (double *)calloc(N_RINGS * N_NODES * N_CELLS, sizeof(double));
    double *ux = (double *)calloc(N_RINGS * N_NODES * (NX - 1) * NY * NZ, sizeof(double));
    double *uy = (double *)calloc(N_RINGS * N_NODES * NX * (NY - 1) * NZ, sizeof(double));
    double *uz = (double *)calloc(N_RINGS * N_NODES * NX * NY * (NZ - 1), sizeof(double));
    double *Vw = (double *)calloc(N_RINGS * N_NODES * M_SEG, sizeof(double));
    double *Qw = (double *)calloc(N_RINGS * N_NODES * M_SEG, sizeof(double));
    double *Vs = (double *)calloc(N_NODES * M_SEG, sizeof(double));
    double *Qs = (double *)calloc(N_NODES * M_SEG, sizeof(double));
    double q_necks[7][2][12];
    memset(q_necks, 0, sizeof(q_necks));

    double K_sep_0[12][12];
    double k_scale_0 = do_ramp ? (1.0 / 6.4) : 1.0;
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            K_sep_0[i][j] = k_scale_0 * K_sep_open[i][j];

    if (job->init_velocity_peak) {
        double v_init[2][12];
        for (int i = 0; i < 12; ++i) {
            v_init[0][i] = job->init_A[b * 12 + i];
            v_init[1][i] = job->init_B[b * 12 + i];
        }
        for (int hi = 0; hi < job->n_hops; ++hi) {
            int j = job->hops[hi];
            double Gj = job->G_neck[hi];
            for (int r = 0; r < 2; ++r) {
                if (j == 0) {
                    for (int i = 0; i < 12; ++i) q_necks[hi][r][i] = Gj * v_init[r][i];
                } else if (j < 6) {
                    for (int i = 0; i < 12; ++i) q_necks[hi][r][i] = Gj * (v_init[r][i] - v_init[r][(i + j) % 12]);
                } else {
                    for (int i = 0; i < 6; ++i) q_necks[hi][r][i] = Gj * (v_init[r][i] - v_init[r][i + 6]);
                }
            }
        }
    } else {
        double K_wall_inv[12][12], K_sep0_inv[12][12];
        inv12(K_wall, K_wall_inv);
        inv12(K_sep_0, K_sep0_inv);
        double p0[2][12];
        for (int i = 0; i < 12; ++i) {
            p0[0][i] = job->init_A[b * 12 + i];
            p0[1][i] = job->init_B[b * 12 + i];
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < N_CELLS; ++c) p[(r * N_NODES + i) * N_CELLS + c] = p0[r][i];
                double vw_val = 0.0;
                for (int j = 0; j < 12; ++j) vw_val += K_wall_inv[i][j] * p0[r][j];
                for (int m = 0; m < M_SEG; ++m) Vw[idx_vw(r, i, m)] = vw_val;
            }
            double vs_val = 0.0;
            for (int j = 0; j < 12; ++j) vs_val += K_sep0_inv[i][j] * (p0[0][j] - p0[1][j]);
            for (int m = 0; m < M_SEG; ++m) Vs[idx_vs(i, m)] = vs_val;
        }
    }

    job->E_init_out[b] = compute_energy(job, p, ux, uy, uz, q_necks, Vw, Qw, Vs, Qs, K_sep_0);
    double W_param = 0.0;

    const double hc_ux = 0.5 * dt / (job->rho * job->dx);
    const double hc_uy = 0.5 * dt / (job->rho * job->dy);
    const double hc_uz = 0.5 * dt / (job->rho * job->dz);
    const double hc_px = 0.5 * job->K_fl * dt / job->dx;
    const double hc_py = 0.5 * job->K_fl * dt / job->dy;
    const double hc_pz = 0.5 * job->K_fl * dt / job->dz;
    const double hc_port = 0.5 * job->K_fl * dt / job->V_cell;
    double hdt_M[7];
    for (int hi = 0; hi < job->n_hops; ++hi) hdt_M[hi] = 0.5 * dt / job->M_neck[hi];

    int tr_idx = 0;

    for (int step = 0; step < job->n_steps; ++step) {
        /* 1. advance_u_q_half */
        for (int half = 0; half < 2; ++half) {
            if (half == 0) {
                /* u & q half */
                double p_port[2][12];
                for (int r = 0; r < 2; ++r) {
                    for (int i = 0; i < 12; ++i) {
                        double pp = 0.0;
                        for (int x = 0; x < NX; ++x)
                            for (int y = 0; y < NY; ++y)
                                for (int z = 0; z < NZ; ++z) {
                                    double pv = p[idx_p(r, i, x, y, z)];
                                    pp += pv * job->W_port[(x * NY + y) * NZ + z];
                                    if (x < NX - 1) ux[idx_ux(r, i, x, y, z)] -= hc_ux * (p[idx_p(r, i, x + 1, y, z)] - pv);
                                    if (y < NY - 1) uy[idx_uy(r, i, x, y, z)] -= hc_uy * (p[idx_p(r, i, x, y + 1, z)] - pv);
                                    if (z < NZ - 1) uz[idx_uz(r, i, x, y, z)] -= hc_uz * (p[idx_p(r, i, x, y, z + 1)] - pv);
                                }
                        p_port[r][i] = pp;
                    }
                }
                for (int hi = 0; hi < job->n_hops; ++hi) {
                    int j = job->hops[hi];
                    double hm = hdt_M[hi];
                    for (int r = 0; r < 2; ++r) {
                        if (j == 0) {
                            for (int i = 0; i < 12; ++i) q_necks[hi][r][i] += hm * p_port[r][i];
                        } else if (j < 6) {
                            for (int i = 0; i < 12; ++i) q_necks[hi][r][i] += hm * (p_port[r][i] - p_port[r][(i + j) % 12]);
                        } else {
                            for (int i = 0; i < 6; ++i) q_necks[hi][r][i] += hm * (p_port[r][i] - p_port[r][i + 6]);
                        }
                        if (!job->lossless) {
                            if (j < 6) {
                                double tmp[12];
                                for (int i = 0; i < 12; ++i) {
                                    double s = 0.0;
                                    for (int k = 0; k < 12; ++k) s += job->D_neck[i * 12 + k] * q_necks[hi][r][k];
                                    tmp[i] = s;
                                }
                                memcpy(q_necks[hi][r], tmp, 12 * sizeof(double));
                            } else {
                                double full12[12], tmp[6];
                                for (int i = 0; i < 6; ++i) { full12[i] = q_necks[hi][r][i]; full12[i + 6] = -q_necks[hi][r][i]; }
                                for (int i = 0; i < 6; ++i) {
                                    double s = 0.0;
                                    for (int k = 0; k < 12; ++k) s += job->D_neck[i * 12 + k] * full12[k];
                                    tmp[i] = s;
                                }
                                memcpy(q_necks[hi][r], tmp, 6 * sizeof(double));
                            }
                        }
                    }
                }
            }

            /* advance_p_half */
            double Q_out[2][12];
            memset(Q_out, 0, sizeof(Q_out));
            for (int hi = 0; hi < job->n_hops; ++hi) {
                int j = job->hops[hi];
                for (int r = 0; r < 2; ++r) {
                    if (j == 0) {
                        for (int i = 0; i < 12; ++i) Q_out[r][i] += q_necks[hi][r][i];
                    } else if (j < 6) {
                        for (int i = 0; i < 12; ++i) {
                            Q_out[r][i] += q_necks[hi][r][i];
                            Q_out[r][(i + j) % 12] -= q_necks[hi][r][i];
                        }
                    } else {
                        for (int i = 0; i < 6; ++i) {
                            Q_out[r][i] += q_necks[hi][r][i];
                            Q_out[r][i + 6] -= q_necks[hi][r][i];
                        }
                    }
                }
            }
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < 12; ++i) {
                    double qn = hc_port * Q_out[r][i];
                    for (int x = 0; x < NX; ++x)
                        for (int y = 0; y < NY; ++y)
                            for (int z = 0; z < NZ; ++z) {
                                double dv = 0.0;
                                if (x < NX - 1) dv += hc_px * ux[idx_ux(r, i, x, y, z)];
                                if (x > 0)      dv -= hc_px * ux[idx_ux(r, i, x - 1, y, z)];
                                if (y < NY - 1) dv += hc_py * uy[idx_uy(r, i, x, y, z)];
                                if (y > 0)      dv -= hc_py * uy[idx_uy(r, i, x, y - 1, z)];
                                if (z < NZ - 1) dv += hc_pz * uz[idx_uz(r, i, x, y, z)];
                                if (z > 0)      dv -= hc_pz * uz[idx_uz(r, i, x, y, z - 1)];
                                p[idx_p(r, i, x, y, z)] -= dv + qn * job->W_port[(x * NY + y) * NZ + z];
                            }
                }
            }

            if (half == 0) {
                /* Middle step: 144 continuous outer-wall segments on z = 0 */
                for (int r = 0; r < 2; ++r) {
                    for (int m = 0; m < M_SEG; ++m) {
                        int x = m / NY, y = m % NY;
                        double pw[12], qold[12], vold[12];
                        for (int i = 0; i < 12; ++i) {
                            pw[i] = p[idx_p(r, i, x, y, 0)];
                            qold[i] = Qw[idx_vw(r, i, m)];
                            vold[i] = Vw[idx_vw(r, i, m)];
                        }
                        for (int i = 0; i < 12; ++i) {
                            double qnew = 0.0;
                            for (int j = 0; j < 12; ++j)
                                qnew += Mw_Q[i][j] * qold[j] + Mw_f[i][j] * pw[j] - Mw_V[i][j] * vold[j];
                            double dvw = 0.5 * dt * (qold[i] + qnew);
                            Vw[idx_vw(r, i, m)] = vold[i] + dvw;
                            Qw[idx_vw(r, i, m)] = qnew;
                            p[idx_p(r, i, x, y, 0)] -= K_face * dvw;
                        }
                    }
                }

                /* Middle step: 144 continuous septum segments on z = NZ - 1 */
                double t_a = step * dt;
                double t_b = (step + 1) * dt;
                int in_ramp = do_ramp && (t_a < job->t_ramp_s || t_b > job->duration_s - job->t_ramp_s);
                double (*Ms_Q)[12] = Ms_Q_c, (*Ms_f)[12] = Ms_f_c, (*Ms_V)[12] = Ms_V_c;
                double Ms_Q_r[12][12], Ms_f_r[12][12], Ms_V_r[12][12];
                double dk_scale = 0.0;
                if (in_ramp) {
                    double sva = (t_a < job->t_ramp_s) ? sin(0.5 * M_PI * t_a / job->t_ramp_s) :
                                 ((t_a > job->duration_s - job->t_ramp_s) ? sin(0.5 * M_PI * fmax(0.0, job->duration_s - t_a) / job->t_ramp_s) : 1.0);
                    double svb = (t_b < job->t_ramp_s) ? sin(0.5 * M_PI * t_b / job->t_ramp_s) :
                                 ((t_b > job->duration_s - job->t_ramp_s) ? sin(0.5 * M_PI * fmax(0.0, job->duration_s - t_b) / job->t_ramp_s) : 1.0);
                    double ka = 1.0 / (6.4 - 5.4 * sva * sva);
                    double kb = 1.0 / (6.4 - 5.4 * svb * svb);
                    double km = 0.5 * (ka + kb);
                    dk_scale = kb - ka;
                    double Ks_m[12][12];
                    for (int i = 0; i < 12; ++i)
                        for (int j = 0; j < 12; ++j)
                            Ks_m[i][j] = km * K_sep_open[i][j];
                    build_sep_ops(Ks_m, K_face, job->m_sep_seg, dt, Ms_Q_r, Ms_f_r, Ms_V_r);
                    Ms_Q = Ms_Q_r; Ms_f = Ms_f_r; Ms_V = Ms_V_r;
                }
                for (int m = 0; m < M_SEG; ++m) {
                    int x = m / NY, y = m % NY;
                    double dps[12], qold[12], vold[12], vnew[12];
                    for (int i = 0; i < 12; ++i) {
                        dps[i] = p[idx_p(0, i, x, y, NZ - 1)] - p[idx_p(1, i, x, y, NZ - 1)];
                        qold[i] = Qs[idx_vs(i, m)];
                        vold[i] = Vs[idx_vs(i, m)];
                    }
                    for (int i = 0; i < 12; ++i) {
                        double qnew = 0.0;
                        for (int j = 0; j < 12; ++j)
                            qnew += Ms_Q[i][j] * qold[j] + Ms_f[i][j] * dps[j] - Ms_V[i][j] * vold[j];
                        double dvs = 0.5 * dt * (qold[i] + qnew);
                        vnew[i] = vold[i] + dvs;
                        Vs[idx_vs(i, m)] = vnew[i];
                        Qs[idx_vs(i, m)] = qnew;
                        p[idx_p(0, i, x, y, NZ - 1)] -= K_face * dvs;
                        p[idx_p(1, i, x, y, NZ - 1)] += K_face * dvs;
                    }
                    if (in_ramp && dk_scale != 0.0) {
                        double e1 = 0.0, e2 = 0.0;
                        for (int i = 0; i < 12; ++i) {
                            double kvo = 0.0, kvn = 0.0;
                            for (int j = 0; j < 12; ++j) {
                                kvo += K_sep_open[i][j] * vold[j];
                                kvn += K_sep_open[i][j] * vnew[j];
                            }
                            e1 += vold[i] * kvo;
                            e2 += vnew[i] * kvn;
                        }
                        W_param += 0.25 * dk_scale * (e1 + e2);
                    }
                }
            } else {
                /* Second half: u & q half */
                double p_port[2][12];
                for (int r = 0; r < 2; ++r) {
                    for (int i = 0; i < 12; ++i) {
                        double pp = 0.0;
                        for (int x = 0; x < NX; ++x)
                            for (int y = 0; y < NY; ++y)
                                for (int z = 0; z < NZ; ++z) {
                                    double pv = p[idx_p(r, i, x, y, z)];
                                    pp += pv * job->W_port[(x * NY + y) * NZ + z];
                                    if (x < NX - 1) ux[idx_ux(r, i, x, y, z)] -= hc_ux * (p[idx_p(r, i, x + 1, y, z)] - pv);
                                    if (y < NY - 1) uy[idx_uy(r, i, x, y, z)] -= hc_uy * (p[idx_p(r, i, x, y + 1, z)] - pv);
                                    if (z < NZ - 1) uz[idx_uz(r, i, x, y, z)] -= hc_uz * (p[idx_p(r, i, x, y, z + 1)] - pv);
                                }
                        p_port[r][i] = pp;
                    }
                }
                for (int hi = 0; hi < job->n_hops; ++hi) {
                    int j = job->hops[hi];
                    double hm = hdt_M[hi];
                    for (int r = 0; r < 2; ++r) {
                        if (j == 0) {
                            for (int i = 0; i < 12; ++i) q_necks[hi][r][i] += hm * p_port[r][i];
                        } else if (j < 6) {
                            for (int i = 0; i < 12; ++i) q_necks[hi][r][i] += hm * (p_port[r][i] - p_port[r][(i + j) % 12]);
                        } else {
                            for (int i = 0; i < 6; ++i) q_necks[hi][r][i] += hm * (p_port[r][i] - p_port[r][i + 6]);
                        }
                        if (!job->lossless) {
                            if (j < 6) {
                                double tmp[12];
                                for (int i = 0; i < 12; ++i) {
                                    double s = 0.0;
                                    for (int k = 0; k < 12; ++k) s += job->D_neck[i * 12 + k] * q_necks[hi][r][k];
                                    tmp[i] = s;
                                }
                                memcpy(q_necks[hi][r], tmp, 12 * sizeof(double));
                            } else {
                                double full12[12], tmp[6];
                                for (int i = 0; i < 6; ++i) { full12[i] = q_necks[hi][r][i]; full12[i + 6] = -q_necks[hi][r][i]; }
                                for (int i = 0; i < 6; ++i) {
                                    double s = 0.0;
                                    for (int k = 0; k < 12; ++k) s += job->D_neck[i * 12 + k] * full12[k];
                                    tmp[i] = s;
                                }
                                memcpy(q_necks[hi][r], tmp, 6 * sizeof(double));
                            }
                        }
                    }
                }
            }
        }

        if (job->record_trace && (step % job->trace_every == 0) && tr_idx < job->n_trace_max) {
            if (b == 0) job->trace_t_out[tr_idx] = (step + 1) * dt;
            double Q_tr[2][12];
            memset(Q_tr, 0, sizeof(Q_tr));
            for (int hi = 0; hi < job->n_hops; ++hi) {
                int j = job->hops[hi];
                for (int r = 0; r < 2; ++r) {
                    if (j == 0) {
                        for (int i = 0; i < 12; ++i) Q_tr[r][i] += q_necks[hi][r][i];
                    } else if (j < 6) {
                        for (int i = 0; i < 12; ++i) {
                            Q_tr[r][i] += q_necks[hi][r][i];
                            Q_tr[r][(i + j) % 12] -= q_necks[hi][r][i];
                        }
                    } else {
                        for (int i = 0; i < 6; ++i) {
                            Q_tr[r][i] += q_necks[hi][r][i];
                            Q_tr[r][i + 6] -= q_necks[hi][r][i];
                        }
                    }
                }
            }
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 12; ++i)
                    job->trace_q_out[((b * job->n_trace_max + tr_idx) * 2 + r) * 12 + i] = Q_tr[r][i];
            tr_idx++;
        }
    }

    if (b == 0 && job->record_trace) *job->n_trace_out = tr_idx;

    job->E_final_out[b] = compute_energy(job, p, ux, uy, uz, q_necks, Vw, Qw, Vs, Qs, K_sep_0);
    job->W_param_out[b] = W_param;

    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < 12; ++i) {
            double ps = 0.0;
            for (int c = 0; c < N_CELLS; ++c) ps += p[(r * N_NODES + i) * N_CELLS + c];
            job->p_mean_end_out[(b * 2 + r) * 12 + i] = ps / (double)N_CELLS;
            double vws = 0.0;
            for (int m = 0; m < M_SEG; ++m) vws += Vw[idx_vw(r, i, m)];
            job->Vw_tot_end_out[(b * 2 + r) * 12 + i] = vws;
        }
    }
    for (int i = 0; i < 12; ++i) {
        double vss = 0.0;
        for (int m = 0; m < M_SEG; ++m) vss += Vs[idx_vs(i, m)];
        job->Vs_tot_end_out[b * 12 + i] = vss;
    }
    for (int hi = 0; hi < job->n_hops; ++hi) {
        for (int r = 0; r < 2; ++r)
            for (int i = 0; i < 12; ++i)
                job->q_necks_end_out[((b * 7 + hi) * 2 + r) * 12 + i] = q_necks[hi][r][i];
    }

    /* Project 3D chamber fluid kinetic energy (ux, uy, uz) onto the 12 orthonormal ring modes */
    double ek_fac = 0.5 * job->rho * job->V_cell;
    for (int r = 0; r < 2; ++r) {
        double mode_e[12] = {0};
        for (int x = 0; x < NX - 1; ++x)
            for (int y = 0; y < NY; ++y)
                for (int z = 0; z < NZ; ++z)
                    for (int k = 0; k < 12; ++k) {
                        double c = 0.0;
                        for (int i = 0; i < 12; ++i) c += ux[idx_ux(r, i, x, y, z)] * job->U12_col[i * 12 + k];
                        mode_e[k] += ek_fac * c * c;
                    }
        for (int x = 0; x < NX; ++x)
            for (int y = 0; y < NY - 1; ++y)
                for (int z = 0; z < NZ; ++z)
                    for (int k = 0; k < 12; ++k) {
                        double c = 0.0;
                        for (int i = 0; i < 12; ++i) c += uy[idx_uy(r, i, x, y, z)] * job->U12_col[i * 12 + k];
                        mode_e[k] += ek_fac * c * c;
                    }
        for (int x = 0; x < NX; ++x)
            for (int y = 0; y < NY; ++y)
                for (int z = 0; z < NZ - 1; ++z)
                    for (int k = 0; k < 12; ++k) {
                        double c = 0.0;
                        for (int i = 0; i < 12; ++i) c += uz[idx_uz(r, i, x, y, z)] * job->U12_col[i * 12 + k];
                        mode_e[k] += ek_fac * c * c;
                    }
        for (int k = 0; k < 12; ++k) job->u3d_mode_E_out[(b * 2 + r) * 12 + k] = mode_e[k];
    }

    free(p); free(ux); free(uy); free(uz);
    free(Vw); free(Qw); free(Vs); free(Qs);
}

static void *worker_fn(void *arg) {
    BatchJob *job = (BatchJob *)arg;
    for (;;) {
        pthread_mutex_lock(&job->mtx);
        int b = job->next_b++;
        pthread_mutex_unlock(&job->mtx);
        if (b >= job->B) break;
        run_single_case(job, b);
    }
    return NULL;
}

void run_ring12_3d_batch(
    int B, int n_steps, double dt, double rho, double K_fl,
    double dx, double dy, double dz, double V_cell,
    double m_wall_seg, double m_sep_seg,
    int n_hops, const int *hops, const double *M_neck, const double *G_neck,
    const double *K_wall_seg, const double *W_port, const double *D_neck,
    int lossless, int init_velocity_peak, int record_trace, int trace_every, int n_trace_max,
    double duration_s, double t_ramp_s,
    const double *init_A, const double *init_B, const double *K_sep_open_seg, const int *ramp_mask,
    double *E_init_out, double *E_final_out, double *W_param_out,
    double *p_mean_end_out, double *Vw_tot_end_out, double *Vs_tot_end_out, double *q_necks_end_out,
    double *u3d_mode_E_out, const double *U12_col,
    double *trace_t_out, double *trace_q_out, int *n_trace_out, int n_threads
) {
    BatchJob job;
    memset(&job, 0, sizeof(job));
    job.B = B; job.n_steps = n_steps; job.dt = dt;
    job.rho = rho; job.K_fl = K_fl; job.dx = dx; job.dy = dy; job.dz = dz; job.V_cell = V_cell;
    job.m_wall_seg = m_wall_seg; job.m_sep_seg = m_sep_seg;
    job.n_hops = n_hops;
    for (int i = 0; i < n_hops; ++i) {
        job.hops[i] = hops[i]; job.M_neck[i] = M_neck[i]; job.G_neck[i] = G_neck[i];
    }
    job.K_wall_seg = K_wall_seg; job.W_port = W_port; job.D_neck = D_neck;
    job.lossless = lossless; job.init_velocity_peak = init_velocity_peak;
    job.record_trace = record_trace; job.trace_every = trace_every; job.n_trace_max = n_trace_max;
    job.duration_s = duration_s; job.t_ramp_s = t_ramp_s;
    job.init_A = init_A; job.init_B = init_B; job.K_sep_open_seg = K_sep_open_seg; job.ramp_mask = ramp_mask;
    job.E_init_out = E_init_out; job.E_final_out = E_final_out; job.W_param_out = W_param_out;
    job.p_mean_end_out = p_mean_end_out; job.Vw_tot_end_out = Vw_tot_end_out;
    job.Vs_tot_end_out = Vs_tot_end_out; job.q_necks_end_out = q_necks_end_out;
    job.u3d_mode_E_out = u3d_mode_E_out; job.U12_col = U12_col;
    job.trace_t_out = trace_t_out; job.trace_q_out = trace_q_out; job.n_trace_out = n_trace_out;
    job.next_b = 0;
    pthread_mutex_init(&job.mtx, NULL);

    int nt = (n_threads < B) ? n_threads : B;
    if (nt < 1) nt = 1;
    pthread_t *th = (pthread_t *)malloc(nt * sizeof(pthread_t));
    for (int t = 0; t < nt; ++t) pthread_create(&th[t], NULL, worker_fn, &job);
    for (int t = 0; t < nt; ++t) pthread_join(th[t], NULL);
    free(th);
    pthread_mutex_destroy(&job.mtx);
}
