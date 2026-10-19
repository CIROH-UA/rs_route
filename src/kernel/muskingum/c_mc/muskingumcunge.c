#include <math.h>
#include "muskingumcunge.h"

/*
 * C port of the t-route Fortran Muskingum-Cunge kernel
 * (src/kernel/muskingum/t-route/muskingum_cunge.f90).
 *
 * Kept in single precision with expression order mirroring the Fortran so the
 * two kernels agree to within float rounding. Do not build with -ffast-math.
 */

static const float TWOTHIRDS = 2.0f/3.0f;
static const float FIVETHIRDS = 5.0f/3.0f;

typedef struct channel_properties {
    float bfd;
    float bw;
    float twcc;
    float z;
    float s0;
    float n;
    float ncc;
    float dt;
    float dx;
    float sqrt_s0;      /* sqrtf(s0), constant per call */
    float sqrt_1z2;     /* sqrtf(1 + z*z), constant per call */
} channel_properties;

typedef struct hydraulic_geometry {
    float twl;
    float R;
    float AREA;
    float AREAC;
    float WP;
    float WPC;
    float h_lt_bf;
    float h_gt_bf;
} hydraulic_geometry;

/* Coefficients shared between the two secant intervals, as in Fortran secant2_h. */
typedef struct mc_coeffs {
    float C1;
    float C2;
    float C3;
    float C4;
    float X;
} mc_coeffs;

enum { UPPER_INTERVAL = 1, LOWER_INTERVAL = 2 };


static void compute_hydraulic_geometry(
    const float h,
    const channel_properties *chan,
    hydraulic_geometry *hg) {

    hg->twl = chan->bw + 2.0f*chan->z*h;

    hg->h_gt_bf = fmaxf(h - chan->bfd, 0.0f);
    hg->h_lt_bf = fminf(chan->bfd, h);

    /* NWM 3.0 channel geometry: if depth is beyond bankfull but there is no
       floodplain, extend the trapezoidal channel upwards beyond bankfull */
    if((hg->h_gt_bf > 0.0f) && (chan->twcc <= 0.0f)) {
        hg->h_gt_bf = 0.0f;
        hg->h_lt_bf = h;
    }

    hg->AREA = (chan->bw + hg->h_lt_bf * chan->z) * hg->h_lt_bf;

    hg->WP = (chan->bw + 2.0f * hg->h_lt_bf * chan->sqrt_1z2);

    hg->AREAC = (chan->twcc * hg->h_gt_bf);

    hg->WPC = (hg->h_gt_bf > 0.0f) ? chan->twcc + (2.0f * hg->h_gt_bf) : 0.0f;

    hg->R = (hg->AREA + hg->AREAC)/(hg->WP + hg->WPC);
}


/*
 * Area-weighted kinematic celerity of the main channel (depth h_chan) and the
 * floodplain (depth h_over). R23 is powf(hg->R, TWOTHIRDS).
 */
static float compound_celerity(
    const channel_properties *chan,
    const hydraulic_geometry *hg,
    const float R23,
    const float h_chan,
    const float h_over) {

    return fmaxf(0.0f, ((chan->sqrt_s0/chan->n)
        * (FIVETHIRDS*R23
        - (TWOTHIRDS*powf(hg->R, FIVETHIRDS)
        * (2.0f*chan->sqrt_1z2/(chan->bw + 2.0f*h_chan*chan->z))))
        * hg->AREA
        + ((chan->sqrt_s0/chan->ncc)*FIVETHIRDS
        * powf(h_over, TWOTHIRDS))*hg->AREAC)
        / (hg->AREA + hg->AREAC));
}


/*
 * One secant evaluation at depth h. Interval 1 (h_0) computes X from the
 * previous Qj_0; interval 2 (h) computes X from the C1-C4 left by interval 1.
 * Updates the shared coefficients in c and returns the new Qj.
 */
static float secant2_h(
    const channel_properties *chan,
    const float qup,
    const float quc,
    const float qdp,
    const float ql,
    const float h,
    const int interval,
    const float Qj,
    mc_coeffs *c) {

    const float s0 = chan->s0;
    const float bfd = chan->bfd;
    const float dt = chan->dt;
    const float dx = chan->dx;

    hydraulic_geometry hg;
    compute_hydraulic_geometry(h, chan, &hg);
    const float R23 = powf(hg.R, TWOTHIRDS);
    const bool overbank = (h > bfd) && (chan->twcc > 0.0f) && (chan->ncc > 0.0f);

    /* kinematic celerity, Ck */
    float Ck;
    if(overbank) {
        Ck = compound_celerity(chan, &hg, R23, bfd, h - bfd);
    } else if(h > 0.0f) {
        Ck = fmaxf(0.0f, (chan->sqrt_s0/chan->n)
            * (FIVETHIRDS*R23
            - (TWOTHIRDS*powf(hg.R, FIVETHIRDS)
            * (2.0f*chan->sqrt_1z2/(chan->bw + 2.0f*h*chan->z)))));
    } else {
        Ck = 0.0f;
    }

    /* MC parameter, K */
    const float Km = (Ck > 0.0f) ? fmaxf(dt, dx/Ck) : dt;

    /* MC parameter, X */
    if(Ck > 0.0f) {
        const float width = overbank ? chan->twcc : hg.twl;
        const bool upper = (interval == UPPER_INTERVAL);
        const float q = upper ? Qj : (c->C1*qup) + (c->C2*quc) + (c->C3*qdp) + c->C4;
        const float Xmin = upper ? 0.0f : 0.25f;
        c->X = fminf(0.5f, fmaxf(Xmin, 0.5f*(1.0f - (q/(2.0f*width*s0*Ck*dx)))));
    } else {
        c->X = 0.5f;
    }

    const float X = c->X;
    const float D = (Km*(1.0f - X) + dt/2.0f);
    c->C1 = (Km*X + dt/2.0f)/D;
    c->C2 = (dt/2.0f - Km*X)/D;
    c->C3 = (Km*(1.0f - X) - dt/2.0f)/D;
    c->C4 = (ql*dt)/D;

    const float t = (c->C1*qup) + (c->C2*quc) + (c->C3*qdp);

    /* C4 (channel loss) cannot remove more water than the other terms supply */
    if((interval == LOWER_INTERVAL) && (c->C4 < 0.0f) && (fabsf(c->C4) > t)) {
        c->C4 = -t;
    }

    if((hg.WP + hg.WPC) > 0.0f) {
        return (t + c->C4)
            - ((1.0f/(((hg.WP*chan->n) + (hg.WPC*chan->ncc))/(hg.WP + hg.WPC)))
            * (hg.AREA + hg.AREAC) * R23 * chan->sqrt_s0);
    }
    return 0.0f;
}


static void courant(const float h, const channel_properties *chan, float *ck, float *cn) {
    hydraulic_geometry hg;
    compute_hydraulic_geometry(h, chan, &hg);

    *ck = compound_celerity(chan, &hg, powf(hg.R, TWOTHIRDS), hg.h_lt_bf, hg.h_gt_bf);
    *cn = *ck * (chan->dt/chan->dx);
}


void c_binding_c_mc_muskingum_cunge(
    const MC_input *input,
    QVD_float *rv,
    bool calculate_courant
) {
    const float qup = input->qup;
    const float quc = input->quc;
    const float qdp = input->qdp;
    const float ql = input->ql;
    const float bw = input->bw;
    const float tw = input->tw;

    const float z = (input->cs == 0.0f) ? 1.0f : 1.0f/input->cs;

    float bfd;
    if(bw > tw) {                       /* effectively infinite deep bankfull */
        bfd = bw/0.00001f;
    } else if(bw == tw) {
        bfd = bw/(2.0f*z);
    } else {
        bfd = (tw - bw)/(2.0f*z);
    }

    const channel_properties chan = {
        .bfd = bfd,
        .bw = bw,
        .twcc = input->twcc,
        .z = z,
        .s0 = input->s0,
        .n = input->n,
        .ncc = input->ncc,
        .dt = input->dt,
        .dx = input->dx,
        .sqrt_s0 = sqrtf(input->s0),
        .sqrt_1z2 = sqrtf(1.0f + z*z),
    };

    /* parameters of secant method */
    int maxiter = 100;
    const float mindepth = 0.01f;
    float aerror = 0.01f;
    float rerror = 1.0f;

    mc_coeffs c = {0};
    float Qj = 0.0f;
    float Qj_0 = 0.0f;

    float depthc = fmaxf(input->depthp, 0.0f);
    float h = (depthc * 1.33f) + mindepth;
    float h_0 = (depthc * 0.67f);

    *rv = (QVD_float){0};

    if(ql > 0.0f || qup > 0.0f || quc > 0.0f || qdp > 0.0f) {
        for(int tries = 0; ; tries++) {
            int iter = 0;

            while((rerror > 0.01f) && (aerror >= mindepth) && (iter <= maxiter)) {
                Qj_0 = secant2_h(&chan, qup, quc, qdp, ql, h_0, UPPER_INTERVAL, Qj_0, &c);
                Qj = secant2_h(&chan, qup, quc, qdp, ql, h, LOWER_INTERVAL, Qj, &c);

                float h_1;
                if(Qj_0 - Qj != 0.0f) {
                    h_1 = h - ((Qj * (h_0 - h))/(Qj_0 - Qj));
                    if(h_1 < 0.0f) {
                        h_1 = h;
                    }
                } else {
                    h_1 = h;
                }

                if(h > 0.0f) {
                    rerror = fabsf((h_1 - h)/h);
                    aerror = fabsf(h_1 - h);
                } else {
                    rerror = 0.0f;
                    aerror = 0.9f;
                }

                h_0 = fmaxf(0.0f, h);
                h = fmaxf(0.0f, h_1);
                iter++;

                if(h < mindepth) {      /* exit loop if depth is very small */
                    break;
                }
            }

            /* converged, or out of retries */
            if((iter < maxiter) || (tries == 4)) {
                break;
            }
            /* expand the search space */
            h = h * 1.33f;
            h_0 = h_0 * 0.67f;
            maxiter += 25;
        }

        const float C1 = c.C1;
        const float C2 = c.C2;
        const float C3 = c.C3;
        const float C4 = c.C4;
        const float t = (C1*qup) + (C2*quc) + (C3*qdp);
        if((t + C4) < 0.0f) {
            if((C4 < 0.0f) && (fabsf(C4) > t)) {
                rv->qdc = 0.0f;         /* channel loss greater than water in channel */
            } else {
                rv->qdc = fmaxf((C1*qup) + (C2*quc) + C4, (C1*qup) + (C3*qdp) + C4);
            }
        } else {
            rv->qdc = t + C4;
        }

        /* Reproduces the legacy NWM velocity; ignores floodplain flow and n_cc */
        const float twl = bw + 2.0f*chan.z*h;
        const float half_spread = (twl - bw)/2.0f;
        const float R = (h*(bw + twl)/2.0f) / (bw + 2.0f*sqrtf(half_spread*half_spread + h*h));
        rv->velc = (1.0f/chan.n) * powf(R, TWOTHIRDS) * chan.sqrt_s0;
        rv->depthc = h;
        rv->X = c.X;
    }

    /* Matches Fortran: courant is evaluated even when there is no flow to route */
    if(calculate_courant) {
        courant(h, &chan, &rv->ck, &rv->cn);
    }
}
