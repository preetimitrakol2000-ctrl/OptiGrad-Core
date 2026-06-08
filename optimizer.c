#include <math.h>
#include "optimizer.h"

void step_sgd_momentum(double* param, double grad, OptNode* state, double lr, double momentum) {
    state->velocity = (momentum * state->velocity) + grad;
    *param -= (lr * state->velocity);
}

void step_adam(double* param, double grad, OptNode* state, double lr, double beta1, double beta2, int t) {
    state->m_t = (beta1 * state->m_t) + (1.0 - beta1) * grad;
    state->v_t = (beta2 * state->v_t) + (1.0 - beta2) * (grad * grad);

    // Bias corrections
    double m_hat = state->m_t / (1.0 - pow(beta1, t));
    double v_hat = state->v_t / (1.0 - pow(beta2, t));

    *param -= (lr * m_hat) / (sqrt(v_hat) + 1e-8);
}
