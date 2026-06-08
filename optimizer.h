#ifndef OPTIMIZER_H
#define OPTIMIZER_H

typedef struct {
    double velocity;
    double m_t; // First moment vector scalar tracking
    double v_t; // Second moment vector tracking
} OptNode;

void step_sgd_momentum(double* param, double grad, OptNode* state, double lr, double momentum);
void step_adam(double* param, double grad, OptNode* state, double lr, double beta1, double beta2, int time_step);

#endif
