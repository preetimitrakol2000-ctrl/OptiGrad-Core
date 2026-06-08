#include <stdio.h>
#include "optimizer.h"

int main() {
    printf("🏎️ Initializing OptiGrad-Core Mathematical Descent Loops...\n\n");

    double weight_parameter = 5.0; // Synthetic structural initial position
    double loss_gradient = 0.42;   // Evaluated cost tracking component
    
    OptNode optimization_state = {0.0, 0.0, 0.0};

    printf("📦 Starting Weight Layer Coordinate Metric: %.4f\n", weight_parameter);

    // Process single tuning step using Adam parameters
    step_adam(&weight_parameter, loss_gradient, &optimization_state, 0.01, 0.9, 0.999, 1);
    printf("✨ Post-Adam Calibration Weight parameter: %.4f\n", weight_parameter);

    // Process single fallback step using SGD with momentum parameters
    step_sgd_momentum(&weight_parameter, loss_gradient, &optimization_state, 0.01, 0.9);
    printf("✨ Post-SGD Momentum Calibration Adjustment: %.4f\n", weight_parameter);

    return 0;
}
