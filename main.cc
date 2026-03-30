#include <math.h>
#include "PRNG.h"
#include <algorithm>

//Function definition for monte carlo simulation
double monteCarlo(int samples, double St0, double strike, double sigma, double r);

int main(){
    
}


//Monte Carlo implementation.
double monteCarlo(int samples, double St0, double strike, double sigma, double r){
    int t = 0;
    double mu_t = (r - 0.5 * sigma * sigma) * t;
    double sigma_sqrt_t = sigma * sqrt(t);
    double total_payoff = 0.0;

    int seed = 1;

    for(int i = 0; i < samples; ++i){
        double randVariate = mersenneTwister(seed); //Probably more efficient to take this outside for loop and store No. of samples worth of random numbers first.

        double S_T = St0 * exp(mu_t + sigma_sqrt_t * randVariate);

        double path_payoff = std::max(S_T - strike, 0);
        total_payoff += path_payoff;
    }

    total_payoff = total_payoff/samples;

    double payoff_value = exp(-r * t) * total_payoff;

    return payoff_value;
}