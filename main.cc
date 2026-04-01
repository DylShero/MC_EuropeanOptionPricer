#include <math.h>
#include "PRNG.h"
#include <algorithm>
#include <iostream>
#include <omp.h>

//Function definition for monte carlo simulation
double monteCarloSerial(int samples, double St0, double strike, double sigma, double r, double T);

double monteCarloParallel(int samples, double St0, double strike, double sigma, double r, double T);

int main(){
    //Example inputs
    int samples = 1000000;       //Number of simulation paths (higher = more accurate, but slower)
    double St0 = 100.0;          //Initial stock price (S_0)
    double strike = 105.0;       //Strike price (K)
    double sigma = 0.20;         //Volatility (20%)
    double r = 0.05;             //Risk-free interest rate (5%)
    double T = 1.0;

    std::cout << "Running Monte Carlo simulation" << std::endl;
    std::cout << "Samples: " << samples << std::endl;

    //Call the function and store the result
    double startSerial = omp_get_wtime();
    double estimatedPriceSerial = monteCarloSerial(samples, St0, strike, sigma, r, T);
    double endSerial = omp_get_wtime();
    double serialTime = endSerial - startSerial;

    double startParallel = omp_get_wtime();
    double estimatedPriceParallel = monteCarloParallel(samples, St0, strike, sigma, r, T);
    double endParallel = omp_get_wtime();
    double parallelTime = endParallel - startParallel;

    std::cout << "-----------------------------------" << std::endl;
    std::cout << "Estimated Option Price (Serial): $" << estimatedPriceSerial << " Took: " << serialTime << " seconds" << std::endl;
    std::cout << "Estimated Option Price (Parallel): $" << estimatedPriceParallel << " Took: " << parallelTime << " seconds" << std::endl;

    return 0;
}


//Serial Monte Carlo implementation.
double monteCarloSerial(int samples, double St0, double strike, double sigma, double r, double T){
    double mu_t = (r - 0.5 * sigma * sigma) * T;
    double sigma_sqrt_t = sigma * sqrt(T);
    double total_payoff = 0.0;

    PRNG myGenerator(1);

    for(int i = 0; i < samples; ++i){
        double randVariate = myGenerator.getStandardNormal(); //Probably more efficient to take this outside for loop and store No. of samples worth of random numbers first.

        double S_T = St0 * exp(mu_t + sigma_sqrt_t * randVariate);

        double path_payoff = std::max(S_T - strike, 0.0);
        total_payoff += path_payoff;
    }

    total_payoff = total_payoff/samples;

    double payoff_value = exp(-r * T) * total_payoff;

    return payoff_value;
}

//Parallel Monte Carlo implementation.
double monteCarloParallel(int samples, double St0, double strike, double sigma, double r, double T){
    double mu_t = (r - 0.5 * sigma * sigma) * T;
    double sigma_sqrt_t = sigma * sqrt(T);
    double total_payoff = 0.0;

    #pragma omp parallel
    {
    //Each thread creates its own PRNG with a different seed to generate a
    // different array of random numbers.
    int thread_id = omp_get_thread_num();
    PRNG myGenerator(1 + thread_id);

    //Parallel reduction of total_payoff
    #pragma omp for reduction(+:total_payoff)
    for(int i = 0; i < samples; ++i){
        double randVariate = myGenerator.getStandardNormal(); //Probably more efficient to take this outside for loop and store No. of samples worth of random numbers first.

        double S_T = St0 * exp(mu_t + sigma_sqrt_t * randVariate);

        double path_payoff = std::max(S_T - strike, 0.0);
        total_payoff += path_payoff;
    }
    }

    total_payoff = total_payoff/samples;

    double payoff_value = exp(-r * T) * total_payoff;

    return payoff_value;
}